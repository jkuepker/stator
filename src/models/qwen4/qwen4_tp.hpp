#pragma once

// src/models/qwen4/qwen4_tp.hpp — Qwen4-35B-A3B tensor-parallel (TP = 1 | 2) layout, weight slicers, vocab-parallel
// lm_head reductions and the lockstep step-command channel (namespace stator::qwen4). Pure C++20 header (no
// <cuda_runtime.h>): the device side lives in kernels/qw4_tp_exact.cu (IEEE-strict, `qw4_tp_*_exact` kernels).
//
// ---------------------------------------------------------------------------------------------------------------
// Sharding contract (Megatron-style column -> row pairs; ONE AllReduce [R, D] per mixer and ONE per MoE block)
// ---------------------------------------------------------------------------------------------------------------
// Replicated on every rank (bit-identical copies, aliased from the full bundle):
//   embed_tokens [V, D], PLE (wired key / value / norms / conv + the UNWIRED 10M n-gram table), the final
//   hyper-connection mixer, every hyper-connection (attn_hc / mlp_hc: norm, down, up, inject), every RMSNorm weight
//   (FullAttn per-head q_norm / k_norm [head_dim] are shared across heads; GDN `norm` is [128] == [Dv], shared across
//   v heads), the QSA indexer (idx_qk [(ih + 1) * 128, D], idx_q_norm / idx_k_norm [128]: tiny, so every rank selects
//   the SAME sparse groups), the MoE router [E, D] (both ranks route identically) and sh_gate_scalar [1, D], and the
//   MTP fc_embedding / fc_hidden [D, D] + pre-fc norms + MTP mixer.
// Sharded (rank r of T, contiguous head / feature ranges; `_l` = local = full / T):
//   GDN (Hq = Hk = lin_k_heads, Hv = lin_v_heads, Dk = Dv = 128; v head j reads q/k head j / (Hv / Hk)):
//     qkv  [q(Hk*Dk) | k(Hk*Dk) | v(Hv*Dv), D] -> [q_l | k_l | v_l, D]  rows q: r*Hk_l*Dk.., k: Hk*Dk + r*Hk_l*Dk..,
//                                                                       v: 2*Hk*Dk + r*Hv_l*Dv..   (3 segments)
//     conv [C, 4] BF16 (no bias)                -> same 3 channel segments ([C_l, 4], C_l = 2*Hk_l*Dk + Hv_l*Dv)
//     z [Hv*Dv, D], b / a [Hv, D], A_log / dt_bias [Hv]  -> v-head rows r*Hv_l..
//     out [D, Hv*Dv]                            -> columns r*Hv_l*Dv.. (K split; partial sums AllReduced)
//     The local v head j_l reads local k head j_l / (Hv_l / Hk_l) == (global j / (Hv / Hk)) - r*Hk_l: contiguous
//     ranges preserve repeat_interleave exactly when Hv_l % Hk_l == 0.
//   FullAttn (Hq query heads, Hkv KV heads, head_dim hd; query head h reads KV head h / (Hq / Hkv)):
//     q_proj [Hq * (q_h(hd) | gate_h(hd)), D] (PER-HEAD INTERLEAVED, see qwen4_graph.cpp: gate = qg + hd,
//            g_head_stride = 2 * hd) -> rows r*Hq_l*2*hd .. (one contiguous range; each rank keeps whole heads)
//     k_proj / v_proj [Hkv*hd, D] -> rows r*Hkv_l*hd..;  o_proj [D, Hq*hd] -> columns r*Hq_l*hd..
//     KV cache / QSA state per rank: Hkv_l KV heads (35B, T = 2: ONE KV head per rank).
//   MoE (E routed experts all present on every rank, tensor-parallel over d_ff; gated shared expert likewise):
//     w_gate / w_up [E, I, D] -> [E, I_l, D] rows r*I_l..;  w_down [E, D, I] -> [E, D, I_l] columns r*I_l..
//       FP8_Block128 scales [E, I/128, D/128] / [E, D/128, I/128] slice along the 128-block axis (I_l % 128 == 0);
//       NVFP4_G16 block scales [E, N, K/16] (linear, not swizzled) slice rows / the K/16 axis (I_l % 64 == 0:
//       kernel contract K % 64), the per-expert F32 tensor scales [E] are replicated, and the sliced aux is written
//       in exactly the `.stator` aux layout `s_block | zero pad to 16 B | F32 [E]` (Nvfp4ExpertWeights::bind_*).
//     shared gate / up [Is, D] -> [Is_l, D];  shared down [D, Is] -> [D, Is_l].
//     out_r = routed_partial_r + rA(sigmoid(sh_gate_scalar . x)) * shared_partial_r  (sh_down has no bias, the
//     scalar gate is computed redundantly from the replicated weight) => sum_r out_r == routed + g * shared.
//   Dense projection quantisations (DenseWeight): BF16 / FP8_PerRow (row slices slice row_scale [N]; column slices
//     keep the FULL row_scale because it is indexed per output row) / NVFP4_G16 (s_block [N, K/16] sliced with the
//     data; the F32 s_tensor [1] replicated). The v0.16 startup FP8 cache (fp8_w / fp8_row_scale) slices like
//     FP8_PerRow.
//   Vocab-parallel lm_head [V, D]: V0 = min(align_up(ceil_div(V, 2), 128), V) (T = 2), V1 = V - V0; rank 0 owns
//     token ids [0, V0), rank 1 owns [V0, V). T = 1: V0 = V. Greedy argmax merges per-rank (max, global id) records;
//     full-vocab logits (Mode B T > 0, prompt_logprobs) are all-gathered and merged bit-exactly.
//   MTP (mtp.layers.0): its full-attention layer + MoE shard exactly like a trunk layer; fc_embedding / fc_hidden are
//     replicated (they feed the replicated hidden stream; a row-parallel fc would need an extra AllGather).
// AllReduces per decoded token: 2 per decoder layer (after attn.o / gdn.out and after the MoE combine).

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_weights.hpp"

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <vector>

// cudaStream_t is `CUstream_st*` (driver_types.h); forward-declared so this header stays CUDA-free.
struct CUstream_st;

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kTpMaxSize     = 2;    // supported tensor-parallel degrees: 1, 2
inline constexpr uint32_t kTpVocabAlign  = 128;  // vocab split point alignment (lm_head row tiles)
inline constexpr uint32_t kTpFp8Block    = 128;  // FP8_Block128 scale block (rows and columns)
inline constexpr uint32_t kTpNvfp4Group  = 16;   // NVFP4_G16 elements per E4M3 block scale
inline constexpr uint32_t kTpNvfp4KAlign = 64;   // NVFP4 kernel contract: K % 64 == 0 (nvfp4_gemv_exact / MoE)

// ---------------------------------------------------------------------------------------------------------------
// Ranges
// ---------------------------------------------------------------------------------------------------------------
// Half-open [offset, offset + count) range of rows / columns / heads / token ids within the FULL tensor.
struct TpRange {
    uint32_t offset = 0;
    uint32_t count  = 0;
    constexpr uint32_t end() const noexcept { return offset + count; }
    constexpr bool     empty() const noexcept { return count == 0; }
    constexpr bool     operator==(const TpRange& o) const noexcept { return offset == o.offset && count == o.count; }
};

constexpr uint32_t tp_ceil_div(uint32_t a, uint32_t b) noexcept { return b == 0 ? 0u : (a / b) + ((a % b) != 0u ? 1u : 0u); }
constexpr uint32_t tp_align_up(uint32_t a, uint32_t b) noexcept { return b == 0 ? a : tp_ceil_div(a, b) * b; }

// Vocab split point V0 (rank 0 owns [0, V0)). T = 1 => V. T = 2 => min(align_up(ceil_div(V, 2), 128), V).
constexpr uint32_t tp_vocab_split(uint32_t vocab, uint32_t tp_size) noexcept {
    if (tp_size <= 1u) return vocab;
    const uint32_t v0 = tp_align_up(tp_ceil_div(vocab, tp_size), kTpVocabAlign);
    return v0 < vocab ? v0 : vocab;
}
// Token-id range owned by `rank` (empty for an invalid rank).
constexpr TpRange tp_vocab_range(uint32_t vocab, uint32_t tp_size, uint32_t rank) noexcept {
    const uint32_t v0 = tp_vocab_split(vocab, tp_size);
    if (tp_size <= 1u) return rank == 0u ? TpRange{0u, vocab} : TpRange{};
    if (rank == 0u) return TpRange{0u, v0};
    if (rank == 1u) return TpRange{v0, vocab - v0};
    return TpRange{};
}
// Even split of `n` items (heads, features) over `tp_size` ranks; requires n % tp_size == 0 (checked by the layout).
constexpr TpRange tp_even_range(uint32_t n, uint32_t tp_size, uint32_t rank) noexcept {
    if (tp_size == 0u || rank >= tp_size) return TpRange{};
    const uint32_t per = n / tp_size;
    return TpRange{rank * per, per};
}

static_assert(tp_vocab_split(k35bVocab, 2) == 124160u && (124160u % kTpVocabAlign) == 0u, "35B vocab split");
static_assert(tp_vocab_range(k35bVocab, 2, 1).end() == k35bVocab, "35B vocab ranges tile [0, V)");
static_assert(tp_vocab_split(100u, 2) == 100u && tp_vocab_range(100u, 2, 1).count == 0u, "tiny vocab clamps");

// ---------------------------------------------------------------------------------------------------------------
// Tensor families and their sharding rule
// ---------------------------------------------------------------------------------------------------------------
enum class TpShard : uint8_t {
    Replicated = 0,  // full copy on every rank
    RowSplit   = 1,  // output-feature (N) rows: column-parallel linear
    ColSplit   = 2,  // input-feature (K) columns: row-parallel linear, partial sums AllReduced
    VocabSplit = 3,  // lm_head rows by token-id range
};

enum class TpTensor : uint8_t {
    Embed, LmHead, FinalMixer, Ple, HcNorm, HcDown, HcUp, HcInject,
    GdnQkv, GdnConv, GdnZ, GdnB, GdnA, GdnALog, GdnDtBias, GdnNorm, GdnOut,
    AttnQ, AttnK, AttnV, AttnO, AttnQNorm, AttnKNorm, IdxQk, IdxQNorm, IdxKNorm,
    MoeRouter, MoeGate, MoeUp, MoeDown, SharedGate, SharedUp, SharedDown, SharedGateScalar,
    MtpFcEmbedding, MtpFcHidden, MtpNorms,
};

constexpr TpShard tp_shard_of(TpTensor t) noexcept {
    switch (t) {
        case TpTensor::LmHead: return TpShard::VocabSplit;
        case TpTensor::GdnQkv: case TpTensor::GdnConv: case TpTensor::GdnZ: case TpTensor::GdnB: case TpTensor::GdnA:
        case TpTensor::GdnALog: case TpTensor::GdnDtBias: case TpTensor::AttnQ: case TpTensor::AttnK:
        case TpTensor::AttnV: case TpTensor::MoeGate: case TpTensor::MoeUp: case TpTensor::SharedGate:
        case TpTensor::SharedUp:
            return TpShard::RowSplit;
        case TpTensor::GdnOut: case TpTensor::AttnO: case TpTensor::MoeDown: case TpTensor::SharedDown:
            return TpShard::ColSplit;
        case TpTensor::Embed: case TpTensor::FinalMixer: case TpTensor::Ple: case TpTensor::HcNorm:
        case TpTensor::HcDown: case TpTensor::HcUp: case TpTensor::HcInject: case TpTensor::GdnNorm:
        case TpTensor::AttnQNorm: case TpTensor::AttnKNorm: case TpTensor::IdxQk: case TpTensor::IdxQNorm:
        case TpTensor::IdxKNorm: case TpTensor::MoeRouter: case TpTensor::SharedGateScalar:
        case TpTensor::MtpFcEmbedding: case TpTensor::MtpFcHidden: case TpTensor::MtpNorms:
            return TpShard::Replicated;
    }
    return TpShard::Replicated;
}

// ---------------------------------------------------------------------------------------------------------------
// Quantisation plan (bundle tier) for validation + wired-byte estimates
// ---------------------------------------------------------------------------------------------------------------
struct TpQuantPlan {
    QuantKind dense   = QuantKind::None;          // GDN qkv / z / out, attention q / k / v / o, idx_qk
    QuantKind hc      = QuantKind::None;          // hyper-connection down / up (replicated)
    QuantKind shared  = QuantKind::None;          // shared expert gate / up / down
    QuantKind experts = QuantKind::FP8_Block128;  // routed experts: FP8_Block128 | NVFP4_G16
    QuantKind mtp_fc  = QuantKind::None;          // MTP fc_embedding / fc_hidden (replicated)
    bool      include_mtp = true;                 // count mtp.layers.0 when the config carries it

    // `.stator` weight_tier = 1: NVFP4_G16 everywhere except BF16 embeddings / lm_head / norms / router.
    static TpQuantPlan nvfp4_tier() noexcept {
        TpQuantPlan p;
        p.dense = p.hc = p.shared = p.experts = p.mtp_fc = QuantKind::NVFP4_G16;
        return p;
    }
    // Qwen/Qwen4-35B-A3B-FP8: FP8_PerRow dense, FP8_Block128 routed experts, BF16 shared expert.
    static TpQuantPlan fp8_tier() noexcept {
        TpQuantPlan p;
        p.dense = p.hc = p.mtp_fc = QuantKind::FP8_PerRow;
        p.experts = QuantKind::FP8_Block128;
        p.shared  = QuantKind::None;
        return p;
    }
};

// Bytes of one dense [n, k] projection / one stacked [e, n, k] expert projection (data + aux) in `.stator` layout.
uint64_t tp_dense_bytes(QuantKind q, uint64_t n, uint64_t k) noexcept;
uint64_t tp_expert_bytes(QuantKind q, uint64_t e, uint64_t n, uint64_t k) noexcept;

struct TpWiredEstimate {
    uint64_t replicated_bytes    = 0;  // identical on every rank
    uint64_t sharded_bytes       = 0;  // this rank's slices (incl. its lm_head rows)
    uint64_t total_bytes         = 0;  // replicated + sharded (WIRED only: the PLE n-gram table is unwired)
    uint64_t routed_expert_bytes = 0;  // subset of sharded
    uint64_t lm_head_bytes       = 0;  // subset of sharded
    double   total_gib() const noexcept { return double(total_bytes) / double(1ull << 30); }
};

// ---------------------------------------------------------------------------------------------------------------
// Qwen4TpLayout — validated per-rank slice geometry
// ---------------------------------------------------------------------------------------------------------------
struct Qwen4TpLayout {
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;

    // Trunk (replicated)
    uint32_t hidden     = 0;  // D
    uint32_t vocab      = 0;  // V
    uint32_t num_layers = 0;
    uint32_t num_gdn    = 0;
    uint32_t num_full   = 0;
    uint32_t hc_count   = 0;
    uint32_t hc_lowrank = 0;

    // Gated DeltaNet (q heads == k heads == lin_k_heads)
    uint32_t gdn_hk = 0, gdn_hv = 0, gdn_dk = 0, gdn_dv = 0, conv_kernel = 0;
    uint32_t gdn_hk_local = 0, gdn_hv_local = 0;
    uint32_t gdn_conv_dim = 0, gdn_conv_dim_local = 0;
    TpRange  gdn_k_heads;  // == q heads
    TpRange  gdn_v_heads;

    // Full gated attention + QSA indexer (indexer replicated)
    uint32_t attn_hq = 0, attn_hkv = 0, head_dim = 0;
    uint32_t attn_hq_local = 0, attn_hkv_local = 0;
    uint32_t idx_heads = 0, idx_head_dim = 0;
    TpRange  attn_q_heads;
    TpRange  attn_kv_heads;

    // MoE
    uint32_t num_experts = 0, moe_inter = 0, moe_inter_local = 0, shared_inter = 0, shared_inter_local = 0;
    TpRange  moe_ff;     // routed gate / up rows, down columns
    TpRange  shared_ff;  // shared gate / up rows, down columns

    // Vocab-parallel lm_head
    uint32_t vocab_split = 0;  // V0
    TpRange  vocab_rows;       // this rank's token ids / lm_head rows

    // PLE / MTP
    bool     ple_present   = false;
    uint32_t ple_embed_dim = 0;
    bool     mtp_present   = false;  // cfg.mtp_usable()

    // Validates tp_size in {1, 2}, tp_rank < tp_size and every divisibility rule above (InvalidArgument naming the
    // violated rule). Quantisation-specific alignment is checked separately by validate_quant().
    static Status create(const Qwen4Config& cfg, uint32_t tp_size, uint32_t tp_rank, Qwen4TpLayout* out);

    // FP8_Block128 experts: I_l % 128 == 0 and D % 128 == 0. NVFP4_G16 experts: I_l % 64 == 0 (=> % 16) and
    // D % 64 == 0. NVFP4 dense: every local K (D, Hv_l*Dv, Hq_l*hd) % 64 == 0. NVFP4 shared: Is_l % 64 == 0.
    // Quantised shared experts require NVFP4 routed experts (same rule as Qwen4Weights::load). Unsupported kinds =>
    // Unsupported.
    Status validate_quant(const TpQuantPlan& plan) const;

    // Copy of `full` with the per-rank head / feature counts (lin_k_heads, lin_v_heads, num_heads, num_kv_heads,
    // moe_inter, shared_inter). `vocab` stays global (embed_tokens is replicated; the lm_head range is vocab_rows).
    Qwen4Config make_local_config(const Qwen4Config& full) const;

    // ---- per-tensor offset / extent helpers (rows or K columns within the FULL tensor) ----------------------------
    TpRange gdn_qkv_q_rows() const noexcept { return {gdn_k_heads.offset * gdn_dk, gdn_hk_local * gdn_dk}; }
    TpRange gdn_qkv_k_rows() const noexcept {
        return {gdn_hk * gdn_dk + gdn_k_heads.offset * gdn_dk, gdn_hk_local * gdn_dk};
    }
    TpRange gdn_qkv_v_rows() const noexcept {
        return {2u * gdn_hk * gdn_dk + gdn_v_heads.offset * gdn_dv, gdn_hv_local * gdn_dv};
    }
    TpRange gdn_z_rows() const noexcept { return {gdn_v_heads.offset * gdn_dv, gdn_hv_local * gdn_dv}; }
    TpRange gdn_head_rows() const noexcept { return gdn_v_heads; }  // b / a rows, A_log / dt_bias elements
    TpRange gdn_out_cols() const noexcept { return gdn_z_rows(); }
    // Local k head read by local v head `j_local` (== global mapping minus this rank's first k head).
    uint32_t gdn_local_k_head_of_v(uint32_t j_local) const noexcept {
        const uint32_t grp = gdn_hk_local == 0 ? 1u : gdn_hv_local / gdn_hk_local;
        return grp == 0 ? 0u : j_local / grp;
    }
    TpRange attn_q_rows() const noexcept { return {attn_q_heads.offset * 2u * head_dim, attn_hq_local * 2u * head_dim}; }
    TpRange attn_kv_rows() const noexcept { return {attn_kv_heads.offset * head_dim, attn_hkv_local * head_dim}; }
    TpRange attn_o_cols() const noexcept { return {attn_q_heads.offset * head_dim, attn_hq_local * head_dim}; }
    TpRange lm_head_rows() const noexcept { return vocab_rows; }
    uint32_t vocab_offset() const noexcept { return vocab_rows.offset; }
    uint32_t vocab_local() const noexcept { return vocab_rows.count; }
    TpRange  vocab_range_of(uint32_t rank) const noexcept { return tp_vocab_range(vocab, tp_size, rank); }

    // AllReduce([R, D]) calls per decoded token (trunk + MTP layer when present).
    uint32_t allreduces_per_token() const noexcept { return tp_size > 1u ? 2u * num_layers : 0u; }

    // Wired bytes resident on THIS rank for `plan` (the unwired PLE n-gram table is excluded).
    TpWiredEstimate estimate_wired_bytes(const TpQuantPlan& plan) const noexcept;
};

// ---------------------------------------------------------------------------------------------------------------
// Device slicing / reduction launchers (kernels/qw4_tp_exact.cu). All are CUDA-Graph capturable: no host sync, no
// allocation, validation before launch (InvalidArgument, nothing written), launch errors => CudaError. Copies are
// pure bit moves (exact for every dtype, NaN payloads and -0 preserved). src / dst must not overlap.
// ---------------------------------------------------------------------------------------------------------------
namespace tp {

// Generic byte box: src [batch, src_rows, src_pitch] -> dst [batch, row_count, dst_pitch]
//   dst[b, i, 0 .. col_bytes) = src[b, row_offset + i, col_byte_offset .. + col_bytes).
struct CopyBoxArgs {
    BufferView src;
    BufferView dst;
    uint32_t   batch           = 1;
    uint32_t   src_rows        = 0;
    uint64_t   src_pitch       = 0;  // bytes per src row
    uint32_t   row_offset      = 0;
    uint32_t   row_count       = 0;
    uint64_t   col_byte_offset = 0;
    uint64_t   col_bytes       = 0;
    uint64_t   dst_pitch       = 0;  // bytes per dst row (0 => col_bytes)
};
Status copy_box(CudaStream& s, const CopyBoxArgs& a);  // qw4_tp_copy_box_exact

// BF16 [batch, n, k] -> rows [row_offset, +row_count) / columns [col_offset, +col_count).
Status slice_bf16_rows(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                       uint32_t k, TpRange rows);  // qw4_tp_slice_bf16_rows_exact
Status slice_bf16_cols(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                       uint32_t k, TpRange cols);  // qw4_tp_slice_bf16_cols_exact
// F32 [batch, n, k] sub-box (scales).
Status slice_f32_box(CudaStream& s, const BufferView& src, const BufferView& dst, uint32_t batch, uint32_t n,
                     uint32_t k, TpRange rows, TpRange cols);  // qw4_tp_copy_box_exact

enum class Fp8ScaleMode : uint8_t {
    None     = 0,  // data only
    PerRow   = 1,  // F32 [batch, n]: row slices slice it, column slices copy it whole
    Block128 = 2,  // F32 [batch, n / 128, k / 128]: sliced along the split axis (offset / count % 128 == 0)
};
// U8 E4M3 [batch, n, k] + its scale, in ONE launch.
struct Fp8SliceArgs {
    BufferView   w_src, w_dst;
    BufferView   s_src, s_dst;
    uint32_t     batch = 1;
    uint32_t     n     = 0;
    uint32_t     k     = 0;
    TpRange      range;  // rows (slice_fp8_rows) or columns (slice_fp8_cols)
    Fp8ScaleMode scale = Fp8ScaleMode::None;
};
Status slice_fp8_rows(CudaStream& s, const Fp8SliceArgs& a);  // qw4_tp_slice_fp8_rows_exact
Status slice_fp8_cols(CudaStream& s, const Fp8SliceArgs& a);  // qw4_tp_slice_fp8_cols_exact

// NVFP4_G16 packed E2M1 U8 [batch, n, k / 2] + linear E4M3 block scales U8 [batch, n, k / 16], in ONE launch.
// Columns: range.offset % 16 == 0 && range.count % 16 == 0 (byte offset offset / 2, scale column offset / 16).
// The per-tensor F32 scales are not touched (replicated by the caller).
struct Nvfp4SliceArgs {
    BufferView w_src, w_dst;      // U8 [batch, n, k / 2]
    BufferView sb_src, sb_dst;    // U8 [batch, n, k / 16]
    uint32_t   batch = 1;
    uint32_t   n     = 0;
    uint32_t   k     = 0;          // % 16 == 0
    TpRange    range;
};
Status slice_nvfp4_rows(CudaStream& s, const Nvfp4SliceArgs& a);  // qw4_tp_slice_nvfp4_rows_exact
Status slice_nvfp4_cols(CudaStream& s, const Nvfp4SliceArgs& a);  // qw4_tp_slice_nvfp4_cols_exact

// Fused GDN [q(hk*dk) | k(hk*dk) | v(hv*dv)] rows of `row_bytes` each -> [q_l | k_l | v_l] for (tp_rank, tp_size),
// in ONE launch. Covers the qkv weight (BF16 row_bytes = 2 D, FP8 D, NVFP4 D / 2), its FP8 row_scale (4) / NVFP4
// block scales (D / 16) and the depthwise conv1d weight [C, 4] BF16 (8).
struct GdnQkvSliceArgs {
    BufferView src, dst;
    uint32_t   hk = 0, hv = 0, dk = 0, dv = 0;
    uint32_t   tp_size = 1, tp_rank = 0;
    uint64_t   row_bytes = 0;
};
Status slice_gdn_qkv(CudaStream& s, const GdnQkvSliceArgs& a);  // qw4_tp_slice_gdn_qkv_exact

// Vocab-parallel greedy top-1 record: packed F32 [rows, 2] = (max value bits, global token id bits as u32).
// Mode A (local_logits invalid): from a local argmax (ids I32 [rows] local ids, vals F32 [rows]); an id outside
//   [0, vocab_local) marks "no candidate". Mode B (local_logits valid): scans F32 [rows, logit_stride] over
//   [0, vocab_local) with the qw4_argmax order. vocab_local == 0 / no candidate => (qNaN 0x7FC00000, 0xFFFFFFFF),
//   which loses against every real record.
struct VocabTop1PackArgs {
    BufferView local_logits;
    uint32_t   logit_stride = 0;  // 0 => vocab_local
    BufferView local_ids, local_vals;
    BufferView packed;            // F32 [rows, 2]
    uint32_t   rows         = 1;
    uint32_t   vocab_local  = 0;
    uint32_t   vocab_offset = 0;
};
Status vocab_top1_pack(CudaStream& s, const VocabTop1PackArgs& a);  // qw4_tp_vocab_top1_pack_exact

// Reduces gathered F32 [tp_size, rows, 2] records (rank-major) to the global argmax with the qw4_argmax total order:
// NaN loses to any number, larger value wins, equal values (incl. -0 == +0) and NaN-vs-NaN => lowest token id.
struct VocabTop1ReduceArgs {
    BufferView gathered;    // F32 [tp_size, rows, 2]
    BufferView out_ids;     // I32 [rows]
    BufferView out_vals;    // F32 [rows] (optional)
    BufferView out_packed;  // F32 [rows, 2] (optional)
    uint32_t   rows    = 1;
    uint32_t   tp_size = 1;
};
Status vocab_top1_reduce(CudaStream& s, const VocabTop1ReduceArgs& a);  // qw4_tp_vocab_top1_reduce_exact

// Full-vocab merge: gathered [tp_size, rows, v0_pitch] (rank q holds its vocab range in columns [0, count_q)) ->
// full [rows, full_stride] (columns [offset_q, offset_q + count_q)), elem_bytes in {2, 4}.
struct VocabMergeArgs {
    BufferView gathered, full;
    uint32_t   rows        = 1;
    uint32_t   vocab       = 0;
    uint32_t   v0_pitch    = 0;  // elements per gathered row (== V0)
    uint32_t   full_stride = 0;  // elements per full row (0 => vocab)
    uint32_t   tp_size     = 1;
    uint32_t   elem_bytes  = 4;
};
Status vocab_merge(CudaStream& s, const VocabMergeArgs& a);  // qw4_tp_vocab_merge_exact

// ---- v24 vocab-parallel NVFP4 draft head top-2 (16 B records, u32[4] wire layout of Qw4DraftTop2 in
// kernels/qw4_graph_ctrl.cuh: {v1 F32 bits, id1, v2 F32 bits, flags}) ------------------------------------------
// Pack: this rank's local record (LOCAL id1 in [0, vocab_local)) -> wire record with the GLOBAL id1 = vocab_offset +
// id1. A missing local_top2 view, vocab_local == 0, a record without kQw4DraftTop2HasTop1, or id1 >= vocab_local =>
// the "none" record {-inf, 0xFFFFFFFF, -inf, flags 0}. Values are re-canonicalised (NaN -> -inf, -0 -> +0: the
// HeadScreen key order) and the runner-up is dropped unless both flags are set. One thread, pure bit moves.
struct DraftTop2PackArgs {
    BufferView local_top2;        // 16 B, 4-byte aligned (optional)
    BufferView packed;            // 16 B, 4-byte aligned
    uint32_t   vocab_local  = 0;
    uint32_t   vocab_offset = 0;
};
Status draft_top2_pack(CudaStream& s, const DraftTop2PackArgs& a);  // qw4_tp_draft_top2_pack_exact

// Reduces gathered [tp_size] wire records (rank-major) to the TP = 1 draft result, BITWISE:
//   winner    = the record with the largest HeadScreen key (canonical v1, then LOWEST global id) -- TP = 1's top-1 key;
//   runner-up = the largest canonical value among { winner.v2 (if it has a runner-up), every other rank's v1 (if it
//               has a top-1) } -- the global distinct-row runner-up of the union of the disjoint per-rank scans;
//   out_token = winner global id (0 when no rank scanned a row, as the TP = 1 kernel's empty key);
//   out_margin (optional) = +inf without a runner-up, else winner.v1 - runner_up evaluated EXACTLY as the TP = 1
//               draft kernel does (that kernel lives in a --use_fast_math TU => sub.ftz.f32; reproduced here with
//               IEEE-RN subtraction + explicit integer flush of subnormal operands / results to signed zero);
//   out_top2  (optional, 16 B) = {winner.v1, winner global id, runner-up value, flags} (none record if no winner).
struct DraftTop2ReduceArgs {
    BufferView gathered;          // u32 [tp_size, 4]
    BufferView out_token;         // I32 [1]
    BufferView out_margin;        // F32 [1] (optional)
    BufferView out_top2;          // 16 B global record (optional)
    uint32_t   tp_size = 1;
};
Status draft_top2_reduce(CudaStream& s, const DraftTop2ReduceArgs& a);  // qw4_tp_draft_top2_reduce_exact

// cudaStreamSynchronize(stream) (nullptr => legacy default stream).
Status stream_synchronize(CUstream_st* stream);

} // namespace tp

// ---------------------------------------------------------------------------------------------------------------
// Host weight slicers (qwen4_tp.cpp). Each sliced tensor gets its own 256 B aligned device allocation appended to
// `storage`; replicated tensors alias the full views. Work is enqueued on `stream` (synchronise before use / before
// releasing the full weights).
// ---------------------------------------------------------------------------------------------------------------
struct TpShardStorage {
    std::vector<CudaBuffer> buffers;
    uint64_t                bytes = 0;
};

enum class TpSplitAxis : uint8_t { Rows = 0, Cols = 1 };

// DenseWeight [N, K] (BF16 / FP8_PerRow / NVFP4_G16 + the optional v0.16 FP8 cache) -> rows or K columns `r`.
Status tp_slice_dense(CudaDevice& dev, CudaStream& stream, const DenseWeight& full, TpSplitAxis axis, TpRange r,
                      TpShardStorage* storage, DenseWeight* out);
// BF16 [n, k] rows (b / a / A_log / dt_bias / lm_head).
Status tp_slice_bf16_rows(CudaDevice& dev, CudaStream& stream, const BufferView& full, uint32_t n, uint32_t k,
                          TpRange rows, TpShardStorage* storage, BufferView* out);
// Routed experts: gate / up rows and down columns over d_ff range `ff` (FP8_Block128 or NVFP4_G16).
Status tp_slice_experts(CudaDevice& dev, CudaStream& stream, const ExpertStack& full, TpRange ff,
                        TpShardStorage* storage, ExpertStack* out);

Status tp_slice_gdn(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const GdnWeights& full,
                    TpShardStorage* storage, GdnWeights* out);
Status tp_slice_attn(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const AttnWeights& full,
                     TpShardStorage* storage, AttnWeights* out);
Status tp_slice_moe(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const MoeWeights& full,
                    TpShardStorage* storage, MoeWeights* out);
Status tp_slice_layer(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const LayerWeights& full,
                      TpShardStorage* storage, LayerWeights* out);
Status tp_slice_mtp(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const MtpWeights& full,
                    TpShardStorage* storage, MtpWeights* out);
// lm_head BF16 [V, D] (V = L.vocab, D = L.hidden; the view must hold V * D * 2 bytes, checked for every tp_size)
// -> [V_local, D]. tp_size == 1 aliases; an empty rank range yields an invalid view, no allocation.
Status tp_slice_lm_head(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const BufferView& full,
                        TpShardStorage* storage, BufferView* out);
// Quantised / tiered lm_head as a DenseWeight [V, D] (BF16 / FP8_PerRow / NVFP4_G16, + the optional FP8 cache), e.g.
// the HeadScreen tiers. Distinct name on purpose: DenseWeight converts implicitly to its raw BufferView payload, so an
// overload could silently route a quantised weight through the BF16 slicer. n_rows / k_cols must equal [V, D].
Status tp_slice_lm_head_dense(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const DenseWeight& full,
                              TpShardStorage* storage, DenseWeight* out);

// One rank's resolved weights (same POD views as Qwen4Weights; replicated tensors alias the full weights).
struct Qwen4TpWeights {
    BufferView                embed;    // replicated [V, D]
    BufferView                lm_head;  // [V_local, D]
    HcWeights                 mixer;    // replicated
    std::vector<LayerWeights> layers;
    PleWeights                ple;      // replicated (unwired table pointer shared)
    MtpWeights                mtp;
    bool                      has_nvfp4_experts = false;
    TpShardStorage            storage;
};
Status tp_shard_weights(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& stream, const Qwen4Weights& full,
                        Qwen4TpWeights* out);

// ---------------------------------------------------------------------------------------------------------------
// Vocab-parallel collectives (CollectiveBackend::all_gather_bf16 used as a raw byte transport: 2 bytes per "element";
// a gather never does arithmetic, so float payloads, NaNs and -0 travel bit-exactly; rank q's block lands at
// recv + q * send_bytes). tp_size == 1: no collective call.
// ---------------------------------------------------------------------------------------------------------------
struct TpVocabTop1Args {
    BufferView local_logits;   // mode B: F32 [rows, logit_stride] (local vocab columns)
    uint32_t   logit_stride = 0;
    BufferView local_ids;      // mode A: I32 [rows] LOCAL argmax ids
    BufferView local_vals;     // mode A: F32 [rows]
    BufferView packed;         // scratch F32 [rows, 2]
    BufferView gathered;       // scratch F32 [tp_size, rows, 2]
    BufferView out_ids;        // I32 [rows] global argmax ids
    BufferView out_vals;       // F32 [rows] (optional)
    uint32_t   rows = 1;
};
Status qw4_tp_vocab_top1_allreduce(CollectiveBackend& comm, CudaStream& stream, const Qwen4TpLayout& L,
                                   const TpVocabTop1Args& a);

struct TpVocabMergeArgs {
    BufferView local_logits;   // [rows, local_stride] (this rank's vocab_local columns)
    uint32_t   local_stride = 0;  // elements (0 => vocab_local)
    BufferView send;           // scratch [rows, V0] (tp_size > 1)
    BufferView gathered;       // scratch [tp_size, rows, V0] (tp_size > 1)
    BufferView full;           // [rows, full_stride]
    uint32_t   full_stride = 0;   // elements (0 => vocab)
    uint32_t   rows        = 1;
    uint32_t   elem_bytes  = 4;   // 4 (F32 logits) or 2 (BF16)
};
// tp_size == 1: passthrough (no-op when full aliases local with the same stride, else one exact copy).
Status qw4_tp_vocab_allgather_or_merge(CollectiveBackend& comm, CudaStream& stream, const Qwen4TpLayout& L,
                                       const TpVocabMergeArgs& a);

// Required scratch bytes.
inline uint64_t tp_top1_gathered_bytes(uint32_t tp_size, uint32_t rows) noexcept {
    return uint64_t(tp_size) * rows * 2u * 4u;
}
inline uint64_t tp_merge_gathered_bytes(const Qwen4TpLayout& L, uint32_t rows, uint32_t elem_bytes) noexcept {
    return uint64_t(L.tp_size) * rows * L.vocab_split * elem_bytes;
}

// ---------------------------------------------------------------------------------------------------------------
// v24 TP2_HEADSCREEN: sharded FP8 HeadScreen (mode A) + sharded NVFP4 MTP draft head
// ---------------------------------------------------------------------------------------------------------------
// HeadScreen greedy head under TP = 2 (exact): each rank runs qw4_head_screen_candidates (rows = 1, out_logit) or
// qw4_head_screen_batch (rows = batch_bucket <= kMaxHeadScreenBatch = 16, out_logits) on ITS lm_head shard, then
// qw4_tp_vocab_top1_allreduce in mode A (local_logits = BufferView{}, local_ids = the local tokens, local_vals = the
// local exact logits). HeadScreen logits are canonical key values (no NaN, no -0), on which the qw4_argmax order used
// by the reduce equals the HeadScreen key order, so the merged (id, value) is BITWISE the TP = 1 HeadScreen result.
// Dead batch slots carry (-1, qNaN) and merge to id -1 on every rank. The packed / gathered scratch of the TP lm_head
// (tp_top1_gathered_bytes(tp_size, rows), rows <= 16) covers every batch bucket.
//
// Draft head under TP = 2: rank r runs qw4_head_screen_draft_nvfp4(..., shortlist_n = scan.head_rows, out_margin =
// BufferView{} (or a scratch), fit_grid, fused, out_top2 = <16 B local record>, tail_rows = scan.tail_rows) with
// scan = tp_draft_scan_range(L, shortlist_n) (skipped, with local_top2 = BufferView{}, when scan.skip), then
// qw4_tp_draft_top2_allreduce. Each row's NVFP4 logit depends only on that row's quantised weights (quantisation is
// per row) and x, the per-rank scans partition the TP = 1 scan set, and the top-2 merge is a max over exact keys =>
// draft token AND margin are BITWISE the TP = 1 qw4_head_screen_draft_nvfp4(shortlist_n, out_margin) result.
inline constexpr uint64_t kTpDraftTop2Bytes = 16;  // sizeof(Qw4DraftTop2)
inline uint64_t tp_draft_top2_gathered_bytes(uint32_t tp_size) noexcept { return uint64_t(tp_size) * kTpDraftTop2Bytes; }
// Any TP lm_head top-1 scratch sized for >= 2 rows (packed rows * 8 B, gathered tp_size * rows * 8 B; the engine's is
// sized for kTpHeadRows >= 16) already holds one draft record (packed) and one per rank (gathered).
static_assert(kTpDraftTop2Bytes <= 2u * 8u, "a draft top-2 record fits the packed top-1 scratch of 2 rows");

// Per-rank explicit draft scan range (qw4_head_screen_draft_nvfp4's (shortlist_n = head_rows, tail_rows) pair, LOCAL
// rows of the shard): rows [0, head_rows) U [Vl - tail_rows, Vl). (0, 0) => the FULL shard (qw4_draft_scan_plan).
// skip => this rank scans NO row (empty shard or empty intersection): do not launch the draft head, pass
// local_top2 = BufferView{} to qw4_tp_draft_top2_allreduce.
struct TpDraftScan {
    uint32_t head_rows = 0;
    uint32_t tail_rows = 0;
    bool     skip      = false;
};
// Intersection of the GLOBAL explicit scan set of qw4_draft_scan_plan(vocab, head_rows, tail_rows) (explicit mode:
// [0, H) U [V - T, V) when (H > 0 || T > 0) && T < V && H < V - T, else all of [0, V)) with rank `rank`'s vocab shard,
// as a LOCAL prefix / suffix pair. The prefix and suffix are disjoint, so the kernel never re-maps or double-visits.
constexpr TpDraftScan tp_draft_scan_split(uint32_t vocab, uint32_t tp_size, uint32_t rank, uint32_t head_rows,
                                          uint32_t tail_rows) noexcept {
    const TpRange r = tp_vocab_range(vocab, tp_size, rank);
    TpDraftScan   out{};
    if (r.count == 0u) {
        out.skip = true;
        return out;
    }
    const bool partial = (head_rows > 0u || tail_rows > 0u) && tail_rows < vocab && head_rows < vocab - tail_rows;
    if (!partial) {
        return out;  // full shard
    }
    const uint32_t tail_begin = vocab - tail_rows;  // global [tail_begin, V)
    out.head_rows = head_rows > r.offset ? (head_rows - r.offset < r.count ? head_rows - r.offset : r.count) : 0u;
    out.tail_rows = r.end() > tail_begin ? (r.end() - tail_begin < r.count ? r.end() - tail_begin : r.count) : 0u;
    out.skip      = out.head_rows == 0u && out.tail_rows == 0u;
    return out;
}
static_assert(tp_draft_scan_split(248320u, 2, 0, 32768u, 512u).head_rows == 32768u &&
                  tp_draft_scan_split(248320u, 2, 0, 32768u, 512u).tail_rows == 0u &&
                  tp_draft_scan_split(248320u, 2, 1, 32768u, 512u).head_rows == 0u &&
                  tp_draft_scan_split(248320u, 2, 1, 32768u, 512u).tail_rows == 512u,
              "35B shortlist: rank 0 scans the head, rank 1 the special-token tail");
static_assert(tp_draft_scan_split(1000u, 2, 0, 100u, 512u).head_rows == 100u &&
                  tp_draft_scan_split(1000u, 2, 0, 100u, 512u).tail_rows == 24u &&
                  tp_draft_scan_split(1000u, 2, 1, 100u, 512u).tail_rows == 488u,
              "a tail wider than V1 spills into rank 0's suffix");
static_assert(!tp_draft_scan_split(100u, 2, 0, 0u, 0u).skip && tp_draft_scan_split(100u, 2, 1, 0u, 0u).skip,
              "full scan; the empty rank-1 shard skips");

// The per-rank range of the TP = 1 call qw4_head_screen_draft_nvfp4(shortlist_n) (legacy v0.9 rule: shortlist iff
// shortlist_n > 0 && shortlist_n + kDraftShortlistTailRows < V, else the full vocabulary). TP = 1 => {shortlist_n,
// kDraftShortlistTailRows} or the full shard. A rank with an active shortlist and vocab_local > 0 never skips.
TpDraftScan tp_draft_scan_range(const Qwen4TpLayout& L, uint32_t shortlist_n) noexcept;

// Global draft top-2 merge: pack (local -> global id) + all_gather_bf16 of the raw 16 B record (8 "bf16 elements",
// bit-exact transport) + reduce (tp::draft_top2_reduce) => out_token / out_margin / out_top2 identical on every rank.
// tp_size == 1: no collective (gathered = packed). Zero host syncs / allocations: CUDA-Graph capturable.
struct TpDraftTop2Args {
    BufferView local_top2;  // 16 B Qw4DraftTop2 of THIS rank's scan (LOCAL id1); BufferView{} => no row scanned
    BufferView packed;      // scratch >= kTpDraftTop2Bytes, 4-byte aligned (must not alias local_top2 / gathered)
    BufferView gathered;    // scratch >= tp_draft_top2_gathered_bytes(tp_size), 4-byte aligned (tp_size > 1)
    BufferView out_token;   // I32 [1] global draft token
    BufferView out_margin;  // F32 [1] (optional) TP = 1 qw4_head_screen_draft_nvfp4 out_margin, bitwise
    BufferView out_top2;    // 16 B (optional) global record {v1, global id, runner-up value, flags}
};
Status qw4_tp_draft_top2_allreduce(CollectiveBackend& comm, CudaStream& stream, const Qwen4TpLayout& L,
                                   const TpDraftTop2Args& a);

// Live rollback: STATOR_NO_V24_TP2_HEADSCREEN=1 => TP = 2 keeps the v23 exact vocab-parallel lm_head GEMV heads
// (no sharded HeadScreen / NVFP4 draft head). Re-read on EVERY call (never cached; record-time for captured graphs).
bool tp2_headscreen_v24_enabled() noexcept;

// ---------------------------------------------------------------------------------------------------------------
// v25 TP = 2 DFlash2 collectives: hidden-state broadcast (rank 0 -> all ranks) + per-rank lm_head top-16 gather
// ---------------------------------------------------------------------------------------------------------------
// Both helpers transport raw bit patterns over CollectiveBackend::all_gather_bf16 (no arithmetic, zero host sync,
// CUDA-Graph capturable). tp_size == 1: no collective call.
inline constexpr uint32_t kTpDFlashTopK              = 16u;
inline constexpr uint64_t kTpDFlashStatusTrailerBytes = 16u;  // 16 B aligned per-rank status trailer (u32 ok flag + pad)
inline constexpr uint64_t tp_dflash_top16_pack_bytes(uint32_t rows) noexcept {
    // Per rank: rows * 16 * sizeof(int32_t) ids + rows * 16 * sizeof(float) vals (128 B/row) + 16 B status trailer.
    return uint64_t(rows) * kTpDFlashTopK * 8u + kTpDFlashStatusTrailerBytes;
}
inline constexpr uint64_t tp_dflash_top16_gathered_bytes(uint32_t tp_size, uint32_t rows) noexcept {
    return uint64_t(tp_size) * tp_dflash_top16_pack_bytes(rows);
}

// Broadcast rank 0's BF16 [rows, D] DFlash2 final-normed hidden rows to every rank (<= 28 KiB for rows <= 7).
// tp_size == 1: *out_h aliases local_h; tp_size == 2: *out_h is rank 0's block inside gathered [0, rows*D*2).
struct TpDFlashBroadcastHArgs {
    BufferView local_h;   // BF16 [rows, D] (populated on rank 0; scratch on rank 1)
    BufferView gathered;  // BF16 [tp_size, rows, D] (tp_size > 1)
    uint32_t   rows = 1;
};
Status qw4_tp_dflash_broadcast_h(CollectiveBackend& comm, CudaStream& stream, const Qwen4TpLayout& L,
                                 const TpDFlashBroadcastHArgs& a, BufferView* out_h);

// Gather each rank's lm_head top-16 candidates (ids I32 [rows, 16], vals F32 [rows, 16], <= 912 B/rank for rows <= 7)
// plus an optional 16 B status trailer (so rank 0 observes asymmetric rank-1 failures before broadcasting the proposal).
// Packs [ids | vals | status] into `packed` and all-gathers into `gathered`; outputs rank-0 and rank-1 views.
struct TpDFlashGatherTop16Args {
    BufferView local_ids;     // I32 [rows, 16]
    BufferView local_vals;    // F32 [rows, 16]
    BufferView local_status;  // optional >= kTpDFlashStatusTrailerBytes (device/mapped); invalid => all-1s (OK)
    BufferView packed;        // scratch >= tp_dflash_top16_pack_bytes(rows) (tp_size > 1)
    BufferView gathered;      // scratch >= tp_dflash_top16_gathered_bytes(tp_size, rows) (tp_size > 1)
    uint32_t   rows = 1;
};
struct TpDFlashGatheredTop16 {
    BufferView ids0, vals0, status0;
    BufferView ids1, vals1, status1;
};
// v25 Wave 2: when local_ids / local_vals / local_status already ARE the packed slots (local_ids == packed[0, half),
// local_vals == packed[half, 2 half), local_status == packed[2 half, +16)), the corresponding pack copy is skipped
// (same bytes reach the all-gather); any other placement is copied exactly as before.
Status qw4_tp_dflash_gather_top16(CollectiveBackend& comm, CudaStream& stream, const Qwen4TpLayout& L,
                                  const TpDFlashGatherTop16Args& a, TpDFlashGatheredTop16* out);

// v25 Wave 2: the rank-0 / rank-1 views qw4_tp_dflash_gather_top16 reports for tp_size == 2 and `rows`, derived from
// `gathered` alone (pure host arithmetic, no validation). Lets a captured gather be replayed without re-running the
// helper: the views depend only on (gathered, rows).
TpDFlashGatheredTop16 tp_dflash_gathered_top16_views(const BufferView& gathered, uint32_t rows) noexcept;

// ---------------------------------------------------------------------------------------------------------------
// Lockstep step command (rank 0 -> every rank, once per engine step, over CollectiveBackend::broadcast_bytes)
// ---------------------------------------------------------------------------------------------------------------
enum class TpCmdKind : uint32_t {
    kNone           = 0,
    kStepDecode     = 1,  // rows = 1 (or batch decode bucket) at pos0
    kStepVerify     = 2,  // rows = 1 + k_draft (R <= 8)
    kStepPrefill    = 3,  // rows = chunk tokens (tokens[] carries up to 64; larger chunks via a side channel)
    kStepDraft      = 4,  // MTP draft step
    kResetSlot      = 5,
    kPromptLogprobs = 6,
    kShutdown       = 7,
};
inline constexpr uint32_t kTpCmdKindCount = 8;
inline constexpr uint32_t kTpStepMagic    = 0x50543451u;  // "Q4TP" little-endian
inline constexpr uint32_t kTpMaxCmdTokens = 64;

struct TpStepCommand {
    uint32_t magic;                    // kTpStepMagic
    uint32_t cmd_kind;                 // TpCmdKind
    uint64_t seq;                      // strictly increasing per channel
    uint32_t slot_id;
    uint32_t pos0;
    uint32_t rows;
    uint32_t k_draft;
    uint32_t n_tokens;                 // valid entries of tokens[]
    uint32_t flags;
    int32_t  tokens[kTpMaxCmdTokens];
    uint64_t checksum;                 // FNV-1a 64 over bytes [0, offsetof(checksum))
};
static_assert(std::is_trivially_copyable_v<TpStepCommand>, "TpStepCommand is broadcast as raw bytes");
static_assert(std::is_standard_layout_v<TpStepCommand>, "TpStepCommand must be standard-layout");
static_assert(std::has_unique_object_representations_v<TpStepCommand>, "TpStepCommand has no padding holes");
static_assert(offsetof(TpStepCommand, magic) == 0 && offsetof(TpStepCommand, cmd_kind) == 4 &&
                  offsetof(TpStepCommand, seq) == 8 && offsetof(TpStepCommand, slot_id) == 16 &&
                  offsetof(TpStepCommand, pos0) == 20 && offsetof(TpStepCommand, rows) == 24 &&
                  offsetof(TpStepCommand, k_draft) == 28 && offsetof(TpStepCommand, n_tokens) == 32 &&
                  offsetof(TpStepCommand, flags) == 36 && offsetof(TpStepCommand, tokens) == 40 &&
                  offsetof(TpStepCommand, checksum) == 296,
              "TpStepCommand wire layout");
static_assert(sizeof(TpStepCommand) == 304 && alignof(TpStepCommand) == 8, "TpStepCommand is 304 B");

uint64_t      tp_step_checksum(const TpStepCommand& cmd) noexcept;
// Zero-initialised command with magic / kind / seq / slot / pos0 / rows / k_draft / tokens set and the checksum
// sealed (n_tokens is clamped to kTpMaxCmdTokens; rows == 0 => n_tokens).
TpStepCommand make_step_command(TpCmdKind kind, uint64_t seq, uint32_t slot_id, uint32_t pos0, const int32_t* tokens,
                                uint32_t n_tokens, uint32_t k_draft = 0, uint32_t rows = 0) noexcept;
// Magic, kind, n_tokens / k_draft bounds, checksum. FormatError naming the first violation.
Status        validate_step_command(const TpStepCommand& cmd);

// Rank 0: validates `cmd` (InvalidArgument on a malformed command), reseals the checksum and broadcasts it.
// Other ranks: receive into `cmd` and validate (FormatError on a bad magic / kind / checksum).
// `stream` (optional): synchronised first so device work that produced the command inputs has completed.
Status broadcast_step_command(CollectiveBackend& comm, TpStepCommand& cmd, CUstream_st* stream = nullptr);

} // namespace stator::qwen4
