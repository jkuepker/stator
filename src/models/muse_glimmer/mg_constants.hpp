#pragma once

// src/models/muse_glimmer/mg_constants.hpp — Frozen Muse-Glimmer-1.5-30B-NVFP4 (text-only v1) geometry, special token ids,
// layer-topology rules, SWA ring addressing and NVFP4 byte-geometry helpers for `src/models/muse_glimmer/`.
// Authoritative spec: docs/plans/2026-12-18-muse-glimmer-15-contract.md (§1 geometry, §2 tensors, §3 math, §4 tokens,
// §5 DFlash-2 taps).
//
// Pure C++20, constexpr only (no CUDA, no stator runtime types): host-compilable from property tests.

#include <array>
#include <cstdint>

namespace stator::muse_glimmer {

// ---- core geometry (contract §1) ------------------------------------------------------------------------------------
inline constexpr uint32_t vocab_size              = 202048;
inline constexpr uint32_t hidden_size             = 6656;   // divisible by 128 and 16
inline constexpr uint32_t num_layers              = 52;     // [SWA, SWA, SWA, Full] x 13
inline constexpr uint32_t num_q_heads             = 32;
inline constexpr uint32_t num_kv_heads            = 2;      // GQA 16:1
inline constexpr uint32_t head_dim                = 128;
inline constexpr uint32_t sliding_window          = 2048;   // inclusive window [max(0, pos - 2047), pos]
inline constexpr uint32_t intermediate_size       = 19968;  // SwiGLU, 3 x H
inline constexpr uint32_t max_position_embeddings = 1048576;
inline constexpr float    rms_norm_eps            = 1e-5f;  // embed_norm, input / pre_ff layernorm, QK norm, final norm
inline constexpr float    post_norm_eps           = 1e-8f;  // post_attention / post_feedforward layernorm (NOT 1e-5)
inline constexpr float    qk_scale_factor         = 3.87f;  // Q *= 3.87 after the weightless QK RMSNorm
inline constexpr float    rope_theta              = 500000.0f;  // NeoX rotate_half on SWA layers
inline constexpr float    output_multiplier       = 0.19611613513818404f;  // 1 / sqrt(6656 / 256), before softcap
inline constexpr float    final_logit_softcap     = 20.0f;  // logits = 20 * tanh(logits * mult / 20)
inline constexpr uint32_t kv_page_tokens          = 256;    // paged full-attention KV page
inline constexpr uint32_t kMaxVerifyRows          = 16;     // verify R = 1..16 (DFlash-2 block_size 16)

// ---- special token ids (contract §4) --------------------------------------------------------------------------------
inline constexpr int32_t bos_token_id         = 200000;  // <|begin_of_text|>
inline constexpr int32_t eos_token_id         = 200001;  // <|end_of_text|>
inline constexpr int32_t eom_token_id         = 200007;  // <|eom|>
inline constexpr int32_t eot_token_id         = 200008;  // <|eot|>
inline constexpr int32_t pad_token_id         = 200018;  // <|finetune_right_pad|>
inline constexpr int32_t start_token_id       = 200022;  // <|start|>
inline constexpr int32_t message_token_id     = 200023;  // <|message|>
inline constexpr int32_t dflash_mask_token_id = 201818;  // DFlash-2 block mask token
inline constexpr std::array<int32_t, 2> kStopTokenIds = {eos_token_id, eot_token_id};

// ---- DFlash-2 drafter (contract §5, Wave 2) --------------------------------------------------------------------------
inline constexpr uint32_t kNumTapLayers                    = 5;
inline constexpr std::array<uint32_t, kNumTapLayers> kTapLayerIds = {1, 13, 25, 37, 49};
inline constexpr uint32_t kDflashBlockSize                 = 16;  // max_draft_k = 15
inline constexpr uint32_t kDflashNumLayers                 = 5;
inline constexpr uint32_t kDflashNumKvHeads                = 8;

// ---- layer topology (contract §1 / §3.2) -----------------------------------------------------------------------------
// Default rule: layer l is FULL attention + NoPE iff l % 4 == 3 (13 layers 3, 7, ..., 51), otherwise SWA-2048 + RoPE.
// (Synthetic / future configs may override the per-layer kinds via `layer_types` in the bundle metadata; see MgConfig.)
inline constexpr uint32_t kFullAttnPeriod = 4;

constexpr bool default_is_full_layer(uint32_t l) noexcept { return (l % kFullAttnPeriod) == kFullAttnPeriod - 1u; }
constexpr uint32_t default_num_full_layers(uint32_t layers) noexcept { return layers / kFullAttnPeriod; }
constexpr uint32_t default_num_swa_layers(uint32_t layers) noexcept { return layers - default_num_full_layers(layers); }
// Dense index of layer l among the full (resp. SWA) layers under the default rule.
constexpr uint32_t default_full_index(uint32_t l) noexcept { return l / kFullAttnPeriod; }
constexpr uint32_t default_swa_index(uint32_t l) noexcept { return l - (l + 1u) / kFullAttnPeriod; }

inline constexpr uint32_t num_full_layers = default_num_full_layers(num_layers);  // 13
inline constexpr uint32_t num_swa_layers  = default_num_swa_layers(num_layers);   // 39

static_assert(num_full_layers == 13 && num_swa_layers == 39, "contract §1: 13 full + 39 SWA layers");
static_assert(default_is_full_layer(3) && default_is_full_layer(51) && !default_is_full_layer(0) &&
                  !default_is_full_layer(50),
              "full layers are 3, 7, ..., 51");
static_assert(default_full_index(51) == 12 && default_swa_index(50) == 38 && default_swa_index(0) == 0 &&
                  default_swa_index(4) == 3,
              "dense layer index maps");

// ---- NVFP4_G16 (ModelOpt) byte geometry ------------------------------------------------------------------------------
// Logical [N, K] weight: packed E2M1 U8 [N, K/2] (low nibble = even k), E4M3 block scales U8 [N, K/16],
// F32 tensor scale (`weight_scale_2`). ALWAYS carry the LOGICAL K and derive bytes only through these helpers.
inline constexpr uint32_t kNvfp4Group  = 16;
inline constexpr uint32_t kNvfp4KAlign = 64;  // decode GEMV lane contract (K % 64 == 0), checked on every local K

constexpr uint64_t nvfp4_row_bytes(uint64_t k) noexcept { return k / 2u; }
constexpr uint64_t nvfp4_scale_row_bytes(uint64_t k) noexcept { return k / kNvfp4Group; }
constexpr uint64_t nvfp4_data_bytes(uint64_t n, uint64_t k) noexcept { return n * nvfp4_row_bytes(k); }
constexpr uint64_t nvfp4_scale_bytes(uint64_t n, uint64_t k) noexcept { return n * nvfp4_scale_row_bytes(k); }

// ---- SWA ring addressing (mg-kernels "SWA ring protocol", kernels/mg_kernels.hpp) ---------------------------------------
// Per-slot ring of `ring_cap == sliding_window` rows per (SWA layer, K|V) holding ONLY committed positions
// [max(0, hist - cap), hist) at slot p % cap. A step's own K / V rows are never written before attention: attention
// reads p < hist from the ring and p >= hist from the step's contiguous K / V buffer; mg_swa_kv_write_exact commits the
// first n_commit rows afterwards. Rejected drafts therefore never touch the ring (exact for every R = 1..16).
// Truncating BELOW the committed length (not a verify rollback) can lose window history: after truncating to `n`, the
// keys [n - W + 1, n) are resident iff no committed position y < hi satisfies y == x (mod cap), y > x
// (see mg_ring_intact in mg_kv_state.hpp); otherwise the caller rebuilds the window.
inline constexpr uint32_t kSwaRingSlack = 0;
inline constexpr uint32_t kSwaRingCap   = sliding_window + kSwaRingSlack;  // 2048 == kernels::kMgSwaRingCap

constexpr uint32_t mg_ring_cap(uint32_t window) noexcept { return window + kSwaRingSlack; }
constexpr uint32_t mg_ring_slot(uint64_t pos, uint32_t ring_cap) noexcept {
    return static_cast<uint32_t>(pos % ring_cap);
}
// First key position visible to query `pos` under an inclusive window of `window` tokens.
constexpr uint32_t mg_window_lo(uint32_t pos, uint32_t window) noexcept {
    return pos + 1u > window ? pos + 1u - window : 0u;
}

static_assert(kSwaRingCap == 2048u, "ring cap == window (mg-kernels SWA ring protocol)");
static_assert(mg_window_lo(2047, 2048) == 0 && mg_window_lo(2048, 2048) == 1, "inclusive 2048 window");

// ---- TP=2 production shard geometry (contract §1 / §2) ----------------------------------------------------------------
static_assert(num_q_heads % 2 == 0 && num_kv_heads % 2 == 0, "TP=2 head split (16 Q / 1 KV per rank)");
static_assert((num_q_heads * head_dim) / 2 == 2048 && ((num_q_heads * head_dim) / 2) % kNvfp4KAlign == 0,
              "o_proj K_local = 2048 per rank");
static_assert(intermediate_size / 2 == 9984 && (intermediate_size / 2) % kNvfp4KAlign == 0,
              "mlp down_proj K_local = 9984 per rank");
static_assert(vocab_size / 2 == 101024 && vocab_size % 2 == 0, "lm_head vocab split [0, 101024) / [101024, 202048)");
static_assert(hidden_size % kNvfp4KAlign == 0, "D % 64");
static_assert(nvfp4_row_bytes(4096) == 2048 && nvfp4_scale_row_bytes(4096) == 256, "o_proj HF U8 [6656, 2048]");
static_assert(nvfp4_row_bytes(19968) == 9984 && nvfp4_scale_row_bytes(19968) == 1248, "down_proj HF U8 [6656, 9984]");

// Wave W10 prefill defaults and rollback flags (latched once; "" / "0" / unset => the W10 lever stays ON).
//   STATOR_NO_MG_W10_CHUNK4K=1   : default prefill chunk 2048 instead of 4096 (--prefill-chunk always wins)
//   STATOR_NO_MG_W10_QUANT_OPT=1 : fused norm + quant keeps the scalar row staging and always writes the BF16 copy
//   STATOR_NO_MG_W10_ROPE_FUSE=1 : prefill QK norm + RoPE uses the one-CTA-per-head mg_qk_norm_rope_kernel
inline constexpr const char* kMgNoW10Chunk4kEnv  = "STATOR_NO_MG_W10_CHUNK4K";
inline constexpr const char* kMgNoW10QuantOptEnv = "STATOR_NO_MG_W10_QUANT_OPT";
inline constexpr const char* kMgNoW10RopeFuseEnv = "STATOR_NO_MG_W10_ROPE_FUSE";

// Value of a W10 kill switch: any value but unset / "" / "0" disables the lever.
constexpr bool mg_w10_killed(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}
constexpr uint32_t mg_w10_default_prefill_chunk(const char* no_chunk4k) noexcept {
    return mg_w10_killed(no_chunk4k) ? 2048u : 4096u;
}

} // namespace stator::muse_glimmer
