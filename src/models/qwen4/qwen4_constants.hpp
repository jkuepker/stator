#pragma once

// src/models/qwen4/qwen4_constants.hpp — Qwen4 family constants (namespace stator::qwen4).
//
// FAMILY ISOLATION (AGENTS.md §3.3): every Qwen4-specific number lives here (or in the kernel header for the
// kernel-internal geometry). Shared code (`include/stator/`, `src/{cuda,format,kernels,cache,tokenizer,server}/`)
// never sees them. The 35B values are the contract §1.1 numbers and are asserted against the bundle JSON metadata at
// load; every other (e.g. tiny test) geometry is config-driven.
//
// This header deliberately does NOT include `kernels/qwen4_kernels.hpp` (owned by the kernels lane) and defines no
// `QW4_*` macros: the names below carry a `...Contract` / `kGdn...` / `kQsa...` spelling that cannot collide with the
// kernel header's own `kRmsEps` / `kRopeTheta` / `kPleScalarScale` / `kPleHash` / `QW4_*` definitions, so both headers
// can be included in one translation unit (qwen4_graph.cpp).

#include "stator/kv_cache.hpp"

#include <cstdint>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------
// Bundle / codec identity
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kFamilyConfigVersion    = 1;   // JSON "family_config_version"
inline constexpr uint16_t kCodecLayoutVersion     = 1;   // RecurrentStateCodec::layout_version (bump on any change)
inline constexpr uint32_t kResumeGranularity      = 64;  // absolute GDN chunk grid (contract §4.5)
inline constexpr uint32_t kBuildFingerprintVersion = 1;  // salts the BLAKE3 build fingerprint

// Snapshot section tags (RecurrentStateSnapshot / `.idt` v2 payload). Offsets are 16 KiB aligned.
inline constexpr uint32_t kTagGdnState  = snapshot_tag('G', 'D', 'N', 'S'); // F32 [L_gdn, Hv, 128, 128]
inline constexpr uint32_t kTagGdnConv   = snapshot_tag('G', 'D', 'N', 'C'); // BF16 [L_gdn, 3, C_gdn]
inline constexpr uint32_t kTagQsaTail   = snapshot_tag('Q', 'S', 'A', 'T'); // BF16 [L_full, 4, 128]
inline constexpr uint32_t kTagPleConv   = snapshot_tag('P', 'L', 'E', 'C'); // BF16 [9, hc*D] ++ I32 ple_ngram_ctx[2]
inline constexpr uint32_t kTagPartialKv = snapshot_tag('P', 'K', 'V', 'S'); // per full layer: K rows, V rows, QSA keys
inline constexpr uint32_t kNumSnapshotSections = 5;

// ---------------------------------------------------------------------------------------------------------
// Kernel-fixed geometry (every config is validated against these; tiny fixtures use the same constants)
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kGdnHeadDim        = 128; // GDN d_k == d_v
inline constexpr uint32_t kGdnConvTaps       = 4;   // causal conv taps (state holds 3 lags)
inline constexpr uint32_t kGdnConvLags       = 3;
inline constexpr uint32_t kQsaDim            = 128; // indexer head dim == compressed key row
inline constexpr uint32_t kQsaRatio          = 4;   // tokens per compressed group
inline constexpr uint32_t kRotDim            = 64;  // partial rotary dims
inline constexpr uint32_t kRotPairs          = 32;
inline constexpr uint32_t kAttnMaxHeadDim    = 256;
inline constexpr uint32_t kPleConvLags       = 9;   // (K - 1) * dilation = 3 * 3 rows of PLE conv state
inline constexpr uint32_t kPleHeads          = 16;  // 8 bigram + 8 trigram heads
inline constexpr uint32_t kPleHeadDim35b     = 128;
inline constexpr uint32_t kRowsPerStepMax    = 8;   // rows-exact verify rows (== kMaxTokensPerStep)
static_assert(kRowsPerStepMax == ::stator::kMaxTokensPerStep, "Qwen4 verify rows must equal kMaxTokensPerStep");

inline constexpr float    kEpsContract            = 1e-6f;
inline constexpr float    kRopeThetaContract      = 1.0e7f;
inline constexpr float    kPleScalarScaleContract = 0.005126953125f; // BF16 0x3BA8 = 21 * 2^-12
inline constexpr int32_t  kPleEosContract         = 248044;           // <|endoftext|> (NOT <|im_end|>)

// ---------------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B-FP8 contract §1.1 dimensions (asserted when the bundle claims the 35B geometry)
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t k35bHidden          = 2048;
inline constexpr uint32_t k35bVocab           = 248320;
inline constexpr uint32_t k35bLayers          = 40;
inline constexpr uint32_t k35bFullLayers      = 10;
inline constexpr uint32_t k35bHeads           = 16;
inline constexpr uint32_t k35bKvHeads         = 2;
inline constexpr uint32_t k35bHeadDim         = 256;
inline constexpr uint32_t k35bLinKHeads       = 16;
inline constexpr uint32_t k35bLinVHeads       = 32;
inline constexpr uint32_t k35bExperts         = 256;
inline constexpr uint32_t k35bTopK            = 8;
inline constexpr uint32_t k35bMoeInter        = 512;
inline constexpr uint32_t k35bSharedInter     = 512;
inline constexpr uint32_t k35bHcCount         = 4;
inline constexpr uint32_t k35bHcLowrank       = 256;
inline constexpr uint32_t k35bIndexerHeads    = 4;
inline constexpr uint32_t k35bIndexerBudget   = 2048;
inline constexpr int32_t  k35bEosId           = 248044;  // <|endoftext|>
inline constexpr int32_t  k35bImEndId         = 248046;  // <|im_end|>
inline constexpr uint64_t k35bPlePaddedRows   = 160003584ULL;

// PLE hashing constants (contract §5.1)
inline constexpr uint64_t kSplitmixGamma  = 0x9E3779B97F4A7C15ULL;
inline constexpr uint64_t kSplitmixM1     = 0xBF58476D1CE4E5B9ULL;
inline constexpr uint64_t kSplitmixM2     = 0x94D049BB133111EBULL;
inline constexpr uint64_t kPlePrime1      = 10007ULL;
inline constexpr uint64_t kDefaultPleSeed = 1234ULL;

// 35B closed forms (contract §5.1), asserted against the splitmix64 / n-th-prime formulas at config parse.
struct PleHashConsts35b {
    uint64_t mult[4];
    uint32_t prime[16];
    uint32_t off[16];
};
inline constexpr PleHashConsts35b kPle35b = {
    {23703573157769ULL, 20109073645365ULL, 8052911324071ULL, 0ULL},
    {10000019u, 10000079u, 10000103u, 10000121u, 10000139u, 10000141u, 10000169u, 10000189u,
     10000223u, 10000229u, 10000247u, 10000253u, 10000261u, 10000271u, 10000303u, 10000339u},
    {0u, 10000019u, 20000098u, 30000201u, 40000322u, 50000461u, 60000602u, 70000771u,
     80000960u, 90001183u, 100001412u, 110001659u, 120001912u, 130002173u, 140002444u, 150002747u},
};

// ---------------------------------------------------------------------------------------------------------
// GDN replay tape (commit-by-replay, contract §4.4.1): per row per layer
//   k [Hk*128] + v [Hv*128] BF16, g + beta [Hv] F32 (as 2 * Hv BF16-width slots), mixed_qkv BF16 [2*Hk*128 + Hv*128]
// ---------------------------------------------------------------------------------------------------------
// NOTE: named `tape_layout_*` (not `gdn_tape_*`) because kernels/qwen4_kernels.hpp declares `gdn_tape_row_bytes` /
// `gdn_tape_mixed_off` in the same namespace; both are pinned to the same 28,928 B value below / by the kernels header.
constexpr uint32_t tape_layout_row_bytes(uint32_t hk, uint32_t hv) noexcept {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u + (2u * hk * 128u + hv * 128u) * 2u;
}
constexpr uint32_t tape_layout_mixed_off(uint32_t hk, uint32_t hv) noexcept {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u;
}
static_assert(tape_layout_row_bytes(16, 32) == 28928, "contract §4.4.1: 28,928 B/row/layer");

// ---------------------------------------------------------------------------------------------------------
// Engine limits
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMaxDecodeBatch       = 16;   // B <= 16 concurrent decode slots (sequential per slot)
inline constexpr uint32_t kMaxPassRows          = 8192; // activation scratch rows per prefill pass (multiple of 64)
inline constexpr uint32_t kGdnChunkCallTokens   = 2048; // gdn_chunk tokens per dispatch (bounds the work scratch)
inline constexpr uint32_t kQsaRowBlock          = 64;   // QSA score/topk/sparse-attention query rows per block
// v0.17: QSA sparse PROMPT-prefill row block (score / topk / union sparse attention per step of the r0 loop). The
// scratch (scores [rows, Gcap] F32 dominates) is halved down to kQsaRowBlock until it fits kQsaPrefillScoreBudget, so
// long max_model_len configs never pay more than the budget. Rollback: STATOR_NO_V17_QSA_ROW512=1 -> kQsaRowBlock.
inline constexpr uint32_t kQsaPrefillRowBlock    = 512;
inline constexpr uint64_t kQsaPrefillScoreBudget = 64ULL * 1024ULL * 1024ULL; // max bytes of the prefill scores scratch
static_assert(kQsaPrefillRowBlock % kQsaRowBlock == 0u && (kQsaRowBlock % 2u) == 0u,
              "QSA prefill row blocks must be even multiples of kQsaRowBlock (BR=2 union pairs never straddle blocks)");
inline constexpr uint32_t kLogitRowBlock        = 64;   // lm_head rows per frame for prompt_logprobs
inline constexpr uint32_t kMoeRowBlock          = 8;    // moe_layer composite row cap
inline constexpr uint32_t kPleStagingBuffers    = 2;    // double-buffered PLE staging ring (pinned host -> device)
inline constexpr uint32_t kGdnTapeRows          = 7;    // replay tape rows (R <= 8 verify => at most 7 accepted+draft)
inline constexpr uint32_t kMaxSpecDraft         = kRowsPerStepMax - 1; // MTP drafts per step (K <= 7)
inline constexpr uint32_t kSlotAlign            = 16384;
inline constexpr uint64_t kLegacyPerSlotWiredBudget = 135ULL * 1024ULL * 1024ULL; // ModelDefaults::per_slot_wired_state_bytes

} // namespace stator::qwen4
