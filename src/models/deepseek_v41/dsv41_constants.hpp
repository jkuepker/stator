#pragma once

// src/models/deepseek_v41/dsv41_constants.hpp — Frozen DeepSeek-V4.1-Flash-1214 architecture constants,
// layer topology helpers, and shared descriptor structs for `src/models/deepseek_v41/`.
// Authoritative spec: docs/plans/2026-12-16-deepseek-v41-math-contracts.md.

#include "stator/cuda_ctx.hpp"

#include <array>
#include <cstdint>

namespace stator::deepseek_v41 {

// Core geometry (config.json -> text_config)
inline constexpr uint32_t kVocabSize          = 129280;
inline constexpr uint32_t kHiddenSize         = 5120;
inline constexpr uint32_t kNumLayers          = 40;
inline constexpr uint32_t kNumEncoderLayers   = 20;
inline constexpr uint32_t kNumDecoderLayers   = 20;
inline constexpr uint32_t kNumHeads           = 64;
inline constexpr uint32_t kNumKvHeads         = 1;
inline constexpr uint32_t kHeadDim            = 512;
inline constexpr uint32_t kNopeDim            = 448;
inline constexpr uint32_t kRopeDim            = 64;
inline constexpr uint32_t kQLoraRank          = 1280;
inline constexpr uint32_t kOLoraRank          = 1024;
inline constexpr uint32_t kOGroups            = 8;
inline constexpr uint32_t kOGroupInDim        = 4096;  // 8 heads * 512
inline constexpr uint32_t kOConcatDim         = 8192;  // 8 groups * 1024
inline constexpr uint32_t kMaxPositionEmb     = 1048576;
inline constexpr uint32_t kSlidingWindow      = 128;
inline constexpr uint32_t kSwaRingSize        = 256;   // power-of-2 >= 128 + 16

// RoPE / DeepSeek YaRN
inline constexpr float    kRopeThetaPlain     = 10000.0f;
inline constexpr float    kRopeThetaCompress  = 160000.0f;
inline constexpr float    kYarnFactor         = 16.0f;
inline constexpr uint32_t kYarnOrigMaxPos     = 65536;
inline constexpr float    kYarnBetaFast       = 32.0f;
inline constexpr float    kYarnBetaSlow       = 1.0f;

// CSA2 & Hierarchical Lightning Indexer
inline constexpr uint32_t kNumKvSources       = 4;     // layers {2, 8, 14, 20}
inline constexpr uint32_t kNumIndexSources    = 8;     // layers {2, 8, 14, 20, 24, 28, 32, 36}
inline constexpr uint32_t kIndexNumHeads      = 32;
inline constexpr uint32_t kIndexHeadDim       = 128;
inline constexpr uint32_t kIndexTopK          = 512;
inline constexpr uint32_t kCandSourceLayer    = 20;
inline constexpr uint32_t kCandTopKBlocks     = 2048;
inline constexpr uint32_t kCandBlockSize      = 8;
inline constexpr uint32_t kCandMaxPositions   = kCandTopKBlocks * kCandBlockSize;  // 16384
inline constexpr uint32_t kKvRecordBytes      = 584;   // 448 B FP8 NoPE + 128 B BF16 RoPE + 8 B UE8M0 scales
inline constexpr uint32_t kKvNopeTiles        = 7;     // 448 / 64
inline constexpr uint32_t kKvNopeTileSize     = 64;
inline constexpr uint32_t kIndexKeyFp8Bytes   = 132;   // 128 B FP8 + 4 B F32 scale

// Single-Pass Delayed 4-Stream mHC
inline constexpr uint32_t kHcStreams          = 4;
inline constexpr uint32_t kHcFlatDim          = kHcStreams * kHiddenSize;  // 20480
inline constexpr uint32_t kHcMixDim           = 24;    // 4 pre + 4 post + 16 comb
inline constexpr uint32_t kHcSinkhornIters    = 20;
inline constexpr float    kHcEps              = 1e-6f;
inline constexpr float    kHcPostAlpha        = 2.0f;
inline constexpr float    kRmsNormEps         = 1e-20f;

// MoE (Backbone & DSpark)
inline constexpr uint32_t kNumRoutedExperts   = 384;
inline constexpr uint32_t kTopKExperts        = 6;
inline constexpr uint32_t kNumSharedExperts   = 1;
inline constexpr uint32_t kMoeInterSize       = 2304;
inline constexpr float    kRoutedScaleFactor  = 1.5f;
inline constexpr float    kSwigluLimit        = 10.0f;

// Engram (layers 1 and 14)
inline constexpr uint32_t kNumEngramLayers    = 2;
inline constexpr uint32_t kEngramMaxNgram     = 4;
inline constexpr uint32_t kEngramHeadsPerOrd  = 8;
inline constexpr uint32_t kEngramTotalCols    = 24;    // (4 - 1) * 8
inline constexpr uint32_t kEngramColsPerRank  = 12;    // TP=2: rank 0 [0..11], rank 1 [12..23]
inline constexpr uint32_t kEngramHeadDim      = 256;
inline constexpr uint32_t kEngramEmbedDim     = kEngramTotalCols * kEngramHeadDim;  // 6144
inline constexpr uint32_t kEngramWkvOutDim    = 5 * kHiddenSize;                    // 25600
inline constexpr uint32_t kEngramRowBytes     = 264;   // 256 B FP8_E4M3 + 8 B UE8M0
inline constexpr uint32_t kEngramCompVocab    = 99092;
inline constexpr uint32_t kEngramPadTokenId   = 2;
inline constexpr uint32_t kEngramHeaderBytes  = 4096;
inline constexpr uint64_t kEngramShardMagic   = 0x31344E4531565344ULL;  // "DSV1EN41"
inline constexpr uint64_t kEngramMapMagic     = 0x313052474E455344ULL;  // "DSENGR01"

// 3-Layer DSpark Speculative Drafter (mtp.0..2)
inline constexpr uint32_t kDsparkNumLayers    = 3;
inline constexpr uint32_t kDsparkBlockSize    = 5;
inline constexpr int32_t  kDsparkNoiseTokenId = 128799;
inline constexpr uint32_t kDsparkMarkovRank   = 256;
inline constexpr uint32_t kDsparkNumExperts   = 128;
inline constexpr uint32_t kDsparkTopK         = 3;
inline constexpr uint32_t kDsparkConfDim      = kHiddenSize + kDsparkMarkovRank;  // 5376
inline constexpr uint32_t kDsparkTapLayers[3] = {37, 38, 39};

// EXL3 v3 mul1 constants
inline constexpr uint32_t kExl3TileSize       = 16;
inline constexpr uint32_t kExl3HadamardBlock  = 128;
inline constexpr uint32_t kExl3Mul1Const      = 0x83DCD12Du;

// Special token IDs
inline constexpr int32_t  kBosTokenId         = 0;
inline constexpr int32_t  kEosTokenId         = 1;
inline constexpr int32_t  kPadTokenId         = 2;
inline constexpr int32_t  kImageTokenId       = 129264;

enum class LayerAttnRole : uint8_t {
    Swa     = 0,  // ratio=0: layers 0, 1, and mtp.0..2
    Full    = 1,  // owns compressed KV + indexer: layers 2, 8, 14, 20
    Reindex = 2,  // reuses layer 20 KV + candidate blocks, runs own indexer: layers 24, 28, 32, 36
    Reuse   = 3,  // reuses parent KV + parent top-512 indices
};

struct LayerTopology {
    uint32_t      layer_id        = 0;
    bool          is_decoder      = false;
    uint32_t      compress_ratio  = 0;   // 0, 2, or 1
    LayerAttnRole role            = LayerAttnRole::Swa;
    int32_t       kv_source       = -1;  // 2, 8, 14, 20, or -1
    int32_t       kv_slot         = -1;  // 0..3 for kv_source {2,8,14,20}, else -1
    int32_t       index_source    = -1;  // 2, 8, 14, 20, 24, 28, 32, 36, or -1
    bool          writes_cands    = false;
    bool          reads_cands     = false;
    int32_t       engram_slot     = -1;  // 0 for layer 1, 1 for layer 14, else -1
    int32_t       dspark_tap_slot = -1;  // 0..2 for layers 37..39, else -1
};

constexpr LayerTopology layer_topology(uint32_t l) noexcept {
    LayerTopology t{};
    t.layer_id = l;
    t.is_decoder = (l >= kNumEncoderLayers);
    if (l < 2u) {
        t.compress_ratio = 0;
        t.role           = LayerAttnRole::Swa;
    } else if (l < kNumEncoderLayers) {
        t.compress_ratio = 2;
        if (l == 2u || l == 8u || l == 14u) {
            t.role         = LayerAttnRole::Full;
            t.kv_source    = static_cast<int32_t>(l);
            t.index_source = static_cast<int32_t>(l);
        } else {
            t.role         = LayerAttnRole::Reuse;
            t.kv_source    = (l < 8u) ? 2 : (l < 14u ? 8 : 14);
            t.index_source = t.kv_source;
        }
        t.kv_slot = (t.kv_source == 2) ? 0 : (t.kv_source == 8 ? 1 : 2);
    } else {
        t.compress_ratio = 1;
        t.kv_source      = 20;
        t.kv_slot        = 3;
        if (l == 20u) {
            t.role         = LayerAttnRole::Full;
            t.index_source = 20;
            t.writes_cands = true;
        } else if (l == 24u || l == 28u || l == 32u || l == 36u) {
            t.role         = LayerAttnRole::Reindex;
            t.index_source = static_cast<int32_t>(l);
            t.reads_cands  = true;
        } else {
            t.role         = LayerAttnRole::Reuse;
            t.index_source = static_cast<int32_t>((l / 4u) * 4u);  // 20, 24, 28, 32, 36
        }
    }
    if (l == 1u)  t.engram_slot = 0;
    if (l == 14u) t.engram_slot = 1;
    if (l >= 37u && l <= 39u) t.dspark_tap_slot = static_cast<int32_t>(l - 37u);
    return t;
}

// Device view of a single EXL3 v3 mul1 linear matrix W[K, N] (y = x @ W).
// `trellis` is int16 [K/16, N/16, 8 * k2] where k2 = 2 * bpw in {5 (2.5bpw), 6 (3bpw), 10 (5bpw), 12 (6bpw)}.
struct Exl3MatrixView {
    BufferView trellis;       // I16 [K/16, N/16, 8*k2]
    BufferView suh;           // F16 [K]
    BufferView svh;           // F16 [N]
    uint32_t   k     = 0;     // input dim (multiple of 128)
    uint32_t   n     = 0;     // output dim (multiple of 128)
    uint32_t   k2    = 0;     // 2 * bpw: 5, 6, 10, 12
    uint32_t   mul1  = kExl3Mul1Const;
    bool valid() const noexcept { return trellis.valid() && suh.valid() && svh.valid() && k > 0 && n > 0 && k2 > 0; }
};

// Device view of a stacked MoE EXL3 bank: E experts stored contiguously as
//   trellis [E, K/16, N/16, 8*k2], suh [E, K], svh [E, N] (same k, n, k2 across experts).
// Note: shared expert (5.0 bpw) is kept as separate Exl3MatrixView since its k2 differs from routed (2.5 bpw).
struct Exl3ExpertBankView {
    BufferView trellis;       // I16 [E, K/16, N/16, 8*k2]
    BufferView suh;           // F16 [E, K]
    BufferView svh;           // F16 [E, N]
    uint32_t   num_experts = 0;
    uint32_t   k           = 0;
    uint32_t   n           = 0;
    uint32_t   k2          = 0;
    uint32_t   mul1        = kExl3Mul1Const;
    bool valid() const noexcept {
        return trellis.valid() && suh.valid() && svh.valid() && num_experts > 0 && k > 0 && n > 0 && k2 > 0;
    }
};

} // namespace stator::deepseek_v41
