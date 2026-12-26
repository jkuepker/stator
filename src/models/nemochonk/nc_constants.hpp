#pragma once

// src/models/nemochonk/nc_constants.hpp — NemoChonk-Nano-95B-A7B-Preview constants (namespace stator::nemochonk).
// Authoritative spec: docs/plans/2026-12-25-nemochonk-95b-stator.md.
// Runtime code reads dimensions from NcConfig (so synthetic nemochonk-tiny parses); these constants are
// reference values for defaults, sizing, and sanity checks. Pure C++20 (zero CUDA headers).

#include <cstdint>
#include <string_view>

namespace stator::nemochonk {

// ---- bundle schema / family constants ---------------------------------------------------------------------
inline constexpr uint32_t kNcFamilyConfigVersion = 1;
inline constexpr uint16_t kQuantMxfp4G32         = 20;  // OCP MXFP4 (E2M1 + UE8M0 block-32)
inline constexpr uint32_t kMxfp4BlockSize        = 32;
inline constexpr uint32_t kNcKvPageTokens        = 256;
inline constexpr uint32_t kNcExactMaxRows        = 4;   // R = 1 decode or R <= 4 MTP verify (1 + depth <= 4)
inline constexpr uint32_t kNcMtpMaxDepth         = 3;
inline constexpr uint32_t kNcMaxBatchSeqs        = 64;
inline constexpr uint32_t kNcMaxTpRanks          = 2;

// ---- hybrid layer pattern (72 sublayers -> 40 blocks) -----------------------------------------------------
inline constexpr char kSubGdp   = 'M';  // GDP mixer: starts a block
inline constexpr char kSubDsa   = '*';  // DSA sparse MQA mixer: starts a block
inline constexpr char kSubDense = '-';  // dense FFN: attaches to preceding mixer (own sublayer index)
inline constexpr char kSubMoe   = 'E';  // shortcut latent MoE: attaches to preceding mixer (mixer's index)

inline constexpr std::string_view kNemoChonkHybridPattern =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

inline constexpr uint32_t kNumSublayers = 72;
inline constexpr uint32_t kNumBlocks    = 40;
inline constexpr uint32_t kNumGdpBlocks = 32;
inline constexpr uint32_t kNumDsaBlocks = 8;
inline constexpr uint32_t kNumMoeBlocks = 28;
inline constexpr uint32_t kNumDenseFfn  = 4;

// ---- trunk ------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDim                   = 3072;
inline constexpr uint32_t kVocabSize             = 262144;
inline constexpr uint32_t kNumSpecialTokens      = 1000;
inline constexpr uint32_t kNumResiduals          = 3;
inline constexpr float    kWideResidualMaxForget = 0.1f;
inline constexpr float    kRmsNormEps            = 1e-5f;
inline constexpr float    kL2NormEps             = 1e-6f;
inline constexpr float    kIndexerLnEps          = 1e-6f;
inline constexpr uint32_t kDenseHiddenDim        = 12288;
inline constexpr uint32_t kMaxPositionEmbeddings = 262144;

// ---- GDP (Gated Delta Product, rank-3 Householder) --------------------------------------------------------
inline constexpr uint32_t kGdpQkHeads     = 24;
inline constexpr uint32_t kGdpVHeads      = 24;
inline constexpr uint32_t kGdpQkHeadDim   = 128;
inline constexpr uint32_t kGdpVHeadDim    = 64;
inline constexpr uint32_t kGdpConvKernel  = 4;
inline constexpr uint32_t kGdpHouseholder = 3;

// ---- DSA (sparse MQA, NoPE) + lightning indexer -----------------------------------------------------------
inline constexpr uint32_t kDsaHeads        = 16;
inline constexpr uint32_t kDsaKvHeads      = 1;
inline constexpr uint32_t kDsaHeadDim      = 256;
inline constexpr uint32_t kDsaIndexHeads   = 4;
inline constexpr uint32_t kDsaIndexHeadDim = 128;
inline constexpr uint32_t kDsaIndexTopk    = 2048;

// ---- shortcut latent MoE ----------------------------------------------------------------------------------
inline constexpr uint32_t kNumExperts       = 512;
inline constexpr uint32_t kExpertTopk       = 10;
inline constexpr float    kRoutedScale      = 3.16f;
inline constexpr uint32_t kExpertHiddenDim  = 4096;
inline constexpr uint32_t kExpertLatentDim  = 768;
inline constexpr uint32_t kSharedHiddenDim  = 4096;
inline constexpr float    kActTanhClampScale = 16.0f;
inline constexpr uint32_t kMtpDepth         = 3;

// ---- Tekken v15 fixed control token ids -------------------------------------------------------------------
inline constexpr int32_t kTokUnk = 0;
inline constexpr int32_t kTokBos = 1;
inline constexpr int32_t kTokEos = 2;

} // namespace stator::nemochonk
