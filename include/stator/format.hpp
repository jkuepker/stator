#pragma once

// include/stator/format.hpp — STATOR01 + DYNAMO01 v1/v2 Binary Bundle Specification.
//
// File layout (all little-endian):
//   [0 .. 4095]                              StatorHeader (4096 B)
//   [table_offset .. +table_bytes]           StatorTensorDesc[num_tensors] (256 B each)
//   [json_meta_offset .. +json_meta_bytes]   UTF-8 JSON metadata
//   [data_offset .. +data_bytes]             WIRED slab   (16 KiB aligned; tensors 128 B aligned)
//   [unwired_data_offset .. +unwired_bytes]  UNWIRED slab (v2 only; 16 KiB aligned; after wired slab)
//
// The frozen 4096 B header / 256 B tensor descriptor / 192 B dims block, wire constants, quant ids and
// layout / tensor flag bits are defined ONCE in `armature::format` (third_party/armature) and re-exported
// here under the historical stator:: names. Byte-layout proofs live in armature/format.hpp.

#include "stator/types.hpp"

#include "armature/format.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace stator {

static_assert(sizeof(ModelFamily) == 2, "ModelFamily occupies header bytes 18..19");

// STATOR01 numbering (DYNAMO01 differs for values >= 4): 4 = deepseek_v41, 5 = muse_glimmer, 6 = nemochonk.
enum class TokenizerKind : uint8_t {
    Unknown              = 0,
    InklingTiktokenO200k = 1,
    Qwen4Tiktoken        = 2,
    Qwen4HfTokenizerJson = 3,
    DeepSeekV41HfJson    = 4,
    MuseGlimmerHfJson    = 5,
    NemoChonkTekken      = 6,
};

using armature::format::kStatorMagic;
using armature::format::kDynamoMagic;
using armature::format::kFormatVersionV1;
using armature::format::kFormatVersionV2;
using armature::format::kHeaderBytes;
using armature::format::kTensorDescBytes;
using armature::format::kPageAlign;
using armature::format::kTensorAlign;
using armature::format::kNameMax;

// STATOR01 quant ids (raw u16 in StatorTensorDesc::quant_kind; 0..13).
using QuantKind = armature::format::StatorQuantKind;

enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor                 = armature::format::kLayoutRowMajor,
    kLayoutTransposed               = armature::format::kLayoutTransposed,
    kLayoutDeinterleavedGU          = armature::format::kLayoutDeinterleavedGU,
    kLayoutP12PlaneAB               = armature::format::kLayoutP12PlaneAB,
    kLayoutNaxTileSwizzled          = armature::format::kLayoutNaxTileSwizzled,
    kLayoutCutlassNvfp4ScaleSwizzle = armature::format::kLayoutStatorCutlassNvfp4Swizzle, // SM120/SM121 SfAtom block-16
    kLayoutFp8Block128ColMajorScale = armature::format::kLayoutStatorFp8Block128ColMajor, // coalesced K-block scale_inv
};

enum TensorFlags : uint32_t {
    kTensorNone      = armature::format::kTensorNone,
    kTensorUnwired   = armature::format::kTensorUnwired,
    kTensorMtpModule = armature::format::kTensorMtpModule,
};

using StatorModelDims  = armature::format::BundleModelDims;
using StatorHeader     = armature::format::BundleHeader;
using StatorTensorDesc = armature::format::BundleTensorDesc;

// Wire-compat proofs: numeric values that stator code and existing bundles depend on.
static_assert(static_cast<uint16_t>(QuantKind::None) == 0 && static_cast<uint16_t>(QuantKind::NVFP4_G16) == 1 &&
              static_cast<uint16_t>(QuantKind::MXFP8_G32) == 2 && static_cast<uint16_t>(QuantKind::P12_Lossless) == 3 &&
              static_cast<uint16_t>(QuantKind::FP8_PerRow) == 4 && static_cast<uint16_t>(QuantKind::FP8_HeadScreen) == 5 &&
              static_cast<uint16_t>(QuantKind::NVFP4_AWQ_GPTQ) == 6 && static_cast<uint16_t>(QuantKind::Affine4_G64) == 7 &&
              static_cast<uint16_t>(QuantKind::Affine8_G64) == 8 && static_cast<uint16_t>(QuantKind::EXL3_MCG_K2) == 9 &&
              static_cast<uint16_t>(QuantKind::EXL3_MCG_K3) == 10 && static_cast<uint16_t>(QuantKind::FP8_Block128) == 11 &&
              static_cast<uint16_t>(QuantKind::FP8_Embedding) == 12 && static_cast<uint16_t>(QuantKind::EXL3_V3_MUL1) == 13,
              "QuantKind wire values frozen");
static_assert(kLayoutRowMajor == 0 && kLayoutTransposed == (1u << 0) && kLayoutDeinterleavedGU == (1u << 1) &&
              kLayoutP12PlaneAB == (1u << 2) && kLayoutNaxTileSwizzled == (1u << 3) &&
              kLayoutCutlassNvfp4ScaleSwizzle == (1u << 4) && kLayoutFp8Block128ColMajorScale == (1u << 5),
              "layout flag bits frozen");
static_assert(kTensorNone == 0 && kTensorUnwired == (1u << 0) && kTensorMtpModule == (1u << 1),
              "tensor flag bits frozen");
static_assert(sizeof(StatorModelDims) == 192, "dims frozen");
static_assert(sizeof(StatorHeader) == 4096 && sizeof(StatorHeader) == kHeaderBytes, "header frozen at 4096 B");
static_assert(sizeof(StatorTensorDesc) == 256 && sizeof(StatorTensorDesc) == kTensorDescBytes,
              "descriptor frozen at 256 B");

struct BundleInfo {
    std::string   path;
    bool          is_stator_magic     = false;
    ModelFamily   family              = ModelFamily::Unknown;
    uint32_t      format_version      = 0;
    TokenizerKind tokenizer_kind      = TokenizerKind::Unknown;
    uint8_t       weight_tier         = 0;
    uint8_t       draft_tier          = 0;
    uint32_t      flags               = 0;
    uint64_t      wired_data_offset   = 0;
    uint64_t      wired_data_bytes    = 0;
    uint64_t      unwired_data_offset = 0;
    uint64_t      unwired_data_bytes  = 0;
    uint64_t      total_file_bytes    = 0;
    Hash256       model_fp{};
    std::string   json_meta;
};

Status decode_bundle_header(const StatorHeader& h, BundleInfo* out);

} // namespace stator
