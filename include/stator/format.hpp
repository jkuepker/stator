#pragma once

// include/stator/format.hpp — STATOR01 + DYNAMO01 v1/v2 Binary Bundle Specification.
//
// File layout (all little-endian):
//   [0 .. 4095]                              StatorHeader (4096 B)
//   [table_offset .. +table_bytes]           StatorTensorDesc[num_tensors] (256 B each)
//   [json_meta_offset .. +json_meta_bytes]   UTF-8 JSON metadata
//   [data_offset .. +data_bytes]             WIRED slab   (16 KiB aligned; tensors 128 B aligned)
//   [unwired_data_offset .. +unwired_bytes]  UNWIRED slab (v2 only; 16 KiB aligned; after wired slab)

#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace stator {

static_assert(sizeof(ModelFamily) == 2, "ModelFamily occupies header bytes 18..19");

enum class TokenizerKind : uint8_t {
    Unknown              = 0,
    InklingTiktokenO200k = 1,
    Qwen4Tiktoken        = 2,
    Qwen4HfTokenizerJson = 3,
    DeepSeekV41HfJson    = 4,
    MuseGlimmerHfJson    = 5,
};

inline constexpr char     kStatorMagic[8]        = {'S', 'T', 'A', 'T', 'O', 'R', '0', '1'};
inline constexpr char     kDynamoMagic[8]        = {'D', 'Y', 'N', 'A', 'M', 'O', '0', '1'};
inline constexpr uint32_t kFormatVersionV1       = 1;
inline constexpr uint32_t kFormatVersionV2       = 2;
inline constexpr uint64_t kHeaderBytes           = 4096;
inline constexpr uint64_t kTensorDescBytes       = 256;
inline constexpr uint64_t kPageAlign             = 16384; // 16 KiB page/O_DIRECT super-alignment
inline constexpr uint64_t kTensorAlign           = 128;   // 128 B CUDA/MMA alignment
inline constexpr size_t   kNameMax               = 128;

enum class QuantKind : uint16_t {
    None           = 0,
    NVFP4_G16      = 1,
    MXFP8_G32      = 2,
    P12_Lossless   = 3,
    FP8_PerRow     = 4,
    FP8_HeadScreen = 5,
    NVFP4_AWQ_GPTQ = 6,
    Affine4_G64    = 7,
    Affine8_G64    = 8,
    EXL3_MCG_K2    = 9,
    EXL3_MCG_K3    = 10,
    FP8_Block128   = 11,
    FP8_Embedding  = 12,
    EXL3_V3_MUL1   = 13,
};

enum TensorLayoutFlags : uint8_t {
    kLayoutRowMajor                = 0,
    kLayoutTransposed              = 1u << 0,
    kLayoutDeinterleavedGU         = 1u << 1,
    kLayoutP12PlaneAB              = 1u << 2,
    kLayoutNaxTileSwizzled         = 1u << 3,
    kLayoutCutlassNvfp4ScaleSwizzle = 1u << 4, // SM120/SM121 CUTLASS SfAtom block-16 scale layout
    kLayoutFp8Block128ColMajorScale = 1u << 5, // Coalesced K-block scale_inv layout
};

enum TensorFlags : uint32_t {
    kTensorNone      = 0,
    kTensorUnwired   = 1u << 0,
    kTensorMtpModule = 1u << 1,
};

#pragma pack(push, 1)

struct StatorModelDims {
    uint32_t vocab_size_padded;
    uint32_t vocab_size_real;
    uint32_t hidden_size;
    uint32_t num_layers;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t num_passes;
    uint32_t num_q_heads;
    uint32_t num_kv_heads;
    uint32_t head_dim;
    uint32_t d_rel;
    uint32_t rel_extent;
    uint32_t sliding_window;
    uint32_t sconv_kernel;
    uint32_t attn_res_block_size;
    uint32_t num_experts;
    uint32_t top_k_experts;
    uint32_t intermediate_size;
    uint32_t gate_rank;
    uint32_t local_layer_mask;
    uint32_t nvfp4_layer_mask;
    uint32_t mxfp8_layer_mask;
    uint32_t dspark_num_layers;
    uint32_t dspark_intermediate;
    uint32_t dspark_markov_rank;
    uint32_t dspark_local_mask;
    uint32_t dspark_tap_visits[4];
    float    rms_norm_eps;
    float    qk_l2_clip;
    float    rel_l2_clip;
    float    log_scaling_n_floor;
    float    log_scaling_alpha;
    float    mlp_gate_softcap;
    float    mlp_up_softcap;
    float    route_scale;
    float    final_logit_softcap;
    float    dspark_rope_theta;
    uint32_t reserved[8];
};

struct StatorHeader {
    char            magic[8];            //   0 "STATOR01" or "DYNAMO01"
    uint32_t        format_version;      //   8 1 | 2
    uint32_t        header_size;         //  12 4096
    uint8_t         weight_tier;         //  16
    uint8_t         draft_tier;          //  17
    uint16_t        model_family;        //  18 ModelFamily
    uint32_t        flags;               //  20
    uint32_t        num_tensors;         //  24
    uint32_t        tensor_desc_size;    //  28 256
    uint64_t        table_offset;        //  32
    uint64_t        table_bytes;         //  40
    uint64_t        json_meta_offset;    //  48
    uint64_t        json_meta_bytes;     //  56
    uint64_t        data_offset;         //  64
    uint64_t        data_bytes;          //  72
    uint64_t        total_file_bytes;    //  80
    uint8_t         model_fp_blake3[32]; //  88
    uint8_t         source_sha256[32];   // 120
    StatorModelDims dims;                // 152..343
    uint64_t        unwired_data_offset; // 344
    uint64_t        unwired_data_bytes;  // 352
    uint8_t         tokenizer_kind;      // 360
    uint8_t         v2_reserved[7];      // 361
    uint8_t         padding[4096 - 368]; // 368..4095
};

static_assert(sizeof(StatorModelDims) == 192,                     "dims frozen");
static_assert(sizeof(StatorHeader) == 4096,                       "header frozen at 4096 B");
static_assert(sizeof(StatorHeader) == kHeaderBytes,               "header frozen at 4096 B");
static_assert(offsetof(StatorHeader, format_version)      ==   8, "layout check");
static_assert(offsetof(StatorHeader, model_family)        ==  18, "layout check");
static_assert(offsetof(StatorHeader, data_offset)         ==  64, "layout check");
static_assert(offsetof(StatorHeader, dims)                == 152, "layout check");
static_assert(offsetof(StatorHeader, unwired_data_offset) == 344, "layout check");
static_assert(offsetof(StatorHeader, tokenizer_kind)      == 360, "layout check");
static_assert(offsetof(StatorHeader, padding)             == 368, "layout check");

struct StatorTensorDesc {
    char     name[kNameMax]; //   0
    uint16_t dtype;          // 128
    uint16_t quant_kind;     // 130
    uint8_t  ndim;           // 132
    uint8_t  layout_flags;   // 133
    uint16_t group_size;     // 134
    uint64_t shape[4];       // 136
    uint64_t data_offset;    // 168
    uint64_t byte_length;    // 176
    uint64_t aux_offset;     // 184
    uint64_t aux_bytes;      // 192
    float    scalar_scale;   // 200
    uint32_t tensor_flags;   // 204
    uint64_t checksum_xxh64; // 208
    uint8_t  reserved[40];   // 216
};
static_assert(sizeof(StatorTensorDesc) == 256,                  "descriptor frozen");
static_assert(sizeof(StatorTensorDesc) == kTensorDescBytes,     "descriptor frozen");
static_assert(offsetof(StatorTensorDesc, dtype)        == 128,  "layout check");
static_assert(offsetof(StatorTensorDesc, data_offset)  == 168,  "layout check");
static_assert(offsetof(StatorTensorDesc, scalar_scale) == 200,  "layout check");
static_assert(offsetof(StatorTensorDesc, tensor_flags) == 204,  "layout check");

#pragma pack(pop)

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
