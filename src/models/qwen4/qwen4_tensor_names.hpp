#pragma once

// src/models/qwen4/qwen4_tensor_names.hpp — canonical `.stator` / `.dynamo` v2 tensor names for Qwen4 (HF names, as
// written by tools/packers/qwen4/pack_qwen4.py). Used ONLY at load time (weight resolution); never in the hot path.

#include <cstdint>
#include <string>

namespace stator::qwen4::names {

inline constexpr const char* kLm            = "model.language_model.";
inline constexpr const char* kEmbed         = "model.language_model.embed_tokens.weight";
inline constexpr const char* kLmHead        = "lm_head.weight";
inline constexpr const char* kMixer         = "model.language_model.hyper_connection_mixer.";
inline constexpr const char* kMtpPrefix     = "mtp.";

// Hyper-connection sub-tensors (suffixes under an `*_hyper_connection.` / mixer prefix).
inline constexpr const char* kHcNorm   = "hc_norm.weight";
inline constexpr const char* kHcDown   = "input_mix_weight_down.weight";
inline constexpr const char* kHcUp     = "input_mix_weight_up.weight";
inline constexpr const char* kHcInject = "block_inject_weight.weight";

// PLE sub-tensors (under `<layer>.ple.`).
inline constexpr const char* kPleKey          = "key_proj.weight";
inline constexpr const char* kPleValue        = "value_proj.weight";
inline constexpr const char* kPleNormKey      = "norm_key.weight";
inline constexpr const char* kPleNormQuery    = "norm_query.weight";
inline constexpr const char* kPleNormConv     = "norm_conv.weight";
inline constexpr const char* kPleConv         = "conv1d.weight";
inline constexpr const char* kPleTable        = "ple_embedding.ngram_embedding.weight";
inline constexpr const char* kPleMultipliers  = "ple_embedding.layer_multipliers";
inline constexpr const char* kPleOffsets      = "ple_embedding.ngram_heads_offsets";
inline constexpr const char* kPleVocabSizes   = "ple_embedding.ngram_heads_vocab_sizes";

inline std::string layer(uint32_t i) { return std::string(kLm) + "layers." + std::to_string(i) + "."; }
inline std::string attn_hc(uint32_t i) { return layer(i) + "attn_hyper_connection."; }
inline std::string mlp_hc(uint32_t i) { return layer(i) + "mlp_hyper_connection."; }
inline std::string linear_attn(uint32_t i) { return layer(i) + "linear_attn."; }
inline std::string self_attn(uint32_t i) { return layer(i) + "self_attn."; }
inline std::string mlp(uint32_t i) { return layer(i) + "mlp."; }
inline std::string ple(uint32_t i) { return layer(i) + "ple."; }
inline std::string expert(uint32_t i, uint32_t e, const char* proj) {
    return mlp(i) + "experts." + std::to_string(e) + "." + proj + ".weight";
}

// MTP module (`mtp.layers.0.*`): one full decoder layer (attention + MoE) plus the fusion projections.
// Exact tensor names are owned by the packer; the loader discovers them by `kTensorMtpModule` + this prefix.
inline std::string mtp_layer(uint32_t i) { return std::string(kMtpPrefix) + "layers." + std::to_string(i) + "."; }

} // namespace stator::qwen4::names
