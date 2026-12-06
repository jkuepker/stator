#pragma once

// src/models/qwen4/qwen4_config.hpp — Qwen4 model geometry decoded from the `.stator` / `.dynamo` v2 JSON metadata
// ("dims", "tokenizer", "ple", "mtp" blocks written by tools/packers/qwen4/pack_qwen4.py).
//
// Supports the 35B checkpoint (every contract §1.1 value asserted) and any smaller geometry that the kernels can
// execute (tiny test fixtures): GDN d_k = d_v = 128, conv K = 4, QSA dim 128 / ratio 4, rotary dims 64,
// attention head_dim <= 256 (multiple of 32), 16 PLE heads with conv lags 9. Pure C++ (no CUDA types).

#include "stator/format.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace stator::qwen4 {

struct PleGeometry {
    bool     present          = false;
    uint32_t layer            = 0;    // 0-based decoder layer owning `.ple` (ple_layer_ids[0] - 1)
    uint32_t layer_index      = 0;    // index into ple_layer_ids (multiplier / prime seed salt)
    uint32_t embed_dim        = 0;    // ple_embed_dim
    uint32_t ngram_size       = 0;    // 3
    uint32_t heads_per_ngram  = 0;    // 8
    uint32_t num_heads        = 0;    // (ngram_size - 1) * heads_per_ngram = 16
    uint32_t head_dim         = 0;    // embed_dim / num_heads
    uint32_t conv_kernel      = 0;    // ple_conv_kernel_size (4)
    uint64_t vocab_base       = 0;    // ngram_vocab_size_base
    uint64_t make_divisible   = 0;
    uint64_t split_parts      = 0;
    uint64_t seed             = 0;
    uint64_t total_rows       = 0;
    uint64_t padded_rows      = 0;
    std::array<uint64_t, 3>  multipliers{};
    std::array<uint64_t, 16> primes{};
    std::array<uint64_t, 16> offsets{};
};

struct Qwen4Config {
    // Trunk
    uint32_t hidden      = 0;   // D
    uint32_t vocab       = 0;   // V
    uint32_t num_layers  = 0;   // L
    std::vector<uint8_t>  is_full;      // [L] 1 = full attention, 0 = Gated DeltaNet
    std::vector<uint32_t> sub_index;    // [L] index among GDN layers or among full layers
    std::vector<uint32_t> full_layers;  // decoder layer ids of full attention layers
    std::vector<uint32_t> gdn_layers;   // decoder layer ids of GDN layers
    uint32_t hc_count    = 0;
    uint32_t hc_lowrank  = 0;
    float    eps         = 1e-6f;
    // Attention
    uint32_t num_heads   = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim    = 0;
    uint32_t rotary_dim  = 0;
    float    rope_theta  = 1.0e7f;
    std::array<uint32_t, 3> mrope_section{11, 11, 10};
    // QSA indexer
    uint32_t idx_heads   = 0;
    uint32_t idx_head_dim = 0;
    uint32_t idx_budget  = 0;
    uint32_t idx_ratio   = 0;
    uint32_t budget_groups() const noexcept { return idx_ratio == 0 ? 0u : idx_budget / idx_ratio; }
    // Gated DeltaNet
    uint32_t lin_k_heads = 0;
    uint32_t lin_v_heads = 0;
    uint32_t lin_k_dim   = 0;
    uint32_t lin_v_dim   = 0;
    uint32_t conv_kernel = 0;
    uint32_t gdn_conv_dim() const noexcept { return 2u * lin_k_heads * lin_k_dim + lin_v_heads * lin_v_dim; }
    // MoE
    uint32_t num_experts = 0;
    uint32_t top_k       = 0;
    uint32_t moe_inter   = 0;
    uint32_t shared_inter = 0;
    bool     norm_topk_prob = true;
    // PLE
    PleGeometry ple;
    // Tokens
    int32_t  eos_id      = -1;
    int32_t  bos_id      = -1;
    int32_t  im_end_id   = -1;
    uint32_t tokenizer_vocab = 0;
    // MTP
    uint32_t mtp_layers  = 0;    // dims.mtp_num_hidden_layers
    bool     mtp_included = false; // bundle carries the MTP tensors (false for `--no-mtp` bundles)
    // Identity
    bool     is_35b      = false;
    std::string json_sha;        // hex BLAKE3 of the JSON metadata (part of the build fingerprint)

    uint32_t num_full() const noexcept { return static_cast<uint32_t>(full_layers.size()); }
    uint32_t num_gdn() const noexcept { return static_cast<uint32_t>(gdn_layers.size()); }
    uint32_t hc_width() const noexcept { return hc_count * hidden; }
    uint32_t dense_t_max() const noexcept { return idx_budget + idx_ratio - 2u; }
    // True when this bundle can serve `SpecMode::Mtp` (one extra full-attention layer with its own KV / QSA state).
    bool     mtp_usable() const noexcept { return mtp_layers == 1u && mtp_included; }
};

// Parse + validate the v2 bundle JSON metadata (`info.json_meta`). Fails with FormatError naming the bad key or
// violated invariant (kernel geometry, contract §1.1 for the 35B geometry, PLE hash formulas).
Status parse_qwen4_config(const BundleInfo& info, Qwen4Config* out);

// Contract §5.1 closed forms (splitmix64 multipliers, n-th primes after base - 1, prefix offsets).
uint64_t splitmix64(uint64_t v) noexcept;
Status   compute_ple_hash(PleGeometry* g, uint64_t vocab_size);

} // namespace stator::qwen4
