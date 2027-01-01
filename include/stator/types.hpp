#pragma once

// include/stator/types.hpp — Frozen family-agnostic fundamental enums & config structs.
// Pure C++20 header — compiles cleanly in both .cpp and .cu translation units.

#include "armature/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace stator {

// Maximum rows of one rows-exact decode / verify step (anchor + drafts).
inline constexpr uint32_t kMaxTokensPerStep = 8;

// Shared pure-C++20 core types provided by `armature`.
using Hash256        = armature::Hash256;
using KVDtype        = armature::KVDtype;
using FinishReason   = armature::FinishReason;
using ErrorCode      = armature::ErrorCode;
using Status         = armature::Status;
using SamplingParams = armature::SamplingParams;
using RequestMetrics = armature::RequestMetrics;

enum class ModelFamily : uint16_t {
    Unknown     = 0,  // auto-detect (EngineConfig) / invalid (bundle)
    Inkling2    = 1,  // thinkingmachines/Inkling-2-Mini
    Qwen4       = 2,  // Qwen/Qwen4-35B-A3B-FP8 & BF16
    DeepSeekV41 = 3,  // deepseek-ai/DeepSeek-V4.1-Flash-1214
    MuseGlimmer = 4,  // meta-models/Muse-Glimmer-1.5-30B-NVFP4 (text-only v1)
    NemoChonk   = 5,  // mistralai/NemoChonk-Nano-95B-A7B-Preview (text-only v1)
};

enum class ArchTier : uint8_t {
    Unknown = 0,
    Sm121a  = 1,  // NVIDIA GB10 (DGX Spark, compute_cap 12.1)
    Sm120a  = 2,  // Consumer Blackwell (compute_cap 12.0)
    Sm100a  = 3,  // Datacenter Blackwell (compute_cap 10.0, tcgen05)
    Sm90a   = 4,  // Hopper (compute_cap 9.0)
    Generic = 5,
};

enum class DType : uint16_t {
    F32             = 0,
    BF16            = 1,
    F16             = 2,
    U8              = 3,
    I8              = 4,
    I32             = 5,
    U32             = 6,
    U64             = 7,
    FP8_E4M3        = 8,   // float8_e4m3fn
    FP8_E5M2        = 9,
    UE8M0           = 10,  // unsigned 8-bit exponent (bias 127)
    FP4_E2M1_PACKED = 11,  // 2x E2M1 nibbles packed per U8
    P12_CODES       = 12,
    P12_AUX         = 13,
    I16             = 14,  // signed 16-bit integer (e.g. EXL3 trellis words)
};

enum class SpecMode : uint8_t {
    Off        = 0,
    SuffixOnly = 1,
    DSpark     = 2,
    Cascade    = 3,
    Mtp        = 4,  // Qwen4 built-in 1-layer MTP drafter
    // Contract addition (v25): family-agnostic DFlash2 speculative mode (Qwen4 external drafter).
    DFlash     = 5,  // Qwen4 external DFlash2 block-diffusion drafter
    SoloSpec   = 6,  // Qwen4 self-speculative LoRA block-diffusion drafter + tree verify
};

struct SpecConfig {
    SpecMode mode                   = SpecMode::Off;
    uint8_t  draft_tier             = 0;
    uint32_t max_draft_k            = 7;
    bool     adaptive_cut           = true;
    float    fixed_cut              = 0.50f;
    float    per_step_tau           = 0.0f;
    bool     sampled_spec           = true;
    bool     use_open_verify        = true;
    uint32_t suffix_min_ngram       = 6;
    uint32_t suffix_confident_match = 24;
    uint32_t suffix_max_k           = 16;
    uint32_t    suffix_cooldown_steps  = 16;
    bool        enable_head_screen     = true;
    // Contract addition (v25): DFlash2 drafter path, weight precision ("bf16"|"nvfp4"), and suffix-bypass toggle.
    std::string dflash_model_path;
    std::string dflash_prec            = "nvfp4";
    bool        dflash_suffix_bypass   = true;
    // SoloSpec self-speculation (docs/plans/2026-12-16-qwen4-solospec.md).
    std::string solospec_adapter_path;       // Adapter dir (adapter_model.safetensors + solospec_config.json [+ litetree/])
    uint32_t    solospec_block_size    = 16; // Draft block width B in {8, 16, 32}
    uint32_t    solospec_tree_nodes    = 16; // Verify tree nodes N in [1, 32]
    uint32_t    solospec_carry_top_k   = 10; // Soft-token prediction carry top-k (0 = mask tokens only, <= 16)
    uint32_t    solospec_draft_experts = 8;  // Block-shared draft MoE experts K_e (0 = native per-row routing)
    bool        solospec_use_litetree  = true; // Use LiteTree 2-gram head when present in adapter dir
    float       solospec_hedge_weight  = 0.5f; // Philox Gumbel-noise hedge weight in [0, 1] for T > 0
    bool        solospec_one_pass      = false; // One-pass packed V+D (Phase 4; false = two-pass default)
};

struct EngineConfig {
    std::string model_path;
    ModelFamily family                 = ModelFamily::Unknown;
    std::string tokenizer_dir;
    std::string served_model_name;
    std::string ssd_cache_dir;
    uint64_t    ssd_cache_max_bytes    = 64ULL * 1024 * 1024 * 1024;
    uint64_t    ram_cache_max_bytes    = 8ULL * 1024 * 1024 * 1024;
    uint64_t    kv_budget_bytes        = 0;     // 0 => auto-cap from /proc/meminfo MemAvailable
    uint32_t    max_model_len          = 65536;
    uint32_t    max_num_seqs           = 16;
    uint32_t    prefill_chunk          = 4096;  // Multiple of 64
    uint32_t    busy_chunk             = 2048;  // Multiple of 64
    uint32_t    kv_page_tokens         = 256;
    uint32_t    ssd_io_threads         = 4;
    KVDtype     kv_dtype               = KVDtype::BF16;
    SpecConfig  spec                   = {};
    bool        wire_weights_on_start  = true;
    bool        prefault_unwired       = false;
    bool        enable_prefix_cache    = true;
    bool        enable_ring_snapshots  = true;
    bool        enable_cuda_graphs     = true;
    bool        enable_macro_fused     = true;
    bool        strict_rows_exact      = false;
    uint32_t    tp_size                = 1;
    uint32_t    tp_rank                = 0;
    std::string tp_master_addr;
    uint16_t    tp_master_port         = 29500;
    std::string tp_hca_list            = "rocep1s0f0,roceP2p1s0f0";
    bool        tp_loopback            = false;
    std::string roce_bind_ip;          // Optional rank-0 RoCE TCP bind IPv4 (fallback: STATOR_ROCE_BIND_IP)
    std::string roce_peer_ip;          // Optional rank-0 expected peer IPv4 (fallback: STATOR_ROCE_PEER_IP)
    std::string roce_auth_token;       // Optional shared secret for RoCE BLAKE3 auth (fallback: STATOR_ROCE_AUTH_KEY)
    std::string engram_path;           // Optional external local-NVMe unwired Engram dir/file (DeepSeek-V4.1)
};

} // namespace stator
