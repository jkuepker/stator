#pragma once

// src/models/qwen4/qwen4_solospec.hpp — Qwen4 SoloSpec self-speculative LoRA block-diffusion drafter +
// widened 32-node tree verifier host contracts (docs/plans/2026-12-16-qwen4-solospec.md).
//
// PURE C++20: ZERO <cuda_runtime.h> / CUDA headers. Device kernels live behind
// `kernels/qw4_solospec_kernels.hpp` (compiled into `qw4_solospec_{lora_mma,draft_screen,verify_exact}.cu`).
// Every GPU-free algorithm (TreePlan32 topology & 4-slot GDN DFS scheduler, marginal & LiteTree best-first tree
// builders, prediction carry shift state machine, block-shared MoE Eq. 9 reference, safetensors header parser,
// rollback flags) lives in `stator::qwen4::solospec_detail` and is directly unit/property tested.

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"
#include "qwen4_tree_spec.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// Constants & Limits
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kSoloSpecMaxBlock       = 32u; // Maximum draft block width B
inline constexpr uint32_t kSoloSpecMaxTreeNodes   = 32u; // Maximum verify tree nodes N (uint32_t anc_mask)
inline constexpr uint32_t kSoloSpecMaxDepth       = kSoloSpecMaxTreeNodes - 1u;
inline constexpr uint32_t kSoloSpecMaxCarryK      = 16u; // Max top-k soft-token carry entries per position
inline constexpr uint32_t kSoloSpecMaxTopK        = 20u; // Max candidates per position (LiteTree top-20)
inline constexpr uint32_t kSoloSpecMaxDraftExp    = 32u; // Max block-shared draft experts K_e
inline constexpr uint32_t kSoloSpecGdnScratchSlots = 4u; // Proved sufficient for EVERY R <= 32 tree x keep_node
inline constexpr int32_t  kSoloSpecMaskTokenId    = 248077; // Qwen4 reserved mask token id
inline constexpr int32_t  kSoloSpecVerdictPad     = -1;
inline constexpr float    kSoloSpecBlockMoeEta    = 0.8f; // Paper App. A.3 Eq. 9 gate power

// Memory proof: 4 transient scratch slots shared across all 30 GDN layers = 8 MiB << 60 MiB budget.
static_assert(uint64_t(kSoloSpecGdnScratchSlots) * kTreeGdnStateBytes35b == 8ull * 1024ull * 1024ull,
              "4 transient GDN scratch slots = 8 MiB");
static_assert(uint64_t(kSoloSpecGdnScratchSlots) * kTreeGdnStateBytes35b <= kTreeGdnBudgetBytes,
              "SoloSpec tree GDN scratch must fit inside the 60 MiB budget");

// Rollback environment variable names (AGENTS.md §5).
inline constexpr const char* kSoloSpecNoGraphsEnv      = "STATOR_NO_V26_SOLOSPEC_GRAPHS";
inline constexpr const char* kSoloSpecNoBlockMoeEnv    = "STATOR_NO_V26_SOLOSPEC_BLOCK_MOE";
inline constexpr const char* kSoloSpecNoCarryEnv       = "STATOR_NO_V26_SOLOSPEC_CARRY";
inline constexpr const char* kSoloSpecNoSparseDraftEnv = "STATOR_NO_V26_SOLOSPEC_SPARSE_DRAFT";
inline constexpr const char* kSoloSpecNoLiteTreeEnv    = "STATOR_NO_V26_SOLOSPEC_LITETREE";

// GDN slot ids for TreePlan32 (extends TreeGdnSlot with Scratch2, Scratch3).
enum Tree32GdnSlot : uint8_t {
    kTree32SlotNone     = 0,
    kTree32SlotRegs     = 1,
    kTree32SlotBase     = 2,
    kTree32SlotScratch0 = 3,
    kTree32SlotScratch1 = 4,
    kTree32SlotScratch2 = 5,
    kTree32SlotScratch3 = 6,
};

// ---------------------------------------------------------------------------------------------------------------
// TreePlan32: device-uploadable POD for R <= 32 tree verify (528 B).
// ---------------------------------------------------------------------------------------------------------------
struct alignas(16) TreePlan32 {
    int32_t  num_nodes;                          // R in [1, 32]
    int32_t  keep_node;                          // node whose GDN post-state lands in pong (-1: none)
    int32_t  max_depth;                          // max depth[r]
    uint32_t flags;                              // kTreeFlag*
    int32_t  token_ids[kSoloSpecMaxTreeNodes];   // input token of row r (anchor at 0); unused -1
    float    draft_probs[kSoloSpecMaxTreeNodes]; // score/prob shaping metadata; unused 0
    uint32_t anc_mask[kSoloSpecMaxTreeNodes];    // 32-bit self + ancestors bitmask
    int8_t   parent[kSoloSpecMaxTreeNodes];      // parent[0] = -1, 0 <= parent[r] < r; unused -1
    uint8_t  depth[kSoloSpecMaxTreeNodes];
    uint8_t  num_children[kSoloSpecMaxTreeNodes];
    uint8_t  gdn_order[kSoloSpecMaxTreeNodes];   // DFS order (gdn_order[0] = 0)
    uint8_t  gdn_load[kSoloSpecMaxTreeNodes];    // Tree32GdnSlot
    uint8_t  gdn_save[kSoloSpecMaxTreeNodes];    // Tree32GdnSlot
    uint8_t  gdn_slots_used;                     // max live scratch slots (<= 4)
    uint8_t  reserved[15];

    bool is_branched() const noexcept { return (flags & kTreeFlagBranched) != 0u; }
};
static_assert(std::is_trivially_copyable_v<TreePlan32> && std::is_standard_layout_v<TreePlan32>,
              "TreePlan32 must be POD");
static_assert(sizeof(TreePlan32) == 608u, "TreePlan32 layout size pinned for device copy");
static_assert(offsetof(TreePlan32, token_ids) == 16u && offsetof(TreePlan32, draft_probs) == 144u &&
                  offsetof(TreePlan32, anc_mask) == 272u && offsetof(TreePlan32, parent) == 400u &&
                  offsetof(TreePlan32, gdn_order) == 496u && offsetof(TreePlan32, gdn_slots_used) == 592u,
              "TreePlan32 field offsets pinned");

// ---------------------------------------------------------------------------------------------------------------
// TreeVerdict32: device-writable verdict POD (272 B).
// ---------------------------------------------------------------------------------------------------------------
struct alignas(16) TreeVerdict32 {
    int32_t accepted_drafts;                  // m in [0, R - 1]
    int32_t emitted_count;                    // m + 1
    int32_t win_end_node;                     // node_ids[m]
    int32_t bonus_tok;                        // bonus/resampled token from row win_end_node
    int32_t node_ids[kSoloSpecMaxTreeNodes];  // [0 .. m] root-to-win chain; pad -1
    int32_t tokens[kSoloSpecMaxTreeNodes];    // [0 .. m-1] accepted tokens, [m] bonus_tok; pad -1
};
static_assert(std::is_trivially_copyable_v<TreeVerdict32> && std::is_standard_layout_v<TreeVerdict32>,
              "TreeVerdict32 must be POD");
static_assert(sizeof(TreeVerdict32) == 272u, "TreeVerdict32 layout size pinned");

// ---------------------------------------------------------------------------------------------------------------
// Prediction Carry POD (SoloSpec §3.3): per draft position top-k verifier distribution.
// ---------------------------------------------------------------------------------------------------------------
struct alignas(16) SoloSpecCarryRow {
    uint32_t k_valid;                        // 0 => use mask_token_id; 1..kSoloSpecMaxCarryK => weighted sum
    int32_t  fallback_id;                    // mask_token_id (or anchor for row 0)
    uint32_t _pad[2];
    int32_t  ids[kSoloSpecMaxCarryK];
    float    probs[kSoloSpecMaxCarryK];
};
static_assert(std::is_trivially_copyable_v<SoloSpecCarryRow> && std::is_standard_layout_v<SoloSpecCarryRow>,
              "SoloSpecCarryRow must be POD");
static_assert(sizeof(SoloSpecCarryRow) == 144u, "SoloSpecCarryRow layout pinned");

struct alignas(16) SoloSpecCarryBlock {
    uint32_t         block_size;                      // B in [2, 32]
    uint32_t         carry_k;                         // <= kSoloSpecMaxCarryK
    int32_t          mask_token_id;                   // default kSoloSpecMaskTokenId
    uint32_t         _pad;
    SoloSpecCarryRow rows[kSoloSpecMaxBlock];         // row 0 = pending token (k_valid=0, fallback=anchor)
};
static_assert(std::is_trivially_copyable_v<SoloSpecCarryBlock> && std::is_standard_layout_v<SoloSpecCarryBlock>,
              "SoloSpecCarryBlock must be POD");

// ---------------------------------------------------------------------------------------------------------------
// Runtime LoRA & LiteTree Device Views (POD, indexed directly in the monomorphic layer loop)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecLoraProj {
    BufferView a;          // BF16 [rank, k_in]   (row-parallel TP: k_in = K_local)
    BufferView b;          // BF16 [n_out, rank]  (col-parallel TP: n_out = N_local)
    uint32_t   rank  = 0;
    uint32_t   n_out = 0;
    uint32_t   k_in  = 0;
    float      scale = 0.0f; // alpha / rank

    bool valid() const noexcept { return rank > 0u && a.valid() && b.valid(); }
};

struct SoloSpecLayerLora {
    bool full = false;
    // FullAttn (when full == true)
    SoloSpecLoraProj q, k, v, o;
    // GDN (when full == false)
    SoloSpecLoraProj qkv, z, out;
};

struct SoloSpecLiteTreeConfig {
    bool     present = false;
    uint32_t d_embed = k35bHidden;
    uint32_t depth   = 15u;  // B - 1
    uint32_t top_k   = 20u;
    uint32_t r_proj  = 256u;
    uint32_t d_h     = k35bHidden;
    uint32_t hid     = 256u;
    uint32_t m_h     = 32u;
};

struct SoloSpecLiteTreeWeights {
    SoloSpecLiteTreeConfig cfg{};
    // Pre-projected vocab tables & small MLP weights (all device views, F32 / BF16 as in LiteTreeScorer).
    BufferView wh;         // BF16 [r_proj, d_h]
    BufferView m_mix;      // F32  [r_proj, r_proj + m_h]
    BufferView mlp0_w;     // F32  [hid, in_dim]
    BufferView mlp0_b;     // F32  [hid]
    BufferView mlp2_w;     // F32  [top_k + 2, hid]
    BufferView mlp2_b;     // F32  [top_k + 2]
    BufferView log_a;      // F32  [depth]
    BufferView temp;       // F32  [depth]
    BufferView e_parent;   // BF16 [V, r_proj] or projected on demand
    BufferView e_child;    // BF16 [V, r_proj]
    BufferView e_unary;    // F32  [V]

    bool valid() const noexcept { return cfg.present && wh.valid() && mlp0_w.valid() && mlp2_w.valid(); }
};

struct SoloSpecAdapterConfig {
    uint32_t rank              = 256u;
    float    lora_alpha        = 512.0f;
    uint32_t block_size        = 16u;
    uint32_t tree_nodes        = 16u;
    uint32_t carry_top_k       = 10u;
    uint32_t draft_experts     = 8u;
    int32_t  mask_token_id     = kSoloSpecMaskTokenId;
    bool     zero_draft_ple    = true;  // Draft rows 1..B-1 zero PLE residual (matches training!)
    bool     one_pass_trained  = false;
    float    lora_scale() const noexcept { return rank > 0u ? (lora_alpha / static_cast<float>(rank)) : 0.0f; }
};

// ---------------------------------------------------------------------------------------------------------------
// GPU-free logic (`solospec_detail`): unit & property tested on CPU, called identically by the engine.
// ---------------------------------------------------------------------------------------------------------------
namespace solospec_detail {

// Rollback flag convention (matches qwen4_dflash / qw4_graph_ctrl): unset, "", or "0" => enabled.
constexpr bool env_flag_disables(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

bool graphs_enabled() noexcept;
bool block_moe_enabled() noexcept;
bool carry_enabled() noexcept;
bool sparse_draft_enabled() noexcept;
bool litetree_enabled() noexcept;

// ---- TreePlan32 topology & 4-slot GDN DFS scheduler -----------------------------------------------------------
void    tree32_reset(TreePlan32* p, int32_t anchor) noexcept;
bool    tree32_derive(TreePlan32* p) noexcept;
int32_t tree32_main_leaf(const TreePlan32& p) noexcept;
bool    schedule_tree32_gdn(TreePlan32* p, int32_t keep_node = kTreeKeepAuto) noexcept;
bool    validate_tree32(const TreePlan32& p) noexcept;
// Canonicalize so the main top-1 chain occupies rows 0 .. *out_chain_len - 1 (same invariant as tree_canonicalize).
bool    tree32_canonicalize(const TreePlan32& in, TreePlan32* out, uint32_t* out_chain_len) noexcept;

// ---- Best-first tree builders (SoloSpec §3.2 & §3.2.1) --------------------------------------------------------
// Marginal builder: `pos_ids` & `pos_logp` are row-major [depth, top_k] for positions 1..depth (depth = B - 1).
// Optional Philox4x32-10 Gumbel hedge applied when temperature > 0 and hedge_weight > 0.
struct MarginalTreeInput {
    int32_t        anchor        = 0;
    uint32_t       depth         = 0;      // <= kSoloSpecMaxDepth
    uint32_t       top_k         = 0;      // <= kSoloSpecMaxTopK
    uint32_t       max_nodes     = 16u;    // N in [1, kSoloSpecMaxTreeNodes]
    const int32_t* pos_ids       = nullptr; // [depth * top_k]
    const float*   pos_logp      = nullptr; // [depth * top_k] log-probabilities
    float          temperature   = 0.0f;
    float          hedge_weight  = 0.0f;
    uint64_t       seed          = 0ull;
    uint32_t       pos0          = 0u;
    bool           force_linear  = false;
};

bool build_solospec_marginal_tree(const MarginalTreeInput& in, TreePlan32* out) noexcept;

// LiteTree builder: `scores` is [depth, top_k + 1, top_k] where slot s in [0, top_k - 1] is parent candidate rank
// at position d-1 (and slot top_k is "root / unmatched"). Position d=0 uses parent slot 0 (anchor).
struct LiteTreeInput {
    int32_t        anchor       = 0;
    uint32_t       depth        = 0;
    uint32_t       top_k        = 0;
    uint32_t       max_nodes    = 16u;
    const int32_t* pos_ids      = nullptr; // [depth * top_k]
    const float*   scores       = nullptr; // [depth * (top_k + 1) * top_k] log-prob S_j(c | s)
    bool           force_linear = false;
};

bool build_solospec_litetree(const LiteTreeInput& in, TreePlan32* out) noexcept;

// ---- Prediction Carry shift state machine (SoloSpec §3.3) -----------------------------------------------------
void carry_reset(SoloSpecCarryBlock* blk, uint32_t block_size, uint32_t carry_k, int32_t mask_token_id) noexcept;

// Shift verifier distributions from the accepted/rejected block into the next draft block:
//   - Row 0 becomes the new pending token `next_anchor` (exact token: k_valid = 0, fallback_id = next_anchor).
//   - For draft row j in [1, B - 1]: if `committed_count + j < prev_block_rows` and verifier row
//     `src_node = path_or_next_node` has valid top-k probs, copy them; else reset row j to mask_token_id.
// `verify_topk_ids` [num_verify_rows * carry_k], `verify_topk_probs` [num_verify_rows * carry_k].
// `carry_src_node[j]` maps next-block row j (1..B-1) to a verify node index (>= 0) or -1 (mask).
void carry_update_from_verify(SoloSpecCarryBlock* blk, int32_t next_anchor, uint32_t num_verify_rows,
                              const int32_t* carry_src_node, const int32_t* verify_topk_ids,
                              const float* verify_topk_probs, uint32_t carry_k) noexcept;

// Default linear/tree shift helper: given `TreePlan32`, `TreeVerdict32` (with committed = m + 1), find for each
// next-block position j in [1..B-1] the rejected suffix node continuing from the previous main chain if available.
void compute_carry_source_nodes(const TreePlan32& plan, const TreeVerdict32& verdict, uint32_t block_size,
                                int32_t* out_src_node) noexcept;

// ---- Block-shared MoE routing CPU reference (Paper App. A.3, Eq. 9) -------------------------------------------
// Input: `router_probs` [rows, n_experts] (softmaxed probabilities, FP32), optional `router_bias` [n_experts] (nullptr
// => 0). Output: `shared_experts` [k_e] (unique expert ids in [0, n_experts)), `out_ids` [rows, k_e] (all rows share
// `shared_experts`), `out_weights` [rows, k_e] (renormalized p^{eta} / sum p^{eta}, summing to 1 per row).
bool compute_block_shared_moe_cpu(const float* router_probs, const float* router_bias, uint32_t rows,
                                  uint32_t n_experts, uint32_t k_e, float eta, int32_t* shared_experts,
                                  int32_t* out_ids, float* out_weights) noexcept;

// ---- Safetensors header parser (strict bounds-checked, zero external deps) ------------------------------------
struct SafetensorsEntry {
    std::string           name;
    std::string           dtype;      // "BF16", "F32", "F16", "U8", "F8_E4M3"
    std::vector<uint64_t> shape;
    uint64_t              data_begin = 0; // relative to start of data section (after 8 + header_len)
    uint64_t              data_end   = 0;
};

Status parse_safetensors_header(std::span<const uint8_t> file_prefix, uint64_t total_file_bytes,
                                uint64_t* out_data_offset, std::vector<SafetensorsEntry>* out_entries);

// ---- Deterministic Philox4x32-10 Gumbel(0,1) host helper (bitwise-aligned with qw4_common.cuh) ----------------
std::array<uint32_t, 4> philox4x32_10_host(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0,
                                           uint32_t k1) noexcept;
float u01_host(uint32_t x) noexcept;
float gumbel_host(uint32_t x) noexcept;

} // namespace solospec_detail

// ---------------------------------------------------------------------------------------------------------------
// Qwen4SoloSpecAdapter: owns device LoRA (+ optional LiteTree) buffers for all layers (TP=1 or TP=2 sharded).
// ---------------------------------------------------------------------------------------------------------------
class Qwen4SoloSpecAdapter final {
public:
    Qwen4SoloSpecAdapter();
    ~Qwen4SoloSpecAdapter();
    Qwen4SoloSpecAdapter(const Qwen4SoloSpecAdapter&) = delete;
    Qwen4SoloSpecAdapter& operator=(const Qwen4SoloSpecAdapter&) = delete;

    // Load from a PEFT/SoloSpec directory (`adapter_model.safetensors`, `adapter_config.json`, optional
    // `solospec_config.json`, optional `litetree/head.safetensors`). Shards according to Qwen4 TP contract.
    static Status load(CudaDevice& device, CudaStream& stream, const std::string& adapter_dir, const Qwen4Config& mc,
                       uint32_t tp_size, uint32_t tp_rank, std::unique_ptr<Qwen4SoloSpecAdapter>* out);

    // Build a deterministic synthetic adapter on device (small non-zero BF16 LoRA factors, optional zero-init or
    // seeded random) for unit/property/parity/microbench testing without requiring a checkpoint on disk.
    static Status create_synthetic(CudaDevice& device, CudaStream& stream, const Qwen4Config& mc, uint32_t rank,
                                   float alpha, uint32_t tp_size, uint32_t tp_rank, uint64_t seed,
                                   std::unique_ptr<Qwen4SoloSpecAdapter>* out);

    const SoloSpecAdapterConfig&          config() const noexcept { return cfg_; }
    const std::vector<SoloSpecLayerLora>& layers() const noexcept { return layers_; }
    const SoloSpecLiteTreeWeights&        litetree() const noexcept { return litetree_; }
    uint64_t                              device_bytes() const noexcept { return device_bytes_; }
    uint32_t                              max_rank() const noexcept { return max_rank_; }
    bool                                  has_litetree() const noexcept { return litetree_.valid(); }

private:
    SoloSpecAdapterConfig          cfg_{};
    std::vector<SoloSpecLayerLora> layers_;
    SoloSpecLiteTreeWeights        litetree_{};
    std::vector<CudaBuffer>        owned_;
    uint64_t                       device_bytes_ = 0;
    uint32_t                       max_rank_     = 0;
};

} // namespace stator::qwen4
