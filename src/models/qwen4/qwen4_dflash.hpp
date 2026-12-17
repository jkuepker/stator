#pragma once

// src/models/qwen4/qwen4_dflash.hpp — Qwen4 DFlash2 block-diffusion drafter runtime (BF16 safetensors checkpoint, optional
// NVFP4 weight-quantised linears), KV-ring slot state machine and the suffix / prompt-lookup bypass.
//
// PURE C++20: ZERO <cuda_runtime.h> / CUDA headers. The device kernels live behind `kernels/qw4_dflash_kernels.hpp`
// (namespace stator::qwen4::dflash), which only qwen4_dflash.cpp includes. Everything GPU-free that the CPU unit /
// property tests need (config parser, safetensors header validation, ring / rollback state machine, bucket + adaptive-k
// math, suffix lookup) is exposed below in `stator::qwen4::dflash_detail` and is the SAME code the drafter runs.
//
// Geometry (Qwen4-35B-A3B-DFlash2): 5 layers, H = 2048, 16 q heads / 2 kv heads (GQA-8), head_dim 128, I = 6144, NeoX RoPE
// theta 1e7, grouped dynamic conv (kernel 2, group 16), block_size 8, candidate selector (rank 256, top-16).
//
// Flow (all on the caller's compute stream; propose / ingest / select allocate nothing after create()):
//   ingest_rows : trunk taps [n, num_taps * H] -> fc -> hidden_norm -> per layer {k|v projection -> K-norm -> NeoX RoPE ->
//                 ring write at positions pos0..pos0+n-1}.
//   propose_body: block [anchor, mask x (B - 1)] at positions anchor_pos.. -> 5 layers (the block's own K/V is written into
//                 the ring at [anchor_pos, anchor_pos + B) and attended together with the context window; CAUSAL inside
//                 the block unless the config says otherwise) -> final norm; rows 1..k_req are copied to the caller.
//                 The whole body is ONE single-device CUDA graph per (slot[, k_req if !is_causal]); every per-step scalar
//                 (anchor_pos, anchor_tok, kv_len, split count) lives in a fixed-address device `DFlashStepParamsDev`
//                 refreshed by ONE tiny async H2D, and the anchor token's embedding row is gathered by a 4 KiB D2D copy
//                 BEFORE the launch, so a captured graph never needs recapture as the context grows.
//   select_chain: candidate selector over the merged top-16 + confidence truncation (host).
//
// KV ring: `kDFlashRingCap = 2112 = 2048 + 64`; position p lives at ring slot p % 2112. The 64 rows of slack absorb the
// block's own speculative writes (positions anchor_pos .. anchor_pos + B - 1 overwrite positions that are already outside
// the attention window), so a rollback of <= 64 positions is a pure `kv_len` clamp; a deeper rollback resets the slot.
//
// Safetensors schema (every tensor BF16, row-major, matrices `[out, in]`; H = hidden, I = intermediate, hd = head_dim,
// Kc = conv_kernel_size, G = H / conv_group_size, T = num_taps):
//   fc.weight [H, T*H] | hidden_norm.weight [H] | norm.weight [H]
//   candidate_selector.hidden_projection.weight [rank, H]
//   candidate_selector.{predecessor,successor}_codebook [>= V, rank]   (first V rows used)
//   layers.{l}.{input_layernorm,post_attention_layernorm}.weight [H]
//   layers.{l}.self_attn.{q_norm,k_norm}.weight [hd]
//   layers.{l}.self_attn.q_proj.weight [qd, H], {k,v}_proj.weight [kvd, H], o_proj.weight [H, qd]
//   layers.{l}.mlp.{gate,up}_proj.weight [I, H], down_proj.weight [H, I]
//   layers.{l}.{attention_conv,mlp_conv}.kernel_projection.weight [2*Kc*G, H]
//   layers.{l}.{attention_conv,mlp_conv}.base_kernel [2, Kc, H]  ([side, tap, channel])
// There is no embed_tokens / lm_head: both are shared with the target (the caller passes the embedding table).
//
// Rollback flags (cached at create(); anything but unset / "" / "0" disables):
//   STATOR_NO_V25_DFLASH_GRAPHS=1  eager block body (no CUDA graph capture / replay)
//   STATOR_NO_V25_DFLASH_SUFFIX=1  `try_suffix_propose` always declines

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stator::qwen4 {

enum class DFlashPrec : uint8_t { Bf16 = 0, Nvfp4 = 1 };

struct Qwen4DFlashConfig {
    uint32_t num_layers = 5;
    uint32_t hidden_size = 2048;
    uint32_t intermediate_size = 6144;
    uint32_t num_q_heads = 16;
    uint32_t num_kv_heads = 2;
    uint32_t head_dim = 128;
    uint32_t vocab_size = 248320;
    uint32_t block_size = 8;
    uint32_t sliding_window = 2048;
    uint32_t conv_kernel_size = 2;
    uint32_t conv_group_size = 16;
    uint32_t selector_rank = 256;
    uint32_t selector_top_k = 16;
    int32_t  mask_token_id = 248077;
    float    rms_norm_eps = 1e-6f;
    float    rope_theta = 1e7f;
    float    output_multiplier = 1.0f;
    bool     is_causal = true;
    std::vector<uint32_t> target_layer_ids = {19, 23, 27, 31, 35};
};

struct Qwen4DFlashProposal {
    uint32_t k = 0; // 0..7
    int32_t  ids[16] = {};
    float    probs[16] = {};
    bool     from_suffix = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// Constants shared by the drafter, the CPU tests and the kernel contract.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kDFlashRingCap       = 2112; // 2048 + 64 ring rows per (slot, layer, k|v)
inline constexpr uint32_t kDFlashRingSlack     = 64;
inline constexpr uint32_t kDFlashMaxBlock      = 16;   // block_size upper bound (ids[16] / probs[16])
inline constexpr uint32_t kDFlashTopK          = 16;
inline constexpr uint32_t kDFlashMaxTaps       = 16;
inline constexpr uint32_t kDFlashMaxLayers     = 32;
inline constexpr uint32_t kDFlashIngestRowsCap = 256;  // rows per ingest chunk (device scratch is sized for this)
inline constexpr uint32_t kDFlashStepKind      = 6;    // GraphKey::step_kind (0..5 are taken by decode/verify/mtp/...)
inline constexpr const char* kDFlashNoGraphsEnv = "STATOR_NO_V25_DFLASH_GRAPHS";
inline constexpr const char* kDFlashNoSuffixEnv = "STATOR_NO_V25_DFLASH_SUFFIX";

// ---------------------------------------------------------------------------------------------------------------------
// GPU-free logic (unit / property tested). Everything here is also what the drafter itself calls.
// ---------------------------------------------------------------------------------------------------------------------
namespace dflash_detail {

// Rollback flag convention: set, non-empty and not exactly "0" => the optimisation is DISABLED.
// Only unset, "" and exactly "0" leave the optimisation on ("00", "1", "yes", ... disable it).
constexpr bool env_flag_disables(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// ---- ring / window math ---------------------------------------------------------------------------------------------
constexpr uint32_t ring_slot(uint64_t pos, uint32_t ring_cap = kDFlashRingCap) noexcept {
    return static_cast<uint32_t>(pos % ring_cap);
}
// First position the block attention at `anchor_pos` reads: max(0, anchor_pos - (window - 1)).
constexpr uint32_t window_lo(uint32_t anchor_pos, uint32_t window) noexcept {
    return anchor_pos > window - 1u ? anchor_pos - (window - 1u) : 0u;
}
// Positions attended by a block at `anchor_pos`: [window_lo, anchor_pos + block). Span <= window - 1 + block.
constexpr uint32_t attn_span(uint32_t anchor_pos, uint32_t block, uint32_t window) noexcept {
    return anchor_pos + block - window_lo(anchor_pos, window);
}
// Rows with position < ring_lo(end) are evicted once rows up to position end - 1 have been written (slot p % cap is
// reused by position p + cap).
constexpr uint32_t ring_lo(uint32_t end, uint32_t ring_cap = kDFlashRingCap) noexcept {
    return end > ring_cap ? end - ring_cap : 0u;
}
// True when the attention window [window_lo(anchor), anchor) of a block at `anchor` lies inside the intact region [lo, ..).
constexpr bool window_resident(uint32_t lo, uint32_t anchor_pos, uint32_t window) noexcept {
    return window_lo(anchor_pos, window) >= lo;
}
// First row (offset into an ingest of `n` rows at `pos0`) that still has to be written: rows whose position is
// < (pos0 + n) - ring_cap are overwritten by later rows of the SAME ingest, so they are skipped.
constexpr uint32_t ingest_first_row(uint32_t pos0, uint32_t n, uint32_t ring_cap = kDFlashRingCap) noexcept {
    const uint64_t end = uint64_t(pos0) + n;
    const uint64_t lo  = end > ring_cap ? end - ring_cap : 0u;
    return lo > pos0 ? static_cast<uint32_t>(lo - pos0) : 0u;
}

// Attention split-KV count (host side of the kernel's grid decision; mirrors qw4_df_choose_attn_splits + the kernel's clamp
// to <= tot_k). `kv_head_tiles` = num_kv_heads.
constexpr uint32_t choose_attn_splits(uint32_t tot_k, uint32_t block_rows, uint32_t kv_head_tiles) noexcept {
    if (block_rows == 0u || kv_head_tiles == 0u) return 1u;
    uint32_t       eff     = (tot_k <= 256u) ? 8u : ((tot_k <= 1024u) ? 12u : 16u);
    const uint32_t r_tiles = (block_rows + 7u) / 8u;
    while (eff > 1u) {
        const uint32_t waves = kv_head_tiles * eff * r_tiles * 8u;
        bool           stall = false;
        if (waves >= 1984u) {
            const uint32_t rem = waves & 2047u;
            stall              = (rem <= 64u) || (rem >= 1984u);
        }
        if (!stall) break;
        --eff;
    }
    if (tot_k > 0u && eff > tot_k) eff = tot_k;
    return eff;
}

// ---- per-slot KV state machine ---------------------------------------------------------------------------------------
// `lo` is the start of the intact region: every position in [lo, kv_len) still holds its own latest data in the ring (its
// slot has not been reused by a later write). Positions below `lo` are treated as lost. Each transition below is the exact
// effect of the ring writes it describes (see prop_qwen4_dflash_ring.cpp, which checks them against a linear reference).
struct SlotKv {
    uint32_t kv_len = 0; // committed context rows [0, kv_len)
    uint32_t lo     = 0; // intact region [lo, kv_len)
};

// Intact-region start after ingesting [pos0, pos0 + n): the fresh rows evict positions < (pos0 + n) - cap; the old rows
// [lo, pos0) survive only above that, and nothing below pos0 is claimed when the ingest started below `lo`.
constexpr uint32_t ingest_lo(const SlotKv& s, uint32_t pos0, uint32_t n, uint32_t ring_cap = kDFlashRingCap) noexcept {
    const uint32_t keep = s.lo < pos0 ? s.lo : pos0;
    const uint32_t ev   = ring_lo(pos0 + n, ring_cap);
    return keep > ev ? keep : ev;
}
// Ingest of rows [pos0, pos0 + n): refuses holes (pos0 > kv_len), position overflow, and a re-ingest below the committed
// length whose window would still need rows the ring has already lost (the caller must then re-ingest from 0).
constexpr bool ingest_ok(const SlotKv& s, uint32_t pos0, uint32_t n, uint32_t window,
                         uint32_t ring_cap = kDFlashRingCap) noexcept {
    if (pos0 > s.kv_len || uint64_t(pos0) + n > 0x7fffffffULL) return false;
    return window_resident(ingest_lo(s, pos0, n, ring_cap), pos0 + n, window);
}
constexpr void ingest_commit(SlotKv* s, uint32_t pos0, uint32_t n, uint32_t ring_cap = kDFlashRingCap) noexcept {
    s->lo     = ingest_lo(*s, pos0, n, ring_cap);
    s->kv_len = pos0 + n; // NOT a max: a re-ingest at pos0 < kv_len after a rollback shortens the context
}
// Propose at `anchor_pos` needs the context [0, anchor_pos) ingested and its attention window still intact in the ring.
constexpr bool propose_ok(const SlotKv& s, uint32_t anchor_pos, uint32_t window) noexcept {
    return s.kv_len >= anchor_pos && window_resident(s.lo, anchor_pos, window);
}
// The block wrote speculative rows at [anchor_pos, anchor_pos + block): they evict positions < anchor_pos + block - cap and
// are rewritten by the next ingest, so the committed length is clamped back to anchor_pos.
constexpr void propose_commit(SlotKv* s, uint32_t anchor_pos, uint32_t block, uint32_t ring_cap = kDFlashRingCap) noexcept {
    const uint32_t ev = ring_lo(anchor_pos + block, ring_cap);
    if (ev > s->lo) s->lo = ev;
    if (s->kv_len > anchor_pos) s->kv_len = anchor_pos;
}
// Rollback / truncate: kv_len = min(kv_len, new_len). When the clamped length's window is no longer intact (rollback deeper
// than the ring slack after the ring wrapped) the slot is reset (kv_len = lo = 0) and the caller must re-ingest from
// position 0. Returns true when a plain clamp sufficed.
constexpr bool truncate_kv(SlotKv* s, uint32_t new_len, uint32_t window) noexcept {
    const uint32_t kv = new_len < s->kv_len ? new_len : s->kv_len;
    if (!window_resident(s->lo, kv, window)) {
        s->kv_len = 0;
        s->lo     = 0;
        return false;
    }
    s->kv_len = kv;
    return true;
}

// ---- verify draft-length buckets / confidence / adaptive k ----------------------------------------------------------
// Rounds `raw_m` UP to {1,3,5,7,11,15} (verify rows T = 1 + k in {2,4,6,8,12,16}), clamped to `k_max`; 0 stays 0.
constexpr uint32_t bucket_verify_k(uint32_t raw_m, uint32_t k_max) noexcept {
    if (raw_m == 0u || k_max == 0u) return 0u;
    constexpr uint32_t kB[6] = {1u, 3u, 5u, 7u, 11u, 15u};
    uint32_t           b     = kB[5];
    for (const uint32_t v : kB) {
        if (v >= raw_m) {
            b = v;
            break;
        }
    }
    return b < k_max ? b : k_max;
}
// Number of leading positions kept. `conf[i]` is the per-step confidence of draft position i; the chain is CUMULATIVE
// (the selector's `cum_cut` convention, SpecConfig::fixed_cut): with cum_i = conf[0] * ... * conf[i] it is truncated at the
// first position with cum_i < conf_cut (conf_cut <= 0 keeps all). Never exceeds n; keeps >= 1 when n >= 1 and `keep_min_one`.
// For conf in [0, 1] cum_i is non-increasing, so a larger cut never keeps more.
constexpr uint32_t conf_truncate(const float* conf, uint32_t n, float conf_cut, bool keep_min_one) noexcept {
    uint32_t m = n;
    if (conf != nullptr && conf_cut > 0.0f) {
        float cum = 1.0f;
        for (uint32_t i = 0; i < n; ++i) {
            cum = cum * conf[i];
            if (cum < conf_cut) {
                m = i;
                break;
            }
        }
    }
    if (keep_min_one && n >= 1u && m == 0u) m = 1u;
    return m;
}
// Adaptive draft depth: candidates are capped at min(n, k_max) FIRST, then cut by the confidence rule.
// Monotone: conf_cut up => k down; k_max up => k up.
constexpr uint32_t adaptive_k(const float* conf, uint32_t n, uint32_t k_max, float conf_cut, bool keep_min_one) noexcept {
    const uint32_t cap = n < k_max ? n : k_max;
    return conf_truncate(conf, cap, conf_cut, keep_min_one);
}

// ---- suffix / prompt-lookup bypass ---------------------------------------------------------------------------------
inline constexpr uint32_t kSuffixMinMatch   = 6u;    // the last 6 accepted tokens must occur earlier in the history
inline constexpr uint32_t kSuffixMaxMatch   = 64u;   // backwards extension bound of match_len
inline constexpr uint32_t kSuffixScanWindow = 4096u; // occurrences must END within the last 4096 tokens (O(window) miss)

struct SuffixMatch {
    uint32_t n         = 0; // draft tokens written (0 = miss)
    uint32_t match_end = 0; // index of the last token of the matched earlier occurrence
    uint32_t match_len = 0; // common suffix length (>= kSuffixMinMatch on a hit, <= kSuffixMaxMatch)
};
// `hist` = accepted token history whose LAST token is the current anchor. The MOST RECENT earlier occurrence of the last
// kSuffixMinMatch tokens decides; only tokens that really exist in `hist` are proposed (never extrapolated). The draft is
// min(k_max, block_size - 1, match_len, available continuation, kDFlashMaxBlock - 1) tokens, copied to `out` (>= 16 ints)
// ("up to min(k, match_len)", the reference runtime's adaptive 6-gram mode): a bare 6-gram match drafts at most 6 tokens,
// a longer common suffix (match_len up to kSuffixMaxMatch) the full block.
// `enabled == false` (STATOR_NO_V25_DFLASH_SUFFIX), a history shorter than kSuffixMinMatch + 1, k_max == 0 or
// block_size < 2 is a miss. `window` 0 = unlimited.
SuffixMatch suffix_lookup(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled, int32_t* out,
                          size_t window = kSuffixScanWindow) noexcept;

// ---- config.json ---------------------------------------------------------------------------------------------------
// Parses + validates a drafter config.json: top-level geometry keys (required: hidden_size, num_hidden_layers,
// num_attention_heads, num_key_value_heads, head_dim, intermediate_size, vocab_size; sliding_window optional) plus the
// `dflash_config` object (looked up first, top level as fallback) for block_size, mask_token_id, conv_kernel_size,
// conv_group_size, selector_rank, selector_top_k, output_multiplier, is_causal / causal, target_layer_ids (required).
// rope_theta falls back to `rope_parameters.rope_theta`; partial_rotary_factor must be 1.0. `*out` is only written on
// success. Returns Unsupported when the JSON backend (simdjson) is not built in.
Status parse_config_json(std::string_view json, Qwen4DFlashConfig* out);

// ---- safetensors header --------------------------------------------------------------------------------------------
enum class StShape : uint8_t {
    Vector,        // exactly [rows]
    Matrix,        // exactly [rows, cols]
    MatrixMinRows, // [>= rows, cols]; only the first `rows` rows are loaded (padded-vocab codebooks)
    ConvBase,      // exactly [2, rows, cols] = [side, tap, H]
};
enum class StSlot : uint8_t {
    Fc, HiddenNorm, FinalNorm, SelProj, PredCb, SuccCb,                                // top level
    Ln1, Ln2, QNorm, KNorm, Q, K, V, O, Gate, Up, Down, AKp, ABase, MKp, MBase,       // per layer
};
struct StSpec {
    StSlot      slot  = StSlot::Fc;
    StShape     shape = StShape::Vector;
    uint32_t    layer = 0;
    std::string name;
    uint64_t    rows = 0;
    uint64_t    cols = 0;
    uint64_t    elems() const noexcept;       // elements to LOAD (BF16)
    uint64_t    load_bytes() const noexcept { return elems() * 2u; }
};
// Where one validated tensor lives. Offsets are relative to the start of the data section (after 8 + header_len).
struct StTensorLoc {
    StSlot   slot       = StSlot::Fc;
    uint32_t layer      = 0;
    uint64_t begin      = 0;
    uint64_t end        = 0;
    uint64_t load_bytes = 0; // <= end - begin (codebooks load only their first V rows)
};

// The complete list of tensors a drafter checkpoint must contain, in load order (Q before K before V within a layer).
std::vector<StSpec> expected_tensors(const Qwen4DFlashConfig& cfg);

// Parses the 8-byte little-endian header length of a safetensors file of `file_size` bytes: rejects 0, > 64 MiB and
// `8 + len > file_size`.
Status parse_st_prefix(const uint8_t* prefix8, uint64_t file_size, uint64_t* header_len);

// Strict validation of the JSON header against `expected_tensors(cfg)`: every tensor present, dtype exactly "BF16",
// shape EXACT (rank included), data_offsets = [begin, end] with begin <= end <= data_bytes, begin even, end - begin ==
// numel * 2 (overflow-checked), and no overlap between required tensors. Unknown tensors are ignored. `*out` receives one
// entry per expected tensor (same order). Returns FormatError for every malformed / missing / mismatching tensor.
Status validate_st_header(std::string_view header_json, uint64_t data_bytes, const Qwen4DFlashConfig& cfg,
                          std::vector<StTensorLoc>* out);

} // namespace dflash_detail

// ---------------------------------------------------------------------------------------------------------------------
// The drafter.
// ---------------------------------------------------------------------------------------------------------------------
class Qwen4DFlashDrafter final {
public:
    // `path` = a directory holding config.json + model.safetensors, or a *.safetensors file with config.json beside it.
    // Loads every tensor with pread (never mmap) through pinned staging, optionally quantising the linears to NVFP4 on the
    // GPU, and preallocates every workspace / KV ring / pinned staging buffer (none are allocated afterwards).
    // `stream` is the stream used for the load and as the default compute stream; all device objects must outlive the
    // drafter. NOTE: CudaDevice / CudaStream methods are non-const virtuals; the objects are mutable by construction
    // (create() hands out unique_ptrs), so the const references of this frozen API are const_cast internally.
    static Status create(const CudaDevice& dev, const CudaStream& stream,
                         const std::string& path, DFlashPrec prec,
                         uint32_t num_slots, bool enable_cuda_graphs,
                         std::unique_ptr<Qwen4DFlashDrafter>* out);
    ~Qwen4DFlashDrafter();
    Qwen4DFlashDrafter(const Qwen4DFlashDrafter&)            = delete;
    Qwen4DFlashDrafter& operator=(const Qwen4DFlashDrafter&) = delete;

    const Qwen4DFlashConfig& config() const noexcept;
    DFlashPrec precision() const noexcept;
    uint32_t num_taps() const noexcept;
    void reset_slot(uint32_t slot);
    uint32_t slot_kv_len(uint32_t slot) const noexcept;
    // kv_len = min(kv_len, new_kv_len); a rollback deeper than the ring slack (after the ring wrapped) resets the slot to
    // kv_len 0 (the caller re-ingests from position 0). Check slot_kv_len() afterwards. Out-of-range slots are ignored.
    Status truncate_slot(uint32_t slot, uint32_t new_kv_len);
    // Ingest trunk tap rows [pos0, pos0 + n) for slot (Rank 0 only; uses stream). `taps_bf16` holds exactly n rows of
    // [num_taps * H] BF16. Requires pos0 <= slot_kv_len(slot); afterwards kv_len = pos0 + n.
    Status ingest_rows(const CudaStream& stream, uint32_t slot, BufferView taps_bf16, uint32_t pos0, uint32_t n);
    // Run DFlash2 transformer body (5 layers + final norm) for [anchor, mask x (k_req)] at anchor_pos.
    // Writes k_req final-normed rows [k_req, H] BF16 to out_hidden_bf16 (caller owns buffer >= k_req*H*2).
    // If CUDA graphs enabled & STATOR_NO_V25_DFLASH_GRAPHS!=1, replays single-device graph via H2D params.
    // Requires slot_kv_len(slot) >= anchor_pos; afterwards kv_len is clamped to anchor_pos (the block's speculative rows
    // are rewritten by the next ingest). `embed_tokens_bf16` = the target's [V, H] BF16 embedding table.
    Status propose_body(const CudaStream& stream, uint32_t slot, BufferView embed_tokens_bf16,
                        int32_t anchor_tok, int32_t anchor_pos, uint32_t k_req,
                        BufferView out_hidden_bf16);
    // Select linear chain from merged top-16 candidates [k_req, 16] and final-normed hidden [k_req, H].
    // Synchronises `stream` (one pinned D2H). Truncation: the chain ends at the first position whose cumulative product of probs falls below conf_cut.
    Status select_chain(const CudaStream& stream, BufferView hidden_bf16,
                        BufferView top_ids_i32, BufferView top_vals_f32,
                        int32_t anchor_tok, uint32_t k_req, float conf_cut,
                        bool keep_min_one, Qwen4DFlashProposal* out);
    // Optional suffix/prompt-lookup bypass (STATOR_NO_V25_DFLASH_SUFFIX=1 disables).
    bool try_suffix_propose(const std::vector<int32_t>& history, uint32_t k_max, Qwen4DFlashProposal* out) const;

private:
    Qwen4DFlashDrafter();
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<Qwen4DFlashDrafter>);
static_assert(!std::is_copy_constructible_v<Qwen4DFlashDrafter>);

} // namespace stator::qwen4
