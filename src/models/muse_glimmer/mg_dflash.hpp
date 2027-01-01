#pragma once

// src/models/muse_glimmer/mg_dflash.hpp — Muse-Glimmer DFlash-2 drafter runtime (Muse-Glimmer-1.5-30B-NVFP4-assistant,
// pre-quantised W4A16_NVFP4 safetensors loaded directly, NO requantisation), per-slot KV-ring state machine, the
// speculative-step host logic shared by MuseGlimmerEngine and the GPU-free property tests, and the suffix bypass.
//
// PURE C++20 header (ZERO <cuda_runtime.h>). Kernels: kernels/mg_dflash_kernels.hpp (+ reused mg_kernels.hpp launchers),
// included only by mg_dflash.cpp. Contract: docs/plans/2026-12-18-muse-glimmer-15-contract.md §5.
//
// Checkpoint (153 tensors; optional "model." name prefix; any number of *.safetensors files in the drafter directory):
//   NVFP4 linear S in {fc, layers.l.self_attn.{q,k,v,o}_proj, layers.l.mlp.{gate,up,down}_proj}:
//     S.weight U8 [N, K/2] (low nibble = even k) | S.weight_scale F8_E4M3 [N, K/16] | S.weight_scale_2 F32 [] or [1]
//     (S.input_scale, if present, is ignored: W4A16). fc: [H, T*H]; q [Hq*128, H]; k / v [Hkv*128, H]; o [H, Hq*128];
//     gate / up [I, H]; down [H, I].
//   BF16: hidden_norm.weight [H], norm.weight [H], layers.l.{input,post_attention}_layernorm.weight [H],
//     layers.l.self_attn.{q,k}_norm.weight [128], layers.l.{attention,mlp}_conv.base_kernel [2, Kc, H],
//     layers.l.{attention,mlp}_conv.kernel_projection.weight [2*Kc*G, H] (G = H / conv_group_size),
//     candidate_selector.hidden_projection.weight [rank, H], candidate_selector.{predecessor,successor}_codebook
//     [>= V, rank]. Every norm is STANDARD RMSNorm (x * w).
//   No embed_tokens / lm_head: the drafter reuses the target's RAW NVFP4 embedding (no embed_norm) and the target's
//   (vocab-sharded) NVFP4 lm_head with output_multiplier + final softcap applied to the candidate logits.
//
// Flow (caller's stream; nothing is allocated after create()):
//   ingest : taps [n, T*H] (engine tap buffer, interleaved) -> fc -> hidden_norm -> per layer {k|v proj -> k-norm ->
//            RoPE -> ring write at pos0 ..}. Chunks of <= 16 rows (rows-exact NVFP4 GEMV).
//   propose: block [anchor, mask x 15] at anchor_pos -> 5 layers (NON-causal block attention over [window | block]) ->
//            final norm -> target lm_head (local vocab) -> top-16 (TP = 2: all_gather + merge) -> selector chain of
//            k_req tokens. ONE CUDA graph per slot (fixed-address MgDfStepParamsDev, one H2D), ONE pinned D2H + sync.
// TP = 2: each rank holds 16 Q / 4 KV heads and I / 2 MLP columns (q/k/v/gate/up row-sharded, o/down K-sharded with a
// BF16 AllReduce, or FP32 under STATOR_NO_MG_BF16_AR=1); fc / norms / conv / selector are replicated. Both ranks run ingest / propose in lockstep (the engine's
// TP command stream) and compute bit-identical proposals.
//
// Rollback flags (cached at create(); unset / "" / "0" keep the feature):
//   STATOR_NO_MG_DFLASH_GRAPHS=1  eager drafter body / ingest (and eager spec verify / commit in the engine)
//   STATOR_NO_MG_DFLASH_SUFFIX=1  the suffix / prompt-lookup bypass always declines (also --no-dflash-suffix)
//   STATOR_NO_MG_DFLASH_MMA=1     BF16 conv / selector projections use the exact CUDA-core linear instead of warp MMA
//                                 (also disables every W4A16 MMA path below, like STATOR_NO_MG_W4A16_MMA=1)
//   STATOR_NO_MG_DFLASH_FUSED=1   per-projection q / k / v and gate / up + mg_swiglu_exact instead of the fused
//                                 mg_df_qkv_w4a16_mma (bitwise identical) / mg_df_gate_up_swiglu_w4a16_mma (fast-math
//                                 SwiGLU, ~1 BF16 ulp) in the 5 drafter layers and the k|v ingest
//   STATOR_NO_MG_DF_FUSED_HEAD=1  lm_head -> F32 logits [B - 1, V_local] -> mg_df_top16_exact instead of the fused
//                                 mg_df_lm_head_top16_mma (no 6-12 MB logits round trip; bitwise the same top-16 for
//                                 V_local >= 12288)
//   STATOR_NO_MG_BF16_AR=1        TP = 2 only: o_proj / down partials stay F32 with an FP32 AllReduce (default: BF16
//                                 partials + comm->all_reduce_bf16, half the bytes of the 10 drafter ARs / step). The
//                                 rank-0-first BF16 sum keeps both ranks bit-identical, but the TP = 2 proposals are no
//                                 longer bitwise those of the F32 path. MUST be set identically on both ranks (an
//                                 F32 vs BF16 collective mismatch hangs / corrupts the step).
//   Wave D (latched once at load, never re-decided per call):
//   STATOR_MG_DF_HEAD_SCREEN=1    OPT-IN (default off): the 2-stage SVD screen mg_df_head_screen_top16 (exact (id, value)
//                                 pairs, approximate recall; rank / shortlist via STATOR_MG_DF_SCREEN_RANK /
//                                 STATOR_MG_DF_SCREEN_M) instead of the lm_head top-16 over the full shard (fused head /
//                                 GEMV). A failed screen build falls back to the full shard.
//   STATOR_NO_MG_DF_FUSED_CONV=1  unfused kp projection + side-0 conv and side-1 conv + RMSNorm pairs instead of
//                                 mg_df_kp_dyn_conv_side0_exact / mg_df_dyn_conv_side1_rmsnorm_exact. The side-1 fusion
//                                 is bit-transparent; the kp fusion is bitwise vs the EXACT CUDA-core linear, so with the
//                                 default warp-MMA projection it changes the drafter's kp bits (acceptance only).
//   STATOR_MG_SMART_TREE=1        OPT-IN (default off since Wave E-C): best-first general tree (mg_df_tree_selector_exact,
//                                 <= kMgDfMaxTreeNodes = 32 nodes) in the proposal; STATOR_NO_MG_SMART_TREE=1 kill switch
//   Wave F3 (latched once at load; kernels/mg_dflash_mxf4.hpp). GB10 microbench (test_mg_dflash_mxf4 --bench): W4A16 body
//   + NVFP4 kp 7.78 ms (1.20x vs 9.37 ms with BF16 kp), W4A4 T1/T2 body 10.19 ms, W4A4 lm_head top-16 2.89 vs 2.16 ms
//   W4A16 => the W4A4 body / head are OPT-IN, the NVFP4 kp stays ON by default:
//   STATOR_MG_DF_MXF4_BODY=1      OPT-IN (default OFF): the 5 drafter layers (q|k|v, o_proj, gate/up/SwiGLU, down, NVFP4
//                                 kp) and the <= 16-row ingest chunks (fc, k|v) run the native sm_121a W4A4 mxf4nvf4 m16
//                                 path instead of the W4A16 kernels (T = STATOR_MG_DF_MXF4_TERMS = 1 | 2 activation
//                                 terms, default 1; ingest chunks always T = 2; chunks also follow
//                                 STATOR_NO_MG_DF_MXF4_INGEST=1). Enabled ONLY when STATOR_MG_DF_MXF4_BODY is set (any
//                                 value but "" / "0") AND the kill switch STATOR_NO_MG_DF_MXF4_BODY is NOT set (the kill
//                                 switch wins). Also off on devices < sm_120, under STATOR_NO_MG_DFLASH_MMA=1, or when
//                                 any weight is ineligible.
//   STATOR_MG_DF_MXF4_HEAD=1      OPT-IN (default OFF): the target lm_head top-16 runs the W4A4 head instead of the W4A16
//                                 fused head / GEMV. Enabled ONLY when STATOR_MG_DF_MXF4_HEAD is set AND the kill switch
//                                 STATOR_NO_MG_DF_MXF4_HEAD is NOT set (also off on devices < sm_120, under
//                                 STATOR_NO_MG_DFLASH_MMA=1, or with an ineligible lm_head / draft rows). INDEPENDENT of
//                                 the W4A4 body since Wave G4a (W4A16 body + W4A4 head is a valid split): it quantizes the
//                                 final-normed draft rows itself (T = STATOR_MG_DF_MXF4_HEAD_TERMS: exactly "1" => 1,
//                                 else 2 = default) into the shared MXF4 scratch (sized max(body, head) layout).
//   STATOR_NO_MG_DF_KP_NVFP4=1    rollback (default ON): a_kp / m_kp stay BF16 (221.5 MB / step); default: quantized ONCE
//                                 at load to NVFP4_G16 (62.3 MB; the BF16 never reaches the device) and run as an NVFP4
//                                 linear (W4A4 with the opt-in body, else W4A16 / exact GEMV) + mg_df_dyn_conv_exact side 0
//   STATOR_MG_SUFFIX_MAX_K=N      longest extended suffix continuation (try_suffix_propose_ext / suffix_candidates;
//                                 default 48, clamped to [1, 63]); never changes MgDFlashProposal::k (<= 15)
// The fused / BF16-AR paths are chosen once at create() (eligibility of every weight checked at load), never per call.
// Tuning: STATOR_MG_DFLASH_TAP_OFFSET (default 0, see tap_capture_layer), STATOR_MG_DFLASH_DIR (drafter directory
// fallback), STATOR_MG_DFLASH_K (override of the max draft length, 1..15).

#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace stator::muse_glimmer {

struct MgDFlashConfig {
    uint32_t num_layers        = 5;
    uint32_t hidden_size       = 6656;
    uint32_t intermediate_size = 19968;
    uint32_t num_q_heads       = 32;
    uint32_t num_kv_heads      = 8;
    uint32_t head_dim          = 128;
    uint32_t vocab_size        = 202048;
    uint32_t block_size        = 16;
    uint32_t sliding_window    = 2048;
    uint32_t conv_kernel_size  = 2;
    uint32_t conv_group_size   = 16;
    uint32_t selector_rank     = 256;
    uint32_t selector_top_k    = 16;
    int32_t  mask_token_id     = 201818;
    float    rms_norm_eps      = 1e-5f;
    float    rope_theta        = 500000.0f;
    bool     is_causal         = false;
    std::vector<uint32_t> target_layer_ids = {1, 13, 25, 37, 49};
};

// Smart-tree selector / pack capacity (== kernels::kMgDfTreeMaxNodes; <= kMgTreeMaxNodes = 64 verify rows).
inline constexpr uint32_t kMgDfMaxTreeNodes = 32;

struct MgDFlashProposal {
    uint32_t k = 0;  // 0..15
    int32_t  ids[16]   = {};
    float    probs[16] = {};
    bool     from_suffix = false;
    // Runner-up candidate per chain position i < k (multi-branch tree verify, mg_tree_spec.hpp): the first entry of the
    // drafter's merged top-16 of row i that differs from ids[i] (-1 = none / i >= k / suffix proposal). alt_probs[i] =
    // its probability renormalised over that row's softcapped top-16 (an upper bound of the full-vocab probability;
    // 0 when alt_ids[i] < 0). Diagnostics / tree ranking only — never part of the emitted token stream.
    int32_t  alt_ids[16]   = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    float    alt_probs[16] = {};
    // #3 / #4 candidates per chain position i < k (Wave E-C comb64 hedges, mg_tree_build_comb64): alt2_ids[i] = the next
    // entry of the same merged top-16 row (descending, same validity rules as alt_ids) distinct from ids[i] and
    // alt_ids[i]; alt3_ids[i] additionally distinct from alt2_ids[i]. -1 = none. Read from the already-copied pinned
    // top-16 lists (no extra D2H / GPU work); never part of the emitted token stream.
    int32_t  alt2_ids[16]  = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int32_t  alt3_ids[16]  = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // Best-first general draft tree (Wave D2 smart tree, mg_tree_build_general contract; drafter proposals only):
    // node 0 = the anchor (parent -1), strict topological order (0 <= tree_parents[i] < i), every id in [0, V), pruned
    // to depth <= k (tree_max_depth <= k). has_tree only when tree_n_nodes >= 2; unused slots hold -1.
    bool     has_tree       = false;
    uint32_t tree_n_nodes   = 0;
    uint32_t tree_max_depth = 0;
    int32_t  tree_ids[kMgDfMaxTreeNodes]     = {};
    int32_t  tree_parents[kMgDfMaxTreeNodes] = {};
    // Extended suffix continuation (Wave F3; suffix proposals only, 0 for drafter proposals): ext_ids[0 .. ext_k) are
    // the real history tokens following the matched occurrence (ext_k <= kMgDfSuffixMaxExtK = 63). Invariant: ext_k >= k
    // and ext_ids[i] == ids[i] for i < k, so `k` / `ids` (<= 15, read by mg_graph.cpp) are unchanged. try_suffix_propose
    // mirrors k / ids (ext_k == k); try_suffix_propose_ext extends up to min(k_max_ext, STATOR_MG_SUFFIX_MAX_K) — the
    // engine must clamp ext_k to its own remaining - 1 / verify capacity before using the tail.
    uint32_t ext_k        = 0;
    int32_t  ext_ids[63]  = {};
};

// ---------------------------------------------------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgDfRingCap    = 2112;  // 2048 + 64 ring rows per (slot, layer, k|v)
inline constexpr uint32_t kMgDfRingSlack  = 64;
inline constexpr uint32_t kMgDfMaxBlock   = 16;
inline constexpr uint32_t kMgDfMaxK       = 15;    // block_size 16 => max_draft_k 15
inline constexpr uint32_t kMgDfTopK       = 16;
inline constexpr uint32_t kMgDfMaxTaps    = 16;
inline constexpr uint32_t kMgDfMaxLayers  = 32;
inline constexpr uint32_t kMgDfChunkRows  = 16;    // ingest rows per GEMV chunk (mg_nvfp4_gemv_exact R <= 16)
inline constexpr uint32_t kMgDfStepVerify    = 2;  // GraphKey::step_kind of the engine's deferred-commit spec verify
inline constexpr uint32_t kMgDfStepCommit    = 3;  // ... of the engine's post-acceptance SWA ring commit
inline constexpr uint32_t kMgDfStepBody      = 6;  // ... of the drafter block body
inline constexpr uint32_t kMgDfStepIngest    = 7;  // ... of a <= 16-row drafter ingest
inline constexpr uint32_t kMgDfStepBodyBatch = 10; // ... of Round 2 batched drafter block body (c = 2..4)
inline constexpr uint32_t kMgDfMaxBatchSlots = 4;  // max slots per propose_batch (4 x 16 = 64 rows)
inline constexpr const char* kMgDfNoGraphsEnv = "STATOR_NO_MG_DFLASH_GRAPHS";
inline constexpr const char* kMgDfNoSuffixEnv = "STATOR_NO_MG_DFLASH_SUFFIX";
inline constexpr const char* kMgDfNoMmaEnv    = "STATOR_NO_MG_DFLASH_MMA";
inline constexpr const char* kMgDfNoFusedEnv  = "STATOR_NO_MG_DFLASH_FUSED";
inline constexpr const char* kMgDfNoFusedHeadEnv = "STATOR_NO_MG_DF_FUSED_HEAD";
inline constexpr const char* kMgDfNoBf16ArEnv = "STATOR_NO_MG_BF16_AR";
inline constexpr const char* kMgDfTapOffsetEnv = "STATOR_MG_DFLASH_TAP_OFFSET";
inline constexpr const char* kMgDfDirEnv      = "STATOR_MG_DFLASH_DIR";
inline constexpr const char* kMgDfKEnv        = "STATOR_MG_DFLASH_K";
inline constexpr const char* kMgDfDefaultDirName = "Muse-Glimmer-1.5-30B-NVFP4-assistant";
inline constexpr const char* kMgDfSuffixMaxKEnv  = "STATOR_MG_SUFFIX_MAX_K";
// Wave F3 W4A4 drafter opt-ins (default OFF; the STATOR_NO_MG_DF_MXF4_{BODY,HEAD} kill switches of
// kernels/mg_dflash_mxf4.hpp win). NVFP4 kp stays default ON (rollback STATOR_NO_MG_DF_KP_NVFP4=1).
inline constexpr const char* kMgDfMxf4BodyEnv    = "STATOR_MG_DF_MXF4_BODY";
inline constexpr const char* kMgDfMxf4HeadEnv    = "STATOR_MG_DF_MXF4_HEAD";
inline constexpr uint32_t    kMgDfSuffixMaxExtK  = 63;  // == size of MgDFlashProposal::ext_ids
inline constexpr uint32_t    kMgDfSuffixDefaultMaxK = 48;
static_assert(sizeof(MgDFlashProposal::ext_ids) / sizeof(int32_t) == kMgDfSuffixMaxExtK, "ext_ids holds 63 tokens");

static_assert(kMgDfRingCap == 2048u + kMgDfRingSlack, "ring = window + slack");
static_assert(kMgDfMaxBlock == 16u, "MgDFlashProposal per-position arrays (ids / alt*_ids) hold kMgDfMaxBlock entries");

// ---------------------------------------------------------------------------------------------------------------------
// GPU-free logic (unit / property tested; the drafter and the engine call exactly these functions)
// ---------------------------------------------------------------------------------------------------------------------
namespace mg_df_detail {

// Rollback flag convention: set, non-empty and not exactly "0" => the optimisation is DISABLED.
constexpr bool env_flag_disables(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// ---- tap layer mapping ----------------------------------------------------------------------------------------------
// The target exports the post-layer residual h of layer `l` (MuseGlimmerEngine tap hook after layer l). Qwen4 convention
// (qwen4_graph.cpp: capture the INPUT of layer target_layer_id + 1 == the OUTPUT of layer target_layer_id == HF
// hidden_states[id + 1]) => offset 0 captures after layer `id`. offset -1 captures after layer id - 1 (== HF
// hidden_states[id]). Returns false when id + offset is outside [0, num_layers).
constexpr bool tap_capture_layer(uint32_t target_id, int32_t offset, uint32_t num_layers, uint32_t* out) noexcept {
    const int64_t l = int64_t(target_id) + offset;
    if (l < 0 || l >= int64_t(num_layers)) return false;
    *out = static_cast<uint32_t>(l);
    return true;
}
// STATOR_MG_DFLASH_TAP_OFFSET parser: unset / "" => 0; accepts an optional sign and 1..3 digits in [-8, 8]; anything
// else => `*ok = false` (the engine refuses to start rather than silently tapping the wrong layer).
constexpr int32_t parse_tap_offset(const char* v, bool* ok) noexcept {
    *ok = true;
    if (v == nullptr || v[0] == '\0') return 0;
    int32_t     sign = 1;
    const char* p    = v;
    if (*p == '-' || *p == '+') {
        sign = (*p == '-') ? -1 : 1;
        ++p;
    }
    if (*p == '\0') {
        *ok = false;
        return 0;
    }
    int32_t n = 0, digits = 0;
    for (; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || ++digits > 3) {
            *ok = false;
            return 0;
        }
        n = n * 10 + (*p - '0');
    }
    if (n > 8) {
        *ok = false;
        return 0;
    }
    return sign * n;
}

// ---- draft length ---------------------------------------------------------------------------------------------------
// Configured max draft length: 0 => default 15; otherwise clamped to [1, min(15, block_size - 1)].
constexpr uint32_t clamp_spec_k(uint32_t requested, uint32_t block_size = kMgDfMaxBlock) noexcept {
    const uint32_t hi = std::min<uint32_t>(kMgDfMaxK, block_size > 1u ? block_size - 1u : 0u);
    if (hi == 0u) return 0u;
    if (requested == 0u) return hi;
    return requested > hi ? hi : requested;
}
// Draft rows of the next step: a step emits <= k + 1 tokens, so k <= remaining - 1 (remaining = min(max_tokens - gen,
// max_model_len - seq_len - 1), the engine's `remaining()`); k == 0 => plain one-token decode.
constexpr uint32_t step_k_cap(uint32_t spec_k, uint32_t remaining) noexcept {
    if (remaining <= 1u) return 0u;
    const uint32_t r = remaining - 1u;
    const uint32_t k = spec_k < kMgDfMaxK ? spec_k : kMgDfMaxK;
    return k < r ? k : r;
}

// ---- acceptance / emission -----------------------------------------------------------------------------------------
// target[i] (i = 0..k) = the target's token at verify row i (row 0 = the anchor, row i = draft i - 1). Number of
// accepted drafts = longest prefix with draft[i] == target[i].
constexpr uint32_t accept_len(const int32_t* draft, uint32_t k, const int32_t* target) noexcept {
    uint32_t n = 0;
    while (n < k && draft[n] == target[n]) ++n;
    return n;
}
// Emits the accepted drafts then the bonus token target[n_acc] in order (n_acc + 1 tokens: since draft[i] == target[i]
// for i < n_acc this is target[0..n_acc]), stopping at the first `emit(tok)` returning true (request finished: stop
// token / cancel / length). Returns the number of tokens emitted. `emit` must apply exactly the per-token rules of a
// non-speculative decode (it is the engine's emit() with the cursor advanced by one per token), which makes the token
// stream, stop-in-block and max_tokens handling identical to --spec off.
template <class EmitFn>
uint32_t emit_block(const int32_t* target, uint32_t n_acc, EmitFn&& emit) {
    for (uint32_t i = 0; i <= n_acc; ++i) {
        if (emit(target[i])) return i + 1u;
    }
    return n_acc + 1u;
}

// ---- ring / window math -----------------------------------------------------------------------------------------------
constexpr uint32_t ring_slot(uint64_t pos, uint32_t ring_cap = kMgDfRingCap) noexcept {
    return static_cast<uint32_t>(pos % ring_cap);
}
constexpr uint32_t window_lo(uint32_t anchor_pos, uint32_t window) noexcept {
    return anchor_pos > window - 1u ? anchor_pos - (window - 1u) : 0u;
}
constexpr uint32_t ring_lo(uint32_t end, uint32_t ring_cap = kMgDfRingCap) noexcept {
    return end > ring_cap ? end - ring_cap : 0u;
}
constexpr bool window_resident(uint32_t lo, uint32_t anchor_pos, uint32_t window) noexcept {
    return window_lo(anchor_pos, window) >= lo;
}
// First row of an ingest of n rows at pos0 that survives the same ingest (earlier rows are overwritten in the ring).
constexpr uint32_t ingest_first_row(uint32_t pos0, uint32_t n, uint32_t ring_cap = kMgDfRingCap) noexcept {
    const uint64_t end = uint64_t(pos0) + n;
    const uint64_t lo  = end > ring_cap ? end - ring_cap : 0u;
    return lo > pos0 ? static_cast<uint32_t>(lo - pos0) : 0u;
}

// ---- per-slot KV state machine ----------------------------------------------------------------------------------------
// [lo, kv_len) is the intact region (every position still holds its own latest K / V in the ring).
struct SlotKv {
    uint32_t kv_len = 0;
    uint32_t lo     = 0;
    friend constexpr bool operator==(const SlotKv&, const SlotKv&) = default;
};
constexpr uint32_t ingest_lo(const SlotKv& s, uint32_t pos0, uint32_t n, uint32_t ring_cap = kMgDfRingCap) noexcept {
    const uint32_t keep = s.lo < pos0 ? s.lo : pos0;
    const uint32_t ev   = ring_lo(pos0 + n, ring_cap);
    return keep > ev ? keep : ev;
}
constexpr bool ingest_ok(const SlotKv& s, uint32_t pos0, uint32_t n, uint32_t window,
                         uint32_t ring_cap = kMgDfRingCap) noexcept {
    if (pos0 > s.kv_len || uint64_t(pos0) + n > 0x7fffffffULL) return false;
    return window_resident(ingest_lo(s, pos0, n, ring_cap), pos0 + n, window);
}
constexpr void ingest_commit(SlotKv* s, uint32_t pos0, uint32_t n, uint32_t ring_cap = kMgDfRingCap) noexcept {
    s->lo     = ingest_lo(*s, pos0, n, ring_cap);
    s->kv_len = pos0 + n;
}
// Prefill append (after skip_to): rows [kv_len, kv_len + n) appended contiguously WITHOUT the window policy of ingest_ok
// (the positions before a skip point are never read; the window check happens at propose_ok). Bookkeeping is the same
// ingest_commit, so [lo, kv_len) stays physically intact (prop_mg_dflash P2 op kind 4).
constexpr bool ingest_append_ok(const SlotKv& s, uint32_t pos0, uint32_t n) noexcept {
    return pos0 == s.kv_len && uint64_t(pos0) + n <= 0x7fffffffULL;
}
// Skip-ahead (long prompts): declare [kv_len, pos) never-needed; nothing below pos is intact afterwards. Only forward.
constexpr bool skip_to(SlotKv* s, uint32_t pos) noexcept {
    if (pos < s->kv_len) return false;
    s->kv_len = pos;
    s->lo     = pos;
    return true;
}
// First position worth ingesting for a context that will be read by an anchor at `final_anchor` (window rows before it).
constexpr uint32_t skip_target(uint32_t final_anchor, uint32_t window) noexcept { return window_lo(final_anchor, window); }
constexpr bool propose_ok(const SlotKv& s, uint32_t anchor_pos, uint32_t window) noexcept {
    return s.kv_len >= anchor_pos && window_resident(s.lo, anchor_pos, window);
}
constexpr void propose_commit(SlotKv* s, uint32_t anchor_pos, uint32_t block, uint32_t ring_cap = kMgDfRingCap) noexcept {
    const uint32_t ev = ring_lo(anchor_pos + block, ring_cap);
    if (ev > s->lo) s->lo = ev;
    if (s->kv_len > anchor_pos) s->kv_len = anchor_pos;
}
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

// Cumulative confidence truncation (conf_cut <= 0 keeps all; keeps >= 1 when n >= 1).
constexpr uint32_t conf_truncate(const float* conf, uint32_t n, float conf_cut) noexcept {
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
    return (n >= 1u && m == 0u) ? 1u : m;
}

// ---- suffix / prompt-lookup bypass --------------------------------------------------------------------------------
inline constexpr uint32_t kSuffixMinMatch       = 6u;
inline constexpr uint32_t kSuffixMaxMatch       = 64u;
inline constexpr uint32_t kSuffixScanWindow     = 4096u;
// Gate == stator v0.25.0 (match_len >= 3, >= min(cap, 3) continuation tokens). Audited for k = 15: the lookup itself
// already requires a kSuffixMinMatch (6)-gram, so the match_len gate is a defensive floor (never binding); the
// continuation floor of 3 is what declines weak 1-2 token bypasses in favour of the 15-token drafter block.
inline constexpr uint32_t kSuffixStrongMinMatch = 3u;  // gate: match_len >= 3
inline constexpr uint32_t kSuffixStrongMinCont  = 3u;  // gate: >= min(cap, 3) continuation tokens

struct SuffixMatch {
    uint32_t n         = 0;
    uint32_t match_end = 0;
    uint32_t match_len = 0;
};
constexpr uint32_t suffix_cap(uint32_t k_max, uint32_t block_size) noexcept {
    if (k_max == 0u || block_size < 2u) return 0u;
    return std::min({k_max, block_size - 1u, kMgDfMaxK});
}
constexpr bool suffix_gate_accepts(const SuffixMatch& m, uint32_t k_max, uint32_t block_size) noexcept {
    const uint32_t cap = suffix_cap(k_max, block_size);
    if (m.n == 0u || cap == 0u || m.n > cap) return false;
    const uint32_t min_cont = cap < kSuffixStrongMinCont ? cap : kSuffixStrongMinCont;
    return m.match_len >= kSuffixStrongMinMatch && m.n >= min_cont;
}
// `hist` ends with the current anchor; the MOST RECENT earlier occurrence of the last kSuffixMinMatch tokens decides
// (an older one is never substituted); only real history tokens are proposed. Gated (match_len >= 3 && cont >= 3).
SuffixMatch suffix_lookup(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled, int32_t* out,
                          size_t window = kSuffixScanWindow) noexcept;
inline bool suffix_propose(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled,
                           MgDFlashProposal* out, size_t window = kSuffixScanWindow) noexcept {
    if (out == nullptr) return false;
    *out = MgDFlashProposal{};
    int32_t           ids[kMgDfMaxBlock] = {};
    const SuffixMatch r = suffix_lookup(hist, k_max, block_size, enabled, ids, window);
    if (!suffix_gate_accepts(r, k_max, block_size)) return false;
    out->k = r.n;
    for (uint32_t i = 0; i < r.n; ++i) {
        out->ids[i]   = ids[i];
        out->probs[i] = 1.0f;
    }
    out->from_suffix = true;
    out->ext_k       = r.n;
    for (uint32_t i = 0; i < r.n; ++i) out->ext_ids[i] = ids[i];
    return true;
}

// ---- extended / multi-match suffix bypass (Wave F3) ----------------------------------------------------------------
// STATOR_MG_SUFFIX_MAX_K parser: unset / "" / not a plain decimal => kMgDfSuffixDefaultMaxK (48); else clamped to
// [1, kMgDfSuffixMaxExtK] (0 => 1, > 63 => 63; at most 9 digits are read).
constexpr uint32_t parse_suffix_max_k(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return kMgDfSuffixDefaultMaxK;
    uint64_t n = 0;
    uint32_t d = 0;
    for (const char* p = v; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9' || ++d > 9u) return kMgDfSuffixDefaultMaxK;
        n = n * 10u + uint64_t(*p - '0');
    }
    return n < 1u ? 1u : (n > kMgDfSuffixMaxExtK ? kMgDfSuffixMaxExtK : uint32_t(n));
}

// One earlier occurrence of the current kSuffixMinMatch-gram and its real continuation.
struct SuffixMultiMatch {
    uint32_t n         = 0;  // continuation tokens in ids (1 .. max_k)
    uint32_t match_end = 0;  // index of the last token of the earlier occurrence
    uint32_t match_len = 0;  // common suffix length (kSuffixMinMatch .. kSuffixMaxMatch)
    int32_t  ids[kMgDfSuffixMaxExtK] = {};
};
// Up to `max_matches` DISTINCT continuations of the earlier occurrences of the last kSuffixMinMatch tokens of `hist`
// (ends with the current anchor), most recent occurrence first, scanned over the same window as suffix_lookup. Each
// continuation has n = min(max_k, real tokens after the occurrence, match_len) tokens (max_k clamped to [1, 63]); an
// occurrence is skipped when n < min(max_k, kSuffixStrongMinCont) (the strong gate's continuation floor) or when its
// continuation agrees with an already collected one over their common length (it would add no new tree node). Hence
// every pair of results diverges at some position < min(n_i, n_j). For mg-f4's hybrid64 grafting into spare tree slots.
// Returns the number written to out[0 ..); 0 when disabled / out == nullptr / max_matches == 0 / no match.
uint32_t suffix_lookup_multi(std::span<const int32_t> hist, uint32_t max_k, uint32_t max_matches, bool enabled,
                             SuffixMultiMatch* out, size_t window = kSuffixScanWindow) noexcept;
// Gated suffix proposal (EXACTLY suffix_propose for k / ids / probs / from_suffix: same occurrence, same gate) whose
// continuation is additionally extended into ext_ids up to ext_k = max(k, min(k_max_ext, max_k_ext, real tokens after
// the occurrence, match_len)) tokens (k_max_ext / max_k_ext clamped to <= 63). False (zeroed *out) when the gate declines.
bool suffix_propose_ext(std::span<const int32_t> hist, uint32_t k_max_ext, uint32_t max_k_ext, uint32_t block_size,
                        bool enabled, MgDFlashProposal* out, size_t window = kSuffixScanWindow) noexcept;

// ---- config.json ---------------------------------------------------------------------------------------------------
// Required top-level: hidden_size, num_hidden_layers, num_attention_heads, num_key_value_heads, intermediate_size.
// Optional: head_dim (128), vocab_size, rms_norm_eps, rope_theta (or rope_parameters.rope_theta), sliding_window,
// is_causal / causal (top level or dflash_config), model_type (must be "qwen3" when present). `dflash_config` (top-level
// fallback) carries block_size, mask_token_id, target_layer_ids (required), conv_kernel_size, conv_group_size,
// selector_rank, selector_top_k. Unsupported when simdjson is not built in.
Status parse_config_json(std::string_view json, MgDFlashConfig* out);

// ---- safetensors ---------------------------------------------------------------------------------------------------
enum class StDtype : uint8_t { BF16 = 0, U8 = 1, F8E4M3 = 2, F32 = 3 };
enum class StRole : uint8_t {
    LinW, LinScale, LinScale2,                                            // NVFP4 linear parts
    HiddenNorm, FinalNorm, SelProj, PredCb, SuccCb,                       // BF16 top level
    Ln1, Ln2, QNorm, KNorm, ABase, AKp, MBase, MKp,                       // BF16 per layer
};
enum class StLin : uint8_t { Fc = 0, Q, K, V, O, Gate, Up, Down, None = 255 };
struct StSpec {
    std::string name;      // canonical (prefix-free) name
    StDtype     dtype = StDtype::BF16;
    StRole      role  = StRole::LinW;
    StLin       lin   = StLin::None;
    uint32_t    layer = 0;
    uint32_t    rank  = 1;          // 0 = scalar (F32 weight_scale_2 accepts [] or [1])
    uint64_t    dims[3] = {0, 0, 0};
    bool        min_rows = false;   // codebooks: dims[0] is a lower bound
};
struct StLoc {
    uint32_t file  = 0;   // index into the caller's file list
    uint64_t begin = 0;   // absolute file offset of the payload
    uint64_t bytes = 0;   // payload bytes
    uint64_t dim0  = 0;   // actual leading dimension (codebooks)
};
// Every tensor the drafter needs, in load order (153 for the Muse-Glimmer-1.5 assistant). `target_vocab` is the
// minimum codebook row count.
std::vector<StSpec> expected_tensors(const MgDFlashConfig& cfg, uint32_t target_vocab);
constexpr uint64_t st_dtype_bytes(StDtype d) noexcept {
    return d == StDtype::BF16 ? 2u : (d == StDtype::F32 ? 4u : 1u);
}
const char* st_dtype_name(StDtype d) noexcept;
// 8-byte LE header length of a safetensors file (rejects 0, > 64 MiB, beyond the file).
Status parse_st_prefix(const uint8_t* prefix8, uint64_t file_size, uint64_t* header_len);
// Looks every expected tensor up (canonical name, then "model." + name) in the JSON headers of `headers` (one per file,
// data section starting at data_off[i], data_bytes[i] long): exactly one file must hold it, dtype exact, shape exact
// (rank included; scalars [] or [1]; codebooks >= rows), data_offsets [b, e] inside the data section with e - b ==
// numel * dtype bytes, and no two required tensors of one file overlap. `*out` gets one StLoc per spec (same order).
Status validate_st_headers(const std::vector<std::string>& headers, const std::vector<uint64_t>& data_off,
                           const std::vector<uint64_t>& data_bytes, const std::vector<StSpec>& specs,
                           std::vector<StLoc>* out);

} // namespace mg_df_detail

// ---------------------------------------------------------------------------------------------------------------------
// The drafter
// ---------------------------------------------------------------------------------------------------------------------
// Views into the target engine (device pointers; must outlive the drafter).
struct MgDFlashTarget {
    const uint8_t* embed_w        = nullptr;  // target embed_tokens NVFP4 [V, D] (replicated, RAW: no embed_norm)
    const uint8_t* embed_s        = nullptr;
    float          embed_scale2   = 1.0f;
    const uint8_t* lm_w           = nullptr;  // target lm_head NVFP4 [V_local, D] (this rank's vocab shard)
    const uint8_t* lm_s           = nullptr;
    float          lm_scale2      = 1.0f;
    uint32_t       vocab_size     = 0;        // global V
    uint32_t       vocab_local    = 0;        // rows of the lm_head shard
    uint32_t       vocab_lo       = 0;        // first global id of the shard
    uint32_t       hidden_size    = 0;        // target D (must equal the drafter H)
    float          output_multiplier   = 1.0f;
    float          final_logit_softcap = 0.0f;
    const uint16_t* taps          = nullptr;  // engine tap buffer [taps_rows, T * D] BF16 (mg_df_capture_tap_exact)
    uint32_t        taps_rows     = 0;
};

struct MgDFlashOptions {
    uint32_t           num_slots          = 1;
    bool               enable_cuda_graphs = true;
    uint32_t           tp_size            = 1;
    uint32_t           tp_rank            = 0;
    CollectiveBackend* comm               = nullptr;  // required when tp_size > 1
    bool               smart_tree         = true;     // run the best-first tree selector (engine: tree verify on)
};

// Round 2 batched propose / ingest descriptors (c = 2..4).
struct MgDfProposeReq {
    uint32_t slot       = 0;
    int32_t  anchor_tok = 0;
    uint32_t anchor_pos = 0;
    uint32_t k_req      = 0;
};

struct MgDfIngestItem {
    uint32_t slot     = 0;
    uint32_t pos0     = 0;
    uint32_t n        = 0;
    uint32_t tap_row0 = 0;
};

class MgDFlashDrafter final {
public:
    // `path`: drafter directory (config.json + one or more *.safetensors) or a *.safetensors file with config.json beside.
    static Status create(CudaDevice& dev, CudaStream& stream, const std::string& path, const MgDFlashOptions& opts,
                         const MgDFlashTarget& target, std::unique_ptr<MgDFlashDrafter>* out);
    ~MgDFlashDrafter();
    MgDFlashDrafter(const MgDFlashDrafter&)            = delete;
    MgDFlashDrafter& operator=(const MgDFlashDrafter&) = delete;

    const MgDFlashConfig& config() const noexcept;
    uint32_t num_taps() const noexcept;
    uint64_t device_bytes() const noexcept;
    bool     graphs_enabled() const noexcept;
    bool     suffix_enabled() const noexcept;
    bool     fused_enabled() const noexcept;       // fused Q|K|V + gate/up/SwiGLU in use (create()-time decision)
    bool     fused_head_enabled() const noexcept;  // fused lm_head -> top-16 in use
    bool     bf16_allreduce_enabled() const noexcept;  // TP = 2 BF16 AllReduce in use (always false at TP = 1)
    bool     head_screen_enabled() const noexcept;  // SVD lm_head screen built and in use (Wave D3a)
    bool     fused_conv_enabled() const noexcept;   // fused conv / norm launches in use (Wave D3b)
    bool     smart_tree_enabled() const noexcept;   // best-first general tree in every proposal (Wave D2)
    bool     mxf4_body_enabled() const noexcept;    // native W4A4 drafter body / ingest chunks (Wave F3; OPT-IN)
    bool     mxf4_head_enabled() const noexcept;    // native W4A4 lm_head top-16 (Wave F3; OPT-IN, body-independent G4a)
    bool     kp_nvfp4_enabled() const noexcept;     // a_kp / m_kp quantized to NVFP4 at load (Wave F3; default ON)
    uint32_t mxf4_terms() const noexcept;           // body activation terms (1 | 2; 0 while the W4A4 body is off)
    uint32_t suffix_max_k() const noexcept;         // STATOR_MG_SUFFIX_MAX_K (latched at create(), 1..63)
    bool     batch_draft_enabled() const noexcept;  // Round 2 batched propose / ingest (rollback STATOR_NO_MG_R2_BATCH_DRAFT=1)
    bool     batch_sweep_enabled() const noexcept;  // true when batched single-sweep body_batch path is active
    uint64_t batch_propose_calls() const noexcept;  // multi-slot propose_batch calls executed (count >= 2)
    uint64_t batch_propose_sweeps() const noexcept; // single-sweep body_batch executions (subset of batch_propose_calls)
    uint64_t batch_ingest_calls() const noexcept;   // multi-slot ingest_batch single-sweep executions (count >= 2)
    uint64_t graph_captures() const noexcept;
    uint64_t graph_launches() const noexcept;

    void     reset_slot(uint32_t slot) noexcept;
    uint32_t slot_kv_len(uint32_t slot) const noexcept;
    Status   truncate_slot(uint32_t slot, uint32_t new_kv_len);
    // Declare positions [kv_len, pos) never needed (long-prompt prefill: only the last window rows are ingested).
    Status   skip_to(uint32_t slot, uint32_t pos);
    // Prefix-cache snapshot export/import of a slot's drafter KV ring window [prompt_len - w, prompt_len),
    // w = min(prompt_len, sliding_window), linearized oldest -> newest.
    uint64_t slot_snapshot_bytes(uint32_t prompt_len) const noexcept;
    Status   export_slot_kv_async(CudaStream& stream, uint32_t slot, uint32_t prompt_len, void* dst,
                                  uint64_t dst_bytes) const;
    Status   export_slot_kv(CudaStream& stream, uint32_t slot, uint32_t prompt_len, void* dst, uint64_t dst_bytes) const;
    Status   import_slot_kv(CudaStream& stream, uint32_t slot, uint32_t prompt_len, const void* src, uint64_t src_bytes);
    // Ingest target tap rows [tap_row0, tap_row0 + n) of MgDFlashTarget::taps as positions [pos0, pos0 + n).
    // Requires pos0 <= slot_kv_len(slot); afterwards kv_len = pos0 + n.
    Status   ingest(CudaStream& stream, uint32_t slot, uint32_t pos0, uint32_t n, uint32_t tap_row0 = 0);
    // Round 2: batch-ingest contiguous tap slices of `count` distinct slots in ONE fc + 5 x k|v weight sweep.
    // items[i].tap_row0 must equal items[0].tap_row0 + sum_{j < i} items[j].n.
    Status   ingest_batch(CudaStream& stream, const MgDfIngestItem* items, uint32_t count);
    // Prefill append: like ingest but only requires pos0 == slot_kv_len(slot) (mg_df_detail::ingest_append_ok), so the
    // rows after a skip_to can be ingested chunk by chunk. The window is checked by the next propose.
    Status   ingest_append(CudaStream& stream, uint32_t slot, uint32_t pos0, uint32_t n, uint32_t tap_row0 = 0);
    // Draft k_req (1..block_size - 1) tokens after `anchor_tok` at `anchor_pos` (requires slot_kv_len >= anchor_pos and
    // the window intact). Synchronises `stream` once. Afterwards kv_len is clamped to anchor_pos.
    // need_host_pack == false (Wave G8a, TP = 2 rank 1, which adopts rank 0's proposal from the wire): the same device
    // work (params upload, body / graph incl. its collectives) and the same kv_len clamp, but NO D2H of the selector
    // pack / top-16 lists / tree pack, NO stream synchronize and NO host decode: out->k = k_req, out->from_suffix =
    // false, every other field default (ids / probs / alt* / tree NOT populated). Device errors surface at the
    // stream's next synchronize.
    Status   propose(CudaStream& stream, uint32_t slot, int32_t anchor_tok, uint32_t anchor_pos, uint32_t k_req,
                     MgDFlashProposal* out, bool need_host_pack = true);
    // Round 2 (c = 2..4, TP = 1): propose draft blocks for `count` in [1, kMgDfMaxBatchSlots] distinct slots in ONE
    // batched 5-layer + lm_head weight sweep (or pipelined bodies on fallback) and ONE host synchronize.
    Status   propose_batch(CudaStream& stream, const MgDfProposeReq* reqs, uint32_t count, MgDFlashProposal* outs);
    // Gated suffix bypass over the accepted history (last token = anchor); false when disabled / no strong match.
    bool     try_suffix_propose(const std::vector<int32_t>& history, uint32_t k_max, MgDFlashProposal* out) const;
    // Same gate / k / ids as try_suffix_propose(history, min(k_max_ext, 15)), plus ext_k / ext_ids extended up to
    // min(k_max_ext, suffix_max_k()) tokens (mg_df_detail::suffix_propose_ext). The caller clamps k_max_ext to its
    // remaining - 1 and verify capacity.
    bool     try_suffix_propose_ext(const std::vector<int32_t>& history, uint32_t k_max_ext, MgDFlashProposal* out) const;
    // Up to max_matches distinct suffix continuations (mg_df_detail::suffix_lookup_multi) of at most
    // min(max_k, suffix_max_k()) tokens; 0 when the bypass is disabled.
    uint32_t suffix_candidates(const std::vector<int32_t>& history, uint32_t max_k, uint32_t max_matches,
                               mg_df_detail::SuffixMultiMatch* out) const;

    struct Impl;

private:
    MgDFlashDrafter();
    std::unique_ptr<Impl> impl_;
};

static_assert(std::is_final_v<MgDFlashDrafter>);
static_assert(!std::is_copy_constructible_v<MgDFlashDrafter>);

} // namespace stator::muse_glimmer
