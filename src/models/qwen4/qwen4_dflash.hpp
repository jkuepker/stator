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
//   STATOR_NO_V25_DFLASH_SUFFIX_GATE=1  restore the ungated suffix bypass (any >= 1 token continuation preempts the DFlash2
//                                  block). Default (gate ON): the suffix draft needs match_len >= 3 AND at least
//                                  min(cap, 3) continuation tokens, else `try_suffix_propose` declines and the neural
//                                  block drafts the full k. Read LIVE on every `try_suffix_propose` call.

#include "armature/spec_sampling.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstddef>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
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
inline constexpr const char* kDFlashNoSuffixGateEnv = "STATOR_NO_V25_DFLASH_SUFFIX_GATE";
inline constexpr const char* kQwen4DualDrafterEnv   = "STATOR_Q4_DUAL_DRAFTER";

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

// ---- adaptive-k gate (EMA of the per-step acceptance rate) ----------------------------------------------------------
// Pure, constexpr, zero-heap. `df_gate_choose_k` returns 0 iff k_max == 0, otherwise a value in [1, k_max], monotone
// non-decreasing in ema_accept_rate, in full_streak and in k_max. `df_gate_update` is monotone in `accepted`.
inline constexpr float kDfGateDefaultAlpha = 0.25f;
inline constexpr float kDfGateInitRate     = 0.75f;
inline constexpr float kDfGateLowRate      = 0.18f; // below: k = 1
inline constexpr float kDfGateMidRate      = 0.40f; // [low, mid): k = 3, [mid, high): k = 5
inline constexpr float kDfGateHighRate     = 0.62f; // at or above: k = k_max

struct DfGateState {
    float    ema_accept_rate = kDfGateInitRate; // in [0, 1]
    uint32_t steps           = 0;               // observed speculative steps (proposed > 0), saturating
    uint32_t full_streak     = 0;               // consecutive full-accept steps (accepted == proposed), saturating
    friend constexpr bool operator==(const DfGateState&, const DfGateState&) = default;
};
static_assert(std::is_trivially_copyable_v<DfGateState>);

// Folds one completed speculative step into `*st` (and returns the new state). `proposed == 0` is an exact no-op;
// accepted is clamped to proposed, alpha to [0, 1] (NaN -> default), the EMA to [0, 1] and to the interval between the old
// EMA and the observed rate (a constant rate is approached monotonically, never overshot).
// EMA = (1 - alpha) * ema + alpha * rate: a sum of two non-negative monotone terms, hence bit-monotone in ema and rate.
constexpr DfGateState df_gate_update(DfGateState* st, uint32_t accepted, uint32_t proposed,
                                     float alpha = kDfGateDefaultAlpha) noexcept {
    if (proposed == 0u) return *st;
    const uint32_t acc = accepted < proposed ? accepted : proposed;
    float          a   = (alpha == alpha) ? alpha : kDfGateDefaultAlpha;
    a                  = a < 0.0f ? 0.0f : (a > 1.0f ? 1.0f : a);
    float e            = st->ema_accept_rate;
    e                  = (e >= 0.0f) ? (e > 1.0f ? 1.0f : e) : 0.0f; // NaN -> 0
    const float rate   = float(acc) / float(proposed);
    float       n      = (1.0f - a) * e + a * rate;
    const float lo     = e < rate ? e : rate;
    const float hi     = e < rate ? rate : e;
    n                  = n < lo ? lo : (n > hi ? hi : n);
    st->ema_accept_rate = n;
    if (st->steps != 0xffffffffu) ++st->steps;
    if (acc == proposed) {
        if (st->full_streak != 0xffffffffu) ++st->full_streak;
    } else {
        st->full_streak = 0u;
    }
    return *st;
}
constexpr DfGateState df_gate_update(DfGateState st, uint32_t accepted, uint32_t proposed,
                                     float alpha = kDfGateDefaultAlpha) noexcept {
    return df_gate_update(&st, accepted, proposed, alpha);
}

// Draft depth for the next step: k_max after a full-accept step, when ema >= kDfGateHighRate, or on a periodic probe
// (`probe_interval != 0 && steps != 0 && steps % probe_interval == 0`); otherwise {1, 3, 5} by EMA tier, clamped to k_max.
constexpr uint32_t df_gate_choose_k(const DfGateState& st, uint32_t k_max, uint32_t probe_interval = 0u) noexcept {
    if (k_max == 0u) return 0u;
    const float e = (st.ema_accept_rate >= 0.0f) ? st.ema_accept_rate : 0.0f;
    if (st.full_streak >= 1u || e >= kDfGateHighRate ||
        (probe_interval != 0u && st.steps != 0u && (st.steps % probe_interval) == 0u)) {
        return k_max;
    }
    uint32_t raw = 1u;
    if (e >= kDfGateMidRate) raw = 5u;
    else if (e >= kDfGateLowRate) raw = 3u;
    return raw < k_max ? raw : k_max;
}

// Confidence cut for `conf_truncate`: max_cut at ema 0 down to min_cut at ema 1 (non-increasing in ema).
constexpr float df_gate_conf_cut(const DfGateState& st, float min_cut = 0.0f, float max_cut = 0.35f) noexcept {
    const float e = (st.ema_accept_rate >= 0.0f) ? (st.ema_accept_rate > 1.0f ? 1.0f : st.ema_accept_rate) : 0.0f;
    return max_cut - (max_cut - min_cut) * e;
}

// ---- v25 reward-optimal verify depth (throughput-maximising k, replaces the {3, 7} probe controller) ---------------------
// The drafter always runs at the full k_req (no pre-draft demotion, no probe stutter); AFTER the selector chain exists the
// verify depth b* in {1, 2, 3, 5, 7} (verify rows R = 1 + b in {2, 3, 4, 6, 8}, all <= kRowsPerStepMax, so exactly five
// verify CUDA graphs) maximises the expected tokens emitted per millisecond:
//   cum_j = prod_{i<=j} clamp(gamma * p_i, 0, 1)   E(b) = 1 + sum_{j<b} cum_j   S(b) = E(b) / (t_base + t_row * b)
// `gamma` is the per-request confidence calibration (real / predicted acceptance, see DFlashRewardCalib).
inline constexpr float    kDFlashRewardBaseMs     = 11.2f;
inline constexpr float    kDFlashRewardRowMs      = 2.15f;
inline constexpr uint32_t kDFlashRewardBuckets[5] = {1u, 2u, 3u, 5u, 7u};

// Per-request calibration of the selector confidences: EMAs of the predicted (uncalibrated) and the real accepted draft
// length; gamma = sqrt((real + 0.25) / (pred + 0.25)) clamped to [0.55, 1.15] scales every confidence.
struct DFlashRewardCalib {
    float    pred_ema = 2.0f;
    float    real_ema = 1.9f;
    float    gamma    = 0.95f;
    uint32_t steps    = 0;
    friend constexpr bool operator==(const DFlashRewardCalib&, const DFlashRewardCalib&) = default;
};
static_assert(std::is_trivially_copyable_v<DFlashRewardCalib>);

// NaN / negative -> 0, huge / +inf -> 1e6 (so gamma * p can never overflow to inf and inf * 0 never yields NaN).
constexpr float finite_prob(float x) noexcept {
    if (!(x > 0.0f)) return 0.0f; // also catches NaN
    return x > 1.0e6f ? 1.0e6f : x;
}

// Reward-optimal verify depth for the first `nk` selector confidences, capped at `avail`. 0 iff min(nk, avail) == 0;
// otherwise a bucket in {1, 2, 3, 5, 7} that is <= min(nk, avail) and strictly maximises S(b) (ties keep the smaller b).
// A null `probs` reads as all-zero confidence; NaN / negative inputs read as 0. Never returns b > min(nk, avail).
constexpr uint32_t dflash_reward_verify_k(const float* probs, uint32_t nk, uint32_t avail, float gamma,
                                          float t_base_ms = kDFlashRewardBaseMs,
                                          float t_row_ms = kDFlashRewardRowMs) noexcept {
    const uint32_t m = nk < avail ? nk : avail;
    if (m == 0u) return 0u;
    const float    g      = finite_prob(gamma);
    const uint32_t top    = m < 7u ? m : 7u;
    float          cum    = 1.0f;
    float          e      = 1.0f;
    float          best_s = -1.0e30f;
    uint32_t       best   = 1u; // bucket 1 always exists when m >= 1 (also the fallback for NaN timing constants)
    uint32_t       bi     = 0u;
    for (uint32_t b = 1u; b <= top; ++b) {
        float f = g * (probs != nullptr ? finite_prob(probs[b - 1u]) : 0.0f);
        f       = f > 1.0f ? 1.0f : f;
        cum *= f;
        e += cum;
        if (b == kDFlashRewardBuckets[bi]) {
            ++bi;
            const float s = e / (t_base_ms + t_row_ms * float(b));
            if (s > best_s) {
                best_s = s;
                best   = b;
            }
        }
    }
    return best;
}

// Folds one completed GPU-drafted verify (K_draft drafted rows with confidences probs[0..K_draft), `accepted` of them
// accepted) into the calibration. Null `c` / K_draft == 0 is a no-op; accepted is clamped to K_draft.
inline void dflash_reward_calib_update(DFlashRewardCalib* c, const float* probs, uint32_t K_draft,
                                       uint32_t accepted) noexcept {
    if (c == nullptr || K_draft == 0u) return;
    accepted    = std::min(accepted, K_draft);
    float cum   = 1.0f;
    float e_raw = 0.0f;
    for (uint32_t j = 0; j < K_draft; ++j) {
        const float p = probs != nullptr ? finite_prob(probs[j]) : 0.0f;
        cum *= std::min(p, 1.0f);
        e_raw += cum;
    }
    c->pred_ema = 0.8f * c->pred_ema + 0.2f * e_raw;
    c->real_ema = 0.8f * c->real_ema + 0.2f * float(accepted);
    c->gamma    = std::clamp(std::sqrt((c->real_ema + 0.25f) / (c->pred_ema + 0.25f)), 0.55f, 1.15f);
    ++c->steps;
}

// Rounds `k` DOWN into the 5-tier verify buckets {1, 2, 3, 5, 7} (0 -> 0; 3..4 -> 3; 5..6 -> 5; >= 7 -> 7).
constexpr uint32_t dflash_bucket_5tier_down(uint32_t k) noexcept {
    if (k >= 7u) return 7u;
    if (k >= 5u) return 5u;
    if (k >= 3u) return 3u;
    return k; // 0, 1, 2
}

} // namespace dflash_detail

// ---------------------------------------------------------------------------------------------------------------------
// Wave 7: Qwen4 Online Dual-Drafter Bandit Router (`MTP <-> DFlash-2`) & Calibrated Cost-Aware Tree Planner
// ---------------------------------------------------------------------------------------------------------------------
// Opt-in via `STATOR_Q4_DUAL_DRAFTER=1` (unset / "" / "0" leaves DFlash-2 and MTP 100% unchanged).
inline bool qwen4_dual_drafter_enabled() noexcept {
    return dflash_detail::env_flag_disables(std::getenv(kQwen4DualDrafterEnv));
}

enum class Qwen4DrafterArm : uint32_t {
    DFlash = 0u, // Arm 0: DFlash-2 block-diffusion drafter (wins math, code, file_edit)
    Mtp    = 1u, // Arm 1: built-in 1-layer MTP drafter (wins summarization, reasoning, chat, prose)
};

// Per-sequence online bandit controller routing between DFlash-2 and MTP using `armature::cache::DualDrafterSelector`.
class Qwen4DualDrafterController {
public:
    static armature::cache::DualDrafterConfig default_config() noexcept {
        armature::cache::DualDrafterConfig cfg{};
        cfg.drafters       = 2u;
        cfg.ema_alpha      = 0.20;
        cfg.hysteresis     = 0.08;
        cfg.min_dwell      = 16u;
        cfg.probe_interval = 48u;
        cfg.probe_window   = 4u;
        return cfg;
    }

    explicit Qwen4DualDrafterController(const armature::cache::DualDrafterConfig& cfg = default_config())
        : selector_(cfg) {}

    void reset() noexcept {
        selector_.reset();
        steps_[0] = 0u;
        steps_[1] = 0u;
    }

    Qwen4DrafterArm select() const noexcept {
        return selector_.select() == 1u ? Qwen4DrafterArm::Mtp : Qwen4DrafterArm::DFlash;
    }

    Qwen4DrafterArm active() const noexcept {
        return selector_.active() == 1u ? Qwen4DrafterArm::Mtp : Qwen4DrafterArm::DFlash;
    }

    bool probing() const noexcept { return selector_.probing(); }

    void observe(Qwen4DrafterArm arm, uint32_t emitted_tokens, double elapsed_ms) noexcept {
        const uint32_t idx = static_cast<uint32_t>(arm);
        if (idx < 2u && elapsed_ms > 0.0 && std::isfinite(elapsed_ms)) {
            ++steps_[idx];
        }
        selector_.observe(idx, emitted_tokens, elapsed_ms);
    }

    double rate_tok_per_ms(Qwen4DrafterArm arm) const noexcept {
        return selector_.rate(static_cast<uint32_t>(arm));
    }

    uint64_t switches() const noexcept { return selector_.switches(); }
    uint64_t arm_steps(Qwen4DrafterArm arm) const noexcept {
        const uint32_t idx = static_cast<uint32_t>(arm);
        return idx < 2u ? steps_[idx] : 0u;
    }

    const armature::cache::DualDrafterSelector& selector() const noexcept { return selector_; }

private:
    armature::cache::DualDrafterSelector selector_;
    uint64_t                             steps_[2] = {0u, 0u};
};

// Calibrated GB10 Qwen4 MoE verify latency curve (`11.2 + 2.15 * R` ms for R in [1, max_rows]).
inline armature::cache::TreePlannerConfig qwen4_gb10_tree_planner_config(
    uint32_t max_rows   = 8u,
    uint32_t max_depth  = 7u,
    double   t_draft_ms = 2.2,
    uint32_t batch_size = 1u,
    double   t_base_ms  = static_cast<double>(dflash_detail::kDFlashRewardBaseMs),
    double   t_row_ms   = static_cast<double>(dflash_detail::kDFlashRewardRowMs)) {
    armature::cache::TreePlannerConfig cfg{};
    const uint32_t r_max = std::max<uint32_t>(1u, max_rows);
    cfg.t_verify_ms.resize(r_max);
    for (uint32_t r = 1u; r <= r_max; ++r) {
        cfg.t_verify_ms[r - 1u] = t_base_ms + t_row_ms * static_cast<double>(r);
    }
    cfg.t_draft_ms = t_draft_ms;
    cfg.max_nodes  = r_max - 1u;
    cfg.max_depth  = max_depth;
    cfg.batch_size = std::max<uint32_t>(1u, batch_size);
    return cfg;
}

// Plans a GB10 MoE-cost-calibrated speculative draft tree via `armature::cache::plan_cost_aware_tree`.
inline Status qwen4_plan_cost_aware_tree(
    std::span<const armature::cache::TreeCandidate> candidates,
    armature::cache::TreePlan* out,
    uint32_t max_rows   = 8u,
    uint32_t max_depth  = 7u,
    double   t_draft_ms = 2.2,
    uint32_t batch_size = 1u,
    double   t_base_ms  = static_cast<double>(dflash_detail::kDFlashRewardBaseMs),
    double   t_row_ms   = static_cast<double>(dflash_detail::kDFlashRewardRowMs)) {
    const auto cfg = qwen4_gb10_tree_planner_config(max_rows, max_depth, t_draft_ms, batch_size, t_base_ms, t_row_ms);
    return armature::cache::plan_cost_aware_tree(candidates, cfg, out);
}

namespace dflash_detail {

// ---- suffix / prompt-lookup bypass ---------------------------------------------------------------------------------
inline constexpr uint32_t kSuffixMinMatch  = 6u;    // the last 6 accepted tokens must occur earlier in the history
inline constexpr uint32_t kSuffixMaxMatch   = 64u;   // backwards extension bound of match_len
inline constexpr uint32_t kSuffixScanWindow = 4096u; // occurrences must END within the last 4096 tokens (O(window) miss)
// Strong-suffix gate (default ON; STATOR_NO_V25_DFLASH_SUFFIX_GATE=1 rolls back): bypassing the DFlash2 block needs a common
// suffix >= kSuffixStrongMinMatch AND min(cap, kSuffixStrongMinCont) continuation tokens, so a 1..2 token overlap (period
// 1..2 runs, trivial repeats) never preempts a k = 7 neural draft (v25 reward-k: relaxed 4 -> 3; the verify depth is now
// bucketed down to {1, 2, 3, 5, 7}, so a short strong match is cheap to verify).
inline constexpr uint32_t kSuffixStrongMinMatch = 3u;
inline constexpr uint32_t kSuffixStrongMinCont  = 3u;

struct SuffixMatch {
    uint32_t n         = 0; // draft tokens written (0 = miss)
    uint32_t match_end = 0; // index of the last token of the matched earlier occurrence
    uint32_t match_len = 0; // common suffix length (>= kSuffixMinMatch on a hit, <= kSuffixMaxMatch)
};

// True when the strong-suffix gate is active (STATOR_NO_V25_DFLASH_SUFFIX_GATE unset / "" / "0"). Read live.
inline bool suffix_gate_enabled() noexcept { return !env_flag_disables(std::getenv(kDFlashNoSuffixGateEnv)); }

// Draft-length cap: min(k_max, block_size - 1, kDFlashMaxBlock - 1); 0 when nothing can be drafted.
constexpr uint32_t suffix_cap(uint32_t k_max, uint32_t block_size) noexcept {
    if (k_max == 0u || block_size < 2u) return 0u;
    return std::min({k_max, block_size - 1u, kDFlashMaxBlock - 1u});
}
// Does match `m` justify bypassing the neural drafter? Ungated: any 1 <= n <= cap. Gated: match_len >= 3 and n >= min(cap, 3).
constexpr bool suffix_gate_accepts(const SuffixMatch& m, uint32_t k_max, uint32_t block_size, bool gate_enabled = true) noexcept {
    const uint32_t cap = suffix_cap(k_max, block_size);
    if (m.n == 0u || cap == 0u || m.n > cap) return false;
    if (!gate_enabled) return true;
    const uint32_t min_cont = cap < kSuffixStrongMinCont ? cap : kSuffixStrongMinCont;
    return m.match_len >= kSuffixStrongMinMatch && m.n >= min_cont;
}
// `hist` = accepted token history whose LAST token is the current anchor. The MOST RECENT earlier occurrence of the last
// kSuffixMinMatch tokens decides; only tokens that really exist in `hist` are proposed (never extrapolated). The draft is
// min(k_max, block_size - 1, match_len, available continuation, kDFlashMaxBlock - 1) tokens, copied to `out` (>= 16 ints)
// ("up to min(k, match_len)", the reference runtime's adaptive 6-gram mode): a bare 6-gram match drafts at most 6 tokens,
// a longer common suffix (match_len up to kSuffixMaxMatch) the full block.
// `enabled == false` (STATOR_NO_V25_DFLASH_SUFFIX), a history shorter than kSuffixMinMatch + 1, k_max == 0 or
// block_size < 2 is a miss. `window` 0 = unlimited.
// `require_strong`: the most recent occurrence still decides, but if it fails `suffix_gate_accepts(.., true)` the result is a
// miss (n == 0, `out` untouched); an older occurrence is never substituted (it would be stale / phase-misaligned).
SuffixMatch suffix_lookup(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool enabled, int32_t* out,
                          size_t window = kSuffixScanWindow, bool require_strong = false) noexcept;

// The exact host logic of Qwen4DFlashDrafter::try_suffix_propose. On a miss `*out` is a zeroed proposal and false is
// returned; on a hit 1 <= out->k <= cap, ids[0..k) are real history tokens, probs[0..k) == 1, from_suffix == true.
inline bool suffix_propose(std::span<const int32_t> hist, uint32_t k_max, uint32_t block_size, bool suffix_enabled,
                           bool gate_enabled, Qwen4DFlashProposal* out, size_t window = kSuffixScanWindow) noexcept {
    if (out == nullptr) return false;
    *out = Qwen4DFlashProposal{};
    int32_t           ids[kDFlashMaxBlock] = {};
    const SuffixMatch r = suffix_lookup(hist, k_max, block_size, suffix_enabled, ids, window, gate_enabled);
    if (!suffix_gate_accepts(r, k_max, block_size, gate_enabled)) return false;
    out->k = r.n;
    for (uint32_t i = 0; i < r.n; ++i) {
        out->ids[i]   = ids[i];
        out->probs[i] = 1.0f;
    }
    out->from_suffix = true;
    return true;
}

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
