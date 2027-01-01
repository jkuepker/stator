#pragma once

// src/models/muse_glimmer/mg_r1_helpers.hpp — Pure C++20 Round 1 helpers for Muse-Glimmer-1.5:
//   1. Rollback flag names (latched once in MuseGlimmerEngine::create).
//   2. mg_prefill_take_rows: tail-chunk absorption (a <= 64-row prompt tail joins the previous prefill chunk).
//   3. MgPendingTaps: bookkeeping of the lazily deferred DFlash-2 ingest (rows verified by a neural-bypass step).
//   4. mg_morph_bypass: cost-aware MorphSpec-vs-DFlash-2 decision.
//   5. mg_morph_tree_nodes: MgSpecTree -> armature DraftTreeNode view for observe_verify_tree_greedy.
//
// ZERO <cuda_runtime.h>: shared by mg_graph.cpp and the host property tests (tests/muse_glimmer/prop_mg_r1_helpers.cpp).

#include "mg_constants.hpp"
#include "mg_tree_spec.hpp"

#include "armature/spec_sampling.hpp"

#include <algorithm>
#include <cstdint>

namespace stator::muse_glimmer {

// ---- 1. rollback flags (any value but "" / "0" disables) --------------------------------------------------------------
// STATOR_NO_MG_R1_ATTN_REUSE lives next to its kernel (kernels/mg_prefill_attn.hpp).
inline constexpr const char* kMgNoR1QkvgBm128Env    = "STATOR_NO_MG_R1_QKVG_BM128";
inline constexpr const char* kMgNoR1MorphSpecEnv    = "STATOR_NO_MG_R1_MORPH_SPEC";
inline constexpr const char* kMgNoR1TailAbsorbEnv   = "STATOR_NO_MG_R1_TAIL_ABSORB";
inline constexpr const char* kMgR1MorphDraftMsEnv   = "STATOR_MG_R1_MORPH_DRAFT_MS";  // MgMorphCost::draft_ms override

// ---- 2. tail-chunk absorption -----------------------------------------------------------------------------------------
inline constexpr uint32_t kMgTailAbsorbRows = 64;

// Absorption budget of a chunk size: at most 64 rows and at most half a chunk (0 for exact-sized chunks).
constexpr uint32_t mg_tail_absorb_rows(uint32_t chunk_rows, uint32_t exact_rows) noexcept {
    return chunk_rows > exact_rows ? std::min(kMgTailAbsorbRows, chunk_rows / 2u) : 0u;
}

// Rows of the next prefill pass: everything when it fits `chunk` + `absorb`, else one chunk. The result never exceeds
// chunk + absorb (=> the activation buffers hold that many rows) and is 0 only for remaining == 0.
constexpr uint32_t mg_prefill_take_rows(uint32_t chunk, uint32_t remaining, uint32_t absorb) noexcept {
    return uint64_t(remaining) <= uint64_t(chunk) + absorb ? remaining : chunk;
}

// ---- 3. lazily deferred drafter ingest --------------------------------------------------------------------------------
// Tap rows of consecutive bypass steps, stored densely in [0, rows) of a per-slot device area; they cover target
// positions [pos0, pos0 + rows). Replay must reproduce the EAGER ingest bit for bit, and the drafter ingests segments of
// > 16 live rows on a different (batched MXF4) path than <= 16-row ones. So next() merges neighbouring <= 16-row segments
// into <= 16-row calls (that path's rows do not depend on the partition) and returns a > 16-row segment as its own call.
inline constexpr uint32_t kMgPendingTapRows = 128;
inline constexpr uint32_t kMgPendingTapSmall = 16;  // == kMgDfChunkRows (static_assert in mg_graph.cpp)

struct MgPendingTaps {
    uint32_t pos0 = 0;
    uint32_t rows = 0;
    uint32_t done = 0;  // rows already replayed (only non-zero while a flush is running)
    uint32_t nseg = 0;
    uint8_t  seg[kMgPendingTapRows] = {};  // segment lengths (1 .. 64)

    constexpr void clear() noexcept { pos0 = rows = done = nseg = 0u; }
    constexpr bool empty() const noexcept { return rows == 0u; }

    // n rows at position pos fit behind the pending ones (contiguous, capacity).
    constexpr bool can_append(uint32_t pos, uint32_t n) const noexcept {
        return n >= 1u && n <= kMgTreeMaxEmit && done == 0u && rows + n <= kMgPendingTapRows &&
               (rows == 0u || pos == pos0 + rows);
    }
    // Returns the area row the new segment starts at. Precondition: can_append(pos, n).
    constexpr uint32_t append(uint32_t pos, uint32_t n) noexcept {
        if (rows == 0u) pos0 = pos;
        const uint32_t at = rows;
        seg[nseg++]       = static_cast<uint8_t>(n);
        rows += n;
        return at;
    }

    struct Call {
        uint32_t pos = 0;
        uint32_t row = 0;  // area row
        uint32_t n   = 0;  // 0 => nothing left
    };
    // Next drafter ingest call at replay offset `done`.
    constexpr Call next() const noexcept {
        Call     c{pos0 + done, done, 0u};
        uint32_t lo = 0u;
        for (uint32_t i = 0u; i < nseg; ++i) {
            const uint32_t hi = lo + seg[i];
            if (hi > done) {
                if (seg[i] > kMgPendingTapSmall) {
                    if (c.n == 0u) c.n = seg[i];
                    return c;
                }
                c.n = std::min(hi - done, kMgPendingTapSmall);
                if (c.n == kMgPendingTapSmall) return c;
            }
            lo = hi;
        }
        return c;
    }
    constexpr void advance(uint32_t n) noexcept {
        done += n;
        if (done >= rows) clear();
    }
};

// ---- 4. MorphSpec bypass decision -------------------------------------------------------------------------------------
// Step-time model in ms. The row slope and the R = 32 step time come from the TP = 2 BetterBench p50 figures in STATE.md
// (R = 16: 50.6 ms, R = 32: 52.0 ms); draft_ms is an ESTIMATE, override it with STATOR_MG_R1_MORPH_DRAFT_MS. Constants,
// not run-time measurements, so sampled (T > 0) output stays a function of (prompt, seed) only.
struct MgMorphCost {
    double draft_ms    = 6.0;     // DFlash-2 propose + ingest of one step
    double base_ms     = 43.2;    // verify pass without its per-row part
    double row_ms      = 0.0875;  // per verify row
    double neural_rows = 32.0;    // rows of a DFlash-2 tree verify
    double margin      = 0.05;    // required tokens / ms advantage
};
inline constexpr double kMgNeuralAcceptPrior = 3.0;    // accepted drafts per DFlash-2 step before the first observation
inline constexpr double kMgNeuralAcceptAlpha = 0.125;  // EMA weight of the newest step

// True iff a k-token chain with `morph_expected` accepted tokens beats a DFlash-2 step with `neural_expected` accepted
// tokens in tokens / ms. share >= 1: slots that would share one batched tree verify (the bypass leaves that batch and pays
// a whole pass alone).
constexpr bool mg_morph_bypass(double morph_expected, uint32_t k, double neural_expected, uint32_t share,
                               const MgMorphCost& c) noexcept {
    if (k == 0u || !(morph_expected > 0.0)) return false;
    const double s       = share > 1u ? double(share) : 1.0;
    const double t_morph = c.base_ms + c.row_ms * double(k + 1u);
    const double t_nn    = c.draft_ms + c.base_ms / s + c.row_ms * c.neural_rows;
    if (!(t_morph > 0.0) || !(t_nn > 0.0)) return false;
    const double en = neural_expected > 0.0 ? neural_expected : 0.0;
    return (1.0 + morph_expected) * t_nn >= (1.0 + c.margin) * (1.0 + en) * t_morph;
}

// ---- 5. verify tree -> DraftTreeNode ----------------------------------------------------------------------------------
// Row r of the tree pass is tree node r; armature numbers nodes without the anchor (node i == row i + 1, parent -1 == the
// anchor). Returns the node count n_nodes - 1 (0 for an anchor-only or malformed tree).
inline uint32_t mg_morph_tree_nodes(const MgSpecTree& t, armature::cache::DraftTreeNode (&out)[kMgTreeMaxNodes]) noexcept {
    if (t.n_nodes < 2u || t.n_nodes > kMgTreeMaxNodes) return 0u;
    for (uint32_t r = 1u; r < t.n_nodes; ++r) {
        out[r - 1u].token_id   = t.ids[r];
        out[r - 1u].parent_idx = t.parent[r] - 1;
        out[r - 1u].depth      = static_cast<uint32_t>(t.depth[r]);
    }
    return t.n_nodes - 1u;
}

} // namespace stator::muse_glimmer
