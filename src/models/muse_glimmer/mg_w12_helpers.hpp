#pragma once

// src/models/muse_glimmer/mg_w12_helpers.hpp — Pure C++20 Wave 12 helpers for Muse-Glimmer-1.5:
//   1. MgReqTiming: request timing state machine fixing async prefill enqueue timestamping (prompt_ms / decode_ms).
//   2. MgBatchTreeGroup / MgBatchTreeLayout: deterministic cross-slot batched tree verify planner (c >= 2, R_total <= 64).
//   3. mg_prefill_last_x_row: exact sc.x row index of the final prompt token for opt-in prefill first-token emission.
//
// ZERO <cuda_runtime.h>: shared directly by mg_graph.cpp and host property tests in tests/muse_glimmer/test_mg_forward.cpp.

#include "mg_constants.hpp"
#include "mg_tree_spec.hpp"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace stator::muse_glimmer {

// =====================================================================================================================
// 1. Request timing state machine (async-enqueue timing bug fix)
// =====================================================================================================================
struct MgReqTiming {
    int64_t  t_submit_ns = 0;
    int64_t  t_dec_ns    = 0;
    double   prompt_ms   = 0.0;
    double   decode_ms   = 0.0;
    bool     has_first   = false;

    static constexpr double ns_to_ms(int64_t dt_ns) noexcept {
        return dt_ns > 0 ? static_cast<double>(dt_ns) * 1e-6 : 0.0;
    }

    constexpr void on_admit(int64_t now_ns) noexcept {
        t_submit_ns = now_ns;
        t_dec_ns    = now_ns;
        prompt_ms   = 0.0;
        decode_ms   = 0.0;
        has_first   = false;
    }

    // Async prefill enqueue completion MUST NOT stamp prompt_ms or t_dec (GPU work is still in flight).
    constexpr void on_prefill_enqueue_done() noexcept {}

    // Called in emit() BEFORE gen is incremented (gen_before == 0u marks the real first emitted token).
    constexpr void on_emit(uint32_t gen_before, int64_t now_ns) noexcept {
        if (gen_before == 0u) {
            t_dec_ns  = now_ns;
            prompt_ms = ns_to_ms(now_ns - t_submit_ns);
            has_first = true;
        }
    }

    // Called in finish() AFTER gen holds the final completion_tokens count.
    // Decode duration is non-zero only when at least 2 tokens were generated (time from token 0 to last token).
    constexpr void on_finish(uint32_t gen_total, int64_t now_ns) noexcept {
        decode_ms = (gen_total > 1u && has_first) ? ns_to_ms(now_ns - t_dec_ns) : 0.0;
    }
};

// =====================================================================================================================
// 2. Cross-slot batched tree verify planner (c >= 2, R_total <= 64, c == 1 untouched)
// =====================================================================================================================
inline constexpr uint32_t kMgBatchTreeMaxSlots         = 4u;
inline constexpr uint32_t kMgBatchTreeMaxRows          = kMgTreeMaxNodes;  // 64 rows max across one shared trunk pass
inline constexpr uint32_t kMgBatchTreeMaxGraphCaptures = 32u;              // strict cap on non-evicting graph pool

// True iff a new batch-tree CUDA graph may be captured without exceeding the bounded capture cap.
constexpr bool mg_batch_tree_may_capture(bool graphs_on, bool graph_eligible, uint32_t captured_so_far,
                                         uint32_t max_captures = kMgBatchTreeMaxGraphCaptures) noexcept {
    return graphs_on && graph_eligible && captured_so_far < max_captures;
}

// Per-slot tree node budget for a batch of `batch_size` in [2, 4] slots, capped by `base_tree_nodes` so total rows <= 64:
//   B = 2 -> min(base, 32)  (<= 64 rows)
//   B = 3 -> min(base, 20)  (<= 60 rows)
//   B = 4 -> min(base, 16)  (<= 64 rows)
// Returns 0 when batching is inapplicable (batch_size < 2, > 4, or base_tree_nodes < 2).
constexpr uint32_t mg_batch_tree_slot_budget(uint32_t batch_size, uint32_t base_tree_nodes) noexcept {
    if (batch_size < 2u || batch_size > kMgBatchTreeMaxSlots || base_tree_nodes < 2u) return 0u;
    const uint32_t cap = (batch_size == 2u) ? 32u : (batch_size == 3u ? 20u : 16u);
    const uint32_t b   = base_tree_nodes < cap ? base_tree_nodes : cap;
    return b >= 2u ? b : 0u;
}

struct MgBatchTreeGroup {
    uint32_t count                           = 0;  // 2..4
    uint32_t slot_budget                     = 0;  // per-slot node budget (count * slot_budget <= 64)
    uint32_t indices[kMgBatchTreeMaxSlots]   = {}; // indices into caller's eligible list
};

// Partitions `n_eligible` ready greedy DFlash slots into groups of 2..4 slots (never leaving a singleton remainder
// when n_eligible >= 2: e.g. 5 -> 3 + 2, 6 -> 4 + 2, 7 -> 4 + 3, 8 -> 4 + 4). Emits nothing for n_eligible < 2.
inline void mg_plan_batch_tree_groups(uint32_t n_eligible, uint32_t base_tree_nodes,
                                      std::vector<MgBatchTreeGroup>* out) {
    if (out == nullptr) return;
    out->clear();
    if (n_eligible < 2u || base_tree_nodes < 2u) return;
    uint32_t pos = 0u;
    while (pos < n_eligible) {
        const uint32_t rem  = n_eligible - pos;
        uint32_t       take = 0u;
        if (rem <= kMgBatchTreeMaxSlots) {
            take = rem;
        } else if (rem == 5u) {
            take = 3u;  // leaves 2
        } else {
            take = kMgBatchTreeMaxSlots;  // leaves rem - 4 >= 2
        }
        const uint32_t budget = mg_batch_tree_slot_budget(take, base_tree_nodes);
        if (budget < 2u) {
            out->clear();
            return;
        }
        MgBatchTreeGroup g{};
        g.count       = take;
        g.slot_budget = budget;
        for (uint32_t i = 0u; i < take; ++i) g.indices[i] = pos + i;
        out->push_back(g);
        pos += take;
    }
}

struct MgBatchTreeSlice {
    uint32_t slot       = 0;  // engine KV/DFlash slot id
    uint32_t active_idx = 0;  // caller's index into `active`
    uint32_t row_off    = 0;  // starting row in the concatenated [0, total_rows) batch buffer
    uint32_t row_stride = 0;  // allocated row slice width (== slot_budget for graph stability)
    uint32_t n_nodes    = 0;  // live tree nodes in [1, row_stride]
};

struct MgBatchTreeLayout {
    uint32_t         n_slots                        = 0;
    uint32_t         total_rows                     = 0;  // <= 64
    uint32_t         slot_budget                    = 0;
    uint16_t         slot_mask                      = 0;  // bitmask of slot ids (non-zero iff graph_eligible)
    bool             graph_eligible                 = false;
    MgBatchTreeSlice slices[kMgBatchTreeMaxSlots]   = {};
};

// Packs `count` in [2, 4] ready slots into disjoint row slices [i * slot_budget, (i + 1) * slot_budget), sorted by
// ascending `slot` id so `(slot_mask, total_rows, n_slots)` uniquely identifies every baked pointer for CUDA graphs.
// Rejects duplicate slots (zero cross-slot aliasing), invalid n_nodes, or total_rows > 64.
inline bool mg_pack_batch_tree_layout(const uint32_t* slots, const uint32_t* active_idxs, const uint32_t* n_nodes,
                                      uint32_t count, uint32_t slot_budget, MgBatchTreeLayout* out) noexcept {
    if (out == nullptr || slots == nullptr || active_idxs == nullptr || n_nodes == nullptr) return false;
    *out = MgBatchTreeLayout{};
    if (count < 2u || count > kMgBatchTreeMaxSlots || slot_budget < 2u) return false;
    if (uint64_t(count) * uint64_t(slot_budget) > uint64_t(kMgBatchTreeMaxRows)) return false;

    uint32_t order[kMgBatchTreeMaxSlots] = {0u, 1u, 2u, 3u};
    for (uint32_t i = 0u; i < count; ++i) {
        if (n_nodes[i] == 0u || n_nodes[i] > slot_budget) return false;
        for (uint32_t j = i + 1u; j < count; ++j) {
            if (slots[i] == slots[j]) return false;  // duplicate slot => cross-slot aliasing forbidden
        }
    }
    std::sort(order, order + count, [&](uint32_t a, uint32_t b) { return slots[a] < slots[b]; });

    uint16_t mask       = 0u;
    bool     all_under16 = true;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint32_t src = order[i];
        MgBatchTreeSlice s{};
        s.slot       = slots[src];
        s.active_idx = active_idxs[src];
        s.row_off    = i * slot_budget;
        s.row_stride = slot_budget;
        s.n_nodes    = n_nodes[src];
        out->slices[i] = s;
        if (s.slot < 16u) {
            mask = static_cast<uint16_t>(mask | (uint16_t{1u} << s.slot));
        } else {
            all_under16 = false;
        }
    }
    out->n_slots        = count;
    out->slot_budget    = slot_budget;
    out->total_rows     = count * slot_budget;
    out->graph_eligible = all_under16 && mask != 0u;
    out->slot_mask      = out->graph_eligible ? mask : 0u;
    return true;
}

// =====================================================================================================================
// 3. Prefill first-token helper (row index in sc.x holding the last prompt token after run_rows)
// =====================================================================================================================
constexpr uint32_t mg_prefill_last_x_row(uint32_t chunk_n, bool exact_prefill,
                                         uint32_t exact_max_rows = kMaxVerifyRows) noexcept {
    if (chunk_n == 0u || exact_max_rows == 0u) return 0u;
    if (exact_prefill || chunk_n <= exact_max_rows) return (chunk_n - 1u) % exact_max_rows;
    return chunk_n - 1u;
}

}  // namespace stator::muse_glimmer
