// src/models/qwen4/qwen4_solospec.cpp — Qwen4 SoloSpec host logic, TreePlan32 4-slot GDN DFS scheduler,
// best-first marginal & LiteTree builders, prediction carry state machine, block-shared MoE reference,
// safetensors parser, and TP-aware LoRA adapter loader.

#include "qwen4_solospec.hpp"

#include "qwen4_tp.hpp"
#include "qwen4_weights.hpp"

#include "format/json_meta.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <queue>
#include <unordered_map>
#include <utility>

namespace stator::qwen4 {

namespace solospec_detail {

// ---------------------------------------------------------------------------------------------------------------
// Rollback flags
// ---------------------------------------------------------------------------------------------------------------
bool graphs_enabled() noexcept { return !env_flag_disables(std::getenv(kSoloSpecNoGraphsEnv)); }
bool block_moe_enabled() noexcept { return !env_flag_disables(std::getenv(kSoloSpecNoBlockMoeEnv)); }
bool carry_enabled() noexcept { return !env_flag_disables(std::getenv(kSoloSpecNoCarryEnv)); }
bool sparse_draft_enabled() noexcept { return !env_flag_disables(std::getenv(kSoloSpecNoSparseDraftEnv)); }
bool litetree_enabled() noexcept { return !env_flag_disables(std::getenv(kSoloSpecNoLiteTreeEnv)); }

// ---------------------------------------------------------------------------------------------------------------
// Philox4x32-10 host implementation (exact match to qw4_common.cuh)
// ---------------------------------------------------------------------------------------------------------------
namespace {
constexpr uint32_t mulhi32(uint32_t a, uint32_t b) noexcept {
    return static_cast<uint32_t>((static_cast<uint64_t>(a) * static_cast<uint64_t>(b)) >> 32u);
}

uint16_t f32_to_bf16_local(float f) noexcept { return f32_to_bf16_rne(f); }

uint64_t splitmix64_step(uint64_t& s) noexcept {
    s += 0x9E3779B97F4A7C15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30u)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27u)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31u);
}
} // namespace

std::array<uint32_t, 4> philox4x32_10_host(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0,
                                           uint32_t k1) noexcept {
    constexpr uint32_t kM0 = 0xD2511F53u;
    constexpr uint32_t kM1 = 0xCD9E8D57u;
    constexpr uint32_t kW0 = 0x9E3779B9u;
    constexpr uint32_t kW1 = 0xBB67AE85u;
    uint32_t           x0 = c0, x1 = c1, x2 = c2, x3 = c3;
    uint32_t           kx = k0, ky = k1;
    for (int r = 0; r < 10; ++r) {
        const uint32_t hi0 = mulhi32(kM0, x0);
        const uint32_t lo0 = kM0 * x0;
        const uint32_t hi1 = mulhi32(kM1, x2);
        const uint32_t lo1 = kM1 * x2;
        const uint32_t nx0 = hi1 ^ x1 ^ kx;
        const uint32_t nx1 = lo1;
        const uint32_t nx2 = hi0 ^ x3 ^ ky;
        const uint32_t nx3 = lo0;
        x0 = nx0;
        x1 = nx1;
        x2 = nx2;
        x3 = nx3;
        kx += kW0;
        ky += kW1;
    }
    return {x0, x1, x2, x3};
}

float u01_host(uint32_t x) noexcept {
    return static_cast<float>(x >> 9u) * 1.1920928955078125e-7f + 5.9604644775390625e-8f;
}

float gumbel_host(uint32_t x) noexcept { return -std::log(-std::log(u01_host(x))); }

// ---------------------------------------------------------------------------------------------------------------
// TreePlan32 topology & 4-slot GDN DFS scheduler
// ---------------------------------------------------------------------------------------------------------------
void tree32_reset(TreePlan32* p, int32_t anchor) noexcept {
    std::memset(p, 0, sizeof(TreePlan32));
    p->num_nodes = 1;
    p->keep_node = -1;
    for (uint32_t i = 0; i < kSoloSpecMaxTreeNodes; ++i) {
        p->token_ids[i] = kSoloSpecVerdictPad;
        p->parent[i]    = -1;
    }
    p->token_ids[0]   = anchor;
    p->draft_probs[0] = 1.0f;
    p->anc_mask[0]    = 1u;
    p->gdn_order[0]   = 0u;
    p->gdn_load[0]    = kTree32SlotBase;
}

bool tree32_derive(TreePlan32* p) noexcept {
    const int32_t R = p->num_nodes;
    if (R < 1 || R > static_cast<int32_t>(kSoloSpecMaxTreeNodes) || p->parent[0] != -1) {
        return false;
    }
    p->depth[0]    = 0u;
    p->anc_mask[0] = 1u;
    p->max_depth   = 0;
    p->flags      &= ~kTreeFlagBranched;
    for (uint32_t i = 0; i < kSoloSpecMaxTreeNodes; ++i) {
        p->num_children[i] = 0u;
    }
    for (int32_t r = 1; r < R; ++r) {
        const int32_t par = static_cast<int32_t>(p->parent[r]);
        if (par < 0 || par >= r) {
            return false;
        }
        p->depth[r]          = static_cast<uint8_t>(p->depth[par] + 1u);
        p->anc_mask[r]       = p->anc_mask[par] | (1u << static_cast<uint32_t>(r));
        p->num_children[par] = static_cast<uint8_t>(p->num_children[par] + 1u);
        if (static_cast<int32_t>(p->depth[r]) > p->max_depth) {
            p->max_depth = static_cast<int32_t>(p->depth[r]);
        }
    }
    for (uint32_t r = static_cast<uint32_t>(R); r < kSoloSpecMaxTreeNodes; ++r) {
        p->parent[r]   = -1;
        p->depth[r]    = 0u;
        p->anc_mask[r] = 0u;
    }
    for (int32_t r = 0; r < R; ++r) {
        if (p->num_children[r] >= 2u) {
            p->flags |= kTreeFlagBranched;
        }
    }
    return true;
}

int32_t tree32_main_leaf(const TreePlan32& p) noexcept {
    if (p.num_nodes < 1 || p.num_nodes > static_cast<int32_t>(kSoloSpecMaxTreeNodes)) {
        return 0;
    }
    int32_t cur = 0;
    for (;;) {
        int32_t next = -1;
        for (int32_t r = cur + 1; r < p.num_nodes; ++r) {
            if (static_cast<int32_t>(p.parent[r]) == cur) {
                next = r;
                break; // lowest-index child == highest-priority candidate
            }
        }
        if (next < 0) {
            return cur;
        }
        cur = next;
    }
}

namespace {

struct Sched32Ctx {
    const TreePlan32* p;
    uint32_t          keep_path;
    uint8_t           size[kSoloSpecMaxTreeNodes];
    uint8_t           order[kSoloSpecMaxTreeNodes];
    uint8_t           load[kSoloSpecMaxTreeNodes];
    uint8_t           save[kSoloSpecMaxTreeNodes];
    uint32_t          n_order;
    uint32_t          free_mask; // bits 0..3 set => scratch slot k free
    uint32_t          live;
    uint32_t          max_live;
    bool              ok;
};

constexpr uint8_t slot32_id(uint32_t k) noexcept { return static_cast<uint8_t>(kTree32SlotScratch0 + k); }

uint32_t pick_free_slot32(uint32_t mask) noexcept {
    for (uint32_t k = 0; k < kSoloSpecGdnScratchSlots; ++k) {
        if (((mask >> k) & 1u) != 0u) return k;
    }
    return kSoloSpecGdnScratchSlots;
}

void sched32_visit(Sched32Ctx& c, int32_t v, uint8_t load_kind) noexcept {
    if (!c.ok) return;
    c.order[c.n_order++] = static_cast<uint8_t>(v);
    c.load[v]            = load_kind;
    c.save[v]            = kTree32SlotNone;

    // Order children: non-keep-path children by (subtree size asc, node index asc), keep-path child last.
    // Proof that <= 4 scratch slots suffice for EVERY R <= 32 tree x EVERY keep_node:
    //   Let f(n) be max scratch slots in an n-node non-keep subtree:
    //     f(n) <= max(f(n-1), 1 + f(floor((n-1)/2)))  =>  f(1..2)=0, f(3..6)=1, f(7..14)=2, f(15..30)=3, f(31..32)=4.
    //   Along the keep path, every side subtree has size <= R - 2 <= 30, so slots <= 1 + f(30) = 4. QED.
    int32_t       kids[kSoloSpecMaxTreeNodes] = {};
    uint32_t      nk       = 0;
    int32_t       keep_kid = -1;
    const int32_t R        = c.p->num_nodes;
    for (int32_t r = v + 1; r < R; ++r) {
        if (static_cast<int32_t>(c.p->parent[r]) != v) continue;
        if (((c.keep_path >> static_cast<uint32_t>(r)) & 1u) != 0u) {
            keep_kid = r;
            continue;
        }
        uint32_t pos = nk;
        while (pos > 0u && c.size[kids[pos - 1u]] > c.size[r]) {
            kids[pos] = kids[pos - 1u];
            --pos;
        }
        kids[pos] = r;
        ++nk;
    }
    if (keep_kid >= 0) {
        kids[nk++] = keep_kid;
    }
    if (nk == 0u) return;

    uint32_t slot = 0u;
    if (nk >= 2u) {
        slot = pick_free_slot32(c.free_mask);
        if (slot >= kSoloSpecGdnScratchSlots) {
            c.ok = false;
            return;
        }
        c.free_mask &= ~(1u << slot);
        ++c.live;
        if (c.live > c.max_live) c.max_live = c.live;
        c.save[v] = slot32_id(slot);
    }
    for (uint32_t i = 0; i < nk; ++i) {
        if (i == 0u) {
            sched32_visit(c, kids[i], kTree32SlotRegs);
        } else {
            if (i + 1u == nk) {
                // Last child reloads the slot at its start; afterwards the slot is free for its subtree.
                c.free_mask |= (1u << slot);
                --c.live;
            }
            sched32_visit(c, kids[i], slot32_id(slot));
        }
    }
}

} // namespace

bool schedule_tree32_gdn(TreePlan32* p, int32_t keep_node) noexcept {
    if (p == nullptr || !tree32_derive(p)) return false;
    const int32_t R = p->num_nodes;
    int32_t       k = -1;
    if (keep_node == kTreeKeepNone) {
        k = -1;
    } else if (keep_node >= 0 && keep_node < R) {
        k = keep_node;
    } else {
        k = tree32_main_leaf(*p);
    }
    p->keep_node = k;

    Sched32Ctx c{};
    c.p         = p;
    c.keep_path = (k >= 0) ? p->anc_mask[k] : 0u;
    c.free_mask = (1u << kSoloSpecGdnScratchSlots) - 1u; // 0xFu
    c.ok        = true;
    for (int32_t r = 0; r < R; ++r) c.size[r] = 1u;
    for (int32_t r = R - 1; r >= 1; --r) {
        c.size[p->parent[r]] = static_cast<uint8_t>(c.size[p->parent[r]] + c.size[r]);
    }
    sched32_visit(c, 0, kTree32SlotBase);
    if (!c.ok || c.n_order != static_cast<uint32_t>(R) || c.live != 0u) {
        return false;
    }
    for (uint32_t i = 0; i < kSoloSpecMaxTreeNodes; ++i) {
        p->gdn_order[i] = (i < static_cast<uint32_t>(R)) ? c.order[i] : uint8_t{0u};
        p->gdn_load[i]  = (i < static_cast<uint32_t>(R)) ? c.load[i] : static_cast<uint8_t>(kTree32SlotNone);
        p->gdn_save[i]  = (i < static_cast<uint32_t>(R)) ? c.save[i] : static_cast<uint8_t>(kTree32SlotNone);
    }
    p->gdn_slots_used = static_cast<uint8_t>(c.max_live);
    return true;
}

bool validate_tree32(const TreePlan32& p) noexcept {
    const int32_t R = p.num_nodes;
    if (R < 1 || R > static_cast<int32_t>(kSoloSpecMaxTreeNodes)) return false;
    if (p.parent[0] != -1 || p.depth[0] != 0u || p.anc_mask[0] != 1u) return false;
    if (p.keep_node < -1 || p.keep_node >= R) return false;
    if (p.gdn_slots_used > kSoloSpecGdnScratchSlots) return false;

    uint8_t  ch[kSoloSpecMaxTreeNodes] = {};
    int32_t  md                        = 0;
    bool     branched                  = false;
    for (int32_t r = 1; r < R; ++r) {
        const int32_t par = static_cast<int32_t>(p.parent[r]);
        if (par < 0 || par >= r) return false;
        if (p.depth[r] != static_cast<uint8_t>(p.depth[par] + 1u)) return false;
        if (p.anc_mask[r] != (p.anc_mask[par] | (1u << static_cast<uint32_t>(r)))) return false;
        ++ch[par];
        if (static_cast<int32_t>(p.depth[r]) > md) md = static_cast<int32_t>(p.depth[r]);
    }
    if (md != p.max_depth) return false;
    for (int32_t r = 0; r < R; ++r) {
        if (p.num_children[r] != ch[r]) return false;
        if (ch[r] >= 2u) branched = true;
    }
    if (p.is_branched() != branched) return false;

    // Simulate the 4-slot DFS schedule to verify every node gets its exact parent post-state.
    uint32_t visited_mask                    = 0u;
    int32_t  regs_owner                      = -1;
    int32_t  slot_owner[kSoloSpecGdnScratchSlots];
    for (uint32_t s = 0; s < kSoloSpecGdnScratchSlots; ++s) slot_owner[s] = -1;

    for (int32_t step = 0; step < R; ++step) {
        const uint8_t u = p.gdn_order[step];
        if (u >= static_cast<uint8_t>(R)) return false;
        if (((visited_mask >> u) & 1u) != 0u) return false;
        const uint8_t ld = p.gdn_load[u];
        if (u == 0u) {
            if (ld != kTree32SlotBase) return false;
        } else {
            const int32_t par = static_cast<int32_t>(p.parent[u]);
            if (ld == kTree32SlotRegs) {
                if (regs_owner != par) return false;
            } else if (ld >= kTree32SlotScratch0 && ld < kTree32SlotScratch0 + kSoloSpecGdnScratchSlots) {
                const uint32_t s = static_cast<uint32_t>(ld - kTree32SlotScratch0);
                if (slot_owner[s] != par) return false;
            } else {
                return false;
            }
        }
        visited_mask |= (1u << u);
        regs_owner    = static_cast<int32_t>(u);
        const uint8_t sv = p.gdn_save[u];
        if (sv != kTree32SlotNone) {
            if (sv < kTree32SlotScratch0 || sv >= kTree32SlotScratch0 + kSoloSpecGdnScratchSlots) return false;
            slot_owner[sv - kTree32SlotScratch0] = static_cast<int32_t>(u);
        }
    }
    const uint32_t expect_mask = (R == 32) ? 0xFFFFFFFFu : ((1u << static_cast<uint32_t>(R)) - 1u);
    return visited_mask == expect_mask;
}

bool tree32_canonicalize(const TreePlan32& in, TreePlan32* out, uint32_t* out_chain_len) noexcept {
    if (out == nullptr || out_chain_len == nullptr || !validate_tree32(in)) return false;
    const int32_t R = in.num_nodes;
    int32_t       old_to_new[kSoloSpecMaxTreeNodes];
    int32_t       new_to_old[kSoloSpecMaxTreeNodes];
    for (uint32_t i = 0; i < kSoloSpecMaxTreeNodes; ++i) {
        old_to_new[i] = -1;
        new_to_old[i] = -1;
    }

    // Place the main top-1 chain at indices 0 .. chain_len - 1.
    uint32_t n = 0u;
    int32_t  cur = 0;
    while (cur >= 0) {
        old_to_new[cur] = static_cast<int32_t>(n);
        new_to_old[n]   = cur;
        ++n;
        int32_t next = -1;
        for (int32_t r = cur + 1; r < R; ++r) {
            if (static_cast<int32_t>(in.parent[r]) == cur) {
                next = r;
                break;
            }
        }
        cur = next;
    }
    const uint32_t chain_len = n;
    // Append all remaining nodes in original topological order (preserves parent < child).
    for (int32_t r = 0; r < R; ++r) {
        if (old_to_new[r] < 0) {
            old_to_new[r] = static_cast<int32_t>(n);
            new_to_old[n] = r;
            ++n;
        }
    }
    if (n != static_cast<uint32_t>(R)) return false;

    tree32_reset(out, in.token_ids[0]);
    out->num_nodes = R;
    out->flags     = in.flags;
    for (int32_t nr = 0; nr < R; ++nr) {
        const int32_t or_idx = new_to_old[nr];
        out->token_ids[nr]   = in.token_ids[or_idx];
        out->draft_probs[nr] = in.draft_probs[or_idx];
        out->parent[nr]      = (or_idx == 0) ? -1 : static_cast<int8_t>(old_to_new[in.parent[or_idx]]);
    }
    const int32_t new_keep = (in.keep_node >= 0 && in.keep_node < R) ? old_to_new[in.keep_node] : kTreeKeepNone;
    *out_chain_len         = chain_len;
    return schedule_tree32_gdn(out, new_keep);
}

// ---------------------------------------------------------------------------------------------------------------
// Best-first Marginal & LiteTree builders (SoloSpec §3.2 & §3.2.1)
// ---------------------------------------------------------------------------------------------------------------
namespace {

constexpr uint32_t kSoloSpecTagHedge = 0x53534847u; // 'SSHG'

struct HeapCand {
    float   score;
    int32_t parent_node;
    int32_t token_id;
    uint8_t depth;      // 1 .. depth_max
    uint8_t cand_rank;  // rank within pos_ids[depth-1]
    float   edge_prob;
    bool operator<(const HeapCand& o) const noexcept {
        if (score != o.score) return score < o.score; // max-heap
        if (depth != o.depth) return depth > o.depth; // prefer shallower on tie
        if (parent_node != o.parent_node) return parent_node > o.parent_node;
        return cand_rank > o.cand_rank;
    }
};

bool has_sibling_token32(const TreePlan32& p, int32_t par, int32_t tok) noexcept {
    for (int32_t r = par + 1; r < p.num_nodes; ++r) {
        if (static_cast<int32_t>(p.parent[r]) == par && p.token_ids[r] == tok) return true;
    }
    return false;
}

} // namespace

bool build_solospec_marginal_tree(const MarginalTreeInput& in, TreePlan32* out) noexcept {
    if (out == nullptr) return false;
    tree32_reset(out, in.anchor);
    if (in.depth == 0u || in.top_k == 0u || in.pos_ids == nullptr || in.pos_logp == nullptr || in.max_nodes <= 1u) {
        return schedule_tree32_gdn(out, kTreeKeepAuto);
    }
    const uint32_t D_max = std::min<uint32_t>(in.depth, kSoloSpecMaxDepth);
    const uint32_t K     = std::min<uint32_t>(in.top_k, kSoloSpecMaxTopK);
    const uint32_t N_cap = std::min<uint32_t>(in.max_nodes, kSoloSpecMaxTreeNodes);

    // Optional Philox Gumbel hedge for T > 0 (SoloSpec §3.2.1):
    //   pi_hedged(c) = (1 - w) * pi(c) + w * softmax(log pi(c) + G_c)
    std::array<float, kSoloSpecMaxDepth * kSoloSpecMaxTopK> eff_logp{};
    const bool use_hedge = (in.temperature > 0.0f && in.hedge_weight > 0.0f && !in.force_linear);
    const float w_h      = std::clamp(in.hedge_weight, 0.0f, 1.0f);
    const uint32_t k0    = static_cast<uint32_t>(in.seed & 0xFFFFFFFFull);
    const uint32_t k1    = static_cast<uint32_t>(in.seed >> 32u);

    for (uint32_t d = 0; d < D_max; ++d) {
        const int32_t* row_ids = in.pos_ids + size_t(d) * in.top_k;
        const float*   row_lp  = in.pos_logp + size_t(d) * in.top_k;
        if (!use_hedge) {
            for (uint32_t c = 0; c < K; ++c) eff_logp[d * K + c] = row_lp[c];
            continue;
        }
        float max_g = -std::numeric_limits<float>::infinity();
        float g_lp[kSoloSpecMaxTopK] = {};
        for (uint32_t c = 0; c < K; ++c) {
            const uint32_t                tid = row_ids[c] >= 0 ? static_cast<uint32_t>(row_ids[c]) : 0u;
            const std::array<uint32_t, 4> rnd = philox4x32_10_host(tid, in.pos0 + d, 0u, kSoloSpecTagHedge, k0, k1);
            g_lp[c]                           = row_lp[c] + gumbel_host(rnd[0]);
            if (g_lp[c] > max_g) max_g = g_lp[c];
        }
        float z = 0.0f;
        for (uint32_t c = 0; c < K; ++c) z += std::exp(g_lp[c] - max_g);
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (uint32_t c = 0; c < K; ++c) {
            const float pi_c  = std::exp(row_lp[c]);
            const float g_c   = std::exp(g_lp[c] - max_g) * inv_z;
            const float mix   = (1.0f - w_h) * pi_c + w_h * g_c;
            eff_logp[d * K + c] = (mix > 1e-30f) ? std::log(mix) : -70.0f;
        }
    }

    if (in.force_linear) {
        out->flags |= kTreeFlagForcedLinear;
        for (uint32_t d = 0; d < D_max && static_cast<uint32_t>(out->num_nodes) < N_cap; ++d) {
            const int32_t tok = in.pos_ids[size_t(d) * in.top_k];
            if (tok < 0) break;
            const int32_t r    = out->num_nodes;
            out->parent[r]     = static_cast<int8_t>(r - 1);
            out->token_ids[r]  = tok;
            out->draft_probs[r] = std::exp(eff_logp[d * K]);
            out->num_nodes     = r + 1;
        }
        return schedule_tree32_gdn(out, kTreeKeepAuto);
    }

    // Best-first expansion over cumulative log-prob sigma(u) = sigma(pa(u)) + log p_d(c).
    float node_score[kSoloSpecMaxTreeNodes] = {};
    node_score[0] = 0.0f;

    std::priority_queue<HeapCand> pq;
    auto push_children = [&](int32_t par_node, uint32_t child_depth) {
        if (child_depth > D_max) return;
        const uint32_t d = child_depth - 1u;
        const int32_t* row_ids = in.pos_ids + size_t(d) * in.top_k;
        for (uint32_t c = 0; c < K; ++c) {
            const int32_t tok = row_ids[c];
            if (tok < 0) continue;
            const float lp = eff_logp[d * K + c];
            if (!std::isfinite(lp)) continue;
            pq.push(HeapCand{node_score[par_node] + lp, par_node, tok, static_cast<uint8_t>(child_depth),
                             static_cast<uint8_t>(c), std::exp(lp)});
        }
    };

    push_children(0, 1u);
    while (!pq.empty() && static_cast<uint32_t>(out->num_nodes) < N_cap) {
        const HeapCand top = pq.top();
        pq.pop();
        if (has_sibling_token32(*out, top.parent_node, top.token_id)) continue;
        const int32_t r     = out->num_nodes;
        out->parent[r]      = static_cast<int8_t>(top.parent_node);
        out->token_ids[r]   = top.token_id;
        out->draft_probs[r] = top.edge_prob;
        node_score[r]       = top.score;
        out->num_nodes      = r + 1;
        push_children(r, static_cast<uint32_t>(top.depth) + 1u);
    }

    return schedule_tree32_gdn(out, kTreeKeepAuto);
}

bool build_solospec_litetree(const LiteTreeInput& in, TreePlan32* out) noexcept {
    if (out == nullptr) return false;
    tree32_reset(out, in.anchor);
    if (in.depth == 0u || in.top_k == 0u || in.pos_ids == nullptr || in.scores == nullptr || in.max_nodes <= 1u) {
        return schedule_tree32_gdn(out, kTreeKeepAuto);
    }
    const uint32_t D_max   = std::min<uint32_t>(in.depth, kSoloSpecMaxDepth);
    const uint32_t K       = std::min<uint32_t>(in.top_k, kSoloSpecMaxTopK);
    const uint32_t N_cap   = std::min<uint32_t>(in.max_nodes, kSoloSpecMaxTreeNodes);
    const uint32_t n_slots = in.top_k + 1u;

    auto score_at = [&](uint32_t d, uint32_t parent_slot, uint32_t c) noexcept -> float {
        return in.scores[(size_t(d) * n_slots + parent_slot) * in.top_k + c];
    };

    if (in.force_linear) {
        out->flags |= kTreeFlagForcedLinear;
        uint32_t parent_slot = in.top_k; // root sentinel slot
        for (uint32_t d = 0; d < D_max && static_cast<uint32_t>(out->num_nodes) < N_cap; ++d) {
            uint32_t best_c = 0u;
            float    best_s = -std::numeric_limits<float>::infinity();
            for (uint32_t c = 0; c < K; ++c) {
                if (in.pos_ids[size_t(d) * in.top_k + c] < 0) continue;
                const float s = score_at(d, parent_slot, c);
                if (s > best_s) {
                    best_s = s;
                    best_c = c;
                }
            }
            const int32_t tok = in.pos_ids[size_t(d) * in.top_k + best_c];
            if (tok < 0 || !std::isfinite(best_s)) break;
            const int32_t r     = out->num_nodes;
            out->parent[r]      = static_cast<int8_t>(r - 1);
            out->token_ids[r]   = tok;
            out->draft_probs[r] = std::exp(best_s);
            out->num_nodes      = r + 1;
            parent_slot         = best_c;
        }
        return schedule_tree32_gdn(out, kTreeKeepAuto);
    }

    float   node_score[kSoloSpecMaxTreeNodes] = {};
    uint8_t node_slot[kSoloSpecMaxTreeNodes]  = {};
    node_score[0] = 0.0f;
    node_slot[0]  = static_cast<uint8_t>(in.top_k); // root slot

    std::priority_queue<HeapCand> pq;
    auto push_children = [&](int32_t par_node, uint32_t child_depth) {
        if (child_depth > D_max) return;
        const uint32_t d           = child_depth - 1u;
        const uint32_t parent_slot = node_slot[par_node];
        const int32_t* row_ids     = in.pos_ids + size_t(d) * in.top_k;
        for (uint32_t c = 0; c < K; ++c) {
            const int32_t tok = row_ids[c];
            if (tok < 0) continue;
            const float s = score_at(d, parent_slot, c);
            if (!std::isfinite(s)) continue;
            pq.push(HeapCand{node_score[par_node] + s, par_node, tok, static_cast<uint8_t>(child_depth),
                             static_cast<uint8_t>(c), std::exp(s)});
        }
    };

    push_children(0, 1u);
    while (!pq.empty() && static_cast<uint32_t>(out->num_nodes) < N_cap) {
        const HeapCand top = pq.top();
        pq.pop();
        if (has_sibling_token32(*out, top.parent_node, top.token_id)) continue;
        const int32_t r     = out->num_nodes;
        out->parent[r]      = static_cast<int8_t>(top.parent_node);
        out->token_ids[r]   = top.token_id;
        out->draft_probs[r] = top.edge_prob;
        node_score[r]       = top.score;
        node_slot[r]        = top.cand_rank;
        out->num_nodes      = r + 1;
        push_children(r, static_cast<uint32_t>(top.depth) + 1u);
    }

    return schedule_tree32_gdn(out, kTreeKeepAuto);
}

// ---------------------------------------------------------------------------------------------------------------
// Prediction Carry state machine (SoloSpec §3.3)
// ---------------------------------------------------------------------------------------------------------------
void carry_reset(SoloSpecCarryBlock* blk, uint32_t block_size, uint32_t carry_k, int32_t mask_token_id) noexcept {
    if (blk == nullptr) return;
    std::memset(blk, 0, sizeof(SoloSpecCarryBlock));
    blk->block_size    = std::clamp<uint32_t>(block_size, 2u, kSoloSpecMaxBlock);
    blk->carry_k       = std::min<uint32_t>(carry_k, kSoloSpecMaxCarryK);
    blk->mask_token_id = mask_token_id;
    for (uint32_t r = 0; r < kSoloSpecMaxBlock; ++r) {
        blk->rows[r].k_valid     = 0u;
        blk->rows[r].fallback_id = mask_token_id;
    }
}

void compute_carry_source_nodes(const TreePlan32& plan, const TreeVerdict32& verdict, uint32_t block_size,
                                int32_t* out_src_node) noexcept {
    const uint32_t B = std::clamp<uint32_t>(block_size, 2u, kSoloSpecMaxBlock);
    for (uint32_t j = 0; j < B; ++j) out_src_node[j] = -1;
    if (verdict.win_end_node < 0 || verdict.win_end_node >= plan.num_nodes) return;

    // Follow the highest-priority (lowest-index) rejected suffix starting from `win_end_node`:
    //   win_end_node evaluated the distribution for position `m + 1` (= next_anchor, already committed).
    //   Its first child `c1` (if any) was evaluated conditioned on a rejected hypothesis at depth m+1, and its
    //   verifier distribution estimates position `m + 2` => next draft row j = 1! Continue descending first-child.
    int32_t cur = verdict.win_end_node;
    for (uint32_t j = 1u; j < B; ++j) {
        int32_t next_child = -1;
        for (int32_t r = cur + 1; r < plan.num_nodes; ++r) {
            if (static_cast<int32_t>(plan.parent[r]) == cur) {
                next_child = r;
                break;
            }
        }
        if (next_child < 0) break;
        out_src_node[j] = next_child;
        cur             = next_child;
    }
}

void carry_update_from_verify(SoloSpecCarryBlock* blk, int32_t next_anchor, uint32_t num_verify_rows,
                              const int32_t* carry_src_node, const int32_t* verify_topk_ids,
                              const float* verify_topk_probs, uint32_t carry_k) noexcept {
    if (blk == nullptr) return;
    const uint32_t B = std::clamp<uint32_t>(blk->block_size, 2u, kSoloSpecMaxBlock);
    const uint32_t K = std::min<uint32_t>(carry_k, std::min<uint32_t>(blk->carry_k, kSoloSpecMaxCarryK));

    // Row 0 is ALWAYS the exact pending committed token.
    blk->rows[0].k_valid     = 0u;
    blk->rows[0].fallback_id = next_anchor;
    for (uint32_t i = 0; i < kSoloSpecMaxCarryK; ++i) {
        blk->rows[0].ids[i]   = -1;
        blk->rows[0].probs[i] = 0.0f;
    }

    for (uint32_t j = 1u; j < B; ++j) {
        SoloSpecCarryRow& dst = blk->rows[j];
        dst.k_valid           = 0u;
        dst.fallback_id       = blk->mask_token_id;
        for (uint32_t i = 0; i < kSoloSpecMaxCarryK; ++i) {
            dst.ids[i]   = -1;
            dst.probs[i] = 0.0f;
        }
        if (K == 0u || carry_src_node == nullptr || verify_topk_ids == nullptr || verify_topk_probs == nullptr) {
            continue;
        }
        const int32_t src = carry_src_node[j];
        if (src < 0 || static_cast<uint32_t>(src) >= num_verify_rows) continue;

        const int32_t* s_ids   = verify_topk_ids + size_t(src) * carry_k;
        const float*   s_probs = verify_topk_probs + size_t(src) * carry_k;
        float          sum     = 0.0f;
        uint32_t       cnt     = 0u;
        for (uint32_t i = 0; i < K; ++i) {
            if (s_ids[i] >= 0 && std::isfinite(s_probs[i]) && s_probs[i] > 0.0f) {
                dst.ids[cnt]   = s_ids[i];
                dst.probs[cnt] = s_probs[i];
                sum           += s_probs[i];
                ++cnt;
            }
        }
        if (cnt > 0u && sum > 1e-12f) {
            const float inv = 1.0f / sum;
            for (uint32_t i = 0; i < cnt; ++i) dst.probs[i] *= inv;
            dst.k_valid = cnt;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Block-shared MoE routing CPU reference (Paper App. A.3, Eq. 9)
// ---------------------------------------------------------------------------------------------------------------
bool compute_block_shared_moe_cpu(const float* router_probs, const float* router_bias, uint32_t rows,
                                  uint32_t n_experts, uint32_t k_e, float eta, int32_t* shared_experts,
                                  int32_t* out_ids, float* out_weights) noexcept {
    if (router_probs == nullptr || shared_experts == nullptr || out_ids == nullptr || out_weights == nullptr) {
        return false;
    }
    if (rows == 0u || rows > kSoloSpecMaxBlock || n_experts == 0u || k_e == 0u || k_e > n_experts ||
        k_e > kSoloSpecMaxDraftExp) {
        return false;
    }

    // Depth weights nu_i (Paper App. A.3): 0 for pending row 0, decaying for draft rows 1..rows-1.
    float nu[kSoloSpecMaxBlock] = {};
    float nu_sum                = 0.0f;
    if (rows == 1u) {
        nu[0]  = 1.0f;
        nu_sum = 1.0f;
    } else {
        nu[0] = 0.0f;
        for (uint32_t r = 1u; r < rows; ++r) {
            // Linear decay from 10 down to 1 (exact match for B=8: 10,8,7,6,5,4,3; smooth for B=16/32).
            const float w = (rows <= 8u)
                                ? ((r == 1u) ? 10.0f : static_cast<float>(10u - r))
                                : std::max(1.0f, 10.0f - 9.0f * static_cast<float>(r - 1u) /
                                                             static_cast<float>(rows - 2u));
            nu[r]   = w;
            nu_sum += w;
        }
    }

    // Compute pooled scores s_e = sum_i nu_i rho_{i,e} / sum_i nu_i + b_e.
    std::vector<float> scores(n_experts, 0.0f);
    const float        inv_nu = (nu_sum > 0.0f) ? (1.0f / nu_sum) : 0.0f;
    for (uint32_t e = 0; e < n_experts; ++e) {
        float acc = 0.0f;
        for (uint32_t r = 0; r < rows; ++r) {
            acc += nu[r] * router_probs[size_t(r) * n_experts + e];
        }
        scores[e] = acc * inv_nu + (router_bias != nullptr ? router_bias[e] : 0.0f);
    }

    // Reserve priority delta_e (Paper App. A.3):
    //   top-2 of draft row 1, top-2 of pending row 0, top-1 of draft row 2, top-1 of draft row 3 (capped by k_e).
    std::vector<uint8_t> chosen(n_experts, 0u);
    uint32_t             n_sel = 0u;

    auto add_top_of_row = [&](uint32_t r, uint32_t take) {
        if (r >= rows || n_sel >= k_e) return;
        const float* rp = router_probs + size_t(r) * n_experts;
        for (uint32_t t = 0; t < take && n_sel < k_e; ++t) {
            int32_t best_e = -1;
            float   best_v = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < n_experts; ++e) {
                if (chosen[e] != 0u) continue;
                const float v = rp[e] + (router_bias != nullptr ? router_bias[e] : 0.0f);
                if (v > best_v) {
                    best_v = v;
                    best_e = static_cast<int32_t>(e);
                }
            }
            if (best_e >= 0) {
                chosen[static_cast<uint32_t>(best_e)] = 1u;
                shared_experts[n_sel++]               = best_e;
            }
        }
    };

    if (rows >= 2u) add_top_of_row(1u, 2u);
    add_top_of_row(0u, 2u);
    if (rows >= 3u) add_top_of_row(2u, 1u);
    if (rows >= 4u) add_top_of_row(3u, 1u);

    // Fill remaining slots from pooled score s_e.
    while (n_sel < k_e) {
        int32_t best_e = -1;
        float   best_s = -std::numeric_limits<float>::infinity();
        for (uint32_t e = 0; e < n_experts; ++e) {
            if (chosen[e] != 0u) continue;
            if (scores[e] > best_s) {
                best_s = scores[e];
                best_e = static_cast<int32_t>(e);
            }
        }
        if (best_e < 0) return false;
        chosen[static_cast<uint32_t>(best_e)] = 1u;
        shared_experts[n_sel++]               = best_e;
    }

    // Sort shared_experts ascending for deterministic memory access order.
    std::sort(shared_experts, shared_experts + k_e);

    // Per-row gate renormalization: rho_tilde_{i,e} = rho_{i,e}^eta / sum_{e' in S} rho_{i,e'}^eta.
    const float p_eta = (eta > 0.0f) ? eta : 1.0f;
    for (uint32_t r = 0; r < rows; ++r) {
        const float* rp   = router_probs + size_t(r) * n_experts;
        int32_t*     rids = out_ids + size_t(r) * k_e;
        float*       rw   = out_weights + size_t(r) * k_e;
        float        sum  = 0.0f;
        for (uint32_t j = 0; j < k_e; ++j) {
            rids[j]       = shared_experts[j];
            const float p = std::max(0.0f, rp[shared_experts[j]]);
            const float v = (p > 0.0f) ? std::pow(p, p_eta) : 0.0f;
            rw[j]         = v;
            sum          += v;
        }
        if (sum > 1e-12f) {
            const float inv = 1.0f / sum;
            for (uint32_t j = 0; j < k_e; ++j) rw[j] *= inv;
        } else {
            const float eq = 1.0f / static_cast<float>(k_e);
            for (uint32_t j = 0; j < k_e; ++j) rw[j] = eq;
        }
    }
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Minimal strict safetensors header parser (zero external JSON dependencies)
// ---------------------------------------------------------------------------------------------------------------
namespace {

struct JsonCur {
    const char* p;
    const char* end;

    void skip_ws() noexcept {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }
    bool consume(char ch) noexcept {
        skip_ws();
        if (p < end && *p == ch) {
            ++p;
            return true;
        }
        return false;
    }
    bool parse_string(std::string* out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out->clear();
        while (p < end) {
            const char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                const char e = *p++;
                switch (e) {
                    case '"':  out->push_back('"'); break;
                    case '\\': out->push_back('\\'); break;
                    case '/':  out->push_back('/'); break;
                    case 'b':  out->push_back('\b'); break;
                    case 'f':  out->push_back('\f'); break;
                    case 'n':  out->push_back('\n'); break;
                    case 'r':  out->push_back('\r'); break;
                    case 't':  out->push_back('\t'); break;
                    default:   return false;
                }
            } else {
                out->push_back(c);
            }
        }
        return false;
    }
    bool parse_u64(uint64_t* out) noexcept {
        skip_ws();
        if (p >= end || *p < '0' || *p > '9') return false;
        uint64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            const uint64_t d = static_cast<uint64_t>(*p++ - '0');
            if (v > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
            v = v * 10ull + d;
        }
        *out = v;
        return true;
    }
    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        if (*p == '"') {
            std::string dummy;
            return parse_string(&dummy);
        }
        if (*p == '{') {
            ++p;
            if (consume('}')) return true;
            for (;;) {
                std::string k;
                if (!parse_string(&k) || !consume(':') || !skip_value()) return false;
                if (consume('}')) return true;
                if (!consume(',')) return false;
            }
        }
        if (*p == '[') {
            ++p;
            if (consume(']')) return true;
            for (;;) {
                if (!skip_value()) return false;
                if (consume(']')) return true;
                if (!consume(',')) return false;
            }
        }
        // number / bool / null
        while (p < end && *p != ',' && *p != '}' && *p != ']' && *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            ++p;
        }
        return true;
    }
};

} // namespace

Status parse_safetensors_header(std::span<const uint8_t> file_prefix, uint64_t total_file_bytes,
                                uint64_t* out_data_offset, std::vector<SafetensorsEntry>* out_entries) {
    if (out_data_offset == nullptr || out_entries == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "safetensors: null out pointer");
    }
    out_entries->clear();
    if (file_prefix.size() < 8u || total_file_bytes < 8u) {
        return Status::Err(ErrorCode::FormatError, "safetensors: file smaller than 8-byte header");
    }
    uint64_t hlen = 0;
    std::memcpy(&hlen, file_prefix.data(), sizeof(uint64_t));
    if (hlen == 0u || hlen > (64ull << 20u) || 8ull + hlen > total_file_bytes) {
        return Status::Err(ErrorCode::FormatError, "safetensors: invalid header length");
    }
    if (file_prefix.size() < 8ull + hlen) {
        return Status::Err(ErrorCode::FormatError, "safetensors: prefix shorter than header");
    }
    const uint64_t data_off   = 8ull + hlen;
    const uint64_t data_bytes = total_file_bytes - data_off;

    JsonCur cur{reinterpret_cast<const char*>(file_prefix.data() + 8u),
                reinterpret_cast<const char*>(file_prefix.data() + 8u + hlen)};
    if (!cur.consume('{')) {
        return Status::Err(ErrorCode::FormatError, "safetensors: header must be a JSON object");
    }
    if (!cur.consume('}')) {
        for (;;) {
            std::string key;
            if (!cur.parse_string(&key) || !cur.consume(':')) {
                return Status::Err(ErrorCode::FormatError, "safetensors: malformed top-level key");
            }
            if (key == "__metadata__") {
                if (!cur.skip_value()) {
                    return Status::Err(ErrorCode::FormatError, "safetensors: malformed __metadata__");
                }
            } else {
                if (!cur.consume('{')) {
                    return Status::Err(ErrorCode::FormatError, "safetensors: tensor entry must be an object");
                }
                SafetensorsEntry e{};
                e.name         = std::move(key);
                bool has_dtype = false, has_shape = false, has_off = false;
                if (!cur.consume('}')) {
                    for (;;) {
                        std::string fk;
                        if (!cur.parse_string(&fk) || !cur.consume(':')) {
                            return Status::Err(ErrorCode::FormatError, "safetensors: malformed tensor field");
                        }
                        if (fk == "dtype") {
                            if (!cur.parse_string(&e.dtype)) {
                                return Status::Err(ErrorCode::FormatError, "safetensors: malformed dtype");
                            }
                            has_dtype = true;
                        } else if (fk == "shape") {
                            if (!cur.consume('[')) {
                                return Status::Err(ErrorCode::FormatError, "safetensors: malformed shape");
                            }
                            if (!cur.consume(']')) {
                                for (;;) {
                                    uint64_t dim = 0;
                                    if (!cur.parse_u64(&dim)) {
                                        return Status::Err(ErrorCode::FormatError, "safetensors: malformed shape dim");
                                    }
                                    e.shape.push_back(dim);
                                    if (cur.consume(']')) break;
                                    if (!cur.consume(',')) {
                                        return Status::Err(ErrorCode::FormatError, "safetensors: malformed shape array");
                                    }
                                }
                            }
                            has_shape = true;
                        } else if (fk == "data_offsets") {
                            if (!cur.consume('[') || !cur.parse_u64(&e.data_begin) || !cur.consume(',') ||
                                !cur.parse_u64(&e.data_end) || !cur.consume(']')) {
                                return Status::Err(ErrorCode::FormatError, "safetensors: malformed data_offsets");
                            }
                            has_off = true;
                        } else {
                            if (!cur.skip_value()) {
                                return Status::Err(ErrorCode::FormatError, "safetensors: malformed extra field");
                            }
                        }
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) {
                            return Status::Err(ErrorCode::FormatError, "safetensors: expected ',' in tensor object");
                        }
                    }
                }
                if (!has_dtype || !has_shape || !has_off) {
                    return Status::Err(ErrorCode::FormatError, "safetensors: incomplete tensor entry: " + e.name);
                }
                if (e.data_end < e.data_begin || e.data_end > data_bytes) {
                    return Status::Err(ErrorCode::FormatError, "safetensors: out-of-bounds offsets for " + e.name);
                }
                out_entries->push_back(std::move(e));
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                return Status::Err(ErrorCode::FormatError, "safetensors: expected ',' at top level");
            }
        }
    }
    *out_data_offset = data_off;
    return Status::Ok();
}

} // namespace solospec_detail

// ---------------------------------------------------------------------------------------------------------------
// Qwen4SoloSpecAdapter implementation (safetensors loader + TP=1/TP=2 sharding + synthetic builder)
// ---------------------------------------------------------------------------------------------------------------
Qwen4SoloSpecAdapter::Qwen4SoloSpecAdapter()  = default;
Qwen4SoloSpecAdapter::~Qwen4SoloSpecAdapter() = default;

namespace {

enum class LoraShardKind : uint8_t {
    ColContiguous = 0, // A replicated [r, K], B row-sliced [N_local, r] at offset r_rank * N_local
    ColGdnQkv     = 1, // A replicated [r, D], B row-sliced in 3 segments (q, k, v) matching qwen4_tp.hpp
    RowContiguous = 2, // A col-sliced [r, K_local] at offset r_rank * K_local, B replicated [D, r]
};

Status read_file_bytes(const std::filesystem::path& path, std::vector<uint8_t>* out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return Status::Err(ErrorCode::IoError, "solospec: failed to open " + path.string());
    const std::streamsize sz = f.tellg();
    if (sz < 0) return Status::Err(ErrorCode::IoError, "solospec: tellg failed for " + path.string());
    f.seekg(0, std::ios::beg);
    out->resize(static_cast<size_t>(sz));
    if (sz > 0 && !f.read(reinterpret_cast<char*>(out->data()), sz)) {
        return Status::Err(ErrorCode::IoError, "solospec: read failed for " + path.string());
    }
    return Status::Ok();
}

// Convert a raw safetensors payload (BF16 or F32) to host BF16 [rows, cols].
Status decode_matrix_bf16(const uint8_t* data, const solospec_detail::SafetensorsEntry& e, uint64_t expected_rows,
                          uint64_t expected_cols, std::vector<uint16_t>* out) {
    if (e.shape.size() != 2u || e.shape[0] != expected_rows || e.shape[1] != expected_cols) {
        return Status::Err(ErrorCode::FormatError,
                           "solospec: tensor " + e.name + " has unexpected shape (expected [" +
                               std::to_string(expected_rows) + ", " + std::to_string(expected_cols) + "])");
    }
    const uint64_t n = expected_rows * expected_cols;
    out->resize(static_cast<size_t>(n));
    const uint64_t bytes = e.data_end - e.data_begin;
    if (e.dtype == "BF16") {
        if (bytes != n * 2ull) return Status::Err(ErrorCode::FormatError, "solospec: bad BF16 byte size: " + e.name);
        std::memcpy(out->data(), data + e.data_begin, static_cast<size_t>(bytes));
        return Status::Ok();
    }
    if (e.dtype == "F32") {
        if (bytes != n * 4ull) return Status::Err(ErrorCode::FormatError, "solospec: bad F32 byte size: " + e.name);
        const auto* src = reinterpret_cast<const float*>(data + e.data_begin);
        for (uint64_t i = 0; i < n; ++i) (*out)[static_cast<size_t>(i)] = f32_to_bf16_rne(src[i]);
        return Status::Ok();
    }
    return Status::Err(ErrorCode::FormatError, "solospec: unsupported LoRA dtype '" + e.dtype + "' for " + e.name);
}

Status upload_bf16_matrix(CudaDevice& dev, CudaStream& stream, const std::vector<uint16_t>& host,
                          std::vector<CudaBuffer>* owned, uint64_t* total_bytes, BufferView* out) {
    const uint64_t bytes = static_cast<uint64_t>(host.size()) * sizeof(uint16_t);
    CudaBuffer     buf;
    Status         st = dev.alloc_device(bytes, 256u, &buf);
    if (!st.ok()) return st;
    st = stream.copy_h2d_async(buf.view(), host.data(), bytes);
    if (!st.ok()) return st;
    *out          = buf.view();
    *total_bytes += bytes;
    owned->push_back(std::move(buf));
    return Status::Ok();
}

// Shard BF16 [N_full, K_full] according to TP contract and upload A / B for one projection.
Status upload_lora_pair(CudaDevice& dev, CudaStream& stream, const std::vector<uint16_t>& full_a,
                        const std::vector<uint16_t>& full_b, uint32_t rank, uint32_t n_full, uint32_t k_full,
                        float scale, LoraShardKind kind, const Qwen4Config& mc, uint32_t tp_size, uint32_t tp_rank,
                        std::vector<CudaBuffer>* owned, uint64_t* total_bytes, SoloSpecLoraProj* out) {
    std::vector<uint16_t> local_a;
    std::vector<uint16_t> local_b;
    uint32_t              n_local = n_full;
    uint32_t              k_local = k_full;

    if (tp_size <= 1u) {
        local_a = full_a;
        local_b = full_b;
    } else if (kind == LoraShardKind::ColContiguous) {
        if ((n_full % tp_size) != 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: TP col-parallel N not divisible by tp_size");
        }
        n_local          = n_full / tp_size;
        const uint32_t o = tp_rank * n_local;
        local_a          = full_a;
        local_b.resize(static_cast<size_t>(n_local) * rank);
        std::memcpy(local_b.data(), full_b.data() + static_cast<size_t>(o) * rank,
                    static_cast<size_t>(n_local) * rank * sizeof(uint16_t));
    } else if (kind == LoraShardKind::ColGdnQkv) {
        // 3-segment slice matching qwen4_tp.hpp: q [Hk*128], k [Hk*128], v [Hv*128].
        const uint32_t q_full = mc.lin_k_heads * kGdnHeadDim;
        const uint32_t k_full_seg = mc.lin_k_heads * kGdnHeadDim;
        const uint32_t v_full = mc.lin_v_heads * kGdnHeadDim;
        if (q_full + k_full_seg + v_full != n_full || (mc.lin_k_heads % tp_size) != 0u ||
            (mc.lin_v_heads % tp_size) != 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: GDN qkv shape incompatible with TP");
        }
        const uint32_t ql = q_full / tp_size;
        const uint32_t kl = k_full_seg / tp_size;
        const uint32_t vl = v_full / tp_size;
        n_local           = ql + kl + vl;
        local_a           = full_a;
        local_b.resize(static_cast<size_t>(n_local) * rank);
        const size_t row_elems = rank;
        std::memcpy(local_b.data(), full_b.data() + size_t(tp_rank * ql) * row_elems,
                    size_t(ql) * row_elems * sizeof(uint16_t));
        std::memcpy(local_b.data() + size_t(ql) * row_elems,
                    full_b.data() + size_t(q_full + tp_rank * kl) * row_elems,
                    size_t(kl) * row_elems * sizeof(uint16_t));
        std::memcpy(local_b.data() + size_t(ql + kl) * row_elems,
                    full_b.data() + size_t(q_full + k_full_seg + tp_rank * vl) * row_elems,
                    size_t(vl) * row_elems * sizeof(uint16_t));
    } else { // RowContiguous: shard A along K columns, replicate B [D, r]
        if ((k_full % tp_size) != 0u) {
            return Status::Err(ErrorCode::InvalidArgument, "solospec: TP row-parallel K not divisible by tp_size");
        }
        k_local          = k_full / tp_size;
        const uint32_t o = tp_rank * k_local;
        local_a.resize(static_cast<size_t>(rank) * k_local);
        for (uint32_t r = 0; r < rank; ++r) {
            std::memcpy(local_a.data() + size_t(r) * k_local, full_a.data() + size_t(r) * k_full + o,
                        size_t(k_local) * sizeof(uint16_t));
        }
        local_b = full_b;
    }

    BufferView va{}, vb{};
    Status     st = upload_bf16_matrix(dev, stream, local_a, owned, total_bytes, &va);
    if (!st.ok()) return st;
    st = upload_bf16_matrix(dev, stream, local_b, owned, total_bytes, &vb);
    if (!st.ok()) return st;
    out->a     = va;
    out->b     = vb;
    out->rank  = rank;
    out->n_out = n_local;
    out->k_in  = k_local;
    out->scale = scale;
    return Status::Ok();
}

} // namespace

Status Qwen4SoloSpecAdapter::load(CudaDevice& device, CudaStream& stream, const std::string& adapter_dir,
                                  const Qwen4Config& mc, uint32_t tp_size, uint32_t tp_rank,
                                  std::unique_ptr<Qwen4SoloSpecAdapter>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "solospec::load: null out");
    out->reset();
    if (adapter_dir.empty()) {
        return Status::Err(ErrorCode::InvalidArgument, "solospec::load: empty adapter directory");
    }
    namespace fs = std::filesystem;
    const fs::path dir(adapter_dir);
    const fs::path weights_path = dir / "adapter_model.safetensors";
    if (!fs::exists(weights_path)) {
        return Status::Err(ErrorCode::IoError, "solospec::load: missing " + weights_path.string());
    }

    auto ad = std::unique_ptr<Qwen4SoloSpecAdapter>(new Qwen4SoloSpecAdapter());

    // Optional adapter_config.json (PEFT standard: r, lora_alpha).
    const fs::path acfg_path = dir / "adapter_config.json";
    if (fs::exists(acfg_path)) {
        std::vector<uint8_t> raw;
        Status               st = read_file_bytes(acfg_path, &raw);
        if (!st.ok()) return st;
        format::JsonMeta jm;
        st = format::JsonMeta::parse(std::string(reinterpret_cast<const char*>(raw.data()), raw.size()), &jm);
        if (!st.ok()) return st;
        uint64_t r_val = 0;
        if (jm.has("/r") && jm.get_u64("/r", &r_val).ok() && r_val > 0u) {
            ad->cfg_.rank = static_cast<uint32_t>(r_val);
        }
        double alpha_val = 0.0;
        if (jm.has("/lora_alpha") && jm.get_double("/lora_alpha", &alpha_val).ok()) {
            ad->cfg_.lora_alpha = static_cast<float>(alpha_val);
        } else {
            ad->cfg_.lora_alpha = 2.0f * static_cast<float>(ad->cfg_.rank);
        }
    }

    // Optional solospec_config.json (block_size, tree_nodes, carry_top_k, draft_experts, mask_token_id, zero_draft_ple).
    const fs::path scfg_path = dir / "solospec_config.json";
    if (fs::exists(scfg_path)) {
        std::vector<uint8_t> raw;
        Status               st = read_file_bytes(scfg_path, &raw);
        if (!st.ok()) return st;
        format::JsonMeta jm;
        st = format::JsonMeta::parse(std::string(reinterpret_cast<const char*>(raw.data()), raw.size()), &jm);
        if (!st.ok()) return st;
        uint64_t u = 0;
        int64_t  i = 0;
        bool     b = false;
        if (jm.has("/block_size") && jm.get_u64("/block_size", &u).ok()) ad->cfg_.block_size = static_cast<uint32_t>(u);
        if (jm.has("/tree_nodes") && jm.get_u64("/tree_nodes", &u).ok()) ad->cfg_.tree_nodes = static_cast<uint32_t>(u);
        if (jm.has("/carry_top_k") && jm.get_u64("/carry_top_k", &u).ok())
            ad->cfg_.carry_top_k = static_cast<uint32_t>(u);
        if (jm.has("/draft_experts") && jm.get_u64("/draft_experts", &u).ok())
            ad->cfg_.draft_experts = static_cast<uint32_t>(u);
        if (jm.has("/mask_token_id") && jm.get_i64("/mask_token_id", &i).ok())
            ad->cfg_.mask_token_id = static_cast<int32_t>(i);
        if (jm.has("/zero_draft_ple") && jm.get_bool("/zero_draft_ple", &b).ok()) ad->cfg_.zero_draft_ple = b;
        if (jm.has("/one_pass") && jm.get_bool("/one_pass", &b).ok()) ad->cfg_.one_pass_trained = b;
    }

    // Read safetensors file (adapter is compact: ~120-500 MiB).
    std::vector<uint8_t> st_bytes;
    Status               st = read_file_bytes(weights_path, &st_bytes);
    if (!st.ok()) return st;
    uint64_t                                      data_off = 0;
    std::vector<solospec_detail::SafetensorsEntry> entries;
    st = solospec_detail::parse_safetensors_header(st_bytes, st_bytes.size(), &data_off, &entries);
    if (!st.ok()) return st;

    std::unordered_map<std::string, const solospec_detail::SafetensorsEntry*> by_name;
    by_name.reserve(entries.size() * 2u);
    for (const auto& e : entries) by_name[e.name] = &e;

    const uint8_t* data_base = st_bytes.data() + data_off;
    const uint32_t D         = mc.hidden;
    const uint32_t Hq        = mc.num_heads;
    const uint32_t Hk        = mc.num_kv_heads;
    const uint32_t hd        = mc.head_dim;
    const uint32_t C_gdn     = mc.gdn_conv_dim();
    const uint32_t Hv128     = mc.lin_v_heads * kGdnHeadDim;

    ad->layers_.resize(mc.num_layers);
    uint32_t loaded_projs = 0u;

    auto find_ab = [&](uint32_t l, const char* mod, const char* proj,
                       const solospec_detail::SafetensorsEntry** out_a,
                       const solospec_detail::SafetensorsEntry** out_b) -> bool {
        const std::string prefixes[] = {
            "base_model.model.model.layers." + std::to_string(l) + "." + mod + "." + proj,
            "model.layers." + std::to_string(l) + "." + mod + "." + proj,
            "layers." + std::to_string(l) + "." + mod + "." + proj,
        };
        for (const auto& base : prefixes) {
            const auto ia = by_name.find(base + ".lora_A.weight");
            const auto ib = by_name.find(base + ".lora_B.weight");
            if (ia != by_name.end() && ib != by_name.end()) {
                *out_a = ia->second;
                *out_b = ib->second;
                return true;
            }
            const auto ia2 = by_name.find(base + ".lora_A.default.weight");
            const auto ib2 = by_name.find(base + ".lora_B.default.weight");
            if (ia2 != by_name.end() && ib2 != by_name.end()) {
                *out_a = ia2->second;
                *out_b = ib2->second;
                return true;
            }
        }
        return false;
    };

    auto try_load_proj = [&](uint32_t l, const char* mod, const char* proj, uint32_t n_full, uint32_t k_full,
                             LoraShardKind kind, SoloSpecLoraProj* dst) -> Status {
        const solospec_detail::SafetensorsEntry* ea = nullptr;
        const solospec_detail::SafetensorsEntry* eb = nullptr;
        if (!find_ab(l, mod, proj, &ea, &eb)) return Status::Ok();
        if (ea->shape.size() != 2u || eb->shape.size() != 2u || ea->shape[0] != eb->shape[1]) {
            return Status::Err(ErrorCode::FormatError, "solospec: mismatched LoRA A/B rank on " + ea->name);
        }
        const uint32_t        r     = static_cast<uint32_t>(ea->shape[0]);
        const float           scale = (ad->cfg_.rank > 0u) ? (ad->cfg_.lora_alpha / static_cast<float>(r)) : 2.0f;
        std::vector<uint16_t> fa, fb;
        Status                s = decode_matrix_bf16(data_base, *ea, r, k_full, &fa);
        if (!s.ok()) return s;
        s = decode_matrix_bf16(data_base, *eb, n_full, r, &fb);
        if (!s.ok()) return s;
        s = upload_lora_pair(device, stream, fa, fb, r, n_full, k_full, scale, kind, mc, tp_size, tp_rank, &ad->owned_,
                             &ad->device_bytes_, dst);
        if (!s.ok()) return s;
        if (r > ad->max_rank_) ad->max_rank_ = r;
        ++loaded_projs;
        return Status::Ok();
    };

    for (uint32_t l = 0; l < mc.num_layers; ++l) {
        SoloSpecLayerLora& L = ad->layers_[l];
        L.full               = mc.is_full[l] != 0u;
        if (L.full) {
            st = try_load_proj(l, "self_attn", "q_proj", 2u * Hq * hd, D, LoraShardKind::ColContiguous, &L.q);
            if (!st.ok()) return st;
            st = try_load_proj(l, "self_attn", "k_proj", Hk * hd, D, LoraShardKind::ColContiguous, &L.k);
            if (!st.ok()) return st;
            st = try_load_proj(l, "self_attn", "v_proj", Hk * hd, D, LoraShardKind::ColContiguous, &L.v);
            if (!st.ok()) return st;
            st = try_load_proj(l, "self_attn", "o_proj", D, Hq * hd, LoraShardKind::RowContiguous, &L.o);
            if (!st.ok()) return st;
        } else {
            st = try_load_proj(l, "linear_attn", "in_proj_qkv", C_gdn, D, LoraShardKind::ColGdnQkv, &L.qkv);
            if (!st.ok()) return st;
            st = try_load_proj(l, "linear_attn", "in_proj_z", Hv128, D, LoraShardKind::ColContiguous, &L.z);
            if (!st.ok()) return st;
            st = try_load_proj(l, "linear_attn", "out_proj", D, Hv128, LoraShardKind::RowContiguous, &L.out);
            if (!st.ok()) return st;
        }
    }

    if (loaded_projs == 0u) {
        return Status::Err(ErrorCode::FormatError,
                           "solospec::load: found 0 matching Qwen4 LoRA projections in " + weights_path.string());
    }
    st = stream.synchronize();
    if (!st.ok()) return st;
    *out = std::move(ad);
    return Status::Ok();
}

Status Qwen4SoloSpecAdapter::create_synthetic(CudaDevice& device, CudaStream& stream, const Qwen4Config& mc,
                                              uint32_t rank, float alpha, uint32_t tp_size, uint32_t tp_rank,
                                              uint64_t seed, std::unique_ptr<Qwen4SoloSpecAdapter>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "solospec::create_synthetic: null out");
    if (rank == 0u) return Status::Err(ErrorCode::InvalidArgument, "solospec::create_synthetic: rank must be > 0");
    out->reset();

    auto ad             = std::unique_ptr<Qwen4SoloSpecAdapter>(new Qwen4SoloSpecAdapter());
    ad->cfg_.rank       = rank;
    ad->cfg_.lora_alpha = alpha;
    ad->max_rank_       = rank;
    ad->layers_.resize(mc.num_layers);

    const float    scale = alpha / static_cast<float>(rank);
    const uint32_t D     = mc.hidden;
    const uint32_t Hq    = mc.num_heads;
    const uint32_t Hk    = mc.num_kv_heads;
    const uint32_t hd    = mc.head_dim;
    const uint32_t C_gdn = mc.gdn_conv_dim();
    const uint32_t Hv128 = mc.lin_v_heads * kGdnHeadDim;

    uint64_t rng = seed ^ 0x534F4C4F53504543ULL;
    auto fill_small = [&](uint32_t rows, uint32_t cols, std::vector<uint16_t>* dst) {
        dst->resize(size_t(rows) * cols);
        const float mag = 0.01f / std::sqrt(static_cast<float>(cols));
        for (size_t i = 0; i < dst->size(); ++i) {
            const uint64_t r = solospec_detail::splitmix64_step(rng);
            const float    u = (static_cast<float>(r & 0xFFFFu) / 32767.5f) - 1.0f;
            (*dst)[i]        = solospec_detail::f32_to_bf16_local(u * mag);
        }
    };

    auto make_proj = [&](uint32_t n_full, uint32_t k_full, LoraShardKind kind, SoloSpecLoraProj* dst) -> Status {
        std::vector<uint16_t> fa, fb;
        fill_small(rank, k_full, &fa);
        fill_small(n_full, rank, &fb);
        return upload_lora_pair(device, stream, fa, fb, rank, n_full, k_full, scale, kind, mc, tp_size, tp_rank,
                                &ad->owned_, &ad->device_bytes_, dst);
    };

    for (uint32_t l = 0; l < mc.num_layers; ++l) {
        SoloSpecLayerLora& L = ad->layers_[l];
        L.full               = mc.is_full[l] != 0u;
        Status st;
        if (L.full) {
            st = make_proj(2u * Hq * hd, D, LoraShardKind::ColContiguous, &L.q);
            if (!st.ok()) return st;
            st = make_proj(Hk * hd, D, LoraShardKind::ColContiguous, &L.k);
            if (!st.ok()) return st;
            st = make_proj(Hk * hd, D, LoraShardKind::ColContiguous, &L.v);
            if (!st.ok()) return st;
            st = make_proj(D, Hq * hd, LoraShardKind::RowContiguous, &L.o);
            if (!st.ok()) return st;
        } else {
            st = make_proj(C_gdn, D, LoraShardKind::ColGdnQkv, &L.qkv);
            if (!st.ok()) return st;
            st = make_proj(Hv128, D, LoraShardKind::ColContiguous, &L.z);
            if (!st.ok()) return st;
            st = make_proj(D, Hv128, LoraShardKind::RowContiguous, &L.out);
            if (!st.ok()) return st;
        }
    }

    const Status st = stream.synchronize();
    if (!st.ok()) return st;
    *out = std::move(ad);
    return Status::Ok();
}

} // namespace stator::qwen4
