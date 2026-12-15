// src/models/qwen4/qwen4_tree_spec.cpp — v23 tree speculation host side (see qwen4_tree_spec.hpp).
//
// Pure, deterministic, allocation-free: every routine works on fixed-capacity stack arrays (R <= 8). No floating
// point other than the builder's probability comparisons. The device kernels live in kernels/qw4_tree_spec_exact.cu.

#include "qwen4_tree_spec.hpp"

#include <cstdlib>
#include <cstring>

namespace stator::qwen4 {

namespace {

constexpr int32_t kN = static_cast<int32_t>(kTreeMaxNodes);

// Anchor-only plan (the safe fallback of every failing constructor).
void tree_reset(TreePlan* p, int32_t anchor) noexcept {
    std::memset(p, 0, sizeof(TreePlan));
    p->num_nodes = 1;
    p->keep_node = -1;
    for (int32_t i = 0; i < kN; ++i) {
        p->token_ids[i] = kTreeVerdictPad;
        p->parent[i]    = -1;
    }
    p->token_ids[0]   = anchor;
    p->draft_probs[0] = 1.0f;
    p->anc_mask[0]    = 1u;
    p->gdn_order[0]   = 0u;
    p->gdn_load[0]    = kTreeSlotBase;
}

// Derive depth / anc_mask / num_children / max_depth / branched flag from parent[0..R-1]. False on bad topology.
bool tree_derive(TreePlan* p) noexcept {
    const int32_t R = p->num_nodes;
    if (R < 1 || R > kN || p->parent[0] != -1) {
        return false;
    }
    p->depth[0]        = 0u;
    p->anc_mask[0]     = 1u;
    p->max_depth       = 0;
    p->flags          &= ~kTreeFlagBranched;
    for (int32_t i = 0; i < kN; ++i) {
        p->num_children[i] = 0u;
    }
    for (int32_t r = 1; r < R; ++r) {
        const int32_t par = static_cast<int32_t>(p->parent[r]);
        if (par < 0 || par >= r) {
            return false;
        }
        p->depth[r]    = static_cast<uint8_t>(p->depth[par] + 1u);
        p->anc_mask[r] = static_cast<uint8_t>(p->anc_mask[par] | (1u << static_cast<uint32_t>(r)));
        p->num_children[par] = static_cast<uint8_t>(p->num_children[par] + 1u);
        if (static_cast<int32_t>(p->depth[r]) > p->max_depth) {
            p->max_depth = static_cast<int32_t>(p->depth[r]);
        }
    }
    for (int32_t r = R; r < kN; ++r) {
        p->parent[r]   = -1;
        p->depth[r]    = 0u;
        p->anc_mask[r] = 0u;
    }
    for (int32_t r = 0; r < R; ++r) {
        if (p->num_children[r] >= 2) {
            p->flags |= kTreeFlagBranched;
        }
    }
    return true;
}

// ---- GDN DFS schedule ------------------------------------------------------------------------------------------
struct SchedCtx {
    const TreePlan* p;
    uint8_t         keep_path;           // anc_mask of the keep node (0 when none)
    uint8_t         size[kTreeMaxNodes]; // subtree sizes
    uint8_t         order[kTreeMaxNodes];
    uint8_t         load[kTreeMaxNodes];
    uint8_t         save[kTreeMaxNodes];
    uint32_t        n_order;
    uint32_t        free_mask;           // bit k set => scratch slot k free
    uint32_t        live;
    uint32_t        max_live;
    bool            ok;
};

uint8_t slot_id(uint32_t k) noexcept { return static_cast<uint8_t>(kTreeSlotScratch0 + k); }

void sched_visit(SchedCtx& c, int32_t v, uint8_t load_kind) noexcept {
    if (!c.ok) {
        return;
    }
    c.order[c.n_order++] = static_cast<uint8_t>(v);
    c.load[v]            = load_kind;
    c.save[v]            = kTreeSlotNone;

    // Children ordered: non-keep-path children by (subtree size asc, index asc), then the keep-path child last.
    int32_t  kids[kTreeMaxNodes] = {};
    uint32_t nk       = 0;
    int32_t  keep_kid = -1;
    const int32_t R   = c.p->num_nodes;
    for (int32_t r = v + 1; r < R; ++r) {
        if (static_cast<int32_t>(c.p->parent[r]) != v) {
            continue;
        }
        if (((c.keep_path >> static_cast<uint32_t>(r)) & 1u) != 0u) {
            keep_kid = r;
            continue;
        }
        // insertion sort (stable on index because r ascends)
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
    if (nk == 0u) {
        return;
    }
    uint32_t slot = 0u;
    if (nk >= 2u) {
        if (c.free_mask == 0u) {
            c.ok = false;
            return;
        }
        slot = (c.free_mask & 1u) != 0u ? 0u : 1u;
        c.free_mask &= ~(1u << slot);
        ++c.live;
        if (c.live > c.max_live) {
            c.max_live = c.live;
        }
        c.save[v] = slot_id(slot);
    }
    for (uint32_t i = 0; i < nk; ++i) {
        if (i == 0u) {
            sched_visit(c, kids[i], kTreeSlotRegs);
        } else {
            if (i + 1u == nk) {
                // The last child reloads the slot at its start; afterwards the slot is free for its own subtree
                // (every thread reloads before it could store: per-thread state ownership).
                c.free_mask |= 1u << slot;
                --c.live;
            }
            sched_visit(c, kids[i], slot_id(slot));
        }
    }
}

int32_t resolve_keep(const TreePlan& p, int32_t keep) noexcept {
    if (keep == kTreeKeepNone) {
        return -1;
    }
    if (keep >= 0 && keep < p.num_nodes) {
        return keep;
    }
    return tree_plan_main_leaf(p);
}

bool env_flag_set(const char* name) noexcept {
    return parse_no_v23_tree_spec_env(std::getenv(name));
}

// Add node (parent P, token, prob) — caller checked the budget.
int32_t tree_add(TreePlan* p, int32_t par, int32_t tok, float prob) noexcept {
    const int32_t r = p->num_nodes;
    p->parent[r]      = static_cast<int8_t>(par);
    p->token_ids[r]   = tok;
    p->draft_probs[r] = prob;
    p->num_nodes      = r + 1;
    p->num_children[par] = static_cast<uint8_t>(p->num_children[par] + 1u);
    return r;
}

bool has_child_token(const TreePlan& p, int32_t par, int32_t tok) noexcept {
    for (int32_t r = par + 1; r < p.num_nodes; ++r) {
        if (static_cast<int32_t>(p.parent[r]) == par && p.token_ids[r] == tok) {
            return true;
        }
    }
    return false;
}

} // namespace

// ---------------------------------------------------------------------------------------------------------------
// Rollback flag
// ---------------------------------------------------------------------------------------------------------------
bool parse_no_v23_tree_spec_env(const char* v) noexcept {
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

bool tree_spec_v23_enabled() noexcept { return !env_flag_set("STATOR_NO_V23_TREE_SPEC"); }

// ---------------------------------------------------------------------------------------------------------------
// Plans
// ---------------------------------------------------------------------------------------------------------------
int32_t tree_plan_main_leaf(const TreePlan& p) noexcept {
    const int32_t R = (p.num_nodes >= 1 && p.num_nodes <= kN) ? p.num_nodes : 1;
    int32_t cur = 0;
    for (;;) {
        int32_t next = -1;
        for (int32_t r = cur + 1; r < R; ++r) {
            if (static_cast<int32_t>(p.parent[r]) == cur) {
                next = r;
                break;
            }
        }
        if (next < 0) {
            return cur;
        }
        cur = next;
    }
}

bool tree_plan_schedule_gdn(TreePlan* p, int32_t keep_node) noexcept {
    if (p == nullptr || p->num_nodes < 1 || p->num_nodes > kN) {
        return false;
    }
    if (keep_node >= p->num_nodes || keep_node < kTreeKeepNone) {
        return false;
    }
    const int32_t keep = resolve_keep(*p, keep_node);
    SchedCtx c{};
    c.p         = p;
    c.keep_path = keep >= 0 ? p->anc_mask[keep] : uint8_t{0};
    c.free_mask = (1u << kTreeGdnScratchSlots) - 1u;
    c.ok        = true;
    for (int32_t r = p->num_nodes - 1; r >= 0; --r) {
        uint32_t s = 1u;
        for (int32_t k = r + 1; k < p->num_nodes; ++k) {
            if (static_cast<int32_t>(p->parent[k]) == r) {
                s += c.size[k];
            }
        }
        c.size[r] = static_cast<uint8_t>(s);
    }
    sched_visit(c, 0, kTreeSlotBase);
    if (!c.ok || c.n_order != static_cast<uint32_t>(p->num_nodes) || c.max_live > kTreeGdnScratchSlots) {
        return false;
    }
    for (int32_t i = 0; i < kN; ++i) {
        const bool live      = i < p->num_nodes;
        p->gdn_order[i]      = live ? c.order[i] : static_cast<uint8_t>(i);
        p->gdn_load[i]       = live ? c.load[i] : uint8_t{kTreeSlotNone};
        p->gdn_save[i]       = live ? c.save[i] : uint8_t{kTreeSlotNone};
    }
    p->gdn_slots_used = static_cast<uint8_t>(c.max_live);
    p->keep_node      = keep;
    return true;
}

bool tree_plan_from_parents(const int8_t* parent, uint32_t r, const int32_t* tokens, const float* probs,
                            int32_t keep_node, TreePlan* out) noexcept {
    if (out == nullptr) {
        return false;
    }
    tree_reset(out, tokens != nullptr ? tokens[0] : 0);
    if (parent == nullptr || r < 1u || r > kTreeMaxNodes) {
        return false;
    }
    TreePlan p;
    tree_reset(&p, tokens != nullptr ? tokens[0] : 0);
    p.num_nodes = static_cast<int32_t>(r);
    for (uint32_t i = 0; i < r; ++i) {
        p.parent[i]      = parent[i];
        p.token_ids[i]   = tokens != nullptr ? tokens[i] : static_cast<int32_t>(i);
        p.draft_probs[i] = (probs != nullptr && i > 0u) ? probs[i] : 1.0f;
    }
    if (!tree_derive(&p)) {
        return false;
    }
    if (keep_node >= static_cast<int32_t>(r) || keep_node < kTreeKeepNone) {
        keep_node = kTreeKeepAuto;
    }
    if (!tree_plan_schedule_gdn(&p, keep_node) || !validate_tree_plan(p)) {
        return false;
    }
    *out = p;
    return true;
}

void tree_draft_from_rounds(int32_t anchor, uint32_t k, const int32_t* tok1, const float* p1, const int32_t* tok2,
                            const float* p2, TreeDraftInput* out) noexcept {
    if (out == nullptr) {
        return;
    }
    *out        = TreeDraftInput{};
    out->anchor = anchor;
    if (tok1 == nullptr || p1 == nullptr) {
        return;
    }
    const uint32_t n = k < kTreeMaxDraftSteps ? k : kTreeMaxDraftSteps;
    out->n_steps     = n;
    for (uint32_t j = 0; j < n; ++j) {
        TreeDraftStep& s = out->steps[j];
        s.from = j == 0u ? -1 : static_cast<int32_t>(2u * (j - 1u));
        s.tok1 = tok1[j];
        s.p1   = p1[j];
        s.tok2 = (tok2 != nullptr && p2 != nullptr) ? tok2[j] : -1;
        s.p2   = (tok2 != nullptr && p2 != nullptr) ? p2[j] : 0.0f;
    }
}

bool build_tree_plan_core(const TreeDraftInput& in, const TreeBuildOptions& opts, TreePlan* out) noexcept {
    if (out == nullptr) {
        return false;
    }
    TreePlan p;
    tree_reset(&p, in.anchor);
    const bool     linear = !opts.allow_branching;
    const int32_t  maxn   = static_cast<int32_t>(
        opts.max_nodes < 1u ? 1u : (opts.max_nodes > kTreeMaxNodes ? kTreeMaxNodes : opts.max_nodes));
    const uint32_t n_steps = in.n_steps < kTreeMaxDraftSteps ? in.n_steps : kTreeMaxDraftSteps;
    int32_t node_of[2u * kTreeMaxDraftSteps];
    for (int32_t& x : node_of) {
        x = -1;
    }
    for (uint32_t s = 0; s < n_steps && p.num_nodes < maxn; ++s) {
        const TreeDraftStep& st = in.steps[s];
        int32_t par;
        if (st.from == -1) {
            par = 0;
        } else if (st.from < 0 || st.from >= static_cast<int32_t>(2u * s)) {
            continue; // malformed / forward reference
        } else {
            par = node_of[st.from];
            if (par < 0) {
                continue; // conditioned on a candidate that is not in the tree
            }
        }
        if (linear && ((st.from >= 0 && (st.from & 1) != 0) || p.num_children[par] != 0)) {
            continue; // linear mode: extend the chain tip only
        }
        // top-1
        if (st.tok1 >= 0 && (linear || p.num_nodes == 1 || st.p1 >= opts.edge_min) &&
            !has_child_token(p, par, st.tok1)) {
            node_of[2u * s] = tree_add(&p, par, st.tok1, st.p1);
        }
        // top-2 sibling (branching mode, low-confidence node, strong enough runner-up, distinct token)
        if (!linear && p.num_nodes < maxn && st.p1 < opts.conf_high && st.p2 >= opts.edge_min && st.tok2 >= 0 &&
            st.tok2 != st.tok1 && !has_child_token(p, par, st.tok2)) {
            node_of[2u * s + 1u] = tree_add(&p, par, st.tok2, st.p2);
        }
    }
    if (linear) {
        p.flags |= kTreeFlagForcedLinear;
    }
    int32_t keep = opts.keep_node;
    if (keep >= p.num_nodes || keep < kTreeKeepNone) {
        keep = kTreeKeepAuto;
    }
    if (!tree_derive(&p) || !tree_plan_schedule_gdn(&p, keep) || !validate_tree_plan(p)) {
        tree_reset(out, in.anchor); // unreachable for well-formed fixed arrays; keep the anchor-only fallback
        (void)tree_plan_schedule_gdn(out, kTreeKeepAuto);
        return false;
    }
    *out = p;
    return true;
}

bool build_tree_plan(const TreeDraftInput& in, const TreeBuildOptions& opts, TreePlan* out) noexcept {
    TreeBuildOptions o = opts;
    o.allow_branching  = opts.allow_branching && tree_spec_v23_enabled();
    return build_tree_plan_core(in, o, out);
}

bool validate_tree_plan(const TreePlan& p) noexcept {
    const int32_t R = p.num_nodes;
    if (R < 1 || R > kN || p.parent[0] != -1 || p.depth[0] != 0 || p.anc_mask[0] != 1) {
        return false;
    }
    if (p.keep_node < -1 || p.keep_node >= R || static_cast<uint32_t>(p.gdn_slots_used) > kTreeGdnScratchSlots) {
        return false;
    }
    uint8_t  nchild[kTreeMaxNodes] = {};
    int32_t  maxd                  = 0;
    for (int32_t r = 1; r < R; ++r) {
        const int32_t par = static_cast<int32_t>(p.parent[r]);
        if (par < 0 || par >= r) {
            return false;
        }
        if (p.depth[r] != static_cast<uint8_t>(p.depth[par] + 1u) ||
            p.anc_mask[r] != static_cast<uint8_t>(p.anc_mask[par] | (1u << static_cast<uint32_t>(r)))) {
            return false;
        }
        if (__builtin_popcount(static_cast<unsigned>(p.anc_mask[r])) != static_cast<int>(p.depth[r]) + 1) {
            return false;
        }
        ++nchild[par];
        maxd = static_cast<int32_t>(p.depth[r]) > maxd ? static_cast<int32_t>(p.depth[r]) : maxd;
    }
    bool branched = false;
    for (int32_t r = 0; r < R; ++r) {
        if (nchild[r] != p.num_children[r]) {
            return false;
        }
        branched = branched || nchild[r] >= 2;
    }
    if (maxd != p.max_depth || branched != p.is_branched()) {
        return false;
    }

    // GDN schedule simulation. contents: -1 = empty / unknown; regs / slots hold node ids whose post-state they carry.
    int32_t  regs = -1;
    int32_t  slot[kTreeGdnScratchSlots];
    for (int32_t& s : slot) {
        s = -1;
    }
    uint32_t seen = 0u;
    for (int32_t s = 0; s < R; ++s) {
        const int32_t v = static_cast<int32_t>(p.gdn_order[s]);
        if (v < 0 || v >= R || ((seen >> static_cast<uint32_t>(v)) & 1u) != 0u) {
            return false;
        }
        seen |= 1u << static_cast<uint32_t>(v);
        const int32_t par = static_cast<int32_t>(p.parent[v]);
        const uint8_t ld  = p.gdn_load[v];
        if (v == 0) {
            if (s != 0 || ld != kTreeSlotBase) {
                return false;
            }
        } else if (ld == kTreeSlotRegs) {
            if (regs != par) {
                return false;
            }
        } else if (ld == kTreeSlotScratch0 || ld == kTreeSlotScratch1) {
            if (slot[ld - kTreeSlotScratch0] != par) {
                return false; // clobbered or never saved
            }
        } else {
            return false;
        }
        regs = v;
        const uint8_t sv = p.gdn_save[v];
        if (sv == kTreeSlotScratch0 || sv == kTreeSlotScratch1) {
            slot[sv - kTreeSlotScratch0] = v;
        } else if (sv != kTreeSlotNone) {
            return false;
        }
    }
    return true;
}

TreeVerdict tree_verdict_greedy_host(const TreePlan& p, const int32_t* target_argmax) noexcept {
    TreeVerdict v{};
    for (int32_t i = 0; i < kN; ++i) {
        v.node_ids[i] = kTreeVerdictPad;
        v.tokens[i]   = kTreeVerdictPad;
    }
    const int32_t R = (p.num_nodes >= 1 && p.num_nodes <= kN) ? p.num_nodes : 1;
    int32_t cur = 0;
    int32_t m   = 0;
    v.node_ids[0] = 0;
    for (;;) {
        const int32_t g    = target_argmax != nullptr ? target_argmax[cur] : kTreeVerdictPad;
        int32_t       next = -1;
        for (int32_t c = cur + 1; c < R; ++c) {
            if (static_cast<int32_t>(p.parent[c]) == cur && p.token_ids[c] == g) {
                next = c;
                break;
            }
        }
        if (next < 0) {
            v.bonus_tok = g;
            break;
        }
        cur = next;
        ++m;
        v.node_ids[m]   = cur;
        v.tokens[m - 1] = p.token_ids[cur];
    }
    v.win_end_node    = cur;
    v.accepted_drafts = m;
    v.emitted_count   = m + 1;
    v.tokens[m]       = v.bonus_tok;
    return v;
}

} // namespace stator::qwen4
