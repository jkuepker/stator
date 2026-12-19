// src/models/muse_glimmer/mg_tree_spec.cpp — Muse-Glimmer-1.5 multi-branch DFlash-2 tree builder + exact T = 0 greedy
// tree acceptance (contract: mg_tree_spec.hpp). Pure host C++20, no allocation, no CUDA.

#include "mg_tree_spec.hpp"

#include "mg_dflash.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace stator::muse_glimmer {

namespace {

Status bad(const char* what) { return Status::Err(ErrorCode::InvalidArgument, std::string("mg_tree_build: ") + what); }

bool in_vocab(int32_t id, uint32_t vocab) noexcept { return id >= 0 && uint32_t(id) < vocab; }

bool is_stop(int32_t id, const int32_t* stop_ids, uint32_t n_stop) noexcept {
    if (stop_ids == nullptr) return false;
    for (uint32_t i = 0; i < n_stop; ++i)
        if (stop_ids[i] == id) return true;
    return false;
}

// Appends node `n` with the given parent / token to the tree (positions & masks derived from the parent).
void add_node(MgSpecTree* t, uint32_t n, int32_t parent, int32_t id, int32_t alt_of, float prob) noexcept {
    const uint32_t pmask = parent < 0 ? 0u : t->ancestor_mask[parent];
    const int32_t  dep   = parent < 0 ? 0 : t->depth[parent] + 1;
    t->ids[n]            = id;
    t->parent[n]         = parent;
    t->depth[n]          = dep;
    t->pos[n]            = t->hist_pos + dep;
    t->ancestor_mask[n]  = pmask | (1u << n);
    t->alt_of[n]         = alt_of;
    t->prob[n]           = prob;
}

} // namespace

bool mg_tree_verify_enabled() noexcept {
    const char* e = std::getenv(kMgNoTreeVerifyEnv);
    return e == nullptr || e[0] == '\0' || std::strcmp(e, "0") == 0;
}

Status mg_tree_build(int32_t anchor, const int32_t* draft, uint32_t k, const int32_t* alt_ids, const float* alt_probs,
                     int32_t hist_pos, MgSpecTree* out, const MgTreeBuildOptions& opt) {
    if (out == nullptr) return bad("out == nullptr");
    if (k > kMgTreeMaxDraft) return bad("k > 15");
    if (k > 0u && draft == nullptr) return bad("draft == nullptr with k > 0");
    if (opt.vocab == 0u) return bad("vocab == 0");
    if (!in_vocab(anchor, opt.vocab)) return bad("anchor id outside [0, vocab)");
    for (uint32_t i = 0; i < k; ++i)
        if (!in_vocab(draft[i], opt.vocab)) return bad("draft id outside [0, vocab)");
    if (hist_pos < 0) return bad("hist_pos < 0");
    if (int64_t(hist_pos) + int64_t(k) > int64_t(INT32_MAX)) return bad("hist_pos + k overflows int32");
    if (opt.max_nodes < 1u + k || opt.max_nodes > kMgTreeMaxNodes) return bad("max_nodes outside [1 + k, 32]");

    // ---- candidate alternates (chain index order), then the budget cut by probability
    bool     keep[kMgTreeMaxDraft] = {};
    uint32_t n_valid               = 0;
    if (alt_ids != nullptr) {
        for (uint32_t i = 0; i < k; ++i) {
            const int32_t a = alt_ids[i];
            if (!in_vocab(a, opt.vocab) || a == draft[i]) continue;
            if (alt_probs != nullptr && !(alt_probs[i] >= opt.min_alt_prob)) continue;  // NaN => dropped
            keep[i] = true;
            ++n_valid;
        }
    }
    const uint32_t budget = opt.max_nodes - 1u - k;
    while (n_valid > budget) {  // drop the lowest-probability kept alt (ties / no probs => the highest chain index)
        int32_t worst = -1;
        for (uint32_t i = 0; i < k; ++i) {
            if (!keep[i]) continue;
            if (worst < 0) {
                worst = int32_t(i);
                continue;
            }
            const float pi = alt_probs != nullptr ? alt_probs[i] : 1.0f;
            const float pw = alt_probs != nullptr ? alt_probs[worst] : 1.0f;
            if (pi <= pw) worst = int32_t(i);  // later index wins ties => lower indices are kept
        }
        keep[worst] = false;
        --n_valid;
    }

    // ---- assemble
    MgSpecTree t{};
    t.k        = k;
    t.hist_pos = hist_pos;
    add_node(&t, 0u, -1, anchor, -1, 1.0f);
    for (uint32_t i = 0; i < k; ++i) add_node(&t, i + 1u, int32_t(i), draft[i], -1, 1.0f);
    uint32_t n = 1u + k;
    for (uint32_t i = 0; i < k; ++i) {
        if (!keep[i]) continue;
        add_node(&t, n, int32_t(i), alt_ids[i], int32_t(i), alt_probs != nullptr ? alt_probs[i] : 1.0f);
        ++n;
    }
    t.n_nodes = n;
    t.n_alt   = n - 1u - k;
    for (uint32_t r = n; r < kMgTreeMaxNodes; ++r) {
        t.ids[r]    = -1;
        t.parent[r] = -1;
        t.depth[r]  = -1;
        t.pos[r]    = -1;
        t.alt_of[r] = -1;
    }

    MgTreeMetaDev& m = t.meta;
    m.hist_len       = hist_pos;
    m.n_nodes        = int32_t(n);
    m.n_commit       = 0;
    for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
        m.node_pos[r]      = t.pos[r];
        m.ancestor_mask[r] = r < n ? t.ancestor_mask[r] : 0u;
        m.commit_nodes[r]  = -1;
        m.ids[r]           = t.ids[r];
    }
    *out = t;
    return Status::Ok();
}

Status mg_tree_build_from_proposal(int32_t anchor, const MgDFlashProposal& p, const int32_t* alt_ids,
                                   const float* alt_probs, int32_t hist_pos, MgSpecTree* out,
                                   const MgTreeBuildOptions& opt) {
    if (p.k > kMgTreeMaxDraft) return bad("proposal k > 15");
    return mg_tree_build(anchor, p.ids, p.k, alt_ids, alt_probs, hist_pos, out, opt);
}

uint32_t mg_tree_accept_greedy(const MgSpecTree& tree, const int32_t* tgt, uint32_t remaining, MgTreeAccept* out,
                               const int32_t* stop_ids, uint32_t n_stop) noexcept {
    if (out == nullptr) return 0u;
    *out = MgTreeAccept{};
    if (tgt == nullptr || remaining == 0u || tree.n_nodes == 0u || tree.n_nodes > kMgTreeMaxNodes) return 0u;
    const uint32_t k        = tree.k < kMgTreeMaxDraft ? tree.k : kMgTreeMaxDraft;
    const uint32_t max_emit = remaining < k + 1u ? remaining : k + 1u;
    uint32_t       cur      = 0u;
    uint32_t       n        = 1u;
    out->path_nodes[0]      = 0;
    out->out_ids[0]         = tgt[0];
    while (n < max_emit && !is_stop(out->out_ids[n - 1u], stop_ids, n_stop)) {
        int32_t next = -1;
        for (uint32_t c = 1u; c < tree.n_nodes; ++c) {  // lowest index first => main-chain child before its alternate
            if (tree.parent[c] == int32_t(cur) && tree.ids[c] == tgt[cur]) {
                next = int32_t(c);
                break;
            }
        }
        if (next < 0) break;
        cur                = uint32_t(next);
        out->path_nodes[n] = next;
        out->out_ids[n]    = tgt[cur];
        ++n;
    }
    out->n_emit  = n;
    out->stopped = is_stop(out->out_ids[n - 1u], stop_ids, n_stop);
    return n;
}

void mg_tree_meta_set_commit(MgTreeMetaDev* meta, const MgTreeAccept& acc) noexcept {
    if (meta == nullptr) return;
    const uint32_t n = acc.n_emit < kMgTreeMaxEmit ? acc.n_emit : kMgTreeMaxEmit;
    meta->n_commit   = int32_t(n);
    for (uint32_t j = 0; j < kMgTreeMaxNodes; ++j) meta->commit_nodes[j] = j < n ? acc.path_nodes[j] : -1;
}

} // namespace stator::muse_glimmer
