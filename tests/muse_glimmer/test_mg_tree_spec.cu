// tests/muse_glimmer/test_mg_tree_spec.cu — Muse-Glimmer-1.5 multi-branch DFlash-2 tree speculation (R <= 64):
// mg_tree_spec.{hpp,cpp} (builder, greedy acceptance, key-range helpers) and kernels/mg_tree_attn_exact.{hpp,cu}.
//
// CPU section (always runs):
//   * tree build: k = 1 (no alt), k = 15 with an alternate at every depth (31 nodes), no alternates (nullptr / all -1),
//     duplicate (== draft) / negative / out-of-vocab alternates dropped, probability filter + R budget (top
//     probability kept, numbered by chain index), MgDFlashProposal overload, invalid arguments (out untouched),
//     MgTreeMetaDev layout + image
//   * comb64 v1 (R = 64 / 45) and the Wave G3b v2 slot layout (R = 31: #2 i0..7, continuations i0..3, #3 i0..2; accept
//     through a continuation; v1 when off / at R = 16 / 64; duplicates re-allocated), STATOR_MG_COMB31_V2 flags
//   * Wave G5b hybrid_v2 (R = 31: no / echo-only grafts == comb31_v2 bit for bit; graft => core #2 i0..5 +
//     continuations i0..2 + 6 graft nodes, accept through the graft; depth cap 15 + tail refill; k = 10 chain extension;
//     comb64 v1 at R = 16 / 64; invalid arguments), STATOR_MG_HYBRID_TREE_V2 flags
//   * Wave G6b adaptive32 (R = 31: p = 0.25 exact layout with #2 -> #1 -> #1 / #2 -> #2 / #3 -> #1 and k = 5 < 15, accept
//     through #2 -> #1 -> #1; p = 0.96 depth-15 chain; graft => spine + core #2 i0..3 + 6 graft nodes; draft-echo graft
//     adopted by the chain (k = 15); echo-only grafts == no-graft tree; R = 15 ignores grafts; invalid arguments),
//     STATOR_MG_ADAPTIVE_TREE32 flags; Wave G7b knobs (explicit defaults == G6b, exact_chain_gain R = 31 / 32 layouts,
//     sharp_cont promotions, min_spine = 2, graft_cap = 0 / 2 + out_graft_nodes, out-of-range knobs rejected,
//     parent.score >= child.score), mg_adaptive_parse_knob / STATOR_MG_ADAP_* environment reader
//   * greedy acceptance: full main-chain hit (n_emit k + 1), reject -> alternate hit, reject -> alternate miss, stop
//     token in the middle of the chain / on an alternate, remaining (max_tokens) truncation, remaining 0, commit image
//   * mg_tree_key_range / mg_tree_ancestor_at spot checks, rollback flag
// GPU section:
//   * mg_swa_attn_tree_exact == BITWISE sequential 1-row mg_swa_attn_exact + mg_swa_kv_write_exact along every
//     root-to-leaf path (hist 0 / 5 / 2040 ring wrap / 4100, window 2048 and small windows with ring_cap > window,
//     window 0, split on / off, 32/2 and 16/1 heads, padding rows +0.0, ring untouched by attention)
//   * mg_full_attn_tree_exact == BITWISE sequential mg_paged_kv_write_exact + 1-row mg_full_attn_exact (shuffled table,
//     page_tokens 16 / 3 / 1 so paths cross pages, pool untouched by attention)
//   * KV compaction: mg_tree_kv_commit_{swa,paged}_exact write exactly the accepted path rows (rejected rows absent)
//   * argument guards, resource audit (6 kernels, localSizeBytes == 0)
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_exact.hpp"
#include "models/muse_glimmer/mg_dflash.hpp"
#include "models/muse_glimmer/mg_tree_spec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
namespace mg  = stator::muse_glimmer;
namespace mgk = stator::muse_glimmer::kernels;

using mg::kMgTreeMaxDraft;
using mg::kMgTreeMaxNodes;
using mg::MgSpecTree;
using mg::MgTreeAccept;
using mg::MgTreeMetaDev;

namespace {

// =====================================================================================================================
// Reporting
// =====================================================================================================================
int g_checks   = 0;
int g_failures = 0;

__attribute__((format(printf, 2, 3))) bool report(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void section(const char* title) { std::printf("\n== %s ==\n", title); }

// =====================================================================================================================
// RNG + BF16
// =====================================================================================================================
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    float    gauss() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return float(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

void fill_bf16(uint16_t* p, size_t n, Rng& r, float scale) {
    for (size_t i = 0; i < n; ++i) p[i] = f2bf(r.gauss() * scale);
}

// Managed (unified) buffer: host-visible after cudaDeviceSynchronize.
template <typename T>
struct Managed {
    T*     p = nullptr;
    size_t n = 0;
    explicit Managed(size_t count) : n(count) {
        void* q = nullptr;
        if (cudaMallocManaged(&q, std::max<size_t>(count, 1u) * sizeof(T)) == cudaSuccess) {
            p = static_cast<T*>(q);
            std::memset(q, 0, std::max<size_t>(count, 1u) * sizeof(T));
        }
    }
    ~Managed() {
        if (p != nullptr) cudaFree(p);
    }
    Managed(const Managed&)            = delete;
    Managed& operator=(const Managed&) = delete;
    size_t   bytes() const { return n * sizeof(T); }
};

bool dev_sync() { return cudaDeviceSynchronize() == cudaSuccess; }

// =====================================================================================================================
// Tree helpers
// =====================================================================================================================
uint32_t popcount64(uint64_t v) {
    uint32_t c = 0;
    for (; v != 0ull; v &= v - 1ull) ++c;
    return c;
}

uint32_t path_of(const MgSpecTree& t, uint32_t node, int32_t* path) {
    const uint32_t len = uint32_t(t.depth[node]) + 1u;
    int32_t        c   = int32_t(node);
    for (uint32_t d = len; d-- > 0;) {
        path[d] = c;
        c       = t.parent[c];
    }
    return len;
}

bool is_leaf(const MgSpecTree& t, uint32_t node) {
    for (uint32_t c = 0; c < t.n_nodes; ++c)
        if (t.parent[c] == int32_t(node)) return false;
    return true;
}

// Builder tree of the GPU scenarios: k drafts, an alternate at every `alt_every`-th depth (0 => none).
MgSpecTree make_tree(Rng& r, int32_t hist, uint32_t k, uint32_t alt_every) {
    int32_t draft[kMgTreeMaxDraft] = {};
    int32_t alt[kMgTreeMaxDraft]   = {};
    for (uint32_t i = 0; i < k; ++i) {
        draft[i] = int32_t(r.below(1000));
        alt[i]   = (alt_every != 0u && i % alt_every == 0u) ? (draft[i] + 1) % 1000 : -1;
    }
    mg::MgTreeBuildOptions opt;
    opt.vocab = 1000;
    MgSpecTree   t{};
    const Status s = mg::mg_tree_build(int32_t(r.below(1000)), draft, k, alt, nullptr, hist, &t, opt);
    if (!s.ok()) std::printf("  make_tree: %s\n", s.message.c_str());
    return t;
}

// A hand-made deep general tree (a 63-deep chain with a side branch), exercising depth > 31 / mask bits >= 32 in the
// kernels.
MgSpecTree deep_tree(int32_t hist) {
    MgSpecTree t{};
    t.hist_pos = hist;
    t.n_nodes  = kMgTreeMaxNodes;
    for (uint32_t c = 0; c + 1u < kMgTreeMaxNodes; ++c) t.parent[c] = int32_t(c) - 1;  // chain 0 .. 62
    t.parent[kMgTreeMaxNodes - 1u] = 40;                                               // side leaf at depth 41
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        const int32_t p   = t.parent[c];
        t.depth[c]        = p < 0 ? 0 : t.depth[p] + 1;
        t.pos[c]          = hist + t.depth[c];
        t.ancestor_mask[c] = (p < 0 ? 0ull : t.ancestor_mask[p]) | (1ull << c);
        t.ids[c]          = int32_t(c);
        t.alt_of[c]       = -1;
    }
    t.k              = kMgTreeMaxDraft;
    MgTreeMetaDev& m = t.meta;
    m.hist_len       = hist;
    m.n_nodes        = int32_t(t.n_nodes);
    for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) {
        m.node_pos[c]      = t.pos[c];
        m.ancestor_mask[c] = t.ancestor_mask[c];
        m.commit_nodes[c]  = -1;
        m.ids[c]           = t.ids[c];
    }
    return t;
}

// =====================================================================================================================
// CPU section
// =====================================================================================================================
void cpu_build_tests() {
    section("tree build");
    report(sizeof(MgTreeMetaDev) == 1296u && alignof(MgTreeMetaDev) == 8u && offsetof(MgTreeMetaDev, reserved) == 12u &&
               offsetof(MgTreeMetaDev, ancestor_mask) == 16u && offsetof(MgTreeMetaDev, node_pos) == 528u &&
               offsetof(MgTreeMetaDev, commit_nodes) == 784u && offsetof(MgTreeMetaDev, ids) == 1040u &&
               sizeof(MgTreeMetaDev::ancestor_mask[0]) == 8u && kMgTreeMaxNodes == 64u,
           "MgTreeMetaDev layout (1296 B, 8-byte aligned, u64 masks) and kMgTreeMaxNodes == 64");
    {
        const int32_t draft[1] = {42};
        MgSpecTree    t{};
        const Status  s = mg::mg_tree_build(7, draft, 1, nullptr, nullptr, 100, &t);
        report(s.ok() && t.n_nodes == 2u && t.k == 1u && t.n_alt == 0u && t.ids[0] == 7 && t.ids[1] == 42 &&
                   t.parent[0] == -1 && t.parent[1] == 0 && t.pos[0] == 100 && t.pos[1] == 101 &&
                   t.ancestor_mask[0] == 1u && t.ancestor_mask[1] == 3u && t.meta.hist_len == 100 &&
                   t.meta.n_nodes == 2 && t.meta.n_commit == 0 && t.meta.node_pos[2] == -1 &&
                   t.meta.ancestor_mask[2] == 0u && t.meta.ids[1] == 42 && t.meta.commit_nodes[0] == -1,
               "k = 1, no alternates: 2 nodes, masks {1, 3}, pos {P, P + 1}, meta image");
    }
    {
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t alt[kMgTreeMaxDraft]   = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(1000 + i);
            alt[i]   = int32_t(2000 + i);
        }
        MgSpecTree   t{};
        const Status s  = mg::mg_tree_build(5, draft, kMgTreeMaxDraft, alt, nullptr, 3000, &t);
        bool         ok = s.ok() && t.n_nodes == 31u && t.n_alt == 15u;
        for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i) {
            const uint32_t m = i + 1u, a = 16u + i;
            ok = t.parent[m] == int32_t(i) && t.ids[m] == draft[i] && t.depth[m] == int32_t(i + 1u) &&
                 t.pos[m] == 3000 + int32_t(i + 1u) && t.ancestor_mask[m] == ((2ull << m) - 1ull) &&
                 t.parent[a] == int32_t(i) && t.ids[a] == alt[i] && t.depth[a] == int32_t(i + 1u) &&
                 t.pos[a] == t.pos[m] && t.alt_of[a] == int32_t(i) &&
                 t.ancestor_mask[a] == (t.ancestor_mask[i] | (1ull << a)) &&
                 popcount64(t.ancestor_mask[a]) == i + 2u;
        }
        report(ok && t.meta.n_nodes == 31 && t.meta.node_pos[31] == -1,
               "k = 15, alternate at every depth: 31 nodes (<= 64), alt i -> node 16 + i, parent i, same pos");
    }
    {
        // Wave E-C flat comb: anchor + 15 drafts + 15 #2 hedges + 14 depth-2 continuations + 15 #3 + 4 #4 = 64 rows.
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t a1[kMgTreeMaxDraft]    = {};
        int32_t a2[kMgTreeMaxDraft]    = {};
        int32_t a3[kMgTreeMaxDraft]    = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(1000 + i);
            a1[i]    = int32_t(2000 + i);
            a2[i]    = int32_t(3000 + i);
            a3[i]    = int32_t(4000 + i);
        }
        MgSpecTree   t{};
        const Status s  = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &t);
        bool         ok = s.ok() && t.n_nodes == 64u && t.k == 15u && t.max_depth == 15u && t.n_alt == 48u;
        for (uint32_t c = 1; ok && c < t.n_nodes; ++c) ok = t.parent[c] >= 0 && t.parent[c] < int32_t(c);
        for (uint32_t i = 0; ok && i + 1u < kMgTreeMaxDraft; ++i)
            ok = t.parent[31u + i] == int32_t(16u + i) && t.ids[31u + i] == draft[i + 1u] &&
                 t.depth[31u + i] == int32_t(i + 2u) && t.alt_of[31u + i] == -1;
        ok = ok && t.parent[63] == 3 && t.ids[63] == a3[3] && t.alt_of[63] == 3 &&
             (t.meta.ancestor_mask[63] >> 63) == 1ull && popcount64(t.meta.ancestor_mask[63]) == 5u;
        report(ok, "comb64 k = 15: 64 nodes (chain, #2 @16, continuations @31, #3 @45, #4 @60..63), topological");
        mg::MgTreeBuildOptions o;
        o.max_nodes     = 45u;
        o.comb31_v2     = 0;  // v1 layout regardless of STATOR_MG_COMB31_V2
        const Status s2 = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &t, o);
        const bool   ok2 = s2.ok() && t.n_nodes == 45u && t.ids[44] == draft[14] && t.parent[44] == 29;
        o.max_nodes     = 65u;
        MgSpecTree u{};
        u.n_nodes       = 77u;
        const bool rej  = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &u, o).code ==
                              ErrorCode::InvalidArgument &&
                          mg::mg_tree_build_comb64(5, nullptr, 3, a1, a2, a3, 3000, &u).code ==
                              ErrorCode::InvalidArgument &&
                          u.n_nodes == 77u;
        report(ok2 && rej, "comb64 R = 45 budget (no #3 / #4), max_nodes 65 / null draft rejected, out untouched");
    }
    {
        // Wave G3b comb64 v2 slot layout (opt.comb31_v2 = 1) at R = 31, k = 15.
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t a1[kMgTreeMaxDraft]    = {};
        int32_t a2[kMgTreeMaxDraft]    = {};
        int32_t a3[kMgTreeMaxDraft]    = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(1000 + i);
            a1[i]    = int32_t(2000 + i);
            a2[i]    = int32_t(3000 + i);
            a3[i]    = int32_t(4000 + i);
        }
        mg::MgTreeBuildOptions o;
        o.max_nodes = 31u;
        o.comb31_v2 = 1;
        MgSpecTree   t{};
        const Status s  = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &t, o);
        bool         ok = s.ok() && t.n_nodes == 31u && t.k == 15u && t.max_depth == 15u && t.n_alt == 15u;
        for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i)
            ok = t.parent[i + 1u] == int32_t(i) && t.ids[i + 1u] == draft[i];
        for (uint32_t i = 0; ok && i < 8u; ++i)  // nodes 16 .. 23: #2 hedges at depths 1 .. 8
            ok = t.parent[16u + i] == int32_t(i) && t.ids[16u + i] == a1[i] && t.alt_of[16u + i] == int32_t(i) &&
                 t.depth[16u + i] == int32_t(i + 1u) && t.pos[16u + i] == 3000 + int32_t(i + 1u);
        for (uint32_t i = 0; ok && i < 4u; ++i)  // nodes 24 .. 27: draft[i + 1] below the #2 hedge i
            ok = t.parent[24u + i] == int32_t(16u + i) && t.ids[24u + i] == draft[i + 1u] && t.alt_of[24u + i] == -1 &&
                 t.depth[24u + i] == int32_t(i + 2u) &&
                 t.ancestor_mask[24u + i] == (t.ancestor_mask[16u + i] | (1ull << (24u + i)));
        for (uint32_t i = 0; ok && i < 3u; ++i)  // nodes 28 .. 30: #3 hedges at depths 1 .. 3
            ok = t.parent[28u + i] == int32_t(i) && t.ids[28u + i] == a2[i] && t.alt_of[28u + i] == int32_t(i);
        for (uint32_t c = 1; ok && c < t.n_nodes; ++c) {
            ok = t.parent[c] >= 0 && t.parent[c] < int32_t(c) && t.depth[c] == t.depth[t.parent[c]] + 1 &&
                 t.depth[c] <= 15;
            for (uint32_t d = 1; ok && d < c; ++d) ok = !(t.parent[d] == t.parent[c] && t.ids[d] == t.ids[c]);
        }
        ok = ok && t.meta.n_nodes == 31 && t.meta.node_pos[31] == -1 && t.meta.ids[24] == draft[1];
        report(ok, "comb64 v2 R = 31: chain, #2 i0..7 @16, #2 -> #1 continuations i0..3 @24, #3 i0..2 @28, topological");

        // Reject at depth 1 -> #2 hit -> its continuation hits -> bonus: 3 tokens (v1 at R = 31 stops after 2).
        int32_t tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) tgt[c] = -9;
        tgt[0]  = a1[0];
        tgt[16] = draft[1];
        tgt[24] = 77;
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, 100, &acc, nullptr, 0);
        report(ne == 3u && acc.path_nodes[1] == 16 && acc.path_nodes[2] == 24 && acc.out_ids[0] == a1[0] &&
                   acc.out_ids[1] == draft[1] && acc.out_ids[2] == 77,
               "comb64 v2 accept: anchor -> #2 (16) -> continuation (24) -> bonus = 3 tokens");

        // Flag off / out of range => v1 bit for bit.
        mg::MgTreeBuildOptions off = o;
        off.comb31_v2              = 0;
        MgSpecTree v1{};
        const bool v1_ok = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &v1, off).ok() &&
                           v1.n_nodes == 31u && v1.ids[16] == a1[0] && v1.ids[30] == a1[14] && v1.parent[30] == 14;
        bool same64 = true, same16 = true;
        for (uint32_t cap : {16u, 64u}) {
            mg::MgTreeBuildOptions on = o, of = o;
            on.max_nodes = of.max_nodes = cap;
            of.comb31_v2                = 0;
            MgSpecTree x{}, y{};
            const bool b = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &x, on).ok() &&
                           mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &y, of).ok() &&
                           x.n_nodes == y.n_nodes && std::memcmp(&x.meta, &y.meta, sizeof(MgTreeMetaDev)) == 0 &&
                           std::memcmp(x.alt_of, y.alt_of, sizeof(x.alt_of)) == 0;
            (cap == 64u ? same64 : same16) = b;
        }
        report(v1_ok && same64 && same16, "comb64 v2 off => v1 (#2 i0..14 @16..30); v2 on at R = 16 / 64 == v1");

        // Duplicates: #2 == draft at i0 (no hedge, no continuation), #3 == #2 at i1 => slots go to the next candidates.
        int32_t d1[kMgTreeMaxDraft] = {};
        int32_t d2[kMgTreeMaxDraft] = {};
        std::memcpy(d1, a1, sizeof(d1));
        std::memcpy(d2, a2, sizeof(d2));
        d1[0] = draft[0];
        d2[1] = a1[1];
        MgSpecTree   u{};
        const Status su = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, d1, d2, a3, 3000, &u, o);
        // 16 .. 22 #2 i1..7, 23 .. 25 continuations i1..3, 26 #3 i0, 27 #3 i2, 28 #4 i0, 29 / 30 #2 i8 / i9
        report(su.ok() && u.n_nodes == 31u && u.ids[16] == a1[1] && u.parent[23] == 16 && u.ids[23] == draft[2] &&
                   u.ids[26] == a2[0] && u.ids[27] == a2[2] && u.ids[28] == a3[0] && u.parent[28] == 0 &&
                   u.ids[29] == a1[8] && u.ids[30] == a1[9],
               "comb64 v2 duplicates skipped without burning a slot (#4 i0, deep #2 i8 / i9 fill in)");
    }
    {
        // Wave G5b hybrid_v2 (comb31_v2 core + <= 6 graft nodes + comb31_v2 tail) at R = 31, k = 15.
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t a1[kMgTreeMaxDraft]    = {};
        int32_t a2[kMgTreeMaxDraft]    = {};
        int32_t a3[kMgTreeMaxDraft]    = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(1000 + i);
            a1[i]    = int32_t(2000 + i);
            a2[i]    = int32_t(3000 + i);
            a3[i]    = int32_t(4000 + i);
        }
        auto same = [](const MgSpecTree& x, const MgSpecTree& y) {
            return x.n_nodes == y.n_nodes && x.k == y.k && x.n_alt == y.n_alt && x.max_depth == y.max_depth &&
                   std::memcmp(&x.meta, &y.meta, sizeof(MgTreeMetaDev)) == 0 &&
                   std::memcmp(x.parent, y.parent, sizeof(x.parent)) == 0 &&
                   std::memcmp(x.alt_of, y.alt_of, sizeof(x.alt_of)) == 0 &&
                   std::memcmp(x.prob, y.prob, sizeof(x.prob)) == 0;
        };
        auto topo_ok = [](const MgSpecTree& t) {
            bool ok = true;
            for (uint32_t c = 1; ok && c < t.n_nodes; ++c) {
                ok = t.parent[c] >= 0 && t.parent[c] < int32_t(c) && t.depth[c] == t.depth[t.parent[c]] + 1 &&
                     t.depth[c] <= 15 && t.ancestor_mask[c] == (t.ancestor_mask[t.parent[c]] | (1ull << c));
                for (uint32_t d = 1; ok && d < c; ++d) ok = !(t.parent[d] == t.parent[c] && t.ids[d] == t.ids[c]);
            }
            return ok;
        };
        mg::MgTreeBuildOptions o;
        o.max_nodes = 31u;
        o.comb31_v2 = 1;
        MgSpecTree ref{};
        const bool ref_ok = mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &ref, o).ok();
        mg::MgTreeBuildOptions oh = o;
        oh.comb31_v2              = 0;  // ignored by hybrid_v2 (always the v2 layout)

        // (a) no grafts / grafts that only echo existing nodes => comb31_v2 bit for bit
        MgSpecTree   h0{}, he{};
        const Status s0   = mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, nullptr, 0, 3000, &h0, oh);
        const int32_t echo[3] = {a1[0], draft[1], 999999};  // #2 i0 (16) -> its continuation (22) -> out of vocab: stop
        const mg::MgSuffixGraft ge[3] = {{0, draft, 6}, {0, echo, 3}, {16, draft, 3}};  // 3rd: match_depth > k, skipped
        const Status se = mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, ge, 3, 3000, &he, oh);
        report(ref_ok && s0.ok() && se.ok() && same(h0, ref) && same(he, ref),
               "hybrid_v2 R = 31: n_grafts 0 / echo-only grafts == comb31_v2 bit for bit (opt.comb31_v2 ignored)");

        // (b) graft below chain node 2 (shared prefix draft[0], draft[1]): core 16..24, 6 graft nodes 25..30
        const int32_t gid[10] = {draft[0], draft[1], 5000, 5001, 5002, 5003, 5004, 5005, 5006, 5007};
        const mg::MgSuffixGraft gb[1] = {{0, gid, 10}};
        MgSpecTree   hb{};
        const Status sb = mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, 3000, &hb, o);
        bool ok = sb.ok() && hb.n_nodes == 31u && hb.k == 15u && hb.max_depth == 15u && hb.n_alt == 15u && topo_ok(hb);
        for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i) ok = hb.parent[i + 1u] == int32_t(i) && hb.ids[i + 1u] == draft[i];
        for (uint32_t i = 0; ok && i < 6u; ++i)  // 16 .. 21: #2 hedges at depths 1 .. 6
            ok = hb.parent[16u + i] == int32_t(i) && hb.ids[16u + i] == a1[i] && hb.alt_of[16u + i] == int32_t(i);
        for (uint32_t i = 0; ok && i < 3u; ++i)  // 22 .. 24: draft[i + 1] below the #2 hedge i
            ok = hb.parent[22u + i] == int32_t(16u + i) && hb.ids[22u + i] == draft[i + 1u] && hb.alt_of[22u + i] == -1;
        for (uint32_t j = 0; ok && j < 6u; ++j)  // 25 .. 30: grafts 5000 .. 5005 (5006 / 5007 over the 6-node budget)
            ok = hb.ids[25u + j] == 5000 + int32_t(j) && hb.parent[25u + j] == (j == 0u ? 2 : int32_t(24u + j)) &&
                 hb.depth[25u + j] == int32_t(3u + j) && hb.alt_of[25u + j] == -1 && hb.prob[25u + j] == 1.0f;
        report(ok, "hybrid_v2 R = 31 graft: chain, #2 i0..5 @16, continuations i0..2 @22, 6 graft nodes @25 (budget 6)");
        int32_t tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) tgt[c] = -9;
        tgt[0] = draft[0];
        tgt[1] = draft[1];
        tgt[2] = 5000;
        for (uint32_t j = 0; j < 5u; ++j) tgt[25u + j] = 5001 + int32_t(j);
        tgt[30] = 77;
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(hb, tgt, 100, &acc, nullptr, 0);
        report(ne == 9u && acc.path_nodes[3] == 25 && acc.path_nodes[8] == 30 && acc.out_ids[2] == 5000 &&
                   acc.out_ids[8] == 77,
               "hybrid_v2 accept: chain 2 -> graft 25 .. 30 -> bonus = 9 tokens (comb31_v2 stops after 3)");

        // (c) depth cap 15 binds before the 6-node budget; the tail refills the 3 unused slots (#2 i6 / i7, cont i3)
        const int32_t gd[10] = {7000, 7001, 7002, 7003, 7004, 7005, 7006, 7007, 7008, 7009};
        const mg::MgSuffixGraft gc[1] = {{12, gd, 10}};
        MgSpecTree   hc{};
        const Status sc = mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gc, 1, 3000, &hc, o);
        report(sc.ok() && hc.n_nodes == 31u && hc.k == 15u && topo_ok(hc) && hc.ids[25] == 7000 && hc.parent[25] == 12 &&
                   hc.ids[27] == 7002 && hc.depth[27] == 15 && hc.ids[28] == a1[6] && hc.parent[28] == 6 &&
                   hc.ids[29] == a1[7] && hc.ids[30] == draft[4] && hc.parent[30] == 19,
               "hybrid_v2 graft depth <= 15 (3 nodes), tail #2 i6 / i7 + continuation below core #2 i3");
        int32_t                  short_draft[10] = {};
        for (uint32_t i = 0; i < 10u; ++i) short_draft[i] = draft[i];
        mg::MgTreeBuildOptions o40 = o;
        o40.max_nodes              = 40u;
        const mg::MgSuffixGraft gs[1] = {{10, gd, 10}};  // past the end of a 10-token chain: depths 11 .. 15 only
        MgSpecTree   hs{};
        const Status ss = mg::mg_tree_build_hybrid_v2(5, short_draft, 10, a1, a2, a3, gs, 1, 3000, &hs, o40);
        uint32_t     n_graft = 0;
        for (uint32_t c = 1; c < hs.n_nodes; ++c) n_graft += (hs.ids[c] >= 7000 && hs.ids[c] < 7010) ? 1u : 0u;
        report(ss.ok() && n_graft == 5u && hs.k == 15u && hs.max_depth == 15u && hs.n_alt == hs.n_nodes - 16u &&
                   topo_ok(hs),
               "hybrid_v2 k = 10: graft extends the chain to depth 15 (5 nodes), k == max_depth == 15");

        // (d) outside [17, 63] => comb64 (v1) bit for bit, grafts ignored
        bool edge = true;
        for (uint32_t cap : {16u, 64u}) {
            mg::MgTreeBuildOptions oc = o;
            oc.max_nodes              = cap;
            MgSpecTree x{}, y{};
            edge = edge && mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, 3000, &x, oc).ok() &&
                   mg::mg_tree_build_comb64(5, draft, kMgTreeMaxDraft, a1, a2, a3, 3000, &y, oc).ok() && same(x, y);
        }
        report(edge, "hybrid_v2 at R = 16 / 64 == comb64 v1 (grafts ignored)");

        // (e) invalid arguments => InvalidArgument, out untouched
        MgSpecTree u{};
        u.n_nodes = 77u;
        const mg::MgSuffixGraft g5[5] = {gb[0], gb[0], gb[0], gb[0], gb[0]};
        mg::MgTreeBuildOptions  o65 = o;
        o65.max_nodes               = 65u;
        auto inv = [&](const Status& s) { return s.code == ErrorCode::InvalidArgument; };
        bool rej = inv(mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, g5, 5, 3000, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, nullptr, 1, 3000, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, 16, a1, a2, a3, gb, 1, 3000, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, nullptr, 3, a1, a2, a3, gb, 1, 3000, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, 3000, &u, o65)) &&
                   inv(mg::mg_tree_build_hybrid_v2(-1, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, 3000, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, -1, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, 3, a1, a2, a3, gb, 1, INT32_MAX - 14, &u, o)) &&
                   inv(mg::mg_tree_build_hybrid_v2(5, draft, kMgTreeMaxDraft, a1, a2, a3, gb, 1, 3000, nullptr, o)) &&
                   u.n_nodes == 77u;
        rej = rej && mg::mg_tree_build_hybrid_v2(5, draft, 3, a1, a2, a3, gb, 1, INT32_MAX - 15, &u, o).ok() &&
              mg::mg_tree_build_hybrid_v2(5, draft, 3, a1, a2, a3, nullptr, 0, INT32_MAX - 3, &u, o).ok();
        report(rej, "hybrid_v2 invalid arguments rejected (out untouched); hist_pos + 15 fits with grafts");
    }
    {
        // Wave G6b adaptive32 (spine 4 + one expected-gain queue + <= 6 graft nodes) at R = 31, k = 15.
        int32_t draft[kMgTreeMaxDraft] = {};
        int32_t a1[kMgTreeMaxDraft]    = {};
        int32_t a2[kMgTreeMaxDraft]    = {};
        int32_t a3[kMgTreeMaxDraft]    = {};
        float   lo[kMgTreeMaxDraft]    = {};
        float   hi[kMgTreeMaxDraft]    = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(1000 + i);
            a1[i]    = int32_t(2000 + i);
            a2[i]    = int32_t(3000 + i);
            a3[i]    = int32_t(4000 + i);
            lo[i]    = 0.25f;
            hi[i]    = 0.96f;
        }
        auto topo_ok = [](const MgSpecTree& t) {
            bool ok = t.n_nodes >= 1u && t.max_depth == t.k && t.n_alt == t.n_nodes - 1u - t.k && t.k <= 15u;
            for (uint32_t c = 1; ok && c < t.n_nodes; ++c) {
                ok = t.parent[c] >= 0 && t.parent[c] < int32_t(c) && t.depth[c] == t.depth[t.parent[c]] + 1 &&
                     t.depth[c] <= int32_t(t.k) && t.ancestor_mask[c] == (t.ancestor_mask[t.parent[c]] | (1ull << c));
                for (uint32_t d = 1; ok && d < c; ++d) ok = !(t.parent[d] == t.parent[c] && t.ids[d] == t.ids[c]);
            }
            return ok;
        };
        auto same = [](const MgSpecTree& x, const MgSpecTree& y) {
            return x.n_nodes == y.n_nodes && x.k == y.k && x.n_alt == y.n_alt && x.max_depth == y.max_depth &&
                   std::memcmp(&x.meta, &y.meta, sizeof(MgTreeMetaDev)) == 0 &&
                   std::memcmp(x.parent, y.parent, sizeof(x.parent)) == 0 &&
                   std::memcmp(x.alt_of, y.alt_of, sizeof(x.alt_of)) == 0 &&
                   std::memcmp(x.prob, y.prob, sizeof(x.prob)) == 0;
        };
        mg::MgTreeBuildOptions o;
        o.max_nodes = 31u;
        auto spine_ok = [&](const MgSpecTree& t) {
            bool ok = true;
            for (uint32_t i = 0; ok && i < mg::kMgAdaptiveMinSpine; ++i)
                ok = t.parent[i + 1u] == int32_t(i) && t.ids[i + 1u] == draft[i];
            return ok;
        };

        // (a) uncertain (p = 0.25, #2 prior 0.5 * miss): scores are exact binary fractions =>
        //   5 #2 i0 | 6 #3 i0 | 7 #4 i0 | 8 #2 i1 | 9 #2->#2 i0 | 10 #2->#1 i0 | 11 #3 i1 | 12 #3->#1 i0 | 13 #4 i1 |
        //   14 #2 i2 | 15 #2->#2 i1 | 16 #2->#1 i1 | 17 #2->#1->#1 i0 | 18 #3 i2 | 19 #3->#1 i1 | 20 #4 i2 | 21 #2 i3 |
        //   22 #2->#2 i2 | 23 #2->#1 i2 | 24 draft[4] | 25 #2->#1->#1 i1 | 26 #3 i3 | 27 #3->#1 i2 | 28 #4 i3 |
        //   29 #2 i4 (sibling of 24) | 30 #2->#2 i3 => max depth 5: the deep chain 6 .. 15 traded for shallow branches.
        //   Ties (#4 i0 / #2 i1, #4 i1 / #2 i2, #4 i2 / #2 i3, #4 i3 / #2 i4) break by the shallower depth.
        MgSpecTree   u{};
        const Status su = mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, lo, a1, nullptr, a2, a3, nullptr, 0,
                                                       3000, &u, o);
        bool ok = su.ok() && u.n_nodes == 31u && u.k == 5u && u.max_depth == 5u && u.n_alt == 25u && topo_ok(u) &&
                  spine_ok(u);
        struct Want {
            uint32_t node;
            int32_t  parent, id, alt_of;
        };
        const Want wu[] = {
            {5, 0, a1[0], 0},         {6, 0, a2[0], 0},         {7, 0, a3[0], 0},        {8, 1, a1[1], 1},
            {9, 5, a1[1], -1},        {10, 5, draft[1], -1},    {11, 1, a2[1], 1},       {12, 6, draft[1], -1},
            {13, 1, a3[1], 1},        {14, 2, a1[2], 2},        {15, 8, a1[2], -1},      {16, 8, draft[2], -1},
            {17, 10, draft[2], -1},   {18, 2, a2[2], 2},        {19, 11, draft[2], -1},  {20, 2, a3[2], 2},
            {21, 3, a1[3], 3},        {22, 14, a1[3], -1},      {23, 14, draft[3], -1},  {24, 4, draft[4], -1},
            {25, 16, draft[3], -1},   {26, 3, a2[3], 3},        {27, 18, draft[3], -1},  {28, 3, a3[3], 3},
            {29, 4, a1[4], 4},        {30, 21, a1[4], -1},
        };
        for (const Want& w : wu)
            ok = ok && u.parent[w.node] == w.parent && u.ids[w.node] == w.id && u.alt_of[w.node] == w.alt_of;
        for (uint32_t c = 6; ok && c < u.n_nodes; ++c) ok = u.prob[c] <= u.prob[c - 1u];  // queue order
        report(ok, "adaptive32 p = 0.25: #2 / #3 / #4 + #2->#1 + #2->#1->#1 + #2->#2 + #3->#1 replace the deep chain "
                   "(k = 5 < 15, 31 nodes, exact layout)");
        int32_t tgt[kMgTreeMaxNodes] = {};
        for (uint32_t c = 0; c < kMgTreeMaxNodes; ++c) tgt[c] = -9;
        tgt[0]  = a1[0];     // reject draft[0], take #2 (node 5)
        tgt[5]  = draft[1];  // #2 -> #1 (node 10)
        tgt[10] = draft[2];  // #2 -> #1 -> #1 (node 17)
        tgt[17] = 77;        // bonus
        MgTreeAccept   acc;
        const uint32_t ne = mg::mg_tree_accept_greedy(u, tgt, 100, &acc, nullptr, 0);
        report(ne == 4u && acc.path_nodes[1] == 5 && acc.path_nodes[2] == 10 && acc.path_nodes[3] == 17 &&
                   acc.out_ids[3] == 77,
               "adaptive32 accept: #2 -> #1 -> #1 -> bonus = 4 tokens (comb31_v2 stops after 3)");

        // (b) confident (p = 0.96): the full depth-15 chain first (nodes 1 .. 15), then hedges (#2 i0 at 16)
        MgSpecTree   c{};
        const Status sc = mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, hi, a1, nullptr, a2, a3, nullptr, 0,
                                                       3000, &c, o);
        ok = sc.ok() && c.n_nodes == 31u && c.k == 15u && c.max_depth == 15u && c.n_alt == 15u && topo_ok(c);
        for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i)
            ok = c.parent[i + 1u] == int32_t(i) && c.ids[i + 1u] == draft[i] && c.alt_of[i + 1u] == -1;
        ok = ok && c.parent[16] == 0 && c.ids[16] == a1[0] && c.alt_of[16] == 0;
        report(ok, "adaptive32 p = 0.96: deep main chain to depth 15 (nodes 1 .. 15), hedges after it");
        for (uint32_t i = 0; i < kMgTreeMaxNodes; ++i) tgt[i] = i < kMgTreeMaxDraft ? draft[i] : -9;
        tgt[15] = 88;
        report(mg::mg_tree_accept_greedy(c, tgt, 100, &acc, nullptr, 0) == 16u && acc.out_ids[15] == 88,
               "adaptive32 p = 0.96 accept: full chain + bonus = 16 tokens");
        MgSpecTree nul{};  // probs == nullptr => prior 0.78 for every depth (still a valid tree)
        report(mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, nullptr, a1, nullptr, a2, a3, nullptr, 0, 3000,
                                            &nul, o)
                       .ok() &&
                   nul.n_nodes == 31u && topo_ok(nul) && spine_ok(nul),
               "adaptive32 probs == nullptr => prior model, 31 nodes");

        // (c) grafts at p = 0.25: core = spine + #2 i0..3 (5 .. 8), 6 graft nodes 9 .. 14 (5000 .. 5005 below node 2),
        // the queue fills 15 .. 30 (core #2 hedges adopted, no slot burned).
        const int32_t gid[10] = {draft[0], draft[1], 5000, 5001, 5002, 5003, 5004, 5005, 5006, 5007};
        const mg::MgSuffixGraft gb[1] = {{0, gid, 10}};
        MgSpecTree   g{};
        const Status sg = mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, lo, a1, nullptr, a2, a3, gb, 1, 3000,
                                                       &g, o);
        ok = sg.ok() && g.n_nodes == 31u && g.k == 8u && topo_ok(g) && spine_ok(g);
        for (uint32_t i = 0; ok && i < 4u; ++i)
            ok = g.parent[5u + i] == int32_t(i) && g.ids[5u + i] == a1[i] && g.alt_of[5u + i] == int32_t(i);
        for (uint32_t j = 0; ok && j < 6u; ++j)
            ok = g.ids[9u + j] == 5000 + int32_t(j) && g.parent[9u + j] == (j == 0u ? 2 : int32_t(8u + j)) &&
                 g.depth[9u + j] == int32_t(3u + j) && g.alt_of[9u + j] == -1 && g.prob[9u + j] == 1.0f;
        ok = ok && g.parent[15] == 0 && g.ids[15] == a2[0] && g.ids[30] == draft[4] && g.parent[30] == 4;
        report(ok, "adaptive32 graft: spine + core #2 i0..3 @5, 6 graft nodes @9 (budget 6), queue fills 15 .. 30");
        // confident + a graft retracing the whole draft: the graft lays draft[4 .. 9], the queue adopts them => k = 15
        const mg::MgSuffixGraft gd[1] = {{0, draft, kMgTreeMaxDraft}};
        MgSpecTree   d{};
        const Status sd = mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, hi, a1, nullptr, a2, a3, gd, 1, 3000,
                                                       &d, o);
        for (uint32_t i = 0; i < kMgTreeMaxNodes; ++i) tgt[i] = -9;
        {
            int32_t cur = 0;  // follow the draft chain through the tree
            for (uint32_t i = 0; i < kMgTreeMaxDraft && cur >= 0; ++i) {
                tgt[cur]     = draft[i];
                int32_t next = -1;
                for (uint32_t x = 1; x < d.n_nodes; ++x)
                    if (d.parent[x] == cur && d.ids[x] == draft[i]) next = int32_t(x);
                cur = next;
            }
            if (cur >= 0) tgt[cur] = 99;
        }
        report(sd.ok() && d.n_nodes == 31u && d.k == 15u && topo_ok(d) &&
                   mg::mg_tree_accept_greedy(d, tgt, 100, &acc, nullptr, 0) == 16u && acc.out_ids[15] == 99,
               "adaptive32 p = 0.96 + graft echoing the draft: chain nodes adopted, still depth 15 (16 tokens)");
        // echo-only grafts (spine / core #2 / out-of-vocab / below an unplaced chain node) => no-graft tree bit for bit
        const int32_t echo[3] = {a1[0], 999999, 6000};
        const mg::MgSuffixGraft ge[3] = {{0, draft, 4}, {0, echo, 3}, {6, gid, 3}};
        MgSpecTree   e{};
        const Status se = mg::mg_tree_build_adaptive32(5, draft, kMgTreeMaxDraft, lo, a1, nullptr, a2, a3, ge, 3, 3000,
                                                       &e, o);
        report(se.ok() && same(e, u), "adaptive32 echo-only grafts == the no-graft tree bit for bit");
        // R = 15 (< kMgAdaptiveGraftMinNodes, k = 10): grafts ignored
        mg::MgTreeBuildOptions o15 = o;
        o15.max_nodes              = 15u;
        MgSpecTree x15{}, y15{};
        int32_t    sd10[10];
        for (uint32_t i = 0; i < 10u; ++i) sd10[i] = draft[i];
        report(mg::mg_tree_build_adaptive32(5, sd10, 10, lo, a1, nullptr, a2, a3, gb, 1, 3000, &x15, o15).ok() &&
                   mg::mg_tree_build_adaptive32(5, sd10, 10, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &y15, o15).ok() &&
                   same(x15, y15) && x15.n_nodes == 15u,
               "adaptive32 R = 15: grafts ignored");

        // (d) invalid arguments => InvalidArgument, out untouched
        MgSpecTree w{};
        w.n_nodes = 77u;
        const mg::MgSuffixGraft g5[5] = {gb[0], gb[0], gb[0], gb[0], gb[0]};
        mg::MgTreeBuildOptions  o65 = o;
        o65.max_nodes               = 65u;
        mg::MgTreeBuildOptions o0   = o;
        o0.vocab                    = 0u;
        auto inv = [&](const Status& s) { return s.code == ErrorCode::InvalidArgument; };
        constexpr uint32_t K = kMgTreeMaxDraft;
        bool rej = inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, g5, 5, 3000, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 1, 3000, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, 16, lo, a1, nullptr, a2, a3, gb, 1, 3000, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, nullptr, 3, lo, a1, nullptr, a2, a3, gb, 1, 3000, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &w, o65)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &w, o0)) &&
                   inv(mg::mg_tree_build_adaptive32(-1, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, -1, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, 3, lo, a1, nullptr, a2, a3, gb, 1, INT32_MAX - 14, &w, o)) &&
                   inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, nullptr, o)) &&
                   w.n_nodes == 77u;
        mg::MgTreeBuildOptions o3 = o;
        o3.max_nodes              = 3u;  // < 1 + k
        rej = rej && inv(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &w, o3)) &&
              w.n_nodes == 77u &&
              mg::mg_tree_build_adaptive32(5, draft, 3, lo, a1, nullptr, a2, a3, gb, 1, INT32_MAX - 15, &w, o).ok() &&
              mg::mg_tree_build_adaptive32(5, draft, 3, lo, a1, nullptr, a2, a3, nullptr, 0, INT32_MAX - 3, &w, o).ok();
        report(rej, "adaptive32 invalid arguments rejected (out untouched); hist_pos + 15 fits with grafts");

        // ---- Wave G7b knobs (MgTreeBuildOptions::adaptive). p = 0.25: scores in units of 4^-4 (exact binary fractions
        // for every tie): H2(i) 96 / 4^i, H3 48, H4 24, C21 18, C22 23.4, C31 8.4, C211 3.6 (sharp: C21 21.6, C22 28.8,
        // C31 10.2, C211 4.86), deep chain draft[4] 1.0 (exact: 0.25).
        auto mono = [](const MgSpecTree& t) {  // parent.score >= child.score on every edge (anchor / spine 1.0f)
            bool ok = true;
            for (uint32_t x = 1; ok && x < t.n_nodes; ++x) ok = t.prob[t.parent[x]] >= t.prob[x];
            return ok;
        };
        auto has_node = [](const MgSpecTree& t, int32_t parent, int32_t id) {
            for (uint32_t x = 1; x < t.n_nodes; ++x)
                if (t.parent[x] == parent && t.ids[x] == id) return int32_t(x);
            return -1;
        };
        // (e) explicit default knobs == the G6b trees bit for bit (+ out_graft_nodes)
        {
            mg::MgTreeBuildOptions od = o;
            od.adaptive               = mg::MgAdaptiveTreeParams{};
            MgSpecTree x{}, y{};
            uint32_t   gx = 77u, gy = 77u;
            report(mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &x, od, &gx).ok() &&
                       mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &y, od, &gy).ok() &&
                       same(x, u) && same(y, g) && gx == 0u && gy == 6u && mono(u),
                   "adaptive32 default knobs == G6b bit for bit; out_graft_nodes 0 / 6");
        }
        // (f) exact_chain_gain: draft[4] scores surv(4) * p(4) = 0.25 units (was 1.0) => at R = 31 it drops out (nodes
        //     5 .. 23 unchanged, 24 .. 29 = the G6b nodes 25 .. 30, node 30 = #2 -> #1 of i3 (0.28125)); at R = 32 it is
        //     node 31 with prob 4^-5.
        {
            mg::MgTreeBuildOptions ox = o;
            ox.adaptive.exact_chain_gain = true;
            MgSpecTree x{};
            const Status sx = mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &x, ox);
            bool ok = sx.ok() && x.n_nodes == 31u && x.k == 5u && topo_ok(x) && spine_ok(x) && mono(x) &&
                      has_node(x, 4, draft[4]) < 0;
            for (uint32_t c = 5; ok && c < 24u; ++c)
                ok = x.parent[c] == u.parent[c] && x.ids[c] == u.ids[c] && x.alt_of[c] == u.alt_of[c] && x.prob[c] == u.prob[c];
            for (uint32_t c = 24; ok && c < 30u; ++c)
                ok = x.ids[c] == u.ids[c + 1u] && x.alt_of[c] == u.alt_of[c + 1u] && x.prob[c] == u.prob[c + 1u];
            ok = ok && x.parent[24] == 16 && x.parent[25] == 3 && x.parent[26] == 18 && x.parent[27] == 3 &&
                 x.parent[28] == 4 && x.parent[29] == 21;
            ok = ok && x.parent[30] == 21 && x.ids[30] == draft[4] && x.alt_of[30] == -1;
            for (uint32_t c = 6; ok && c < x.n_nodes; ++c) ok = x.prob[c] <= x.prob[c - 1u];
            report(ok, "adaptive32 exact_chain_gain p = 0.25: draft[4] (0.25 units) ranks below #2 -> #1 i3, R = 31 layout");
            mg::MgTreeBuildOptions ox32 = ox;
            ox32.max_nodes              = 32u;
            MgSpecTree x32{};
            ok = mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &x32, ox32).ok() &&
                 x32.n_nodes == 32u && topo_ok(x32) && mono(x32) && x32.parent[31] == 4 && x32.ids[31] == draft[4] &&
                 x32.prob[31] == 0.0009765625f;
            for (uint32_t c = 0; ok && c < 31u; ++c) ok = x32.parent[c] == x.parent[c] && x32.ids[c] == x.ids[c];
            report(ok, "adaptive32 exact_chain_gain R = 32: draft[4] = node 31, prob 4^-5 (its own acceptance)");
            // confident steps keep the full chain (every chain node still outranks every hedge)
            MgSpecTree xc{};
            ok = mg::mg_tree_build_adaptive32(5, draft, K, hi, a1, nullptr, a2, a3, nullptr, 0, 3000, &xc, ox).ok() &&
                 xc.n_nodes == 31u && xc.k == 15u && topo_ok(xc) && mono(xc);
            for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i) ok = xc.parent[i + 1u] == int32_t(i) && xc.ids[i + 1u] == draft[i];
            report(ok, "adaptive32 exact_chain_gain p = 0.96: full depth-15 chain, parent.score >= child.score");
        }
        // (g) sharp_cont: #2 -> #2 i0 (28.8) now outranks #4 i0 (24): 5 #2 i0 | 6 #3 i0 | 7 #2->#2 i0 | 8 #4 i0 |
        //     9 #2 i1 | 10 #2->#1 i0 | ... 17 #2->#1->#1 i0 | ... 25 draft[4]; k = 5.
        {
            mg::MgTreeBuildOptions os = o;
            os.adaptive.sharp_cont    = true;
            MgSpecTree x{};
            const Status sx = mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &x, os);
            bool ok = sx.ok() && x.n_nodes == 31u && x.k == 5u && topo_ok(x) && spine_ok(x) && mono(x);
            struct Want {
                uint32_t node;
                int32_t  parent, id, alt_of;
            };
            const Want ws[] = {
                {5, 0, a1[0], 0},      {6, 0, a2[0], 0},         {7, 5, a1[1], -1},        {8, 0, a3[0], 0},
                {9, 1, a1[1], 1},      {10, 5, draft[1], -1},    {17, 10, draft[2], -1},   {25, 4, draft[4], -1},
            };
            for (const Want& w : ws)
                ok = ok && x.parent[w.node] == w.parent && x.ids[w.node] == w.id && x.alt_of[w.node] == w.alt_of;
            for (uint32_t c = 6; ok && c < x.n_nodes; ++c) ok = x.prob[c] <= x.prob[c - 1u];
            // #2 -> #1 -> #1 = 0.90 * 0.90 = 0.81 of S2 * p(1) * p(2): node 17 vs its #2 hedge (node 5)
            ok = ok && x.prob[17] == float(double(u.prob[5]) * (0.25 * 0.90) * (0.25 * 0.90)) && x.prob[17] < x.prob[10] &&
                 x.prob[10] < x.prob[5];
            report(ok, "adaptive32 sharp_cont p = 0.25: #2->#2 / #2->#1 / #2->#1->#1 promoted (0.80 / 0.90 / 0.81)");
        }
        // (h) min_spine = 2: only draft[0 .. 1] are fixed; draft[2] joins the queue (16 units, after #2->#1 i0 = 18)
        {
            mg::MgTreeBuildOptions o2 = o;
            o2.adaptive.min_spine     = 2u;
            MgSpecTree x{};
            bool ok = mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, nullptr, 0, 3000, &x, o2).ok() &&
                      x.n_nodes == 31u && topo_ok(x) && mono(x) && x.parent[1] == 0 && x.ids[1] == draft[0] &&
                      x.parent[2] == 1 && x.ids[2] == draft[1] && x.parent[3] == 0 && x.ids[3] == a1[0] &&
                      x.parent[9] == 2 && x.ids[9] == draft[2] && x.alt_of[9] == -1 && x.prob[9] == 0.0625f;
            MgSpecTree xc{};  // confident: same chain shape, but draft[2 .. 3] now carry their queue scores
            ok = ok && mg::mg_tree_build_adaptive32(5, draft, K, hi, a1, nullptr, a2, a3, nullptr, 0, 3000, &xc, o2).ok() &&
                 xc.k == 15u && topo_ok(xc) && mono(xc) && xc.prob[1] == 1.0f && xc.prob[2] == 1.0f &&
                 xc.prob[3] < 1.0f && xc.prob[4] < xc.prob[3];
            for (uint32_t i = 0; ok && i < kMgTreeMaxDraft; ++i) ok = xc.parent[i + 1u] == int32_t(i) && xc.ids[i + 1u] == draft[i];
            report(ok, "adaptive32 min_spine = 2: spine draft[0 .. 1], draft[2] ranked by the queue (node 9 at p = 0.25)");
        }
        // (i) graft_cap: 0 => the no-graft tree bit for bit (out 0); 2 => exactly 2 graft nodes (5000 / 5001 @ 9 / 10)
        {
            mg::MgTreeBuildOptions og = o;
            og.adaptive.graft_cap     = 0u;
            MgSpecTree x{};
            uint32_t   gx = 77u;
            bool ok = mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &x, og, &gx).ok() &&
                      same(x, u) && gx == 0u;
            og.adaptive.graft_cap = 2u;
            MgSpecTree y{};
            uint32_t   gy = 77u;
            ok = ok && mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &y, og, &gy).ok() &&
                 gy == 2u && y.n_nodes == 31u && topo_ok(y) && spine_ok(y) && y.ids[9] == 5000 && y.parent[9] == 2 &&
                 y.ids[10] == 5001 && y.parent[10] == 9 && has_node(y, 10, 5002) < 0 && y.prob[9] == 1.0f;
            report(ok, "adaptive32 graft_cap = 0 => no-graft tree bit for bit; graft_cap = 2 => 2 graft nodes");
        }
        // (j) knobs out of range => InvalidArgument, out / out_graft_nodes untouched; the range ends are accepted
        {
            MgSpecTree x{};
            x.n_nodes = 77u;
            uint32_t gx = 55u;
            auto with = [&](uint32_t spine, uint32_t gcap) {
                mg::MgTreeBuildOptions ov = o;
                ov.adaptive.min_spine     = spine;
                ov.adaptive.graft_cap     = gcap;
                return mg::mg_tree_build_adaptive32(5, draft, K, lo, a1, nullptr, a2, a3, gb, 1, 3000, &x, ov, &gx);
            };
            bool ok = inv(with(0u, 6u)) && inv(with(16u, 6u)) && inv(with(4u, 17u)) && x.n_nodes == 77u && gx == 55u;
            ok = ok && with(1u, 0u).ok() && with(15u, 16u).ok() && x.n_nodes == 31u && topo_ok(x);
            report(ok, "adaptive32 knobs: min_spine 0 / 16, graft_cap 17 rejected (out untouched); 1 / 15 / 0 / 16 ok");
        }
    }
    {
        int32_t draft[6]  = {1, 2, 3, 4, 5, 6};
        int32_t none[6]   = {-1, -1, -1, -1, -1, -1};
        MgSpecTree   a{}, b{};
        const Status sa = mg::mg_tree_build(0, draft, 6, nullptr, nullptr, 0, &a);
        const Status sb = mg::mg_tree_build(0, draft, 6, none, nullptr, 0, &b);
        report(sa.ok() && sb.ok() && a.n_nodes == 7u && b.n_nodes == 7u && a.n_alt == 0u && b.n_alt == 0u &&
                   std::memcmp(&a.meta, &b.meta, sizeof(MgTreeMetaDev)) == 0,
               "no alternates (nullptr == all -1): main chain only");
    }
    {
        int32_t draft[6] = {10, 11, 12, 13, 14, 15};
        int32_t alt[6]   = {10, 99, -5, 202048, 11, 13};  // dup, ok, negative, out of vocab, ok (dup elsewhere), ok
        MgSpecTree   t{};
        const Status s = mg::mg_tree_build(0, draft, 6, alt, nullptr, 50, &t);
        report(s.ok() && t.n_nodes == 10u && t.n_alt == 3u && t.ids[7] == 99 && t.parent[7] == 1 && t.ids[8] == 11 &&
                   t.parent[8] == 4 && t.ids[9] == 13 && t.parent[9] == 5 && t.alt_of[9] == 5,
               "duplicate (== draft) / negative / out-of-vocab alternates dropped; kept ones numbered by depth");
    }
    {
        int32_t draft[5] = {1, 2, 3, 4, 5};
        int32_t alt[5]   = {11, 12, 13, 14, 15};
        float   pr[5]    = {0.1f, 0.9f, 0.5f, 0.9f, 0.05f};
        mg::MgTreeBuildOptions opt;
        opt.max_nodes = 1u + 5u + 2u;  // room for two alternates
        MgSpecTree   t{};
        const Status s = mg::mg_tree_build(0, draft, 5, alt, pr, 0, &t, opt);
        report(s.ok() && t.n_nodes == 8u && t.ids[6] == 12 && t.ids[7] == 14,
               "R budget keeps the 2 most probable alternates (0.9 @1, 0.9 @3), numbered by depth");
        opt.max_nodes    = kMgTreeMaxNodes;
        opt.min_alt_prob = 0.5f;
        const Status s2  = mg::mg_tree_build(0, draft, 5, alt, pr, 0, &t, opt);
        report(s2.ok() && t.n_nodes == 9u && t.ids[6] == 12 && t.ids[7] == 13 && t.ids[8] == 14,
               "min_alt_prob 0.5 keeps alternates with p >= 0.5");
        opt.max_nodes = 1u + 5u + 1u;
        float tie[5]  = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
        const Status s3 = mg::mg_tree_build(0, draft, 5, alt, tie, 0, &t, opt);
        report(s3.ok() && t.n_nodes == 7u && t.ids[6] == 11, "probability ties keep the lowest depth");
    }
    {
        mg::MgDFlashProposal p;
        p.k      = 3;
        p.ids[0] = 4;
        p.ids[1] = 5;
        p.ids[2] = 6;
        const int32_t alt[3] = {-1, 9, -1};
        MgSpecTree    t{};
        const Status  s = mg::mg_tree_build_from_proposal(3, p, alt, nullptr, 10, &t);
        report(s.ok() && t.n_nodes == 5u && t.ids[3] == 6 && t.ids[4] == 9 && t.parent[4] == 1,
               "MgDFlashProposal overload");
    }
    {
        int32_t       draft[16] = {};
        MgSpecTree    t{};
        t.n_nodes               = 77u;
        mg::MgTreeBuildOptions o;
        bool          ok = true;
        ok = ok && mg::mg_tree_build(0, draft, 16, nullptr, nullptr, 0, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(-1, draft, 3, nullptr, nullptr, 0, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(202048, draft, 3, nullptr, nullptr, 0, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(0, draft, 3, nullptr, nullptr, -1, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(0, nullptr, 3, nullptr, nullptr, 0, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(0, draft, 3, nullptr, nullptr, INT32_MAX - 1, &t).code ==
                       ErrorCode::InvalidArgument;
        o.max_nodes = 3u;
        ok = ok && mg::mg_tree_build(0, draft, 3, nullptr, nullptr, 0, &t, o).code == ErrorCode::InvalidArgument;
        draft[2] = 202048;
        ok = ok && mg::mg_tree_build(0, draft, 3, nullptr, nullptr, 0, &t).code == ErrorCode::InvalidArgument;
        ok = ok && mg::mg_tree_build(0, draft, 3, nullptr, nullptr, 0, nullptr).code == ErrorCode::InvalidArgument;
        report(ok && t.n_nodes == 77u, "invalid arguments => InvalidArgument, out untouched");
        MgSpecTree   z{};
        const Status sz = mg::mg_tree_build(0, nullptr, 0, nullptr, nullptr, 0, &z);
        report(sz.ok() && z.n_nodes == 1u && z.k == 0u, "k = 0 => anchor-only tree");
    }
}

void cpu_accept_tests() {
    section("greedy acceptance");
    // Tree: anchor 100, main 1..5 = {11, 12, 13, 14, 15}, alternates at depth 1 (21, parent 0) and 3 (23, parent 2).
    const int32_t draft[5] = {11, 12, 13, 14, 15};
    const int32_t alt[5]   = {21, -1, 23, -1, -1};
    MgSpecTree    t{};
    const Status  s = mg::mg_tree_build(100, draft, 5, alt, nullptr, 40, &t);
    report(s.ok() && t.n_nodes == 8u && t.ids[6] == 21 && t.parent[6] == 0 && t.ids[7] == 23 && t.parent[7] == 2,
           "acceptance fixture tree");
    const int32_t none[1] = {-7};
    {
        int32_t tgt[8] = {11, 12, 13, 14, 15, 77, 0, 0};
        MgTreeAccept a;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, 100, &a, none, 1);
        bool ok = n == 6u && a.n_emit == 6u && !a.stopped;
        for (uint32_t i = 0; ok && i < 6u; ++i) ok = a.path_nodes[i] == int32_t(i) && a.out_ids[i] == tgt[i];
        report(ok, "full main-chain hit: n_emit = k + 1 (bonus 77)");
        MgTreeMetaDev m = t.meta;
        mg::mg_tree_meta_set_commit(&m, a);
        bool cm = m.n_commit == 6;
        for (uint32_t j = 0; j < kMgTreeMaxNodes; ++j) cm = cm && m.commit_nodes[j] == (j < 6u ? int32_t(j) : -1);
        report(cm, "commit image: n_commit 6, commit_nodes 0..5, -1 after");
    }
    {
        int32_t tgt[8] = {21, 0, 0, 0, 0, 0, 55, 0};  // draft[0] = 11 rejected, alternate 21 verified
        MgTreeAccept a;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, 100, &a, none, 1);
        report(n == 2u && a.path_nodes[1] == 6 && a.out_ids[0] == 21 && a.out_ids[1] == 55,
               "reject draft[0] -> alternate hit: emits 21 + bonus 55 from the alternate row");
    }
    {
        int32_t tgt[8] = {11, 12, 23, 0, 0, 0, 0, 66};  // draft[2] = 13 rejected at node 2, alternate 23 (node 7) hit
        MgTreeAccept a;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, 100, &a, none, 1);
        report(n == 4u && a.path_nodes[3] == 7 && a.out_ids[2] == 23 && a.out_ids[3] == 66,
               "accept 2 drafts, reject draft[2] -> alternate hit at depth 3");
    }
    {
        int32_t tgt[8] = {11, 30, 0, 0, 0, 0, 0, 0};  // draft[1] = 12 rejected, no alternate at depth 2
        MgTreeAccept a;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, 100, &a, none, 1);
        report(n == 2u && a.path_nodes[1] == 1 && a.out_ids[1] == 30, "reject without alternate: correction token");
        int32_t tgt2[8] = {31, 0, 0, 0, 0, 0, 0, 0};  // draft[0] and alternate 21 both rejected
        const uint32_t n2 = mg::mg_tree_accept_greedy(t, tgt2, 100, &a, none, 1);
        report(n2 == 1u && a.out_ids[0] == 31 && a.path_nodes[0] == 0, "reject -> alternate miss: 1 token");
    }
    {
        const int32_t stops[2] = {13, 200008};
        int32_t       tgt[8]   = {11, 12, 13, 14, 15, 77, 0, 0};  // the verified token 13 is a stop id
        MgTreeAccept  a;
        const uint32_t n = mg::mg_tree_accept_greedy(t, tgt, 100, &a, stops, 2);
        report(n == 3u && a.stopped && a.out_ids[2] == 13, "stop token in the middle: emission ends at the stop id");
        const int32_t stop21[1] = {21};
        int32_t       tgt2[8]   = {21, 0, 0, 0, 0, 0, 9, 0};
        const uint32_t n2 = mg::mg_tree_accept_greedy(t, tgt2, 100, &a, stop21, 1);
        report(n2 == 1u && a.stopped && a.out_ids[0] == 21, "stop token == alternate id: never walks into the stop");
    }
    {
        int32_t      tgt[8] = {11, 12, 13, 14, 15, 77, 0, 0};
        MgTreeAccept a;
        const uint32_t n3 = mg::mg_tree_accept_greedy(t, tgt, 3, &a, none, 1);
        report(n3 == 3u && a.out_ids[2] == 13, "remaining (max_tokens) truncation: n_emit == remaining");
        const uint32_t n0 = mg::mg_tree_accept_greedy(t, tgt, 0, &a, none, 1);
        report(n0 == 0u && a.n_emit == 0u, "remaining 0 => nothing emitted");
    }
}

void cpu_helper_tests() {
    section("key-range / ancestor helpers, rollback flag");
    Rng        r(7);
    MgSpecTree t = make_tree(r, 5000, 15, 1);
    bool       ok = true;
    for (uint32_t c = 0; c < t.n_nodes; ++c) {
        const mg::MgTreeKeyRange s = mg::mg_tree_key_range(t.meta, c, 32, false, 2048, 2048, 0);
        const mg::MgTreeKeyRange f = mg::mg_tree_key_range(t.meta, c, 32, true, 1, 0, 1u << 20);
        ok = ok && s.hi == t.pos[c] + 1 && s.lo == t.pos[c] + 1 - 2048 && f.lo == 0 && f.hi == t.pos[c] + 1;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, c, path);
        for (uint32_t d = 0; d < len; ++d) ok = ok && mg::mg_tree_ancestor_at(t.meta, c, 5000 + d, 32) == path[d];
    }
    const mg::MgTreeKeyRange pad = mg::mg_tree_key_range(t.meta, t.n_nodes, 32, false, 2048, 2048, 0);
    const mg::MgTreeKeyRange cut = mg::mg_tree_key_range(t.meta, 3, 2, false, 2048, 2048, 0);
    report(ok && pad.lo == 0 && pad.hi == 0 && cut.hi == 0, "SWA / full ranges, path ancestors, padding rows empty");
    const mg::MgTreeKeyRange w0 = mg::mg_tree_key_range(t.meta, 4, 32, false, 100, 0, 0);
    report(w0.lo == t.pos[4] - 100 && w0.hi == t.pos[4] + 1, "window 0: ring-limited lo = node_pos - ring_cap");

    ::setenv(mg::kMgNoTreeVerifyEnv, "1", 1);
    const bool off = !mg::mg_tree_verify_enabled();
    ::setenv(mg::kMgNoTreeVerifyEnv, "0", 1);
    const bool on0 = mg::mg_tree_verify_enabled();
    ::unsetenv(mg::kMgNoTreeVerifyEnv);
    report(off && on0 && mg::mg_tree_verify_enabled(), "STATOR_NO_MG_TREE_VERIFY rollback flag");

    ::unsetenv(mg::kMgSmartTreeEnv);
    ::unsetenv(mg::kMgNoSmartTreeEnv);
    const bool def_off = !mg::mg_smart_tree_enabled();
    ::setenv(mg::kMgSmartTreeEnv, "1", 1);
    const bool opt_in = mg::mg_smart_tree_enabled();
    ::setenv(mg::kMgNoSmartTreeEnv, "1", 1);
    const bool killed = !mg::mg_smart_tree_enabled();
    ::unsetenv(mg::kMgSmartTreeEnv);
    ::unsetenv(mg::kMgNoSmartTreeEnv);
    report(def_off && opt_in && killed,
           "smart tree default OFF, STATOR_MG_SMART_TREE=1 opt-in, STATOR_NO_MG_SMART_TREE=1 kill switch wins");

    const bool latched = mg::mg_comb31_v2_latched();
    ::unsetenv(mg::kMgComb31V2Env);
    ::unsetenv(mg::kMgNoComb31V2Env);
    const bool v2_def_off = !mg::mg_comb31_v2_enabled();
    ::setenv(mg::kMgComb31V2Env, "0", 1);
    const bool v2_zero_off = !mg::mg_comb31_v2_enabled();
    ::setenv(mg::kMgComb31V2Env, "1", 1);
    const bool v2_opt_in = mg::mg_comb31_v2_enabled();
    ::setenv(mg::kMgNoComb31V2Env, "0", 1);
    const bool v2_kill0 = mg::mg_comb31_v2_enabled();
    ::setenv(mg::kMgNoComb31V2Env, "1", 1);
    const bool v2_killed = !mg::mg_comb31_v2_enabled();
    ::unsetenv(mg::kMgComb31V2Env);
    ::unsetenv(mg::kMgNoComb31V2Env);
    report(v2_def_off && v2_zero_off && v2_opt_in && v2_kill0 && v2_killed && mg::mg_comb31_v2_latched() == latched &&
               mg::MgTreeBuildOptions{}.comb31_v2 < 0,
           "comb64 v2 default OFF, STATOR_MG_COMB31_V2=1 opt-in, STATOR_NO_MG_COMB31_V2=1 kill switch wins, latched once");

    ::unsetenv(mg::kMgHybridTreeV2Env);
    ::unsetenv(mg::kMgNoHybridTreeV2Env);
    ::unsetenv(mg::kMgHybridTreeEnv);
    const bool h2_def_off = !mg::mg_hybrid_tree_v2_enabled();
    ::setenv(mg::kMgHybridTreeEnv, "1", 1);  // hybrid64's opt-in does not enable hybrid_v2 (and vice versa)
    const bool h2_indep = !mg::mg_hybrid_tree_v2_enabled();
    ::unsetenv(mg::kMgHybridTreeEnv);
    ::setenv(mg::kMgHybridTreeV2Env, "0", 1);
    const bool h2_zero_off = !mg::mg_hybrid_tree_v2_enabled();
    ::setenv(mg::kMgHybridTreeV2Env, "1", 1);
    const bool h2_opt_in = mg::mg_hybrid_tree_v2_enabled() && !mg::mg_hybrid_tree_enabled();
    ::setenv(mg::kMgNoHybridTreeV2Env, "0", 1);
    const bool h2_kill0 = mg::mg_hybrid_tree_v2_enabled();
    ::setenv(mg::kMgNoHybridTreeV2Env, "1", 1);
    const bool h2_killed = !mg::mg_hybrid_tree_v2_enabled();
    ::unsetenv(mg::kMgHybridTreeV2Env);
    ::unsetenv(mg::kMgNoHybridTreeV2Env);
    report(h2_def_off && h2_indep && h2_zero_off && h2_opt_in && h2_kill0 && h2_killed &&
               std::strcmp(mg::kMgHybridTreeV2Env, "STATOR_MG_HYBRID_TREE_V2") == 0 &&
               std::strcmp(mg::kMgNoHybridTreeV2Env, "STATOR_NO_MG_HYBRID_TREE_V2") == 0,
           "hybrid_v2 default OFF, STATOR_MG_HYBRID_TREE_V2=1 opt-in (independent of STATOR_MG_HYBRID_TREE), "
           "STATOR_NO_MG_HYBRID_TREE_V2=1 kill switch wins");

    ::unsetenv(mg::kMgAdaptiveTree32Env);
    ::unsetenv(mg::kMgNoAdaptiveTree32Env);
    ::unsetenv(mg::kMgHybridTreeV2Env);
    const bool a_def_off = !mg::mg_adaptive_tree32_enabled();
    ::setenv(mg::kMgHybridTreeV2Env, "1", 1);  // hybrid_v2's opt-in does not enable adaptive32 (and vice versa)
    const bool a_indep = !mg::mg_adaptive_tree32_enabled();
    ::unsetenv(mg::kMgHybridTreeV2Env);
    ::setenv(mg::kMgAdaptiveTree32Env, "0", 1);
    const bool a_zero_off = !mg::mg_adaptive_tree32_enabled();
    ::setenv(mg::kMgAdaptiveTree32Env, "1", 1);
    const bool a_opt_in = mg::mg_adaptive_tree32_enabled() && !mg::mg_hybrid_tree_v2_enabled();
    ::setenv(mg::kMgNoAdaptiveTree32Env, "0", 1);
    const bool a_kill0 = mg::mg_adaptive_tree32_enabled();
    ::setenv(mg::kMgNoAdaptiveTree32Env, "1", 1);
    const bool a_killed = !mg::mg_adaptive_tree32_enabled();
    ::unsetenv(mg::kMgAdaptiveTree32Env);
    const bool a_kill_only = !mg::mg_adaptive_tree32_enabled();
    ::unsetenv(mg::kMgNoAdaptiveTree32Env);
    report(a_def_off && a_indep && a_zero_off && a_opt_in && a_kill0 && a_killed && a_kill_only &&
               std::strcmp(mg::kMgAdaptiveTree32Env, "STATOR_MG_ADAPTIVE_TREE32") == 0 &&
               std::strcmp(mg::kMgNoAdaptiveTree32Env, "STATOR_NO_MG_ADAPTIVE_TREE32") == 0,
           "adaptive32 default OFF, STATOR_MG_ADAPTIVE_TREE32=1 opt-in (independent of STATOR_MG_HYBRID_TREE_V2), "
           "STATOR_NO_MG_ADAPTIVE_TREE32=1 kill switch wins");

    // Wave G7b adaptive32 knobs: pure parser + environment reader (defaults == G6b).
    {
        auto pk = [](const char* s) { return mg::mg_adaptive_parse_knob(s, 1u, 15u, 4u); };
        const bool parse_ok = pk(nullptr) == 4u && pk("") == 4u && pk("abc") == 4u && pk("7x") == 4u &&
                              pk(" ") == 4u && pk("+") == 4u && pk("7") == 7u && pk("+7") == 7u && pk("1") == 1u &&
                              pk("15") == 15u && pk("0") == 1u && pk("-3") == 1u && pk("16") == 15u &&
                              pk("99999999999999999999999") == 15u && pk("-99999999999999999999999") == 1u &&
                              mg::mg_adaptive_parse_knob("0", 0u, 16u, 6u) == 0u &&
                              mg::mg_adaptive_parse_knob("17", 0u, 16u, 6u) == 16u &&
                              mg::mg_adaptive_parse_knob("x", 0u, 16u, 6u) == 6u;
        report(parse_ok, "adaptive32 knob parser: unset / empty / garbage => default, numeric clamped to [lo, hi]");

        const char* const names[4] = {mg::kMgAdapMinSpineEnv, mg::kMgAdapGraftCapEnv, mg::kMgAdapExactChainEnv,
                                      mg::kMgAdapSharpContEnv};
        for (const char* n : names) ::unsetenv(n);
        const mg::MgAdaptiveTreeParams d = mg::mg_adaptive_tree_params_from_env();
        const mg::MgAdaptiveTreeParams b{};
        const bool def_ok = d.min_spine == 4u && d.graft_cap == 6u && !d.exact_chain_gain && !d.sharp_cont &&
                            b.min_spine == mg::kMgAdaptiveMinSpine && b.graft_cap == mg::kMgAdaptiveGraftCap &&
                            !b.exact_chain_gain && !b.sharp_cont && mg::MgTreeBuildOptions{}.adaptive.min_spine == 4u &&
                            mg::MgTreeBuildOptions{}.adaptive.graft_cap == 6u;
        ::setenv(mg::kMgAdapMinSpineEnv, "2", 1);
        ::setenv(mg::kMgAdapGraftCapEnv, "0", 1);
        ::setenv(mg::kMgAdapExactChainEnv, "1", 1);
        ::setenv(mg::kMgAdapSharpContEnv, "yes", 1);
        const mg::MgAdaptiveTreeParams e = mg::mg_adaptive_tree_params_from_env();
        const bool set_ok = e.min_spine == 2u && e.graft_cap == 0u && e.exact_chain_gain && e.sharp_cont;
        ::setenv(mg::kMgAdapMinSpineEnv, "40", 1);
        ::setenv(mg::kMgAdapGraftCapEnv, "99", 1);
        ::setenv(mg::kMgAdapExactChainEnv, "0", 1);
        ::setenv(mg::kMgAdapSharpContEnv, "", 1);
        const mg::MgAdaptiveTreeParams c = mg::mg_adaptive_tree_params_from_env();
        const bool clamp_ok = c.min_spine == 15u && c.graft_cap == 16u && !c.exact_chain_gain && !c.sharp_cont;
        for (const char* n : names) ::unsetenv(n);
        report(def_ok && set_ok && clamp_ok && std::strcmp(mg::kMgAdapMinSpineEnv, "STATOR_MG_ADAP_MIN_SPINE") == 0 &&
                   std::strcmp(mg::kMgAdapGraftCapEnv, "STATOR_MG_ADAP_GRAFT_CAP") == 0 &&
                   std::strcmp(mg::kMgAdapExactChainEnv, "STATOR_MG_ADAP_EXACT_CHAIN") == 0 &&
                   std::strcmp(mg::kMgAdapSharpContEnv, "STATOR_MG_ADAP_SHARP_CONT") == 0,
               "adaptive32 knobs from env: defaults 4 / 6 / off / off, STATOR_MG_ADAP_* set / clamped / \"\" / \"0\"");
    }
}

// =====================================================================================================================
// GPU section
// =====================================================================================================================
struct SwaCase {
    int32_t  hist;
    uint32_t window, cap, kh, G, k, alt_every;
    bool     split, deep;
    uint32_t pad;
};

// Tree attention vs sequential 1-row decode along every path + ring commit of the accepted path.
void gpu_swa_case(const SwaCase& c, uint64_t seed) {
    Rng            r(seed);
    MgSpecTree     t     = c.deep ? deep_tree(c.hist) : make_tree(r, c.hist, c.k, c.alt_every);
    const uint32_t rows  = std::min<uint32_t>(kMgTreeMaxNodes, t.n_nodes + c.pad);
    const uint32_t qh    = c.kh * c.G, width = c.kh * mgk::kMgHeadDim;
    const size_t   sq    = size_t(qh) * mgk::kMgHeadDim;
    const size_t   nring = size_t(c.cap) * width;
    Managed<uint16_t> q(rows * sq), ks(size_t(rows) * width), vs(size_t(rows) * width), kr(nring), vr(nring),
        kr2(nring), vr2(nring), o1(rows * sq), o2(rows * sq);
    Managed<float>         part(mgk::mg_tree_attn_partial_bytes(rows, qh) / 4u);
    Managed<MgTreeMetaDev> meta(1);
    if (q.p == nullptr || kr2.p == nullptr || part.p == nullptr || meta.p == nullptr || o2.p == nullptr) {
        report(false, "SWA case alloc");
        return;
    }
    fill_bf16(q.p, q.n, r, 2.0f);
    fill_bf16(ks.p, ks.n, r, 1.0f);
    fill_bf16(vs.p, vs.n, r, 1.0f);
    std::vector<uint16_t> ek(nring), ev(nring);
    fill_bf16(ek.data(), nring, r, 1.0f);
    fill_bf16(ev.data(), nring, r, 1.0f);
    std::memcpy(kr.p, ek.data(), nring * 2u);
    std::memcpy(vr.p, ev.data(), nring * 2u);
    std::memset(o1.p, 0xA5, o1.bytes());
    *meta.p             = t.meta;
    float*         pp   = c.split ? part.p : nullptr;
    const uint64_t pb   = c.split ? part.bytes() : 0u;
    Status         s    = mgk::mg_swa_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kr.p, vr.p, o1.p, pp, pb, rows, qh, c.kh,
                                                      mgk::kMgHeadDim, c.cap, c.window, meta.p);
    bool ok = s.ok() && dev_sync();
    const bool ring_same = ok && std::memcmp(kr.p, ek.data(), nring * 2u) == 0 &&
                           std::memcmp(vr.p, ev.data(), nring * 2u) == 0;
    bool pad_zero = ok;
    for (size_t i = size_t(t.n_nodes) * sq; pad_zero && i < size_t(rows) * sq; ++i) pad_zero = o1.p[i] == 0u;
    for (uint32_t leaf = 0; ok && leaf < t.n_nodes; ++leaf) {
        if (!is_leaf(t, leaf)) continue;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, leaf, path);
        std::memcpy(kr2.p, ek.data(), nring * 2u);
        std::memcpy(vr2.p, ev.data(), nring * 2u);
        for (uint32_t d = 0; ok && d < len; ++d) {
            const size_t  node = size_t(path[d]);
            const int32_t pos  = c.hist + int32_t(d);
            ok = mgk::mg_swa_attn_exact(nullptr, q.p + node * sq, ks.p + node * width, vs.p + node * width, kr2.p,
                                        vr2.p, o2.p + node * sq, pp, pb, 1, qh, c.kh, mgk::kMgHeadDim, c.cap, c.window,
                                        nullptr, pos)
                     .ok() &&
                 mgk::mg_swa_kv_write_exact(nullptr, ks.p + node * width, vs.p + node * width, kr2.p, vr2.p, 1, c.kh,
                                            mgk::kMgHeadDim, c.cap, nullptr, pos)
                     .ok();
        }
        ok = ok && dev_sync();
    }
    bool same = ok;
    for (uint32_t n = 0; same && n < t.n_nodes; ++n) same = std::memcmp(o1.p + n * sq, o2.p + n * sq, sq * 2u) == 0;
    report(ok && same && ring_same && pad_zero,
           "SWA tree (n %u, rows %u, hist %d, window %u, cap %u, %u/%u heads, split %d%s) == sequential 1-row path "
           "decode (bitwise); ring untouched; padding +0.0",
           t.n_nodes, rows, c.hist, c.window, c.cap, qh, c.kh, c.split ? 1 : 0, c.deep ? ", depth 62" : "");

    // Accept a path that takes the alternate at depth 1 when present (else the main chain) and commit it.
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t n = 0; n < t.n_nodes; ++n) tgt[n] = -3;
    for (uint32_t n = 0; n < t.n_nodes; ++n) {
        const int32_t p = t.parent[n];
        if (p >= 0 && tgt[p] == -3) tgt[p] = t.ids[n];  // lowest-index child (main chain)
    }
    for (uint32_t n = 0; n < t.n_nodes; ++n)
        if (t.alt_of[n] == 0) tgt[0] = t.ids[n];  // prefer the depth-1 alternate
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, 64, &acc, nullptr, 0);
    MgTreeMetaDev  cm = t.meta;
    mg::mg_tree_meta_set_commit(&cm, acc);
    *meta.p = cm;
    s       = mgk::mg_tree_kv_commit_swa_exact(nullptr, ks.p, vs.p, kr.p, vr.p, rows, c.kh, mgk::kMgHeadDim, c.cap,
                                               meta.p);
    ok      = s.ok() && dev_sync();
    const int32_t j0 = std::max<int32_t>(0, int32_t(ne) - int32_t(c.cap));
    for (int32_t j = j0; j < int32_t(ne); ++j) {
        const size_t slot = size_t((int64_t(c.hist) + j) % int64_t(c.cap));
        std::memcpy(ek.data() + slot * width, ks.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
        std::memcpy(ev.data() + slot * width, vs.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
    }
    report(ok && ne >= 1u && std::memcmp(kr.p, ek.data(), nring * 2u) == 0 &&
               std::memcmp(vr.p, ev.data(), nring * 2u) == 0,
           "SWA commit compaction: %u accepted path rows -> ring slots (hist + j) %% cap, rejected rows absent", ne);
}

struct FullCase {
    int32_t  hist;
    uint32_t pt, kh, G, k, alt_every;
    bool     split, deep;
};

void gpu_full_case(const FullCase& c, uint64_t seed) {
    Rng            r(seed);
    MgSpecTree     t     = c.deep ? deep_tree(c.hist) : make_tree(r, c.hist, c.k, c.alt_every);
    const uint32_t rows  = t.n_nodes;
    const uint32_t qh    = c.kh * c.G, width = c.kh * mgk::kMgHeadDim;
    const size_t   sq    = size_t(qh) * mgk::kMgHeadDim;
    const uint32_t nblk  = uint32_t((uint64_t(c.hist) + kMgTreeMaxNodes + c.pt - 1u) / c.pt);
    const uint32_t pages = nblk + 2u;
    const size_t   npool = size_t(pages) * c.pt * width;
    Managed<uint16_t> q(rows * sq), ks(size_t(rows) * width), vs(size_t(rows) * width), kp(npool), vp(npool),
        kp2(npool), vp2(npool), o1(rows * sq), o2(rows * sq);
    Managed<int32_t>       table(nblk);
    Managed<float>         part(mgk::mg_tree_attn_partial_bytes(rows, qh) / 4u);
    Managed<MgTreeMetaDev> meta(1);
    if (q.p == nullptr || vp2.p == nullptr || table.p == nullptr || part.p == nullptr || meta.p == nullptr ||
        o2.p == nullptr) {
        report(false, "full case alloc");
        return;
    }
    fill_bf16(q.p, q.n, r, 2.0f);
    fill_bf16(ks.p, ks.n, r, 1.0f);
    fill_bf16(vs.p, vs.n, r, 1.0f);
    std::vector<uint16_t> pk(npool), pv(npool);
    fill_bf16(pk.data(), npool, r, 1.0f);
    fill_bf16(pv.data(), npool, r, 1.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    for (uint32_t i = 0; i < nblk; ++i) table.p[i] = perm[i];
    std::memcpy(kp.p, pk.data(), npool * 2u);
    std::memcpy(vp.p, pv.data(), npool * 2u);
    std::memcpy(kp2.p, pk.data(), npool * 2u);
    std::memcpy(vp2.p, pv.data(), npool * 2u);
    *meta.p = t.meta;
    const mgk::MgPagedKv kv{kp.p, vp.p, nullptr, nullptr, table.p, c.pt, pages, nblk, KVDtype::BF16};
    const mgk::MgPagedKv kv2{kp2.p, vp2.p, nullptr, nullptr, table.p, c.pt, pages, nblk, KVDtype::BF16};
    float*               pp = c.split ? part.p : nullptr;
    const uint64_t       pb = c.split ? part.bytes() : 0u;
    Status s = mgk::mg_full_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kv, o1.p, pp, pb, rows, qh, c.kh,
                                            mgk::kMgHeadDim, meta.p);
    bool ok  = s.ok() && dev_sync();
    const bool pool_same = ok && std::memcmp(kp.p, pk.data(), npool * 2u) == 0 &&
                           std::memcmp(vp.p, pv.data(), npool * 2u) == 0;
    for (uint32_t leaf = 0; ok && leaf < t.n_nodes; ++leaf) {
        if (!is_leaf(t, leaf)) continue;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, leaf, path);
        for (uint32_t d = 0; ok && d < len; ++d) {
            const size_t  node = size_t(path[d]);
            const int32_t pos  = c.hist + int32_t(d);
            ok = mgk::mg_paged_kv_write_exact(nullptr, ks.p + node * width, vs.p + node * width, kv2, 1, c.kh,
                                              mgk::kMgHeadDim, nullptr, pos)
                     .ok() &&
                 mgk::mg_full_attn_exact(nullptr, q.p + node * sq, kv2, o2.p + node * sq, pp, pb, 1, qh, c.kh,
                                         mgk::kMgHeadDim, nullptr, pos)
                     .ok();
        }
    }
    ok        = ok && dev_sync();
    bool same = ok;
    for (uint32_t n = 0; same && n < t.n_nodes; ++n) same = std::memcmp(o1.p + n * sq, o2.p + n * sq, sq * 2u) == 0;
    report(ok && same && pool_same,
           "full tree (n %u, hist %d, page_tokens %u, %u/%u heads, split %d%s) == sequential write + 1-row full "
           "attention (bitwise); pool untouched by attention",
           t.n_nodes, c.hist, c.pt, qh, c.kh, c.split ? 1 : 0, c.deep ? ", depth 62" : "");

    // Commit the main chain up to depth 2 (or less), then compare the whole pool with the host model.
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t n = 0; n < t.n_nodes; ++n) tgt[n] = -3;
    if (t.n_nodes > 1u) tgt[0] = t.ids[1];
    if (t.n_nodes > 2u && t.parent[2] == 1) tgt[1] = t.ids[2];
    MgTreeAccept   acc;
    const uint32_t ne = mg::mg_tree_accept_greedy(t, tgt, 64, &acc, nullptr, 0);
    MgTreeMetaDev  cm = t.meta;
    mg::mg_tree_meta_set_commit(&cm, acc);
    *meta.p = cm;
    s       = mgk::mg_tree_kv_commit_paged_exact(nullptr, ks.p, vs.p, kv, rows, c.kh, mgk::kMgHeadDim, meta.p);
    ok      = s.ok() && dev_sync();
    for (uint32_t j = 0; j < ne; ++j) {
        const int64_t p   = int64_t(c.hist) + j;
        const size_t  off = (size_t(table.p[p / c.pt]) * c.pt + size_t(p % c.pt)) * width;
        std::memcpy(pk.data() + off, ks.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
        std::memcpy(pv.data() + off, vs.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
    }
    report(ok && std::memcmp(kp.p, pk.data(), npool * 2u) == 0 && std::memcmp(vp.p, pv.data(), npool * 2u) == 0,
           "paged commit compaction: %u accepted path rows at hist + j, nothing else written", ne);
}

void gpu_guard_tests() {
    section("argument guards + resource audit");
    Managed<uint16_t>      buf(64u * 32u * 128u);
    Managed<MgTreeMetaDev> meta(1);
    Managed<int32_t>       table(4);
    uint16_t*              b = buf.p;
    const mgk::MgPagedKv   kv{b, b, nullptr, nullptr, table.p, 16, 4, 4, KVDtype::BF16};
    bool                   ok = true;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 65, 2, 2, 128, 2048, 2048, meta.p)
                       .code == ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 4, 2, 2, 128, 2048, 2048, nullptr)
                       .code == ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 4, 34, 2, 128, 2048, 2048, meta.p)
                       .code == ErrorCode::Unsupported;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 4, 2, 2, 128, 100, 2048, meta.p)
                       .code == ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, reinterpret_cast<float*>(b), 16, 4, 2, 2, 128,
                                           2048, 2048, meta.p)
                       .code == ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_full_attn_tree_exact(nullptr, b, b, b, kv, b, nullptr, 0, 4, 2, 2, 64, meta.p).code ==
                   ErrorCode::Unsupported;
    ok = ok && mgk::mg_tree_kv_commit_swa_exact(nullptr, b, b, b, b, 4, 2, 128, 0, meta.p).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_tree_kv_commit_paged_exact(nullptr, b, b, kv, 4, 2, 128, nullptr).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 0, 2, 2, 128, 2048, 2048, nullptr)
                   .ok();  // rows 0 => no-op
    report(ok, "guards: rows > 64, null d_meta, G > 16, ring_cap < window, short partial, head_dim, ring_cap 0");

    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mgk::mg_tree_attn_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 6u, "mg_tree_attn_kernel_attrs_for_test: %u kernels (want 6), max "
                                             "localSizeBytes %u (want 0), max regs %u",
           nk, lb, regs);
}

} // namespace

int main() {
    std::printf("test_mg_tree_spec — Muse-Glimmer-1.5 multi-branch DFlash-2 tree verify (R <= 64)\n");
    cpu_build_tests();
    cpu_accept_tests();
    cpu_helper_tests();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("\nSKIP GPU section: no CUDA device\n");
        std::printf("\n=== test_mg_tree_spec: %d checks, %d failures ===\n", g_checks, g_failures);
        return g_failures != 0 ? 1 : 77;
    }

    section("SWA tree attention == sequential 1-row decode");
    const SwaCase swa[] = {
        {0, 2048, 2048, 2, 16, 15, 1, false, false, 0},
        {5, 2048, 2048, 2, 16, 15, 1, true, false, 1},
        {2040, 2048, 2048, 1, 16, 12, 2, false, false, 2},  // ring wrap inside the path
        {4100, 2048, 2048, 2, 16, 15, 3, true, false, 0},
        {300, 7, 9, 2, 4, 15, 1, false, false, 1},           // window < depth, ring_cap > window
        {300, 7, 9, 1, 8, 15, 1, true, false, 0},
        {3000, 0, 2048, 2, 2, 9, 1, false, false, 0},        // unbounded window, ring-limited
        {2030, 2048, 2048, 2, 16, 0, 0, true, true, 0},      // 64-node deep general tree crossing the ring wrap
        {17, 5, 5, 1, 1, 1, 1, false, false, 3},             // k = 1 + padding rows
    };
    uint64_t seed = 1;
    for (const SwaCase& c : swa) gpu_swa_case(c, seed++);

    section("full (paged) tree attention == sequential write + 1-row decode");
    const FullCase full[] = {
        {0, 16, 2, 16, 15, 1, false, false},
        {37, 16, 2, 16, 15, 2, true, false},
        {250, 3, 1, 16, 15, 1, false, false},  // page boundaries every 3 positions
        {1000, 1, 2, 8, 13, 1, true, false},   // one token per page
        {511, 256, 2, 16, 0, 0, false, true},  // deep tree crossing the 512 page boundary
    };
    for (const FullCase& c : full) gpu_full_case(c, seed++);

    gpu_guard_tests();

    std::printf("\n=== test_mg_tree_spec: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
