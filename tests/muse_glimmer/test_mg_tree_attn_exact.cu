// tests/muse_glimmer/test_mg_tree_attn_exact.cu — Wave D additions of kernels/mg_tree_attn_exact.{hpp,cu}:
//   * mg_tree_qk_norm_rope_exact (ONE launch, R <= 64) == BITWISE per-16-row-chunk mg_qk_norm_rope_exact calls
//     (rows [16 h, 16 h + 16), MgStepMetaDev chunk images pos = live ? node_pos : -1), RoPE on / off, padding rows,
//     in place and out of place, small and ~1M positions (Payne-Hanek path of the RoPE sin / cos)
//   * fused attn_gate (gate_bf16 != nullptr) of mg_swa_attn_tree_exact / mg_full_attn_tree_exact == BITWISE the ungated
//     call followed by mg_attn_gate_exact, split on / off, padding rows, gate aliasing out
//   * Wave E-C comb64 trees (R = 32 / 46 / 61 / 64, u64 ancestor masks): tree QK norm + RoPE == chunked calls; SWA /
//     paged tree attention == BITWISE sequential 1-row decode along every root-to-leaf path (ring wrap, small windows,
//     page boundaries, split on / off); accepted #2-hedge + depth-2-continuation path committed exactly
//   * argument guards (rows > 64, d_meta / d_tree not 8-byte aligned), resource audits (Wave D ext audit: 5 kernels,
//     localSizeBytes == 0; base audit still 6)
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_exact.hpp"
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
#include <utility>
#include <vector>

using namespace stator;
namespace mg  = stator::muse_glimmer;
namespace mgk = stator::muse_glimmer::kernels;

using mg::kMgTreeMaxDraft;
using mg::kMgTreeMaxNodes;
using mg::MgSpecTree;
using mg::MgTreeMetaDev;

namespace {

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

// k drafts, an alternate at every `alt_every`-th depth (0 => none).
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

// Wave E-C flat comb (k = 15, all tiers distinct and valid): exactly min(cap, 64) nodes —
// chain 1..15, #2 hedges 16..30, depth-2 continuations 31..44, #3 hedges 45..59, #4 hedges 60..63.
MgSpecTree comb_tree(Rng& r, int32_t hist, uint32_t cap, int32_t* draft, int32_t* a1) {
    int32_t a2[kMgTreeMaxDraft] = {};
    int32_t a3[kMgTreeMaxDraft] = {};
    for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
        draft[i] = int32_t(r.below(250));
        a1[i]    = int32_t(250 + r.below(250));
        a2[i]    = int32_t(500 + r.below(250));
        a3[i]    = int32_t(750 + r.below(250));
    }
    mg::MgTreeBuildOptions opt;
    opt.vocab     = 1000;
    opt.max_nodes = cap;
    MgSpecTree   t{};
    const Status s =
        mg::mg_tree_build_comb64(int32_t(r.below(1000)), draft, kMgTreeMaxDraft, a1, a2, a3, hist, &t, opt);
    if (!s.ok()) std::printf("  comb_tree: %s\n", s.message.c_str());
    return t;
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

// The engine's per-16-row step-meta images (mg_graph.cpp upload_tree): chunk h covers tree rows [16 h, 16 h + 16).
void half_metas(const MgSpecTree& t, mgk::MgStepMetaDev* half, uint32_t n_half) {
    for (uint32_t hf = 0; hf < n_half; ++hf) {
        mgk::MgStepMetaDev& sm = half[hf];
        std::memset(&sm, 0, sizeof(sm));
        sm.hist_len = t.hist_pos;
        sm.n_commit = 0;
        for (uint32_t r = 0; r < mgk::kMgMaxRows; ++r) {
            const uint32_t node = hf * mgk::kMgMaxRows + r;
            const bool     live = node < t.n_nodes;
            sm.pos[r]           = live ? t.meta.node_pos[node] : -1;
            sm.kv_len[r]        = live ? t.meta.node_pos[node] + 1 : 0;
        }
    }
}

// =====================================================================================================================
// 1. Single-launch tree QK norm + RoPE
// =====================================================================================================================
void qk_run(const MgSpecTree& t, Rng& r, int32_t hist, uint32_t rows, uint32_t qh, uint32_t kh, bool rope,
            bool in_place);

void qk_case(int32_t hist, uint32_t k, uint32_t alt_every, uint32_t rows, uint32_t qh, uint32_t kh, bool rope,
             bool in_place, uint64_t seed) {
    Rng              r(seed);
    const MgSpecTree t = make_tree(r, hist, k, alt_every);
    qk_run(t, r, hist, rows, qh, kh, rope, in_place);
}

// comb64 tree with budget `cap` (R = cap rows of live nodes) + `pad` padding rows.
void qk_comb_case(int32_t hist, uint32_t cap, uint32_t pad, uint32_t qh, uint32_t kh, bool rope, bool in_place,
                  uint64_t seed) {
    Rng              r(seed);
    int32_t          draft[kMgTreeMaxDraft] = {};
    int32_t          a1[kMgTreeMaxDraft]    = {};
    const MgSpecTree t                      = comb_tree(r, hist, cap, draft, a1);
    qk_run(t, r, hist, std::min<uint32_t>(kMgTreeMaxNodes, t.n_nodes + pad), qh, kh, rope, in_place);
}

void qk_run(const MgSpecTree& t, Rng& r, int32_t hist, uint32_t rows, uint32_t qh, uint32_t kh, bool rope,
            bool in_place) {
    const size_t sq = size_t(qh) * mgk::kMgHeadDim, sk = size_t(kh) * mgk::kMgHeadDim;
    const uint32_t n_half = (rows + mgk::kMgMaxRows - 1u) / mgk::kMgMaxRows;  // 16-row step-meta chunks
    Managed<uint16_t>           qi(rows * sq), ki(rows * sk), qa(rows * sq), ka(rows * sk), qb(rows * sq),
        kb(rows * sk);
    Managed<float>              inv(64);
    Managed<MgTreeMetaDev>      tm(1);
    Managed<mgk::MgStepMetaDev> hm(n_half);
    if (qi.p == nullptr || kb.p == nullptr || inv.p == nullptr || tm.p == nullptr || hm.p == nullptr) {
        report(false, "qk case alloc");
        return;
    }
    fill_bf16(qi.p, qi.n, r, 3.0f);
    fill_bf16(ki.p, ki.n, r, 3.0f);
    mgk::mg_rope_inv_freq_host(mgk::kMgRopeTheta, mgk::kMgHeadDim, inv.p);
    *tm.p = t.meta;
    half_metas(t, hm.p, n_half);
    std::memset(qa.p, 0xA5, qa.bytes());
    std::memset(ka.p, 0xA5, ka.bytes());
    // Reference: one mg_qk_norm_rope_exact call per 16-row chunk (out of place into qa / ka).
    bool ok = true;
    for (uint32_t r0 = 0; ok && r0 < rows; r0 += mgk::kMgMaxRows) {
        const uint32_t m = std::min(mgk::kMgMaxRows, rows - r0);
        ok = mgk::mg_qk_norm_rope_exact(nullptr, qi.p + r0 * sq, ki.p + r0 * sk, qa.p + r0 * sq, ka.p + r0 * sk,
                                        rope ? inv.p : nullptr, m, qh, kh, mgk::kMgHeadDim, hm.p + r0 / mgk::kMgMaxRows,
                                        0, rope, mgk::kMgQScale, 1.0f, mgk::kMgRmsEps)
                 .ok();
    }
    // Fused: one launch (in place on a copy, or out of place).
    uint16_t* qo = qb.p;
    uint16_t* ko = kb.p;
    if (in_place) {
        std::memcpy(qb.p, qi.p, qi.bytes());
        std::memcpy(kb.p, ki.p, ki.bytes());
    } else {
        std::memset(qb.p, 0x5A, qb.bytes());
        std::memset(kb.p, 0x5A, kb.bytes());
    }
    const uint16_t* qs = in_place ? qb.p : qi.p;
    const uint16_t* ks = in_place ? kb.p : ki.p;
    const Status    s  = mgk::mg_tree_qk_norm_rope_exact(nullptr, qs, ks, qo, ko, rope ? inv.p : nullptr, rows, qh, kh,
                                                         mgk::kMgHeadDim, rope ? tm.p : nullptr, rope,
                                                         mgk::kMgQScale, 1.0f, mgk::kMgRmsEps);
    ok = ok && s.ok() && dev_sync();
    const bool same = ok && std::memcmp(qa.p, qb.p, qa.bytes()) == 0 && std::memcmp(ka.p, kb.p, ka.bytes()) == 0;
    report(same,
           "tree qk_norm_rope (n %u, rows %u, hist %d, %u/%u heads, rope %d, %s) == %u 16-row mg_qk_norm_rope_exact "
           "chunks (bitwise)",
           t.n_nodes, rows, hist, qh, kh, rope ? 1 : 0, in_place ? "in place" : "out of place", n_half);
}

// =====================================================================================================================
// 1b. comb64 tree attention (R = 32 / 46 / 61 / 64) == sequential 1-row decode along every path + accepted commit
// =====================================================================================================================
struct CombCase {
    bool     paged;
    int32_t  hist;
    uint32_t R;      // comb64 node budget == live rows
    uint32_t kh, G;
    bool     split;
    uint32_t window, cap;  // SWA: window / ring_cap; paged: cap = page_tokens
};

void comb_attn_case(const CombCase& c, uint64_t seed) {
    Rng              r(seed);
    int32_t          draft[kMgTreeMaxDraft] = {};
    int32_t          a1[kMgTreeMaxDraft]    = {};
    const MgSpecTree t                      = comb_tree(r, c.hist, c.R, draft, a1);
    const uint32_t   rows                   = t.n_nodes;
    const uint32_t   qh                     = c.kh * c.G;
    const uint32_t   width                  = c.kh * mgk::kMgHeadDim;
    const size_t     sq                     = size_t(qh) * mgk::kMgHeadDim;
    const uint32_t   pt                     = c.cap;
    const uint32_t   nblk  = c.paged ? uint32_t((uint64_t(c.hist) + kMgTreeMaxNodes + pt - 1u) / pt) : 1u;
    const uint32_t   pages = nblk + 2u;
    const size_t     nkv   = c.paged ? size_t(pages) * pt * width : size_t(c.cap) * width;
    Managed<uint16_t> q(rows * sq), ks(size_t(rows) * width), vs(size_t(rows) * width), kk(nkv), vv(nkv), kk2(nkv),
        vv2(nkv), o1(rows * sq), o2(rows * sq);
    Managed<int32_t>       table(nblk);
    Managed<float>         part(mgk::mg_tree_attn_partial_bytes(rows, qh) / 4u);
    Managed<MgTreeMetaDev> meta(1);
    if (q.p == nullptr || vv2.p == nullptr || o2.p == nullptr || table.p == nullptr || part.p == nullptr ||
        meta.p == nullptr) {
        report(false, "comb case alloc");
        return;
    }
    if (t.n_nodes != c.R) {
        report(false, "comb64 R = %u built %u nodes", c.R, t.n_nodes);
        return;
    }
    fill_bf16(q.p, q.n, r, 2.0f);
    fill_bf16(ks.p, ks.n, r, 1.0f);
    fill_bf16(vs.p, vs.n, r, 1.0f);
    std::vector<uint16_t> ek(nkv), ev(nkv);
    fill_bf16(ek.data(), nkv, r, 1.0f);
    fill_bf16(ev.data(), nkv, r, 1.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    for (uint32_t i = 0; i < nblk; ++i) table.p[i] = perm[i];
    std::memcpy(kk.p, ek.data(), nkv * 2u);
    std::memcpy(vv.p, ev.data(), nkv * 2u);
    std::memset(o1.p, 0xA5, o1.bytes());
    *meta.p = t.meta;
    const mgk::MgPagedKv kv{kk.p, vv.p, nullptr, nullptr, table.p, pt, pages, nblk, KVDtype::BF16};
    const mgk::MgPagedKv kv2{kk2.p, vv2.p, nullptr, nullptr, table.p, pt, pages, nblk, KVDtype::BF16};
    float*               pp = c.split ? part.p : nullptr;
    const uint64_t       pb = c.split ? part.bytes() : 0u;
    Status               s  = c.paged ? mgk::mg_full_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kv, o1.p, pp, pb, rows,
                                                                     qh, c.kh, mgk::kMgHeadDim, meta.p)
                                      : mgk::mg_swa_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kk.p, vv.p, o1.p, pp, pb,
                                                                    rows, qh, c.kh, mgk::kMgHeadDim, c.cap, c.window,
                                                                    meta.p);
    bool       ok        = s.ok() && dev_sync();
    const bool kv_intact =
        ok && std::memcmp(kk.p, ek.data(), nkv * 2u) == 0 && std::memcmp(vv.p, ev.data(), nkv * 2u) == 0;
    // Sequential 1-row reference along every root-to-leaf path (fresh KV copy per path).
    for (uint32_t leaf = 0; ok && leaf < t.n_nodes; ++leaf) {
        if (!is_leaf(t, leaf)) continue;
        int32_t        path[kMgTreeMaxNodes] = {};
        const uint32_t len                   = path_of(t, leaf, path);
        std::memcpy(kk2.p, ek.data(), nkv * 2u);
        std::memcpy(vv2.p, ev.data(), nkv * 2u);
        for (uint32_t d = 0; ok && d < len; ++d) {
            const size_t  node = size_t(path[d]);
            const int32_t pos  = c.hist + int32_t(d);
            if (c.paged) {
                ok = mgk::mg_paged_kv_write_exact(nullptr, ks.p + node * width, vs.p + node * width, kv2, 1, c.kh,
                                                  mgk::kMgHeadDim, nullptr, pos)
                         .ok() &&
                     mgk::mg_full_attn_exact(nullptr, q.p + node * sq, kv2, o2.p + node * sq, pp, pb, 1, qh, c.kh,
                                             mgk::kMgHeadDim, nullptr, pos)
                         .ok();
            } else {
                ok = mgk::mg_swa_attn_exact(nullptr, q.p + node * sq, ks.p + node * width, vs.p + node * width, kk2.p,
                                            vv2.p, o2.p + node * sq, pp, pb, 1, qh, c.kh, mgk::kMgHeadDim, c.cap,
                                            c.window, nullptr, pos)
                         .ok() &&
                     mgk::mg_swa_kv_write_exact(nullptr, ks.p + node * width, vs.p + node * width, kk2.p, vv2.p, 1,
                                                c.kh, mgk::kMgHeadDim, c.cap, nullptr, pos)
                         .ok();
            }
        }
        ok = ok && dev_sync();
    }
    bool same = ok;
    for (uint32_t n = 0; same && n < t.n_nodes; ++n) same = std::memcmp(o1.p + n * sq, o2.p + n * sq, sq * 2u) == 0;
    report(ok && same && kv_intact,
           "comb64 %s tree (R %u, hist %d, %u/%u heads, split %d) == sequential 1-row path decode (bitwise); KV "
           "untouched by attention",
           c.paged ? "full" : "SWA", rows, c.hist, qh, c.kh, c.split ? 1 : 0);

    // Accept anchor -> #2 hedge of depth 1 (node 16) -> depth-2 continuation draft[1] (node 31) -> main-chain-like
    // tail beyond it is absent => bonus token; commit those 3 rows and compare with the host KV model.
    int32_t tgt[kMgTreeMaxNodes] = {};
    for (uint32_t n = 0; n < kMgTreeMaxNodes; ++n) tgt[n] = -3;
    tgt[0]  = a1[0];
    tgt[16] = draft[1];
    tgt[31] = 5;
    mg::MgTreeAccept acc;
    const uint32_t   ne = mg::mg_tree_accept_greedy(t, tgt, 64, &acc, nullptr, 0);
    MgTreeMetaDev    cm = t.meta;
    mg::mg_tree_meta_set_commit(&cm, acc);
    *meta.p = cm;
    s = c.paged ? mgk::mg_tree_kv_commit_paged_exact(nullptr, ks.p, vs.p, kv, rows, c.kh, mgk::kMgHeadDim, meta.p)
                : mgk::mg_tree_kv_commit_swa_exact(nullptr, ks.p, vs.p, kk.p, vv.p, rows, c.kh, mgk::kMgHeadDim, c.cap,
                                                   meta.p);
    ok = s.ok() && dev_sync();
    for (uint32_t j = 0; j < ne; ++j) {
        const int64_t p   = int64_t(c.hist) + j;
        const size_t  off = c.paged ? (size_t(table.p[p / pt]) * pt + size_t(p % pt)) * width
                                    : size_t(p % int64_t(c.cap)) * width;
        std::memcpy(ek.data() + off, ks.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
        std::memcpy(ev.data() + off, vs.p + size_t(acc.path_nodes[j]) * width, size_t(width) * 2u);
    }
    report(ok && ne == 3u && acc.path_nodes[1] == 16 && acc.path_nodes[2] == 31 &&
               std::memcmp(kk.p, ek.data(), nkv * 2u) == 0 && std::memcmp(vv.p, ev.data(), nkv * 2u) == 0,
           "comb64 %s commit: #2 hedge + depth-2 continuation path (%u rows) written, rejected rows absent",
           c.paged ? "paged" : "SWA ring", ne);
}

// =====================================================================================================================
// 2. Fused attention output gate
// =====================================================================================================================
struct GateCase {
    bool     paged;
    int32_t  hist;
    uint32_t k, alt_every, pad, kh, G;
    bool     split;
    bool     alias_out;  // gate buffer == out buffer
};

void gate_case(const GateCase& c, uint64_t seed) {
    Rng              r(seed);
    const MgSpecTree t     = make_tree(r, c.hist, c.k, c.alt_every);
    const uint32_t   rows  = std::min<uint32_t>(kMgTreeMaxNodes, t.n_nodes + c.pad);
    const uint32_t   qh    = c.kh * c.G;
    const uint32_t   width = c.kh * mgk::kMgHeadDim;
    const size_t     sq    = size_t(qh) * mgk::kMgHeadDim;
    // SWA ring / paged pool geometry.
    const uint32_t cap   = 2048u;
    const uint32_t pt    = 16u;
    const uint32_t nblk  = uint32_t((uint64_t(c.hist) + kMgTreeMaxNodes + pt - 1u) / pt);
    const uint32_t pages = nblk + 1u;
    const size_t   nkv   = c.paged ? size_t(pages) * pt * width : size_t(cap) * width;
    Managed<uint16_t>      q(rows * sq), ks(size_t(rows) * width), vs(size_t(rows) * width), kk(nkv), vv(nkv),
        gate(rows * sq), ref(rows * sq), fused(rows * sq);
    Managed<int32_t>       table(nblk);
    Managed<float>         part(mgk::mg_tree_attn_partial_bytes(rows, qh) / 4u);
    Managed<MgTreeMetaDev> meta(1);
    if (q.p == nullptr || vv.p == nullptr || fused.p == nullptr || table.p == nullptr || part.p == nullptr ||
        meta.p == nullptr) {
        report(false, "gate case alloc");
        return;
    }
    fill_bf16(q.p, q.n, r, 2.0f);
    fill_bf16(ks.p, ks.n, r, 1.0f);
    fill_bf16(vs.p, vs.n, r, 1.0f);
    fill_bf16(kk.p, kk.n, r, 1.0f);
    fill_bf16(vv.p, vv.n, r, 1.0f);
    fill_bf16(gate.p, gate.n, r, 4.0f);
    for (uint32_t i = 0; i < nblk; ++i) table.p[i] = int32_t((i * 7u + 3u) % pages);
    // A few special gate values (+-0, +-Inf, NaN, large) to cover the sigmoid edges.
    if (gate.n >= 8u) {
        gate.p[0] = 0x0000u;
        gate.p[1] = 0x8000u;
        gate.p[2] = 0x7F80u;
        gate.p[3] = 0xFF80u;
        gate.p[4] = 0x7FC1u;
        gate.p[5] = f2bf(100.0f);
        gate.p[6] = f2bf(-100.0f);
        gate.p[7] = 0x0001u;  // subnormal
    }
    *meta.p = t.meta;
    const mgk::MgPagedKv kv{kk.p, vv.p, nullptr, nullptr, table.p, pt, pages, nblk, KVDtype::BF16};
    float*               pp = c.split ? part.p : nullptr;
    const uint64_t       pb = c.split ? part.bytes() : 0u;
    const auto           attn = [&](uint16_t* out, const uint16_t* g) -> Status {
        if (c.paged)
            return mgk::mg_full_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kv, out, pp, pb, rows, qh, c.kh,
                                                          mgk::kMgHeadDim, meta.p, mgk::kMgSoftmaxScale, g);
        return mgk::mg_swa_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kk.p, vv.p, out, pp, pb, rows, qh, c.kh,
                                                     mgk::kMgHeadDim, cap, 2048u, meta.p, mgk::kMgSoftmaxScale, g);
    };
    std::memset(ref.p, 0xA5, ref.bytes());
    bool ok = attn(ref.p, nullptr).ok() &&
              mgk::mg_attn_gate_exact(nullptr, ref.p, gate.p, ref.p, rows, uint32_t(sq)).ok() && dev_sync();
    uint16_t* out = fused.p;
    if (c.alias_out) {
        std::memcpy(fused.p, gate.p, gate.bytes());  // gate read from the very buffer the kernel writes
        ok = ok && attn(out, fused.p).ok() && dev_sync();
    } else {
        std::memset(fused.p, 0x5A, fused.bytes());
        ok = ok && attn(out, gate.p).ok() && dev_sync();
    }
    const bool same = ok && std::memcmp(ref.p, fused.p, ref.bytes()) == 0;
    report(same,
           "%s tree attention + fused gate (n %u, rows %u, hist %d, %u/%u heads, split %d%s) == ungated + "
           "mg_attn_gate_exact (bitwise, padding rows included)",
           c.paged ? "full" : "SWA", t.n_nodes, rows, c.hist, qh, c.kh, c.split ? 1 : 0,
           c.alias_out ? ", gate aliases out" : "");
}

// =====================================================================================================================
// 2b. Campaign 2 Round 2 multi-slot QK norm + RoPE and commits == per-slot solo calls (memcmp)
// =====================================================================================================================
void batch_case(uint32_t n_slots, uint32_t rows, uint32_t qh, uint32_t kh, bool rope, uint64_t seed) {
    Rng            r(seed);
    const uint32_t cap = 40u, pt = 8u, blocks = 16u, pages = 4u * blocks;  // small ring: the commits wrap
    const size_t   sq = size_t(qh) * mgk::kMgHeadDim, sk = size_t(kh) * mgk::kMgHeadDim;
    const size_t   all = kMgTreeMaxNodes, nring = size_t(4u) * cap * sk, npool = size_t(pages) * pt * sk;
    Managed<uint16_t>      q0(all * sq), k0(all * sk), q1(all * sq), k1(all * sk);
    Managed<uint16_t>      kr0(nring), vr0(nring), kr1(nring), vr1(nring), kp0(npool), vp0(npool), kp1(npool), vp1(npool);
    Managed<int32_t>       table(size_t(4u) * blocks);
    Managed<float>         inv(64);
    Managed<MgTreeMetaDev> meta(4);
    if (!q0.p || !k0.p || !q1.p || !k1.p || !kr0.p || !vr0.p || !kr1.p || !vr1.p || !kp0.p || !vp0.p || !kp1.p ||
        !vp1.p || !table.p || !inv.p || !meta.p) {
        report(false, "batch case alloc");
        return;
    }
    fill_bf16(q0.p, q0.n, r, 3.0f);
    fill_bf16(k0.p, k0.n, r, 3.0f);
    std::memcpy(q1.p, q0.p, q0.bytes());
    std::memcpy(k1.p, k0.p, k0.bytes());
    mgk::mg_rope_inv_freq_host(mgk::kMgRopeTheta, mgk::kMgHeadDim, inv.p);
    mgk::MgPagedKv            kv0{kp0.p, vp0.p, nullptr, nullptr, nullptr, pt, pages, blocks, KVDtype::BF16};
    mgk::MgPagedKv            kv1{kp1.p, vp1.p, nullptr, nullptr, nullptr, pt, pages, blocks, KVDtype::BF16};
    muse_glimmer::MgBatchTreeSlotDesc d[muse_glimmer::kMgBatchTreeZ];
    for (uint32_t b = 0; b < n_slots; ++b) {
        MgTreeMetaDev& m = meta.p[b];
        m                = make_tree(r, int32_t(r.below(60u)), 1u + r.below(rows / 2u), 2u).meta;
        m.n_nodes        = std::min(m.n_nodes, int32_t(rows));
        m.n_commit       = b == 1u ? 0 : int32_t(r.below(uint32_t(m.n_nodes) + 1u));  // slot 1: finished, no commit
        for (int32_t j = 0; j < m.n_commit; ++j) m.commit_nodes[j] = j;
        for (uint32_t i = 0; i < blocks; ++i) table.p[b * blocks + i] = i == 5u ? -1 : int32_t(b * blocks + i);
        d[b].meta        = &m;
        d[b].row_off     = uint64_t(n_slots - 1u - b) * rows;
        d[b].k_ring      = kr1.p + size_t(b) * cap * sk;
        d[b].v_ring      = vr1.p + size_t(b) * cap * sk;
        d[b].block_table = table.p + size_t(b) * blocks;
    }
    const float* iv = rope ? inv.p : nullptr;
    bool         ok = true;
    for (uint32_t b = 0; ok && b < n_slots; ++b) {
        uint16_t* const qb = q0.p + d[b].row_off * sq;
        uint16_t* const kb = k0.p + d[b].row_off * sk;
        kv0.block_table    = d[b].block_table;
        ok = mgk::mg_tree_qk_norm_rope_exact(nullptr, qb, kb, qb, kb, iv, rows, qh, kh, 128, d[b].meta, rope).ok() &&
             mgk::mg_tree_kv_commit_swa_exact(nullptr, kb, kb, kr0.p + size_t(b) * cap * sk, vr0.p + size_t(b) * cap * sk,
                                              rows, kh, 128, cap, d[b].meta)
                 .ok() &&
             mgk::mg_tree_kv_commit_paged_exact(nullptr, kb, kb, kv0, rows, kh, 128, d[b].meta).ok();
    }
    ok = ok &&
         mgk::mg_tree_qk_norm_rope_exact_batch(nullptr, q1.p, k1.p, q1.p, k1.p, iv, d, n_slots, rows, qh, kh, 128, rope)
             .ok() &&
         mgk::mg_tree_kv_commit_swa_exact_batch(nullptr, k1.p, k1.p, d, n_slots, rows, kh, 128, cap).ok() &&
         mgk::mg_tree_kv_commit_paged_exact_batch(nullptr, k1.p, k1.p, kv1, d, n_slots, rows, kh, 128).ok() && dev_sync();
    const auto same = [](const Managed<uint16_t>& a, const Managed<uint16_t>& b) {
        return std::memcmp(a.p, b.p, a.bytes()) == 0;
    };
    const bool qk = ok && same(q0, q1) && same(k0, k1), ring = ok && same(kr0, kr1) && same(vr0, vr1),
               pool = ok && same(kp0, kp1) && same(vp0, vp1);
    report(qk && ring && pool,
           "batch of %u slots x %u rows (%u/%u heads, rope %d) == solo calls: qk_norm_rope %d, ring commit %d, paged "
           "commit %d",
           n_slots, rows, qh, kh, rope ? 1 : 0, qk ? 1 : 0, ring ? 1 : 0, pool ? 1 : 0);
}

// =====================================================================================================================
// 3. Guards + audits
// =====================================================================================================================
void guard_tests() {
    section("argument guards + resource audits");
    Managed<uint16_t>      buf(32u * 32u * 128u);
    Managed<float>         inv(64);
    Managed<MgTreeMetaDev> meta(1);
    uint16_t*              b  = buf.p;
    bool                   ok = true;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, inv.p, 65, 2, 2, 128, meta.p, true).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, inv.p, 4, 2, 2, 128, nullptr, true).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, nullptr, 4, 2, 2, 128, meta.p, true).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, inv.p, 4, 2, 2, 64, meta.p, true).code ==
                   ErrorCode::Unsupported;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, nullptr, 0, 2, 2, 128, nullptr, true).ok();
    // gate aliasing q
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b + 4096, nullptr, 0, 2, 2, 2, 128, 2048, 2048,
                                           meta.p, mgk::kMgSoftmaxScale, b + 128)
                       .code == ErrorCode::InvalidArgument;
    // MgTreeMetaDev holds u64 masks: a 4-byte (not 8-byte) aligned device image is rejected by every launcher.
    const MgTreeMetaDev* mis = reinterpret_cast<const MgTreeMetaDev*>(reinterpret_cast<const char*>(meta.p) + 4);
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, inv.p, 4, 2, 2, 128, mis, true).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_swa_attn_tree_exact(nullptr, b, b, b, b, b, b, nullptr, 0, 4, 2, 2, 128, 2048, 2048, mis).code ==
                   ErrorCode::InvalidArgument;
    ok = ok && mgk::mg_tree_kv_commit_swa_exact(nullptr, b, b, b, b, 4, 2, 128, 2048, mis).code ==
                   ErrorCode::InvalidArgument;
    report(ok, "guards: rows > 64, rope without d_tree / inv_freq, head_dim 64, rows 0 no-op, gate aliasing q, "
               "d_meta / d_tree not 8-byte aligned");

    uint32_t lb = 0, regs = 0, nk = 0;
    Status   st = mgk::mg_tree_attn_ext_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == mgk::kMgTreeAttnExtNumKernels,
           "mg_tree_attn_ext_kernel_attrs_for_test: %u kernels (want %u), max localSizeBytes %u (want 0), max regs %u",
           nk, mgk::kMgTreeAttnExtNumKernels, lb, regs);
    st = mgk::mg_tree_attn_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 6u,
           "mg_tree_attn_kernel_attrs_for_test unchanged: %u kernels (want 6), max localSizeBytes %u (want 0)", nk, lb);
    st = mgk::mg_tree_batch_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 3u,
           "mg_tree_batch_kernel_attrs_for_test: %u kernels (want 3), max localSizeBytes %u (want 0), max regs %u", nk, lb,
           regs);
}

} // namespace

int main() {
    std::printf("test_mg_tree_attn_exact — single-launch tree QK norm + RoPE, fused tree attn_gate, comb64 "
                "(R <= 64)\n");
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    section("mg_tree_qk_norm_rope_exact == 16-row-chunk mg_qk_norm_rope_exact calls");
    uint64_t seed = 11;
    // (hist, k, alt_every, rows, q_heads, kv_heads, rope, in_place)
    qk_case(0, 0, 0, 1, 32, 4, true, false, seed++);          // anchor only
    qk_case(5, 4, 1, 9, 32, 4, true, true, seed++);           // 9 nodes
    qk_case(100, 7, 1, 16, 16, 2, true, false, seed++);       // exactly one half (15 nodes + 1 padding)
    qk_case(2040, 15, 1, 31, 32, 4, true, false, seed++);     // 31 nodes, crosses the half boundary
    qk_case(2040, 15, 1, 32, 32, 4, true, true, seed++);      // + 1 padding row in the second half
    qk_case(4100, 12, 2, 20, 16, 1, true, false, seed++);     // 19 nodes + padding row 19 in the second half
    qk_case(1048000, 15, 1, 32, 32, 4, true, false, seed++);  // ~1M positions: Payne-Hanek RoPE path
    qk_case(300, 15, 1, 32, 32, 4, false, false, seed++);     // NoPE (Full layers)
    qk_case(300, 15, 1, 17, 0, 4, true, true, seed++);        // K only
    qk_case(300, 15, 3, 24, 32, 0, true, false, seed++);      // Q only

    section("fused tree attn_gate == ungated tree attention + mg_attn_gate_exact");
    const GateCase gc[] = {
        {false, 0, 15, 1, 0, 2, 16, false, false},
        {false, 5, 15, 1, 1, 2, 16, true, false},
        {false, 4100, 12, 2, 3, 1, 16, true, true},
        {false, 2040, 15, 1, 0, 2, 4, false, true},
        {true, 0, 15, 1, 0, 2, 16, false, false},
        {true, 37, 15, 2, 1, 2, 16, true, false},
        {true, 1000, 13, 1, 2, 2, 8, true, true},
        {true, 511, 15, 1, 0, 1, 16, false, true},
    };
    for (const GateCase& c : gc) gate_case(c, seed++);

    section("comb64 (R = 32 / 46 / 61 / 64): tree qk_norm_rope == 16-row chunks, tree attention == sequential decode");
    // (hist, R, padding rows, q_heads, kv_heads, rope, in_place)
    qk_comb_case(2040, 32u, 0u, 32, 4, true, false, seed++);
    qk_comb_case(4100, 46u, 1u, 32, 4, true, true, seed++);
    qk_comb_case(1048000, 61u, 2u, 32, 4, true, false, seed++);  // ~1M positions, padding rows 61 / 62
    qk_comb_case(300, 64u, 0u, 32, 4, true, true, seed++);
    qk_comb_case(300, 64u, 0u, 32, 4, false, false, seed++);  // NoPE
    // (paged, hist, R, kv_heads, G, split, window, ring_cap | page_tokens)
    const CombCase cc[] = {
        {false, 2030, 32u, 2, 16, false, 2048u, 2048u},  // ring wrap inside the paths
        {false, 5, 46u, 2, 16, true, 2048u, 2048u},
        {false, 300, 61u, 1, 8, false, 7u, 9u},       // window < depth, ring_cap > window
        {false, 4100, 64u, 2, 16, true, 2048u, 2048u},
        {false, 3000, 64u, 2, 2, false, 0u, 2048u},   // unbounded window, ring-limited
        {true, 0, 32u, 2, 16, false, 0u, 16u},
        {true, 37, 46u, 2, 16, true, 0u, 3u},         // page boundaries every 3 positions
        {true, 1000, 61u, 2, 8, true, 0u, 1u},        // one token per page
        {true, 511, 64u, 1, 16, false, 0u, 256u},     // crosses the 512 page boundary
    };
    for (const CombCase& c : cc) comb_attn_case(c, seed++);

    section("C2R2 multi-slot launches == solo calls");
    for (uint32_t i = 0; i < 12u; ++i) {
        constexpr uint32_t kShapes[][2] = {{1, 16}, {2, 32}, {3, 20}, {4, 16}};  // n_slots, rows per slot
        const auto&        sh           = kShapes[i % 4u];
        batch_case(sh[0], sh[1], i < 8u ? 32u : 16u, i < 8u ? 2u : 1u, (i & 4u) == 0u, seed++);
    }

    guard_tests();

    std::printf("\n=== test_mg_tree_attn_exact: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
