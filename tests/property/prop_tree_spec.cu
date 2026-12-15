// tests/property/prop_tree_spec.cu — randomized property suite for the v23 Confidence-Adaptive Tree Speculation module
// (src/models/qwen4/qwen4_tree_spec.{hpp,cpp}, kernels/qw4_tree_spec_exact.cu; rollback STATOR_NO_V23_TREE_SPEC=1).
//
// Properties (SplitMix64-seeded; every GPU parity check is a bitwise memcmp against the PRODUCTION R = 1 kernels):
//   1. (CPU) TreePlan topology / GDN schedule: EXHAUSTIVE over all 5914 recursive trees with R = 1..8 (parent[r] < r)
//      x every keep node (auto / none / 0..R-1), plus 2000 random trees: parent / depth / anc_mask (popcount ==
//      depth + 1, bits == ancestors) / num_children / flags, and an independent slot-level simulation of the DFS
//      schedule (every node loads exactly its parent's post-state, no live parent is ever clobbered, <= 2 live
//      scratch slots, bound attained) + the static 60 MiB / 30-layer budget.
//   2. (CPU) build_tree_plan confidence policy: p1 >= 0.80 linear, p1 < 0.80 && p2 >= 0.15 top-2 branch, p_edge < 0.15
//      pruned, R <= 8 budget, distinct sibling tokens, general 2-branch draft trees, malformed steps, linear mode, and
//      the live STATOR_NO_V23_TREE_SPEC rollback (setenv round trips); 4000 fuzzed inputs always validate.
//   3. (GPU) qw4_qsa_tree_attn_exact: 140 trees (linear / binary-split / multi-branch / star / deep-fork / random,
//      R = 2..8, kv_len in {0, 1, 7, 31, 64, 129, 256}, dense + sparse, 8-stream (head_dim 256 / 128) and 16-stream
//      variants): EVERY node r == the R = 1 decode at kv_len + depth[r] over a KV cache holding the root-to-r chain
//      (qw4_attn_decode via launch_attn for 8 streams, qw4_attn_decode_ctrl (vec256 / v2) for 16 streams).
//   4. (GPU) qw4_gdn_tree_recurrent_exact / qw4_gdn_tree_commit_exact / qw4_gdn_tree_conv_exact / conv commit: 120
//      trees (R = 2..8, Hv = 8 and 32): every node's output == sequential launch_gdn_recurrent(R = 1) along its chain;
//      pong == chain state of keep_node; for EVERY win_node (leaves and interior): two-phase commit (replay) AND
//      single-pass schedule give the exact chain state; ping is never modified; keep = none leaves pong untouched;
//      tree conv rows / committed conv state == sequential launch_gdn_conv(R = 1). Plus qw4_tree_kv_compact_exact.
//   5. (GPU) qw4_tree_verdict_exact: T = 0 (precomputed argmax and in-kernel argmax incl. ties / NaN) == host greedy
//      oracle bit for bit; Mode B determinism, offset sensitivity, path validity, residual exclusion, T -> 0 limit ==
//      greedy, and an empirical unbiasedness test (60000 Philox samples, V = 8 two-branch tree: root marginal and the
//      conditional marginals after each accepted branch == p_target within 5 sigma).
//   6. (GPU) cudaFuncGetAttributes of every tree kernel: numRegs <= 128, localSizeBytes == 0.
//
// Seed: `--seed <u64>` / STATOR_PROP_SEED. Exit: 0 pass, 1 fail, 77 no CUDA device (CPU properties still run), 2 usage.

#include "models/qwen4/kernels/qwen4_kernels.hpp"
#include "models/qwen4/kernels/qw4_common.cuh"
#include "models/qwen4/kernels/qw4_graph_ctrl.cuh"
#include "models/qwen4/qwen4_tree_spec.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

using stator::BufferView;
using stator::CudaDevice;
using stator::CudaStream;
using stator::Status;
using namespace stator::qwen4;
namespace q4d = stator::qwen4::detail;

namespace {

constexpr uint64_t kDefaultSeed = 0x7EE5BEC23D00A1CEULL;

// Static GDN budget (mirrors the header asserts, so a header edit cannot silently loosen them).
static_assert(kTreeGdnScratchSlots == 2u, "<= 2 branch scratch states per GDN layer");
static_assert(kTreeGdnStateBytes35b == 2ull * 1024ull * 1024ull, "F32 [32, 128, 128] = 2 MiB per layer");
static_assert(uint64_t(kTreeGdnScratchSlots) * kTreeGdnStateBytes35b <= 60ull * 1024ull * 1024ull,
              "shared transient scratch fits 60 MiB");
static_assert(uint64_t(kTreeGdnLayers35b) * kTreeGdnStateBytes35b <= 60ull * 1024ull * 1024ull,
              "even one extra state per GDN layer stays within 60 MiB across 30 layers");
static_assert(sizeof(TreePlan) == 144u && sizeof(TreeVerdict) == 80u, "device mirror layouts");

// =================================================================================================================
// Reporting
// =================================================================================================================
uint64_t g_seed     = kDefaultSeed;
int      g_checks   = 0;
int      g_failures = 0;

__attribute__((format(printf, 2, 3))) bool chk(bool ok, const char* f, ...) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  [%s] ", ok ? "PASS" : "FAIL");
    va_list ap;
    va_start(ap, f);
    std::vprintf(f, ap);
    va_end(ap);
    std::printf("\n");
    return ok;
}

void section(const char* title) {
    std::printf("\n== %s ==\n", title);
}

struct Tally {
    size_t bad  = 0;
    size_t seen = 0;
    __attribute__((format(printf, 2, 3))) void fail(const char* f, ...) {
        ++bad;
        if (bad > 6) {
            return;
        }
        std::printf("    ! ");
        va_list ap;
        va_start(ap, f);
        std::vprintf(f, ap);
        va_end(ap);
        std::printf("\n");
    }
    void expect(bool ok, const char* what, uint32_t a, uint32_t b) {
        ++seen;
        if (!ok) {
            fail("%s (%u, %u)", what, a, b);
        }
    }
};

// =================================================================================================================
// RNG / numerics helpers
// =================================================================================================================
struct SplitMix64 {
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
    uint32_t below(uint32_t n) { return static_cast<uint32_t>((uint64_t(u32()) * n) >> 32); } // n > 0
    double   unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }             // [0, 1)
};

SplitMix64 g_rng;

float uni(float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(g_rng.unit());
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

void fill_bf16(uint16_t* p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) {
        p[i] = f2bf(uni(lo, hi));
    }
}

void fill_f32(float* p, size_t n, float lo, float hi) {
    for (size_t i = 0; i < n; ++i) {
        p[i] = uni(lo, hi);
    }
}

// Host comparator argmax (== qw4t_better / st_better: NaN loses, ties -> lowest id).
uint32_t host_argmax(const float* row, uint32_t n) {
    uint32_t bi = 0;
    float    bv = row[0];
    for (uint32_t i = 1; i < n; ++i) {
        const float v  = row[i];
        const bool  nv = std::isnan(v);
        const bool  nb = std::isnan(bv);
        if ((nb && !nv) || (!nv && !nb && v > bv)) {
            bv = v;
            bi = i;
        }
    }
    return bi;
}

// =================================================================================================================
// Managed device buffer
// =================================================================================================================
struct DBuf {
    void*  p = nullptr;
    size_t n = 0;
    DBuf() = default;
    explicit DBuf(size_t bytes) {
        if (cudaMallocManaged(&p, bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            p = nullptr;
            return;
        }
        n = bytes;
        std::memset(p, 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) {
            (void)cudaFree(p);
        }
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    bool ok() const { return p != nullptr; }
    template <typename T>
    T* as() const {
        return static_cast<T*>(p);
    }
    BufferView view() const {
        BufferView v{};
        v.size     = n;
        v.host_ptr = p;
        v.dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p));
        return v;
    }
};

std::unique_ptr<CudaDevice> g_dev;
std::unique_ptr<CudaStream> g_stream;
cudaStream_t                g_raw = nullptr;

bool sync_ok(const char* what) {
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) {
        chk(false, "%s: %s", what, cudaGetErrorString(e));
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool st_ok(const Status& st, const char* what) {
    if (!st.ok()) {
        chk(false, "%s: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

bool cu_ok(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        chk(false, "%s: %s", what, cudaGetErrorString(e));
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// =================================================================================================================
// Tree helpers
// =================================================================================================================
enum TreeKind : uint32_t { kLinear = 0, kBinarySplit, kMultiBranch, kStar, kDeepFork, kRandom, kKinds };
const char* const kKindName[kKinds] = {"linear", "binary-split", "multi-branch", "star", "deep-fork", "random"};

void make_tree(uint32_t kind, uint32_t R, int8_t* par) {
    for (uint32_t i = 0; i < kTreeMaxNodes; ++i) {
        par[i] = -1;
    }
    for (uint32_t r = 1; r < R; ++r) {
        uint32_t p = 0;
        switch (kind) {
        case kLinear: p = r - 1u; break;
        case kBinarySplit: p = r <= 2u ? 0u : r - 2u; break;
        case kMultiBranch: p = r <= 3u ? 0u : g_rng.below(r); break;
        case kStar: p = 0u; break;
        case kDeepFork: p = (R >= 3u && r == R - 1u) ? r - 2u : r - 1u; break;
        default: p = g_rng.below(r); break;
        }
        par[r] = static_cast<int8_t>(p);
    }
}

// Root-to-r chain into path[0..d]; returns d.
uint32_t tree_path(const TreePlan& p, uint32_t r, uint32_t* path) {
    const uint32_t d    = p.depth[r];
    uint32_t       node = r;
    for (int32_t i = static_cast<int32_t>(d); i >= 0; --i) {
        path[i] = node;
        if (i > 0) {
            node = static_cast<uint32_t>(p.parent[node]);
        }
    }
    return d;
}

bool plan_from(const int8_t* par, uint32_t R, const int32_t* toks, int32_t keep, TreePlan* out) {
    return tree_plan_from_parents(par, R, toks, nullptr, keep, out);
}

// Independent structural check (does not trust validate_tree_plan).
bool topo_ok(const TreePlan& p) {
    const int32_t R = p.num_nodes;
    if (R < 1 || R > 8 || p.parent[0] != -1 || p.depth[0] != 0 || p.anc_mask[0] != 1) {
        return false;
    }
    int32_t maxd     = 0;
    bool    branched = false;
    for (int32_t r = 0; r < R; ++r) {
        uint32_t kids = 0;
        for (int32_t c = r + 1; c < R; ++c) {
            kids += static_cast<int32_t>(p.parent[c]) == r ? 1u : 0u;
        }
        if (kids != static_cast<uint32_t>(p.num_children[r])) {
            return false;
        }
        branched = branched || kids >= 2u;
        if (r == 0) {
            continue;
        }
        const int32_t par = p.parent[r];
        if (par < 0 || par >= r) {
            return false;
        }
        // depth and anc_mask from an explicit parent walk
        uint32_t mask  = 0;
        int32_t  depth = -1;
        for (int32_t n = r; n >= 0; n = (n == 0) ? -1 : static_cast<int32_t>(p.parent[n])) {
            mask |= 1u << static_cast<uint32_t>(n);
            ++depth;
        }
        if (static_cast<int32_t>(p.depth[r]) != depth || static_cast<uint32_t>(p.anc_mask[r]) != mask ||
            __builtin_popcount(mask) != depth + 1) {
            return false;
        }
        maxd = std::max(maxd, depth);
    }
    return maxd == p.max_depth && branched == p.is_branched();
}

// Independent slot-level simulation of the GDN DFS schedule. *max_live = max simultaneously-needed scratch states.
bool sched_ok(const TreePlan& p, uint32_t* max_live) {
    const int32_t R = p.num_nodes;
    int32_t  regs = -1;
    int32_t  slot[2] = {-1, -1};
    uint32_t seen = 0;
    uint32_t ml   = 0;
    for (int32_t s = 0; s < R; ++s) {
        const int32_t v = p.gdn_order[s];
        if (v < 0 || v >= R || ((seen >> v) & 1u) != 0u) {
            return false;
        }
        seen |= 1u << v;
        const int32_t par = p.parent[v];
        const uint8_t ld  = p.gdn_load[v];
        int32_t       got = -2;
        if (ld == kTreeSlotBase) {
            got = (s == 0 && v == 0) ? -1 : -3;
        } else if (ld == kTreeSlotRegs) {
            got = regs;
        } else if (ld == kTreeSlotScratch0 || ld == kTreeSlotScratch1) {
            got = slot[ld - kTreeSlotScratch0];
        }
        if (got != par) { // root: par == -1 == "base"
            return false;
        }
        regs = v;
        const uint8_t sv = p.gdn_save[v];
        if (sv == kTreeSlotScratch0 || sv == kTreeSlotScratch1) {
            slot[sv - kTreeSlotScratch0] = v;
        } else if (sv != kTreeSlotNone) {
            return false;
        }
        // live = slots whose content is still needed by a later node
        uint32_t live = 0;
        for (int32_t k = 0; k < 2; ++k) {
            if (slot[k] < 0) {
                continue;
            }
            bool needed = false;
            for (int32_t s2 = s + 1; s2 < R; ++s2) {
                const int32_t w = p.gdn_order[s2];
                needed = needed || (static_cast<int32_t>(p.parent[w]) == slot[k] &&
                                    p.gdn_load[w] == static_cast<uint8_t>(kTreeSlotScratch0 + k));
            }
            live += needed ? 1u : 0u;
        }
        ml = std::max(ml, live);
    }
    *max_live = ml;
    return seen == ((1u << R) - 1u);
}

// =================================================================================================================
// 1. Topology + schedule (CPU)
// =================================================================================================================
void prop_topology_schedule() {
    section("TreePlan topology + GDN slot schedule: exhaustive R = 1..8 x every keep node, + 2000 random trees");
    Tally    t;
    uint32_t n_trees   = 0;
    uint32_t max_live  = 0;
    uint32_t max_used  = 0;
    uint64_t n_scheds  = 0;
    for (uint32_t R = 1; R <= kTreeMaxNodes; ++R) {
        uint32_t total = 1;
        for (uint32_t r = 2; r < R; ++r) {
            total *= r;
        }
        for (uint32_t idx = 0; idx < total; ++idx) {
            int8_t   par[kTreeMaxNodes];
            uint32_t rem = idx;
            par[0]       = -1;
            for (uint32_t r = 1; r < kTreeMaxNodes; ++r) {
                if (r < R) {
                    par[r] = static_cast<int8_t>(rem % r);
                    rem /= r;
                } else {
                    par[r] = -1;
                }
            }
            ++n_trees;
            for (int32_t keep = kTreeKeepNone; keep < static_cast<int32_t>(R); ++keep) {
                TreePlan p{};
                const bool built = plan_from(par, R, nullptr, keep, &p);
                ++n_scheds;
                uint32_t ml = 0;
                const bool ok = built && validate_tree_plan(p) && topo_ok(p) && sched_ok(p, &ml) &&
                                static_cast<uint32_t>(p.gdn_slots_used) <= kTreeGdnScratchSlots &&
                                ml <= kTreeGdnScratchSlots;
                const int32_t want_keep = keep == kTreeKeepNone ? -1 : (keep == kTreeKeepAuto ? tree_plan_main_leaf(p) : keep);
                if (!ok || p.keep_node != want_keep) {
                    t.fail("R=%u idx=%u keep=%d: built=%d ml=%u keep_node=%d", R, idx, keep, int(built), ml, p.keep_node);
                }
                ++t.seen;
                max_live = std::max(max_live, ml);
                max_used = std::max<uint32_t>(max_used, p.gdn_slots_used);
            }
        }
    }
    chk(t.bad == 0 && n_trees == 5914u,
        "%u trees (all parent[r] < r trees with R <= 8), %" PRIu64 " schedules: topology + slot simulation valid (%zu bad)",
        n_trees, n_scheds, t.bad);
    chk(max_live == 2u && max_used == 2u, "max live scratch states = %u (schedule reports %u): bound 2 is attained, never exceeded",
        max_live, max_used);

    Tally tr;
    for (uint32_t i = 0; i < 2000u; ++i) {
        const uint32_t R = 1u + g_rng.below(kTreeMaxNodes);
        int8_t         par[kTreeMaxNodes];
        make_tree(i % kKinds, R, par);
        const int32_t keep = static_cast<int32_t>(g_rng.below(R + 2u)) - 2;
        TreePlan      p{};
        uint32_t      ml = 0;
        tr.expect(plan_from(par, R, nullptr, keep, &p) && validate_tree_plan(p) && topo_ok(p) && sched_ok(p, &ml) &&
                      ml <= 2u,
                  "random tree", R, static_cast<uint32_t>(keep + 2));
        // single-pass re-schedule for a random winner keeps the plan valid
        const int32_t win = static_cast<int32_t>(g_rng.below(R));
        tr.expect(tree_plan_schedule_gdn(&p, win) && p.keep_node == win && validate_tree_plan(p) && sched_ok(p, &ml),
                  "reschedule", R, static_cast<uint32_t>(win));
    }
    chk(tr.bad == 0, "2000 random trees (+ single-pass reschedule for a random winner): valid (%zu bad)", tr.bad);

    // Malformed inputs are rejected and leave the anchor-only plan.
    TreePlan     p{};
    const int8_t bad1[3] = {-1, 1, 0};  // parent[1] == 1 (not < 1)
    const int8_t bad2[3] = {0, 0, 0};   // parent[0] != -1
    const int8_t good[3] = {-1, 0, 0};
    bool rej = !plan_from(bad1, 3, nullptr, kTreeKeepAuto, &p) && p.num_nodes == 1 && validate_tree_plan(p);
    rej      = rej && !plan_from(bad2, 3, nullptr, kTreeKeepAuto, &p) && !plan_from(good, 0, nullptr, kTreeKeepAuto, &p) &&
          !plan_from(good, 9, nullptr, kTreeKeepAuto, &p);
    rej = rej && plan_from(good, 3, nullptr, kTreeKeepAuto, &p) && !tree_plan_schedule_gdn(&p, 3) &&
          !tree_plan_schedule_gdn(&p, -3) && p.keep_node == 1;
    chk(rej, "malformed topologies / keep nodes rejected; main leaf of a star = node 1");

    // Host greedy oracle on a hand-made tree: 0 -> {1 (tok 5), 2 (tok 6)}, 2 -> 3 (tok 7).
    const int8_t  hp[4] = {-1, 0, 0, 2};
    const int32_t ht[4] = {9, 5, 6, 7};
    TreePlan      hpln{};
    const int32_t tgt[4] = {6, 0, 7, 4};
    const bool    hb     = plan_from(hp, 4, ht, kTreeKeepAuto, &hpln);
    const TreeVerdict v  = tree_verdict_greedy_host(hpln, tgt);
    chk(hb && v.win_end_node == 3 && v.accepted_drafts == 2 && v.emitted_count == 3 && v.bonus_tok == 4 &&
            v.node_ids[0] == 0 && v.node_ids[1] == 2 && v.node_ids[2] == 3 && v.node_ids[3] == -1 && v.tokens[0] == 6 &&
            v.tokens[1] == 7 && v.tokens[2] == 4 && v.tokens[3] == -1,
        "host greedy oracle: deep side-branch win 0 -> 2 -> 3, bonus 4, padding -1");
}

// =================================================================================================================
// 2. Confidence-adaptive builder (CPU)
// =================================================================================================================
bool parents_are(const TreePlan& p, std::initializer_list<int> want) {
    if (p.num_nodes != static_cast<int32_t>(want.size())) {
        return false;
    }
    int32_t i = 0;
    for (int w : want) {
        if (p.parent[i++] != w) {
            return false;
        }
    }
    return true;
}

TreeDraftInput rounds(uint32_t k, const float* p1, const float* p2, int32_t tok2_mode = 0) {
    int32_t t1[kTreeMaxDraftSteps];
    int32_t t2[kTreeMaxDraftSteps];
    for (uint32_t j = 0; j < kTreeMaxDraftSteps; ++j) {
        t1[j] = 10 + static_cast<int32_t>(j);
        t2[j] = tok2_mode == 0 ? 20 + static_cast<int32_t>(j) : (tok2_mode == 1 ? t1[j] : -1);
    }
    TreeDraftInput in;
    tree_draft_from_rounds(7, k, t1, p1, t2, p2, &in);
    return in;
}

void set_env(const char* name, const char* value) {
    if (value == nullptr) {
        unsetenv(name);
    } else {
        setenv(name, value, 1);
    }
}

void prop_builder_policy() {
    section("build_tree_plan: confidence policy, budget, pruning, general draft trees, STATOR_NO_V23_TREE_SPEC");
    const float lo1[7]  = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};
    const float lo2[7]  = {0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f, 0.3f};
    const float hi1[7]  = {0.9f, 0.95f, 0.85f, 0.99f, 0.8f, 0.9f, 0.9f};
    const float hi2[7]  = {0.05f, 0.04f, 0.1f, 0.01f, 0.19f, 0.05f, 0.05f};
    const float weak2[7] = {0.14f, 0.1f, 0.12f, 0.149f, 0.0f, 0.05f, 0.1f};
    TreeBuildOptions o;
    TreePlan         p{};

    bool ok = build_tree_plan_core(rounds(5, hi1, hi2), o, &p) && parents_are(p, {-1, 0, 1, 2, 3, 4}) && !p.is_branched();
    chk(ok, "p1 >= 0.80 at every step (incl. p1 == 0.80 with p2 = 0.19): linear chain R = K + 1 = 6");
    const float hi_strong2[3] = {0.3f, 0.3f, 0.3f};
    ok = build_tree_plan_core(rounds(3, hi1, hi_strong2), o, &p) && parents_are(p, {-1, 0, 1, 2});
    chk(ok, "p1 >= 0.80 stays linear even with a strong runner-up (p2 = 0.30)");

    ok = build_tree_plan_core(rounds(3, lo1, lo2), o, &p) && parents_are(p, {-1, 0, 0, 1, 1, 3, 3}) && p.is_branched() &&
         p.token_ids[1] == 10 && p.token_ids[2] == 20 && p.token_ids[3] == 11 && p.token_ids[4] == 21 &&
         p.draft_probs[2] == 0.3f && p.keep_node == 5 && tree_plan_main_leaf(p) == 5;
    chk(ok, "p1 = 0.5 < 0.80, p2 = 0.3 >= 0.15: top-2 branch at every step (K = 3 -> R = 7, top-1 lower index)");
    ok = build_tree_plan_core(rounds(7, lo1, lo2), o, &p) && parents_are(p, {-1, 0, 0, 1, 1, 3, 3, 5});
    chk(ok, "K = 7 low confidence: node budget R <= 8 enforced (last step adds top-1 only)");

    const float mix1[3] = {0.95f, 0.6f, 0.9f};
    const float mix2[3] = {0.04f, 0.3f, 0.05f};
    ok = build_tree_plan_core(rounds(3, mix1, mix2), o, &p) && parents_are(p, {-1, 0, 1, 1, 2});
    chk(ok, "mixed confidence: branch only at the low-confidence node (step 1)");

    ok = build_tree_plan_core(rounds(4, lo1, weak2), o, &p) && parents_are(p, {-1, 0, 1, 2, 3});
    chk(ok, "p2 < 0.15 (incl. 0.149) pruned: linear");
    const float drop1[3] = {0.5f, 0.1f, 0.9f};
    const float drop2[3] = {0.05f, 0.05f, 0.05f};
    ok = build_tree_plan_core(rounds(3, drop1, drop2), o, &p) && parents_are(p, {-1, 0});
    chk(ok, "top-1 with p1 < 0.15 beyond the first node is pruned (and its descendants skipped)");
    const float first1[2] = {0.05f, 0.9f};
    const float first2[2] = {0.04f, 0.0f};
    ok = build_tree_plan_core(rounds(2, first1, first2), o, &p) && parents_are(p, {-1, 0, 1});
    chk(ok, "R == 1: the first top-1 is always added even with p1 < 0.15");
    ok = build_tree_plan_core(rounds(3, lo1, lo2, 1), o, &p) && parents_are(p, {-1, 0, 1, 2}) &&
         build_tree_plan_core(rounds(3, lo1, lo2, 2), o, &p) && parents_are(p, {-1, 0, 1, 2});
    chk(ok, "tok2 == tok1 or tok2 < 0: no sibling");

    TreeBuildOptions lin;
    lin.allow_branching = false;
    ok = build_tree_plan_core(rounds(7, lo1, lo2), lin, &p) && parents_are(p, {-1, 0, 1, 2, 3, 4, 5, 6}) &&
         (p.flags & kTreeFlagForcedLinear) != 0u && !p.is_branched();
    chk(ok, "allow_branching = false: top-1 chain R = min(K + 1, 8) = 8");
    TreeBuildOptions small;
    small.max_nodes = 3;
    ok = build_tree_plan_core(rounds(7, lo1, lo2), small, &p) && parents_are(p, {-1, 0, 0});
    chk(ok, "max_nodes = 3 budget");

    // General 2-branch draft tree: step 1 extends the top-1 of step 0, step 2 extends the top-2 of step 0.
    TreeDraftInput g;
    g.anchor   = 3;
    g.n_steps  = 4;
    g.steps[0] = TreeDraftStep{-1, 10, 0.5f, 20, 0.4f};
    g.steps[1] = TreeDraftStep{0, 11, 0.9f, 31, 0.05f};
    g.steps[2] = TreeDraftStep{1, 21, 0.9f, 41, 0.05f};
    g.steps[3] = TreeDraftStep{9, 99, 0.9f, -1, 0.0f}; // forward reference: skipped
    ok = build_tree_plan_core(g, o, &p) && parents_are(p, {-1, 0, 0, 1, 2}) && p.token_ids[3] == 11 && p.token_ids[4] == 21;
    chk(ok, "general 2-branch draft tree (from = top-2 choice) + malformed forward reference skipped");
    ok = build_tree_plan_core(g, lin, &p) && parents_are(p, {-1, 0, 1});
    chk(ok, "linear mode ignores steps that extend a top-2 choice");
    TreeDraftInput dup;
    dup.n_steps  = 2;
    dup.steps[0] = TreeDraftStep{-1, 10, 0.5f, 20, 0.4f};
    dup.steps[1] = TreeDraftStep{-1, 20, 0.5f, 30, 0.3f}; // 20 already a child of the root
    ok = build_tree_plan_core(dup, o, &p) && parents_are(p, {-1, 0, 0, 0}) && p.token_ids[3] == 30;
    chk(ok, "duplicate sibling tokens are never added");

    // Live rollback flag.
    const char* saved   = std::getenv("STATOR_NO_V23_TREE_SPEC");
    std::string saved_s = saved != nullptr ? saved : "";
    set_env("STATOR_NO_V23_TREE_SPEC", "1");
    const bool off1 = !tree_spec_v23_enabled() && build_tree_plan(rounds(3, lo1, lo2), o, &p) &&
                      parents_are(p, {-1, 0, 1, 2}) && (p.flags & kTreeFlagForcedLinear) != 0u;
    const bool core_unaffected = build_tree_plan_core(rounds(3, lo1, lo2), o, &p) && p.is_branched();
    set_env("STATOR_NO_V23_TREE_SPEC", "0");
    const bool on0 = tree_spec_v23_enabled() && build_tree_plan(rounds(3, lo1, lo2), o, &p) && p.is_branched();
    set_env("STATOR_NO_V23_TREE_SPEC", "");
    const bool on_empty = tree_spec_v23_enabled();
    set_env("STATOR_NO_V23_TREE_SPEC", nullptr);
    const bool on_unset = tree_spec_v23_enabled() && build_tree_plan(rounds(3, lo1, lo2), o, &p) && p.num_nodes == 7;
    set_env("STATOR_NO_V23_TREE_SPEC", saved != nullptr ? saved_s.c_str() : nullptr);
    chk(off1 && core_unaffected && on0 && on_empty && on_unset,
        "STATOR_NO_V23_TREE_SPEC=1 forces the linear chain (live); \"0\" / \"\" / unset keep branching");
    chk(parse_no_v23_tree_spec_env("1") && parse_no_v23_tree_spec_env("true") && !parse_no_v23_tree_spec_env("0") &&
            !parse_no_v23_tree_spec_env("") && !parse_no_v23_tree_spec_env(nullptr),
        "parse_no_v23_tree_spec_env: set, non-empty, != \"0\" => rollback");

    // Fuzz.
    Tally t;
    for (uint32_t i = 0; i < 4000u; ++i) {
        TreeDraftInput in;
        in.anchor  = static_cast<int32_t>(g_rng.below(100));
        in.n_steps = g_rng.below(kTreeMaxDraftSteps + 3u); // > 7 exercises the clamp
        bool all_high = true;
        for (uint32_t s = 0; s < kTreeMaxDraftSteps; ++s) {
            TreeDraftStep& st = in.steps[s];
            const bool linear_rounds = (i & 1u) == 0u;
            st.from = linear_rounds ? (s == 0 ? -1 : static_cast<int32_t>(2u * (s - 1u)))
                                    : static_cast<int32_t>(g_rng.below(2u * s + 2u)) - 1;
            st.tok1 = static_cast<int32_t>(g_rng.below(12)) - 1;
            st.p1   = static_cast<float>(g_rng.unit());
            st.tok2 = static_cast<int32_t>(g_rng.below(12)) - 1;
            st.p2   = static_cast<float>(g_rng.unit()) * (1.0f - st.p1);
            if (s < std::min(in.n_steps, kTreeMaxDraftSteps)) {
                all_high = all_high && st.p1 >= kTreeConfHighProb;
            }
        }
        TreeBuildOptions oo;
        oo.allow_branching = (i % 5u) != 0u;
        oo.max_nodes       = 1u + g_rng.below(kTreeMaxNodes + 1u);
        TreePlan q{};
        const bool built = build_tree_plan_core(in, oo, &q);
        bool       inv   = built && validate_tree_plan(q) && topo_ok(q) &&
                     q.num_nodes <= static_cast<int32_t>(std::min(oo.max_nodes, kTreeMaxNodes)) && q.token_ids[0] == in.anchor;
        for (int32_t r = 1; r < q.num_nodes && inv; ++r) {
            inv = q.token_ids[r] >= 0;
            for (int32_t c = r + 1; c < q.num_nodes; ++c) {
                inv = inv && !(q.parent[c] == q.parent[r] && q.token_ids[c] == q.token_ids[r]);
            }
            if (oo.allow_branching && r >= 2) {
                inv = inv && q.draft_probs[r] >= kTreeEdgeMinProb;
            }
        }
        if (!oo.allow_branching || ((i & 1u) == 0u && all_high)) {
            inv = inv && !q.is_branched(); // linear mode / all-confident K-round drafts never branch
        }
        t.expect(inv, "fuzz", i, static_cast<uint32_t>(q.num_nodes));
    }
    chk(t.bad == 0, "4000 fuzzed draft inputs: valid plans, R <= budget, distinct siblings, edges >= 0.15, "
                    "confident / linear inputs never branch (%zu bad)", t.bad);
}

// =================================================================================================================
// 3. FullAttn tree verify (GPU)
// =================================================================================================================
size_t kv_elem(const int32_t* ptab, uint32_t pos, uint32_t pt, uint32_t hk, uint32_t hd) {
    return (size_t(uint32_t(ptab[pos / pt])) * pt + pos % pt) * hk * hd;
}

void make_page_table(int32_t* ptab, uint32_t n_pages, uint32_t n_phys) {
    std::vector<int32_t> perm(n_phys);
    for (uint32_t i = 0; i < n_phys; ++i) {
        perm[i] = static_cast<int32_t>(i);
    }
    for (uint32_t i = n_phys; i > 1u; --i) {
        std::swap(perm[i - 1u], perm[g_rng.below(i)]);
    }
    for (uint32_t i = 0; i < n_pages; ++i) {
        ptab[i] = perm[i];
    }
}

void prop_tree_attn() {
    section("qw4_qsa_tree_attn_exact: every node == sequential R = 1 FullAttn decode along its root-to-node chain");
    const uint32_t kv_lens[7] = {0u, 1u, 7u, 31u, 64u, 129u, 256u};
    const uint32_t heads = 4, hk = 2, pt = 16, ss = 128;
    const uint32_t n_pages = (256u + kTreeMaxNodes) / pt + 1u;
    const uint32_t n_phys  = n_pages + 5u;
    const size_t   pool_b  = size_t(n_phys) * pt * hk * 256u * 2u;
    const size_t   row_b   = size_t(heads) * 256u * 2u;
    DBuf kp(pool_b), vp(pool_b), kr(pool_b), vr(pool_b), q(kTreeMaxNodes * row_b), gate(kTreeMaxNodes * row_b),
        out(kTreeMaxNodes * row_b), oref(row_b), ptab(n_pages * 4u), plan(sizeof(TreePlan)),
        sel(kTreeMaxNodes * ss * 4u), selc(kTreeMaxNodes * 4u), ctrl(sizeof(Qw4StepCtrl));
    if (!kp.ok() || !vp.ok() || !kr.ok() || !vr.ok() || !q.ok() || !gate.ok() || !out.ok() || !oref.ok() ||
        !ptab.ok() || !plan.ok() || !sel.ok() || !selc.ok() || !ctrl.ok()) {
        chk(false, "attn: managed allocation");
        return;
    }
    Tally    t;
    uint32_t n_trees = 0, n_nodes = 0, n_sparse = 0, n_v16 = 0, n_hd128 = 0;
    for (uint32_t cs = 0; cs < 140u; ++cs) {
        const uint32_t kv_len  = kv_lens[cs % 7u];
        const uint32_t kind    = (cs / 7u) % kKinds;
        const uint32_t R       = 2u + g_rng.below(kTreeMaxNodes - 1u);
        const uint32_t variant = cs % 3u; // 0: 8 streams hd 256, 1: 16 streams hd 256, 2: 8 streams hd 128
        const uint32_t hd      = variant == 2u ? 128u : 256u;
        const bool     sparse  = kv_len >= 31u && (cs % 4u) == 3u;
        const float    scale   = 1.0f / std::sqrt(static_cast<float>(hd));
        make_page_table(ptab.as<int32_t>(), n_pages, n_phys);
        fill_bf16(kp.as<uint16_t>(), pool_b / 2u, -1.0f, 1.0f);
        fill_bf16(vp.as<uint16_t>(), pool_b / 2u, -1.0f, 1.0f);
        fill_bf16(q.as<uint16_t>(), kTreeMaxNodes * row_b / 2u, -1.0f, 1.0f);
        fill_bf16(gate.as<uint16_t>(), kTreeMaxNodes * row_b / 2u, -3.0f, 3.0f);
        std::memset(out.p, 0xFF, out.n);
        int8_t   par[kTreeMaxNodes];
        make_tree(kind, R, par);
        TreePlan pl{};
        if (!plan_from(par, R, nullptr, kTreeKeepAuto, &pl)) {
            t.fail("attn: plan build failed (case %u)", cs);
            continue;
        }
        *plan.as<TreePlan>() = pl;
        if (sparse) {
            for (uint32_t r = 0; r < R; ++r) {
                const uint32_t tt   = kv_len + pl.depth[r];
                const uint32_t cg   = (tt + 1u) / 4u;
                uint32_t       nsel = 0;
                for (uint32_t gi = 0; gi < cg && nsel < ss; ++gi) {
                    if (g_rng.below(3u) != 0u) {
                        sel.as<int32_t>()[r * ss + nsel++] = static_cast<int32_t>(gi);
                    }
                }
                selc.as<uint32_t>()[r] = nsel;
            }
        }
        TreeAttnArgs a;
        a.plan = plan.view(); a.q = q.view(); a.gate = gate.view(); a.k_pool = kp.view(); a.v_pool = vp.view();
        a.page_table = ptab.view(); a.sel = sel.view(); a.sel_count = selc.view(); a.out = out.view();
        a.rows = R; a.kv_len = kv_len; a.heads = heads; a.hk = hk; a.head_dim = hd; a.page_tokens = pt;
        a.sparse = sparse; a.sel_stride = ss; a.scale = scale;
        a.variant = variant == 1u ? TreeAttnVariant::Streams16 : TreeAttnVariant::Streams8;
        if (!st_ok(dispatch_qsa_tree_attn(*g_stream, a), "dispatch_qsa_tree_attn") || !sync_ok("tree attn")) {
            return;
        }
        ++n_trees;
        n_sparse += sparse ? 1u : 0u;
        n_v16 += variant == 1u ? 1u : 0u;
        n_hd128 += variant == 2u ? 1u : 0u;
        for (uint32_t r = 0; r < R; ++r) {
            uint32_t       path[kTreeMaxNodes] = {};
            const uint32_t d = tree_path(pl, r, path);
            std::memcpy(kr.p, kp.p, pool_b);
            std::memcpy(vr.p, vp.p, pool_b);
            const int32_t* pt_h = ptab.as<int32_t>();
            for (uint32_t i = 0; i <= d; ++i) { // sequential decode appended chain row i at kv_len + i
                const size_t dst = kv_elem(pt_h, kv_len + i, pt, hk, hd);
                const size_t src = kv_elem(pt_h, kv_len + path[i], pt, hk, hd);
                std::memcpy(kr.as<uint16_t>() + dst, kp.as<uint16_t>() + src, size_t(hk) * hd * 2u);
                std::memcpy(vr.as<uint16_t>() + dst, vp.as<uint16_t>() + src, size_t(hk) * hd * 2u);
            }
            const uint32_t tpos = kv_len + d;
            const size_t   qoff = size_t(r) * heads * hd;
            std::memset(oref.p, 0xEE, oref.n);
            if (variant != 1u) {
                Qw4AttnParams p{};
                p.rows = 1; p.pos0 = tpos; p.heads = heads; p.hk = hk; p.head_dim = hd; p.page_tokens = pt;
                p.q_row_stride = heads * hd; p.q_head_stride = hd; p.g_row_stride = heads * hd; p.g_head_stride = hd;
                p.o_row_stride = heads * hd; p.o_head_stride = hd; p.sparse = sparse ? 1u : 0u; p.sel_stride = ss;
                p.scale = scale;
                if (!cu_ok(q4d::launch_attn(g_raw, p, false, q.as<uint16_t>() + qoff, gate.as<uint16_t>() + qoff,
                                            kr.as<uint16_t>(), vr.as<uint16_t>(), pt_h,
                                            sparse ? sel.as<int32_t>() + size_t(r) * ss : nullptr,
                                            sparse ? selc.as<uint32_t>() + r : nullptr, oref.as<uint16_t>()),
                           "launch_attn (R = 1 reference)")) {
                    return;
                }
            } else {
                Qw4StepCtrl* c = ctrl.as<Qw4StepCtrl>();
                *c             = Qw4StepCtrl{};
                c->pos0        = tpos;
                c->rows        = 1;
                c->sparse      = sparse ? 1u : 0u;
                c->accepted    = 1;
                AttnArgs aa;
                aa.q = q.view().slice(qoff * 2u, size_t(heads) * hd * 2u);
                aa.gate = gate.view().slice(qoff * 2u, size_t(heads) * hd * 2u);
                aa.k_pool = kr.view(); aa.v_pool = vr.view(); aa.page_table = ptab.view();
                aa.sel = sel.view().slice(uint64_t(r) * ss * 4u, uint64_t(ss) * 4u);
                aa.sel_count = selc.view().slice(uint64_t(r) * 4u, 4u);
                aa.out = oref.view();
                aa.rows = 1; aa.pos0 = tpos; aa.heads = heads; aa.hk = hk; aa.head_dim = hd; aa.page_tokens = pt;
                aa.q_row_stride = heads * hd; aa.q_head_stride = hd; aa.g_row_stride = heads * hd; aa.g_head_stride = hd;
                aa.o_row_stride = heads * hd; aa.o_head_stride = hd; aa.sparse = sparse; aa.sel_stride = ss;
                aa.scale = scale;
                if (!st_ok(qw4_attn_decode_ctrl(*g_stream, c, aa), "qw4_attn_decode_ctrl (R = 1 reference)")) {
                    return;
                }
            }
            if (!sync_ok("attn reference")) {
                return;
            }
            ++n_nodes;
            const bool same = std::memcmp(out.as<uint16_t>() + qoff, oref.p, size_t(heads) * hd * 2u) == 0;
            if (!same) {
                t.fail("attn: case %u (%s, R=%u, kv_len=%u, variant %u, sparse %d) node %u depth %u differs", cs,
                       kKindName[kind], R, kv_len, variant, int(sparse), r, d);
            }
            ++t.seen;
        }
    }
    chk(t.bad == 0 && n_trees >= 100u,
        "%u trees / %u nodes (%u sparse, %u 16-stream, %u head_dim 128): 0-bit diff vs sequential R = 1 decode (%zu bad)",
        n_trees, n_nodes, n_sparse, n_v16, n_hd128, t.bad);
}

// =================================================================================================================
// 4. GDN tree recurrence / commit / conv (GPU)
// =================================================================================================================
// legacy4 == true runs everything under STATOR_NO_V11_GDN_FAST=1: the production reference launch_gdn_recurrent then
// runs qw4_gdn_recurrent<4> and the tree dispatchers run qw4_gdn_tree_{recurrent,commit}_exact<4> (rg4 layout), so
// BOTH template instantiations are pinned 0-bit against their own R = 1 numerics (a <4> / <8> mix-up cannot pass).
void prop_tree_gdn(bool legacy4) {
    section(legacy4 ? "GDN tree kernels <4> (STATOR_NO_V11_GDN_FAST=1): every node / every win_node == R = 1 qw4_gdn_recurrent<4>"
                    : "GDN tree kernels <8> (default): every node / every win_node == R = 1 qw4_gdn_recurrent<8, fused>");
    const char*       saved_fast   = std::getenv("STATOR_NO_V11_GDN_FAST");
    const bool        had_fast     = saved_fast != nullptr;
    const std::string saved_fast_s = had_fast ? saved_fast : "";
    set_env("STATOR_NO_V11_GDN_FAST", legacy4 ? "1" : nullptr);
    struct Restore {
        bool        had;
        std::string val;
        ~Restore() { set_env("STATOR_NO_V11_GDN_FAST", had ? val.c_str() : nullptr); }
    } restore{had_fast, saved_fast_s};
    constexpr uint32_t kHvMax = 32u, kHkMax = 16u;
    const uint32_t     stride_max = 2u * kHkMax * 128u + kHvMax * 128u;
    const size_t       sb_max     = size_t(kHvMax) * 128u * 128u * 4u;
    const uint32_t     trb_max    = gdn_tape_row_bytes(kHkMax, kHvMax);
    const size_t       orow_max   = size_t(kHvMax) * 128u * 2u;
    DBuf qkv(kTreeMaxNodes * stride_max * 2u), beta(kTreeMaxNodes * kHvMax * 4u), gg(kTreeMaxNodes * kHvMax * 4u),
        base(sb_max), pong(sb_max), s0(sb_max), s1(sb_max), out(kTreeMaxNodes * orow_max), refout(kTreeMaxNodes * orow_max),
        tape(kTreeMaxNodes * trb_max), ctape(kTreeMaxNodes * trb_max), plan(sizeof(TreePlan)), verdict(sizeof(TreeVerdict)),
        mixed(kTreeMaxNodes * stride_max * 2u), cstate(3u * stride_max * 2u), cw(stride_max * 4u * 2u),
        y(kTreeMaxNodes * stride_max * 2u), yref(kTreeMaxNodes * stride_max * 2u), cnew(3u * stride_max * 2u);
    std::unique_ptr<DBuf> refst[kTreeMaxNodes];
    std::unique_ptr<DBuf> refcs[kTreeMaxNodes];
    bool alloc = qkv.ok() && beta.ok() && gg.ok() && base.ok() && pong.ok() && s0.ok() && s1.ok() && out.ok() &&
                 refout.ok() && tape.ok() && ctape.ok() && plan.ok() && verdict.ok() && mixed.ok() && cstate.ok() &&
                 cw.ok() && y.ok() && yref.ok() && cnew.ok();
    for (uint32_t i = 0; i < kTreeMaxNodes; ++i) {
        refst[i] = std::make_unique<DBuf>(sb_max);
        refcs[i] = std::make_unique<DBuf>(3u * stride_max * 2u);
        alloc    = alloc && refst[i]->ok() && refcs[i]->ok();
    }
    if (!alloc) {
        chk(false, "gdn: managed allocation");
        return;
    }
    std::vector<uint8_t> base_copy(sb_max);
    Tally    t_out, t_keep, t_commit, t_single, t_ping, t_none, t_conv, t_conv_commit;
    uint32_t n_trees = 0, n_wins = 0, n_interior_wins = 0;
    for (uint32_t cs = 0; cs < 120u; ++cs) {
        const bool     big    = (cs % 12u) == 11u;
        const uint32_t hv     = big ? 32u : 8u;
        const uint32_t hk     = big ? 16u : 4u;
        const uint32_t stride = 2u * hk * 128u + hv * 128u; // == conv channels
        const uint32_t C      = stride;
        const size_t   sb     = size_t(hv) * 128u * 128u * 4u;
        const size_t   orow   = size_t(hv) * 128u * 2u;
        const uint32_t trb    = gdn_tape_row_bytes(hk, hv);
        const uint32_t kind   = cs % kKinds;
        const uint32_t R      = cs < 7u ? cs + 2u : 2u + g_rng.below(kTreeMaxNodes - 1u);
        fill_bf16(qkv.as<uint16_t>(), size_t(R) * stride, -1.0f, 1.0f);
        fill_f32(beta.as<float>(), size_t(R) * hv, 0.05f, 0.95f);
        fill_f32(gg.as<float>(), size_t(R) * hv, -1.5f, -0.01f);
        fill_f32(base.as<float>(), sb / 4u, -0.4f, 0.4f);
        std::memcpy(base_copy.data(), base.p, sb);
        int8_t par[kTreeMaxNodes];
        make_tree(kind, R, par);
        TreePlan pl{};
        if (!plan_from(par, R, nullptr, kTreeKeepAuto, &pl)) {
            t_out.fail("gdn: plan build failed (case %u)", cs);
            continue;
        }
        ++n_trees;

        // ---- sequential R = 1 references (production launcher), state of node r == chain state after r ----
        for (uint32_t r = 0; r < R; ++r) {
            const float*  in = r == 0u ? base.as<float>() : refst[uint32_t(pl.parent[r])]->as<float>();
            Qw4GdnParams  gp{};
            gp.rows = 1; gp.hv = hv; gp.hk = hk; gp.qkv_stride = stride; gp.write_out = 1; gp.write_tape = 0;
            if (!cu_ok(q4d::launch_gdn_recurrent(g_raw, gp, qkv.as<uint16_t>() + size_t(r) * stride, beta.as<float>() + size_t(r) * hv,
                                                 gg.as<float>() + size_t(r) * hv, in, refst[r]->as<float>(),
                                                 refout.as<uint16_t>() + size_t(r) * hv * 128u, nullptr),
                       "launch_gdn_recurrent (R = 1 reference)")) {
                return;
            }
        }
        if (!sync_ok("gdn reference")) {
            return;
        }

        auto run_tree = [&](const TreePlan& p) -> bool {
            *plan.as<TreePlan>() = p;
            TreeGdnArgs a;
            a.plan = plan.view(); a.qkv = qkv.view(); a.beta = beta.view(); a.g = gg.view();
            a.state_base = base.view(); a.state_out = pong.view(); a.scratch0 = s0.view(); a.scratch1 = s1.view();
            a.out = out.view(); a.tape = tape.view();
            a.rows = R; a.hv = hv; a.hk = hk; a.qkv_stride = stride; a.write_out = true; a.write_tape = true;
            a.tape_row_bytes = trb;
            return st_ok(dispatch_gdn_tree_recurrent(*g_stream, a), "dispatch_gdn_tree_recurrent") && sync_ok("gdn tree");
        };
        auto ping_intact = [&]() { return std::memcmp(base.p, base_copy.data(), sb) == 0; };
        auto outs_match  = [&]() {
            for (uint32_t r = 0; r < R; ++r) {
                if (std::memcmp(out.as<uint8_t>() + r * orow, refout.as<uint8_t>() + r * orow, orow) != 0) {
                    return false;
                }
            }
            return true;
        };

        std::memset(pong.p, 0xFF, sb);
        std::memset(out.p, 0xFF, out.n);
        if (!run_tree(pl)) {
            return;
        }
        t_out.expect(outs_match(), "per-node outputs", cs, R);
        t_keep.expect(std::memcmp(pong.p, refst[uint32_t(pl.keep_node)]->p, sb) == 0, "pong == keep chain state", cs,
                      uint32_t(pl.keep_node));
        t_ping.expect(ping_intact(), "ping after verify", cs, R);

        for (uint32_t win = 0; win < R; ++win) {
            ++n_wins;
            n_interior_wins += pl.num_children[win] != 0 ? 1u : 0u;
            // (a) two-phase: verify with the default keep node, then commit win (zero-copy or replay from ping)
            if (!run_tree(pl)) {
                return;
            }
            TreeVerdict* v  = verdict.as<TreeVerdict>();
            *v              = TreeVerdict{};
            v->win_end_node = static_cast<int32_t>(win);
            TreeGdnCommitArgs ca;
            ca.plan = plan.view(); ca.verdict = verdict.view(); ca.tape = tape.view(); ca.state_base = base.view();
            ca.state_out = pong.view(); ca.rows = R; ca.hv = hv; ca.hk = hk; ca.tape_row_bytes = trb;
            if (!st_ok(dispatch_gdn_tree_commit(*g_stream, ca), "dispatch_gdn_tree_commit") || !sync_ok("gdn commit")) {
                return;
            }
            t_commit.expect(std::memcmp(pong.p, refst[win]->p, sb) == 0, "two-phase commit", cs, win);
            t_ping.expect(ping_intact(), "ping after commit", cs, win);
            // (b) single-pass: schedule with keep = win
            TreePlan pw = pl;
            if (!tree_plan_schedule_gdn(&pw, static_cast<int32_t>(win)) || !validate_tree_plan(pw)) {
                t_single.fail("single-pass schedule rejected (case %u, win %u)", cs, win);
                continue;
            }
            std::memset(pong.p, 0xFF, sb);
            std::memset(out.p, 0xFF, out.n);
            if (!run_tree(pw)) {
                return;
            }
            t_single.expect(std::memcmp(pong.p, refst[win]->p, sb) == 0 && outs_match(), "single-pass", cs, win);
            t_ping.expect(ping_intact(), "ping after single-pass", cs, win);
        }
        // keep = none: pong untouched
        TreePlan pn = pl;
        if (tree_plan_schedule_gdn(&pn, kTreeKeepNone)) {
            std::memset(pong.p, 0xAB, sb);
            if (!run_tree(pn)) {
                return;
            }
            bool untouched = true;
            for (size_t i = 0; i < sb; ++i) {
                untouched = untouched && pong.as<uint8_t>()[i] == 0xABu;
            }
            t_none.expect(untouched && outs_match(), "keep none", cs, R);
        } else {
            t_none.fail("keep none rejected (case %u)", cs);
        }

        // ---- conv: tree conv rows + conv-state commit vs sequential R = 1 qw4_gdn_conv ----
        fill_bf16(mixed.as<uint16_t>(), size_t(R) * C, -2.0f, 2.0f);
        fill_bf16(cstate.as<uint16_t>(), size_t(3u) * C, -2.0f, 2.0f);
        fill_bf16(cw.as<uint16_t>(), size_t(C) * 4u, -0.5f, 0.5f);
        for (uint32_t r = 0; r < R; ++r) {
            const uint16_t* in = r == 0u ? cstate.as<uint16_t>() : refcs[uint32_t(pl.parent[r])]->as<uint16_t>();
            Qw4GdnConvParams cp{};
            cp.rows = 1; cp.channels = C; cp.x_stride = C; cp.y_stride = C;
            if (!cu_ok(q4d::launch_gdn_conv(g_raw, cp, mixed.as<uint16_t>() + size_t(r) * C, in, cw.as<uint16_t>(),
                                            yref.as<uint16_t>() + size_t(r) * C, refcs[r]->as<uint16_t>(), nullptr),
                       "launch_gdn_conv (R = 1 reference)")) {
                return;
            }
        }
        *plan.as<TreePlan>() = pl;
        std::memset(y.p, 0xFF, y.n);
        TreeGdnConvArgs cva;
        cva.plan = plan.view(); cva.mixed = mixed.view(); cva.state_in = cstate.view(); cva.w = cw.view(); cva.y = y.view();
        cva.tape = ctape.view(); cva.rows = R; cva.channels = C; cva.write_tape = true; cva.tape_row_bytes = trb;
        cva.tape_mixed_off = gdn_tape_mixed_off(hk, hv);
        if (!st_ok(dispatch_gdn_tree_conv(*g_stream, cva), "dispatch_gdn_tree_conv") || !sync_ok("tree conv")) {
            return;
        }
        t_conv.expect(std::memcmp(y.p, yref.p, size_t(R) * C * 2u) == 0, "tree conv rows", cs, R);
        for (uint32_t win = 0; win < R; ++win) {
            for (uint32_t from_tape = 0; from_tape < 2u; ++from_tape) {
                TreeVerdict* v  = verdict.as<TreeVerdict>();
                *v              = TreeVerdict{};
                v->win_end_node = static_cast<int32_t>(win);
                std::memset(cnew.p, 0xFF, cnew.n);
                TreeGdnConvCommitArgs cc;
                cc.plan = plan.view(); cc.verdict = verdict.view(); cc.old_state = cstate.view(); cc.new_state = cnew.view();
                cc.rows = R; cc.channels = C;
                cc.src_rows      = from_tape != 0u ? ctape.view() : mixed.view();
                cc.src_row_bytes = from_tape != 0u ? trb : C * 2u;
                cc.src_off_bytes = from_tape != 0u ? gdn_tape_mixed_off(hk, hv) : 0u;
                if (!st_ok(dispatch_gdn_tree_conv_commit(*g_stream, cc), "dispatch_gdn_tree_conv_commit") ||
                    !sync_ok("conv commit")) {
                    return;
                }
                t_conv_commit.expect(std::memcmp(cnew.p, refcs[win]->p, size_t(3u) * C * 2u) == 0, "conv commit", cs,
                                     win * 2u + from_tape);
            }
        }
    }
    std::printf("  (GDN numerics: kWarps = %s)\n", legacy4 ? "4 (rg4 layout)" : "8 (fused)");
    chk(t_out.bad == 0 && n_trees >= 100u, "%u trees: every node's GDN output == sequential R = 1 chain (%zu bad)", n_trees,
        t_out.bad);
    chk(t_keep.bad == 0, "verify pass: pong == post-state of keep_node (main leaf) (%zu bad)", t_keep.bad);
    chk(t_commit.bad == 0, "two-phase commit for EVERY win_node (%u wins, %u interior): pong == chain state (%zu bad)",
        n_wins, n_interior_wins, t_commit.bad);
    chk(t_single.bad == 0, "single-pass verify+commit (keep = win) for every win_node: exact state + outputs (%zu bad)",
        t_single.bad);
    chk(t_ping.bad == 0, "ping (pre-step base state) never modified (%zu checks, %zu bad)", t_ping.seen, t_ping.bad);
    chk(t_none.bad == 0, "keep = none: pong untouched (%zu bad)", t_none.bad);
    chk(t_conv.bad == 0 && t_conv_commit.bad == 0,
        "tree conv rows + committed conv state (from mixed and from tape) == sequential R = 1 conv (%zu / %zu bad)",
        t_conv.bad, t_conv_commit.bad);
}

void prop_kv_compact() {
    section("qw4_tree_kv_compact_exact: winning chain rows move to kv_len + d, everything else untouched");
    const uint32_t hk = 2, hd = 64, pt = 4;
    const uint32_t n_pages = (40u + kTreeMaxNodes) / pt + 1u;
    const uint32_t n_phys  = n_pages + 2u;
    const size_t   pool_b  = size_t(n_phys) * pt * hk * hd * 2u;
    DBuf kp(pool_b), vp(pool_b), ptab(n_pages * 4u), verdict(sizeof(TreeVerdict));
    if (!kp.ok() || !vp.ok() || !ptab.ok() || !verdict.ok()) {
        chk(false, "kv_compact: allocation");
        return;
    }
    std::vector<uint16_t> ek(pool_b / 2u), ev(pool_b / 2u);
    Tally t;
    for (uint32_t cs = 0; cs < 60u; ++cs) {
        const uint32_t kv_len = g_rng.below(40u);
        const uint32_t R      = 1u + g_rng.below(kTreeMaxNodes);
        int8_t         par[kTreeMaxNodes];
        make_tree(cs % kKinds, R, par);
        TreePlan pl{};
        if (!plan_from(par, R, nullptr, kTreeKeepAuto, &pl)) {
            t.fail("kv_compact: plan");
            continue;
        }
        make_page_table(ptab.as<int32_t>(), n_pages, n_phys);
        fill_bf16(kp.as<uint16_t>(), pool_b / 2u, -1.0f, 1.0f);
        fill_bf16(vp.as<uint16_t>(), pool_b / 2u, -1.0f, 1.0f);
        std::memcpy(ek.data(), kp.p, pool_b);
        std::memcpy(ev.data(), vp.p, pool_b);
        const uint32_t win = g_rng.below(R);
        uint32_t       path[kTreeMaxNodes] = {};
        const uint32_t m = tree_path(pl, win, path);
        TreeVerdict*   v = verdict.as<TreeVerdict>();
        *v               = TreeVerdict{};
        v->win_end_node    = static_cast<int32_t>(win);
        v->accepted_drafts = static_cast<int32_t>(m);
        for (uint32_t d = 0; d < kTreeMaxNodes; ++d) {
            v->node_ids[d] = d <= m ? static_cast<int32_t>(path[d]) : -1;
        }
        const int32_t* pt_h = ptab.as<int32_t>();
        for (uint32_t d = 1; d <= m; ++d) {
            const size_t dst = kv_elem(pt_h, kv_len + d, pt, hk, hd);
            const size_t src = kv_elem(pt_h, kv_len + path[d], pt, hk, hd);
            std::memcpy(ek.data() + dst, kp.as<uint16_t>() + src, size_t(hk) * hd * 2u);
            std::memcpy(ev.data() + dst, vp.as<uint16_t>() + src, size_t(hk) * hd * 2u);
        }
        TreeKvCompactArgs a;
        a.verdict = verdict.view(); a.k_pool = kp.view(); a.v_pool = vp.view(); a.page_table = ptab.view();
        a.rows = R; a.kv_len = kv_len; a.hk = hk; a.head_dim = hd; a.page_tokens = pt;
        if (!st_ok(dispatch_tree_kv_compact(*g_stream, a), "dispatch_tree_kv_compact") || !sync_ok("kv compact")) {
            return;
        }
        t.expect(std::memcmp(kp.p, ek.data(), pool_b) == 0 && std::memcmp(vp.p, ev.data(), pool_b) == 0, "kv compact", cs,
                 win);
    }
    chk(t.bad == 0, "60 random trees / winners: compacted pools == host model (%zu bad)", t.bad);
}

// =================================================================================================================
// 5. Verdict (GPU)
// =================================================================================================================
bool verdict_path_ok(const TreePlan& p, const TreeVerdict& v, uint32_t V, bool check_exclusion) {
    const int32_t R = p.num_nodes;
    if (v.win_end_node < 0 || v.win_end_node >= R) {
        return false;
    }
    const int32_t m = p.depth[v.win_end_node];
    if (v.accepted_drafts != m || v.emitted_count != m + 1 || v.bonus_tok < 0 || v.bonus_tok >= static_cast<int32_t>(V)) {
        return false;
    }
    if (v.node_ids[0] != 0 || v.node_ids[m] != v.win_end_node) {
        return false;
    }
    for (int32_t d = 1; d <= m; ++d) {
        const int32_t n = v.node_ids[d];
        if (n < 1 || n >= R || static_cast<int32_t>(p.parent[n]) != v.node_ids[d - 1]) {
            return false;
        }
    }
    for (int32_t d = 0; d < 8; ++d) {
        if (d > m && v.node_ids[d] != -1) {
            return false;
        }
        const int32_t want = d < m ? p.token_ids[v.node_ids[d + 1]] : (d == m ? v.bonus_tok : -1);
        if (v.tokens[d] != want) {
            return false;
        }
    }
    if (check_exclusion) { // Mode B residual never re-emits a rejected child token of the winning node
        for (int32_t c = v.win_end_node + 1; c < R; ++c) {
            if (static_cast<int32_t>(p.parent[c]) == v.win_end_node && p.token_ids[c] == v.bonus_tok) {
                return false;
            }
        }
    }
    return true;
}

void random_verdict_tree(uint32_t V, TreePlan* pl) {
    const uint32_t R = 1u + g_rng.below(kTreeMaxNodes);
    int8_t         par[kTreeMaxNodes];
    make_tree(g_rng.below(kKinds), R, par);
    int32_t toks[kTreeMaxNodes];
    for (uint32_t r = 0; r < kTreeMaxNodes; ++r) {
        toks[r] = static_cast<int32_t>(g_rng.below(V));
    }
    if (!plan_from(par, R, toks, kTreeKeepAuto, pl)) {
        *pl = TreePlan{};
    }
}

// Target for row cur: with probability 3/4 the token of a random child (so paths get accepted), else random.
int32_t pick_target(const TreePlan& p, uint32_t cur, uint32_t V) {
    int32_t  kids[kTreeMaxNodes] = {};
    uint32_t nk = 0;
    for (int32_t c = static_cast<int32_t>(cur) + 1; c < p.num_nodes; ++c) {
        if (static_cast<uint32_t>(static_cast<int32_t>(p.parent[c])) == cur) {
            kids[nk++] = p.token_ids[c];
        }
    }
    if (nk > 0u && g_rng.below(4u) != 0u) {
        return kids[g_rng.below(nk)];
    }
    return static_cast<int32_t>(g_rng.below(V));
}

void prop_verdict_greedy() {
    section("qw4_tree_verdict_exact T = 0: == host greedy oracle (exact longest accepted path, bonus, padding)");
    const uint32_t N = 256, V = 16;
    DBuf plans(N * sizeof(TreePlan)), logits(size_t(N) * kTreeMaxNodes * V * 4u), amax(N * kTreeMaxNodes * 4u),
        verd(N * sizeof(TreeVerdict));
    if (!plans.ok() || !logits.ok() || !amax.ok() || !verd.ok()) {
        chk(false, "verdict: allocation");
        return;
    }
    for (uint32_t mode = 0; mode < 2u; ++mode) { // 0: precomputed target_argmax, 1: in-kernel argmax of logits
        Tally    t;
        uint32_t n_reject = 0, n_deep = 0, n_side = 0;
        std::vector<TreeVerdict> want(N);
        for (uint32_t b = 0; b < N; ++b) {
            TreePlan& pl = plans.as<TreePlan>()[b];
            random_verdict_tree(V, &pl);
            int32_t* tgt = amax.as<int32_t>() + size_t(b) * kTreeMaxNodes;
            float*   lg  = logits.as<float>() + size_t(b) * kTreeMaxNodes * V;
            for (uint32_t r = 0; r < kTreeMaxNodes; ++r) {
                const int32_t want_t = r < static_cast<uint32_t>(pl.num_nodes) ? pick_target(pl, r, V) : 0;
                float*        row    = lg + size_t(r) * V;
                fill_f32(row, V, -4.0f, 4.0f);
                row[want_t] = 5.0f + static_cast<float>(g_rng.below(3));
                if (g_rng.below(6u) == 0u) { // exact tie: the lowest id must win
                    row[g_rng.below(V)] = row[want_t];
                }
                if (g_rng.below(8u) == 0u) { // NaN never wins
                    row[g_rng.below(V)] = std::nanf("");
                }
                tgt[r] = mode == 0u ? want_t : static_cast<int32_t>(host_argmax(row, V));
            }
            want[b] = tree_verdict_greedy_host(pl, tgt);
            n_reject += want[b].accepted_drafts == 0 ? 1u : 0u;
            n_deep += want[b].accepted_drafts >= 3 ? 1u : 0u;
            const int32_t main_leaf = tree_plan_main_leaf(pl);
            n_side += (want[b].win_end_node != 0 && ((pl.anc_mask[main_leaf] >> want[b].win_end_node) & 1u) == 0u) ? 1u : 0u;
        }
        std::memset(verd.p, 0x5A, verd.n);
        TreeVerdictArgs a;
        a.plan = plans.view(); a.verdict = verd.view(); a.rows = kTreeMaxNodes; a.vocab = V; a.n_seq = N;
        a.plan_seq_stride = 1; a.logit_seq_stride = uint64_t(kTreeMaxNodes) * V; a.temperature = 0.0f;
        if (mode == 0u) {
            a.target_argmax = amax.view();
        } else {
            a.logits = logits.view();
        }
        if (!st_ok(dispatch_tree_verdict(*g_stream, a), "dispatch_tree_verdict (greedy)") || !sync_ok("verdict greedy")) {
            return;
        }
        for (uint32_t b = 0; b < N; ++b) {
            const TreeVerdict& got = verd.as<TreeVerdict>()[b];
            t.expect(std::memcmp(&got, &want[b], sizeof(TreeVerdict)) == 0 &&
                         verdict_path_ok(plans.as<TreePlan>()[b], got, V, false),
                     "greedy verdict", mode, b);
        }
        chk(t.bad == 0 && n_reject > 0u && n_deep > 0u && n_side > 0u,
            "%s: %u sequences == oracle (%u all-reject, %u depth >= 3, %u off-main-path wins) (%zu bad)",
            mode == 0u ? "precomputed target_argmax" : "in-kernel argmax (ties -> lowest id, NaN loses)", N, n_reject,
            n_deep, n_side, t.bad);
    }
}

void prop_verdict_mode_b() {
    section("qw4_tree_verdict_exact T > 0 (Mode B, Philox4x32-10): determinism, validity, T -> 0 limit, unbiasedness");
    const uint32_t N = 512, V = 32;
    DBuf plans(N * sizeof(TreePlan)), logits(size_t(N) * kTreeMaxNodes * V * 4u), v1(N * sizeof(TreeVerdict)),
        v2(N * sizeof(TreeVerdict)), v3(N * sizeof(TreeVerdict));
    if (!plans.ok() || !logits.ok() || !v1.ok() || !v2.ok() || !v3.ok()) {
        chk(false, "mode b: allocation");
        return;
    }
    for (uint32_t b = 0; b < N; ++b) {
        TreePlan& pl = plans.as<TreePlan>()[b];
        random_verdict_tree(V, &pl);
        float* lg = logits.as<float>() + size_t(b) * kTreeMaxNodes * V;
        fill_f32(lg, size_t(kTreeMaxNodes) * V, -3.0f, 3.0f);
        for (int32_t c = 1; c < pl.num_nodes; ++c) { // make children plausible
            lg[size_t(uint32_t(pl.parent[c])) * V + uint32_t(pl.token_ids[c])] += uni(0.0f, 3.0f);
        }
    }
    auto run = [&](DBuf& out, float temp, uint32_t offset, uint64_t seed) -> bool {
        TreeVerdictArgs a;
        a.plan = plans.view(); a.logits = logits.view(); a.verdict = out.view(); a.rows = kTreeMaxNodes; a.vocab = V;
        a.n_seq = N; a.plan_seq_stride = 1; a.logit_seq_stride = uint64_t(kTreeMaxNodes) * V; a.temperature = temp;
        a.seed = seed; a.offset = offset;
        return st_ok(dispatch_tree_verdict(*g_stream, a), "dispatch_tree_verdict (mode b)") && sync_ok("verdict mode b");
    };
    const uint64_t seed = 0xC0FFEE1234567ULL ^ g_seed;
    if (!run(v1, 0.9f, 17u, seed) || !run(v2, 0.9f, 17u, seed) || !run(v3, 0.9f, 18u, seed)) {
        return;
    }
    uint32_t n_diff = 0, n_acc = 0;
    Tally    t;
    for (uint32_t b = 0; b < N; ++b) {
        const TreeVerdict& a = v1.as<TreeVerdict>()[b];
        n_diff += std::memcmp(&a, &v3.as<TreeVerdict>()[b], sizeof(TreeVerdict)) != 0 ? 1u : 0u;
        n_acc += a.accepted_drafts > 0 ? 1u : 0u;
        t.expect(verdict_path_ok(plans.as<TreePlan>()[b], a, V, true) &&
                     verdict_path_ok(plans.as<TreePlan>()[b], v3.as<TreeVerdict>()[b], V, true),
                 "mode b path", b, 0);
    }
    chk(std::memcmp(v1.p, v2.p, v1.n) == 0, "same (seed, offset): 0-bit identical verdicts for %u sequences", N);
    chk(n_diff > 0u, "offset + 1 changes %u / %u verdicts (counter-based Philox stream)", n_diff, N);
    chk(t.bad == 0 && n_acc > 0u,
        "every verdict is a valid root-to-win chain, 0 <= bonus < V, residual never re-emits a rejected sibling "
        "(%u sequences accepted >= 1 draft) (%zu bad)", n_acc, t.bad);

    // T -> 0: distinct integer logits => point masses => Mode B == greedy.
    std::vector<TreeVerdict> want(N);
    for (uint32_t b = 0; b < N; ++b) {
        TreePlan& pl = plans.as<TreePlan>()[b];
        float*    lg = logits.as<float>() + size_t(b) * kTreeMaxNodes * V;
        int32_t   tgt[kTreeMaxNodes];
        for (uint32_t r = 0; r < kTreeMaxNodes; ++r) {
            float* row = lg + size_t(r) * V;
            for (uint32_t i = 0; i < V; ++i) {
                row[i] = static_cast<float>(i);
            }
            for (uint32_t i = V; i > 1u; --i) {
                std::swap(row[i - 1u], row[g_rng.below(i)]);
            }
            const int32_t want_t = r < static_cast<uint32_t>(pl.num_nodes) ? pick_target(pl, r, V) : 0;
            const uint32_t cur_max = host_argmax(row, V);
            std::swap(row[cur_max], row[uint32_t(want_t)]);
            tgt[r] = static_cast<int32_t>(host_argmax(row, V));
        }
        want[b] = tree_verdict_greedy_host(pl, tgt);
    }
    if (!run(v1, 1e-3f, 5u, seed)) {
        return;
    }
    uint32_t n_eq = 0;
    for (uint32_t b = 0; b < N; ++b) {
        n_eq += std::memcmp(&v1.as<TreeVerdict>()[b], &want[b], sizeof(TreeVerdict)) == 0 ? 1u : 0u;
    }
    chk(n_eq == N, "T = 1e-3 with unit-separated logits: Mode B verdict == greedy oracle for %u / %u sequences", n_eq, N);
}

void prop_verdict_unbiased() {
    section("Mode B unbiasedness: emitted-token marginals == p_target at the root and after each accepted branch");
    // Tree: 0 (anchor) -> {1: tok 2, 2: tok 5}; 1 -> 3 (tok 1); 2 -> 4 (tok 3). V = 8, T = 0.8.
    constexpr uint32_t V = 8, N = 60000;
    const float        T = 0.8f;
    const int8_t       par[5] = {-1, 0, 0, 1, 2};
    const int32_t      tok[5] = {7, 2, 5, 1, 3};
    const float rows[5][V] = {
        {0.1f, -0.3f, 1.2f, 0.0f, -1.0f, 0.9f, 0.4f, -0.5f},  // root: p(2) ~ .35, p(5) ~ .24
        {0.5f, 1.4f, -0.2f, 0.3f, 0.0f, -0.8f, 0.6f, 0.2f},   // node 1: p(1) ~ .39
        {-0.4f, 0.2f, 0.7f, 1.1f, -0.1f, 0.3f, 0.0f, 0.8f},   // node 2
        {0.3f, -0.6f, 0.9f, 0.1f, 1.0f, -0.2f, 0.4f, 0.0f},   // node 3 (leaf)
        {1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f},     // node 4 (leaf)
    };
    DBuf plan(sizeof(TreePlan)), logits(5u * V * 4u), verd(size_t(N) * sizeof(TreeVerdict));
    if (!plan.ok() || !logits.ok() || !verd.ok()) {
        chk(false, "unbiased: allocation");
        return;
    }
    TreePlan pl{};
    if (!plan_from(par, 5, tok, kTreeKeepAuto, &pl)) {
        chk(false, "unbiased: plan");
        return;
    }
    *plan.as<TreePlan>() = pl;
    std::memcpy(logits.p, rows, sizeof(rows));
    double p[5][V];
    for (uint32_t r = 0; r < 5u; ++r) {
        double mx = -1e30, s = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            mx = std::max(mx, double(rows[r][i]) / double(T));
        }
        for (uint32_t i = 0; i < V; ++i) {
            p[r][i] = std::exp(double(rows[r][i]) / double(T) - mx);
            s += p[r][i];
        }
        for (uint32_t i = 0; i < V; ++i) {
            p[r][i] /= s;
        }
    }
    TreeVerdictArgs a;
    a.plan = plan.view(); a.logits = logits.view(); a.verdict = verd.view(); a.rows = 5; a.vocab = V; a.n_seq = N;
    a.plan_seq_stride = 0; a.logit_seq_stride = 0; a.temperature = T; a.seed = 0x5EEDF00DULL ^ g_seed; a.offset = 3;
    if (!st_ok(dispatch_tree_verdict(*g_stream, a), "dispatch_tree_verdict (unbiased)") || !sync_ok("verdict unbiased")) {
        return;
    }
    uint64_t c_root[V] = {}, c_n1[V] = {}, c_n2[V] = {}, c_n3[V] = {};
    uint64_t n1 = 0, n2 = 0, n3 = 0, bad_path = 0;
    for (uint32_t b = 0; b < N; ++b) {
        const TreeVerdict& v = verd.as<TreeVerdict>()[b];
        if (!verdict_path_ok(pl, v, V, true)) {
            ++bad_path;
            continue;
        }
        const int32_t f = v.tokens[0];
        ++c_root[f];
        if (f == 2) { // token 2 is emitted first iff node 1 was accepted (the residual excludes it otherwise)
            bad_path += v.node_ids[1] == 1 ? 0u : 1u;
            ++n1;
            ++c_n1[v.tokens[1]];
            if (v.tokens[1] == 1) {
                ++n3;
                ++c_n3[v.tokens[2]];
            }
        } else if (f == 5) {
            bad_path += v.node_ids[1] == 2 ? 0u : 1u;
            ++n2;
            ++c_n2[v.tokens[1]];
        }
    }
    auto check = [&](const char* what, const uint64_t* cnt, uint64_t n, const double* pt) {
        double worst = 0.0, tv = 0.0;
        for (uint32_t i = 0; i < V; ++i) {
            const double f  = n > 0 ? double(cnt[i]) / double(n) : 0.0;
            const double sd = std::sqrt(std::max(pt[i] * (1.0 - pt[i]), 1e-12) / double(std::max<uint64_t>(n, 1)));
            worst           = std::max(worst, std::fabs(f - pt[i]) / sd);
            tv += 0.5 * std::fabs(f - pt[i]);
        }
        chk(n >= 2000u && worst < 5.0, "%s: n = %" PRIu64 ", max |freq - p| = %.2f sigma, TV = %.4f", what, n, worst, tv);
    };
    chk(bad_path == 0, "%u samples: every verdict valid, first token 2 / 5 <=> branch node 1 / 2 accepted", N);
    check("root marginal (two sibling candidates)", c_root, N, p[0]);
    check("after accepting node 1 (token 2)", c_n1, n1, p[1]);
    check("after accepting node 2 (token 5)", c_n2, n2, p[2]);
    check("after accepting nodes 1 -> 3 (leaf bonus)", c_n3, n3, p[3]);
}

// =================================================================================================================
// 6. Resource audit
// =================================================================================================================
void prop_resources() {
    section("CUDA resource audit: every tree kernel REG <= 128, LOCAL == 0");
    TreeKernelAttr attrs[kTreeKernelCount];
    uint32_t       n  = 0;
    const Status   st = tree_spec_kernel_attrs(attrs, kTreeKernelCount, &n);
    if (!st_ok(st, "tree_spec_kernel_attrs")) {
        return;
    }
    bool ok = n == kTreeKernelCount;
    for (uint32_t i = 0; i < n && i < kTreeKernelCount; ++i) {
        const TreeKernelAttr& a = attrs[i];
        std::printf("    %-34s regs %3d  local %" PRIu64 " B  smem %" PRIu64 " B  max_threads %d\n", a.name, a.num_regs,
                    a.local_bytes, a.shared_bytes, a.max_threads);
        ok = ok && a.num_regs <= 128 && a.local_bytes == 0u && std::strncmp(a.name, "qw4_", 4) == 0;
    }
    chk(ok, "%u kernels: numRegs <= 128, localSizeBytes == 0, qw4_ prefix", n);
}

bool parse_u64(const char* s, uint64_t* out) {
    if (s == nullptr || *s == '\0') {
        return false;
    }
    char*                    end = nullptr;
    const unsigned long long v   = std::strtoull(s, &end, 0);
    if (end == nullptr || *end != '\0') {
        return false;
    }
    *out = static_cast<uint64_t>(v);
    return true;
}

void print_summary() {
    std::printf("\n=== prop_tree_spec: %d checks, %d failures (seed 0x%016" PRIx64 ") ===\n", g_checks, g_failures, g_seed);
}

} // namespace

int main(int argc, char** argv) {
    uint64_t seed = kDefaultSeed;
    if (const char* env = std::getenv("STATOR_PROP_SEED")) {
        if (!parse_u64(env, &seed)) {
            std::fprintf(stderr, "STATOR_PROP_SEED: not an unsigned integer: '%s'\n", env);
            return 2;
        }
    }
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--seed" && i + 1 < argc) {
            if (!parse_u64(argv[++i], &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", argv[i]);
                return 2;
            }
        } else if (a.rfind("--seed=", 0) == 0) {
            if (!parse_u64(a.c_str() + 7, &seed)) {
                std::fprintf(stderr, "--seed: not an unsigned integer: '%s'\n", a.c_str() + 7);
                return 2;
            }
        } else if (a == "--gpu") {
            // accepted for ctest symmetry; every property here runs without model weights
        } else {
            std::fprintf(stderr, "usage: %s [--seed <u64>]   (or STATOR_PROP_SEED=<u64>)\n", argv[0]);
            return 2;
        }
    }
    g_seed  = seed;
    g_rng.s = seed;
    std::printf("=== stator Qwen4 v23 tree speculation property suite (tests/property/prop_tree_spec) ===\n");
    std::printf("seed = 0x%016" PRIx64 "  (reproduce: --seed 0x%016" PRIx64 " or STATOR_PROP_SEED)\n", seed, seed);

    prop_topology_schedule();
    prop_builder_policy();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s, %d devices) -- GPU properties not run\n",
                    pe != cudaSuccess ? cudaGetErrorString(pe) : "ok", n_dev);
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    Status st = CudaDevice::create(&g_dev, 0);
    if (st.ok() && g_dev != nullptr) {
        st = CudaStream::create(*g_dev, &g_stream);
    }
    if (!st.ok() || g_dev == nullptr || g_stream == nullptr) {
        std::printf("\nSKIP: CUDA device / stream setup failed (%s) -- GPU properties not run\n", st.message.c_str());
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    g_raw = static_cast<cudaStream_t>(g_stream->raw_stream());

    prop_resources();
    prop_tree_attn();
    prop_tree_gdn(false);
    prop_tree_gdn(true);
    prop_kv_compact();
    prop_verdict_greedy();
    prop_verdict_mode_b();
    prop_verdict_unbiased();

    print_summary();
    std::printf("%s\n", g_failures == 0 ? "PASSED" : "FAILED");
    g_stream.reset();
    g_dev.reset();
    return g_failures == 0 ? 0 : 1;
}
