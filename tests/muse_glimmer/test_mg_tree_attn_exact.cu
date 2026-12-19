// tests/muse_glimmer/test_mg_tree_attn_exact.cu — Wave D additions of kernels/mg_tree_attn_exact.{hpp,cu}:
//   * mg_tree_qk_norm_rope_exact (ONE launch, R <= 32) == BITWISE the engine's two half-split mg_qk_norm_rope_exact
//     calls (rows [0, 16) / [16, R), MgStepMetaDev halves pos = live ? node_pos : -1), RoPE on / off, padding rows,
//     in place and out of place, small and ~1M positions (Payne-Hanek path of the RoPE sin / cos)
//   * fused attn_gate (gate_bf16 != nullptr) of mg_swa_attn_tree_exact / mg_full_attn_tree_exact == BITWISE the ungated
//     call followed by mg_attn_gate_exact, split on / off, padding rows, gate aliasing out
//   * argument guards, resource audits (Wave D ext audit: 5 kernels, localSizeBytes == 0; base audit still 6)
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

// The engine's half-meta image (mg_graph.cpp upload_tree): half h covers tree rows [16 h, 16 h + 16).
void half_metas(const MgSpecTree& t, mgk::MgStepMetaDev* half) {
    for (uint32_t hf = 0; hf < 2u; ++hf) {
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
void qk_case(int32_t hist, uint32_t k, uint32_t alt_every, uint32_t rows, uint32_t qh, uint32_t kh, bool rope,
             bool in_place, uint64_t seed) {
    Rng              r(seed);
    const MgSpecTree t  = make_tree(r, hist, k, alt_every);
    const size_t     sq = size_t(qh) * mgk::kMgHeadDim, sk = size_t(kh) * mgk::kMgHeadDim;
    Managed<uint16_t>           qi(rows * sq), ki(rows * sk), qa(rows * sq), ka(rows * sk), qb(rows * sq),
        kb(rows * sk);
    Managed<float>              inv(64);
    Managed<MgTreeMetaDev>      tm(1);
    Managed<mgk::MgStepMetaDev> hm(2);
    if (qi.p == nullptr || kb.p == nullptr || inv.p == nullptr || tm.p == nullptr || hm.p == nullptr) {
        report(false, "qk case alloc");
        return;
    }
    fill_bf16(qi.p, qi.n, r, 3.0f);
    fill_bf16(ki.p, ki.n, r, 3.0f);
    mgk::mg_rope_inv_freq_host(mgk::kMgRopeTheta, mgk::kMgHeadDim, inv.p);
    *tm.p = t.meta;
    half_metas(t, hm.p);
    std::memset(qa.p, 0xA5, qa.bytes());
    std::memset(ka.p, 0xA5, ka.bytes());
    // Reference: two half calls (out of place into qa / ka).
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
           "tree qk_norm_rope (n %u, rows %u, hist %d, %u/%u heads, rope %d, %s) == 2 half-split mg_qk_norm_rope_exact "
           "(bitwise)",
           t.n_nodes, rows, hist, qh, kh, rope ? 1 : 0, in_place ? "in place" : "out of place");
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
// 3. Guards + audits
// =====================================================================================================================
void guard_tests() {
    section("argument guards + resource audits");
    Managed<uint16_t>      buf(32u * 32u * 128u);
    Managed<float>         inv(64);
    Managed<MgTreeMetaDev> meta(1);
    uint16_t*              b  = buf.p;
    bool                   ok = true;
    ok = ok && mgk::mg_tree_qk_norm_rope_exact(nullptr, b, b, b, b, inv.p, 33, 2, 2, 128, meta.p, true).code ==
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
    report(ok, "guards: rows > 32, rope without d_tree / inv_freq, head_dim 64, rows 0 no-op, gate aliasing q");

    uint32_t lb = 0, regs = 0, nk = 0;
    Status   st = mgk::mg_tree_attn_ext_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == mgk::kMgTreeAttnExtNumKernels,
           "mg_tree_attn_ext_kernel_attrs_for_test: %u kernels (want %u), max localSizeBytes %u (want 0), max regs %u",
           nk, mgk::kMgTreeAttnExtNumKernels, lb, regs);
    st = mgk::mg_tree_attn_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 6u,
           "mg_tree_attn_kernel_attrs_for_test unchanged: %u kernels (want 6), max localSizeBytes %u (want 0)", nk, lb);
}

} // namespace

int main() {
    std::printf("test_mg_tree_attn_exact — single-launch tree QK norm + RoPE, fused tree attn_gate (R <= 32)\n");
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    section("mg_tree_qk_norm_rope_exact == two half-split mg_qk_norm_rope_exact calls");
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

    guard_tests();

    std::printf("\n=== test_mg_tree_attn_exact: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
