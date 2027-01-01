// tests/muse_glimmer/test_mg_tree_attn_mma.cu — kernels/mg_tree_attn_mma.{hpp,cu}: GQA-grouped m16n8k16 BF16 warp-MMA
// tree-masked verify attention (SWA ring + paged full, R = 1..64, fused output gate).
//   1. accuracy vs mg_swa_attn_tree_exact / mg_full_attn_tree_exact (same split mode, with and without gate_bf16):
//      every element within one BF16 ulp (two when gated: double rounding) of the exact result + 2e-3, identical NaN
//      pattern; comb64 multi-branch trees, random 64-node trees (depth up to 63), depth-63 chains, padding rows,
//      hist 0 / 17 / 128 / 512 / 2048 / 8192, ring wrap, tiny windows, unbounded window, page sizes 1 .. 256, masked
//      table entries and short block tables; never-committed ring slots / unwritten pool slots hold NaN (must never
//      leak into a visible key)
//   2. strict rows-exactness: rows R = 1 / 5 / 16 / 31 / 64 of the same 64-node tree => row r bitwise identical
//      (memcmp) for every R containing it, SWA + paged, split on / off, gated / ungated, all hist values above;
//      repeat run bitwise
//   3. guards (Unsupported shapes / alignment, InvalidArgument like the exact launchers) + resource audit
//      (8 kernels, localSizeBytes == 0)
//   4. GB10 microbench (informational): ms per call, exact vs MMA, hist 128 / 512 / 2048 / 8192 x R 1 / 16 / 31 / 64
//      (16 q / 1 kv heads = TP=2 rank, split-KV on)
//   5. Campaign 2 Round 2 multi-slot launches (rollback STATOR_NO_MG_C2R2_BATCH_Z=1): one batched call == one solo call
//      per slot, memcmp, for 1 .. 4 slots with different histories, trees, rings / block tables and padding
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_exact.hpp"
#include "models/muse_glimmer/kernels/mg_tree_attn_mma.hpp"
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

constexpr uint16_t kBfNaN = 0x7FC0u;

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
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

// ---------------------------------------------------------------------------------------------------------------------
// Trees (64 nodes, strict topological order => every prefix [0, R) is a closed tree)
// ---------------------------------------------------------------------------------------------------------------------
enum class Kind { Comb, Chain, Random };
const char* kind_name(Kind k) { return k == Kind::Comb ? "comb64" : (k == Kind::Chain ? "chain63" : "rand64"); }

MgTreeMetaDev meta_from_parents(int32_t hist, const int32_t* parent, uint32_t n) {
    MgTreeMetaDev m{};
    m.hist_len = hist;
    m.n_nodes  = int32_t(n);
    m.n_commit = 0;
    m.reserved = 0;
    int32_t depth[kMgTreeMaxNodes] = {};
    for (uint32_t r = 0; r < kMgTreeMaxNodes; ++r) {
        m.node_pos[r]      = -1;
        m.ancestor_mask[r] = 0ull;
        m.commit_nodes[r]  = -1;
        m.ids[r]           = -1;
    }
    for (uint32_t i = 0; i < n; ++i) {
        const int32_t pa   = parent[i];
        depth[i]           = pa < 0 ? 0 : depth[pa] + 1;
        m.node_pos[i]      = hist + depth[i];
        m.ancestor_mask[i] = (pa < 0 ? 0ull : m.ancestor_mask[pa]) | (1ull << i);
        m.ids[i]           = int32_t(i);
    }
    return m;
}

MgTreeMetaDev make_meta(Kind kind, int32_t hist, Rng& r) {
    int32_t parent[kMgTreeMaxNodes] = {};
    if (kind == Kind::Comb) {
        int32_t draft[kMgTreeMaxDraft] = {}, a1[kMgTreeMaxDraft] = {}, a2[kMgTreeMaxDraft] = {},
                a3[kMgTreeMaxDraft] = {};
        for (uint32_t i = 0; i < kMgTreeMaxDraft; ++i) {
            draft[i] = int32_t(r.below(250));
            a1[i]    = int32_t(250 + r.below(250));
            a2[i]    = int32_t(500 + r.below(250));
            a3[i]    = int32_t(750 + r.below(250));
        }
        mg::MgTreeBuildOptions opt;
        opt.vocab     = 1000;
        opt.max_nodes = kMgTreeMaxNodes;
        MgSpecTree   t{};
        const Status s =
            mg::mg_tree_build_comb64(int32_t(r.below(1000)), draft, kMgTreeMaxDraft, a1, a2, a3, hist, &t, opt);
        if (s.ok() && t.n_nodes == kMgTreeMaxNodes) return t.meta;
        std::printf("  comb64 build failed (%s, %u nodes) -> random tree\n", s.message.c_str(), t.n_nodes);
        kind = Kind::Random;
    }
    parent[0] = -1;
    for (uint32_t i = 1; i < kMgTreeMaxNodes; ++i) parent[i] = kind == Kind::Chain ? int32_t(i - 1) : int32_t(r.below(i));
    return meta_from_parents(hist, parent, kMgTreeMaxNodes);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fixture: one layer's inputs for up to 64 tree rows
// ---------------------------------------------------------------------------------------------------------------------
struct Geo {
    bool     paged       = false;
    int32_t  hist        = 0;
    uint32_t kh          = 1;     // kv heads (q heads = 16 kh)
    uint32_t window      = 2048;  // SWA
    uint32_t ring_cap    = 2048;  // SWA
    uint32_t pt          = 16;    // paged: page_tokens
    bool     hole        = false;  // paged: one masked block-table entry (block nblk / 2)
    bool     short_table = false;  // paged: max_blocks covers only hist + 5 positions
};

struct Fixture {
    Geo                    g;
    uint32_t               qh, width;
    size_t                 sq;
    uint32_t               nblk, pages;
    size_t                 nkv;
    Managed<uint16_t>      q, ks, vs, kk, vv, gate;
    Managed<int32_t>       table;
    Managed<float>         part;
    Managed<MgTreeMetaDev> meta;
    uint32_t               max_blocks = 1;

    explicit Fixture(const Geo& geo)
        : g(geo), qh(geo.kh * mgk::kMgTreeMmaGroup), width(geo.kh * mgk::kMgHeadDim), sq(size_t(qh) * mgk::kMgHeadDim),
          nblk(geo.paged ? uint32_t((uint64_t(geo.hist) + kMgTreeMaxNodes + geo.pt - 1u) / geo.pt) : 1u),
          pages(nblk + 2u), nkv(geo.paged ? size_t(pages) * geo.pt * width : size_t(geo.ring_cap) * width),
          q(kMgTreeMaxNodes * sq), ks(size_t(kMgTreeMaxNodes) * width), vs(size_t(kMgTreeMaxNodes) * width), kk(nkv),
          vv(nkv), gate(kMgTreeMaxNodes * sq), table(nblk),
          part(mgk::mg_tree_attn_mma_partial_bytes(kMgTreeMaxNodes, qh) / 4u), meta(1) {}

    bool ok() const {
        return q.p != nullptr && ks.p != nullptr && vs.p != nullptr && kk.p != nullptr && vv.p != nullptr &&
               gate.p != nullptr && table.p != nullptr && part.p != nullptr && meta.p != nullptr;
    }

    // Random Q / step K / V / gate; committed history random, everything a correct kernel never reads = NaN.
    void fill(Rng& r, const MgTreeMetaDev& tm) {
        fill_bf16(q.p, q.n, r, 2.0f);
        fill_bf16(ks.p, ks.n, r, 1.0f);
        fill_bf16(vs.p, vs.n, r, 1.0f);
        fill_bf16(gate.p, gate.n, r, 4.0f);
        for (size_t i = 0; i < nkv; ++i) kk.p[i] = vv.p[i] = kBfNaN;
        const int64_t hist = g.hist;
        if (g.paged) {
            std::vector<int32_t> perm(pages);
            for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
            for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
            for (uint32_t i = 0; i < nblk; ++i) table.p[i] = perm[i];
            if (g.hole && nblk > 2u) table.p[nblk / 2u] = -1;
            max_blocks = nblk;
            if (g.short_table) max_blocks = std::max<uint32_t>(1u, uint32_t((uint64_t(hist) + 5u + g.pt - 1u) / g.pt));
            for (int64_t p = 0; p < hist; ++p) {
                const int64_t blk = p / g.pt;
                if (blk >= int64_t(max_blocks) || table.p[blk] < 0) continue;
                const size_t off = (size_t(table.p[blk]) * g.pt + size_t(p % g.pt)) * width;
                fill_bf16(kk.p + off, width, r, 1.0f);
                fill_bf16(vv.p + off, width, r, 1.0f);
            }
        } else {
            for (int64_t p = std::max<int64_t>(0, hist - int64_t(g.ring_cap)); p < hist; ++p) {
                const size_t off = size_t(p % g.ring_cap) * width;
                fill_bf16(kk.p + off, width, r, 1.0f);
                fill_bf16(vv.p + off, width, r, 1.0f);
            }
        }
        *meta.p = tm;
    }

    mgk::MgPagedKv kv() const {
        return mgk::MgPagedKv{kk.p, vv.p, nullptr, nullptr, table.p, g.pt, pages, max_blocks, KVDtype::BF16};
    }

    Status run(bool mma, uint16_t* out, uint32_t rows, bool split, bool gated) {
        float*          pp = split ? part.p : nullptr;
        const uint64_t  pb = split ? part.bytes() : 0u;
        const uint16_t* gt = gated ? gate.p : nullptr;
        if (g.paged) {
            const mgk::MgPagedKv pkv = kv();
            return mma ? mgk::mg_full_attn_tree_mma(nullptr, q.p, ks.p, vs.p, pkv, out, pp, pb, rows, qh, g.kh,
                                                    mgk::kMgHeadDim, meta.p, mgk::kMgSoftmaxScale, gt)
                       : mgk::mg_full_attn_tree_exact(nullptr, q.p, ks.p, vs.p, pkv, out, pp, pb, rows, qh, g.kh,
                                                      mgk::kMgHeadDim, meta.p, mgk::kMgSoftmaxScale, gt);
        }
        return mma ? mgk::mg_swa_attn_tree_mma(nullptr, q.p, ks.p, vs.p, kk.p, vv.p, out, pp, pb, rows, qh, g.kh,
                                               mgk::kMgHeadDim, g.ring_cap, g.window, meta.p, mgk::kMgSoftmaxScale, gt)
                   : mgk::mg_swa_attn_tree_exact(nullptr, q.p, ks.p, vs.p, kk.p, vv.p, out, pp, pb, rows, qh, g.kh,
                                                 mgk::kMgHeadDim, g.ring_cap, g.window, meta.p, mgk::kMgSoftmaxScale,
                                                 gt);
    }
};

// One BF16 ulp at |x| (normal range; subnormal / zero => 2^-133).
double bf16_ulp(float x) {
    const double a = std::fabs(double(x));
    if (!(a > 0.0) || !std::isfinite(a)) return std::ldexp(1.0, -133);
    int e = 0;
    (void)std::frexp(a, &e);  // a = m * 2^e, m in [0.5, 1)
    return std::max(std::ldexp(1.0, e - 8), std::ldexp(1.0, -133));
}

struct Cmp {
    double max_abs    = 0.0;
    double max_excess = 0.0;  // max(|d| - ulp(ref), 0)
    size_t ndiff      = 0;
    size_t nan_mis    = 0;
};

// ulps: allowed BF16 ulps of the reference before the 2e-3 budget starts (1 ungated; 2 gated: the gate re-rounds an
// attention value that may already differ by 1 ulp => up to 2 output ulps).
Cmp compare(const uint16_t* got, const uint16_t* ref, size_t n, double ulps) {
    Cmp c;
    for (size_t i = 0; i < n; ++i) {
        if (got[i] != ref[i]) ++c.ndiff;
        const float a = bf2f(got[i]), b = bf2f(ref[i]);
        if (std::isnan(a) || std::isnan(b)) {
            if (std::isnan(a) != std::isnan(b)) ++c.nan_mis;
            continue;
        }
        const double d = std::fabs(double(a) - double(b));
        c.max_abs      = std::max(c.max_abs, d);
        c.max_excess   = std::max(c.max_excess, d - ulps * bf16_ulp(b));
    }
    return c;
}

// =====================================================================================================================
// 1. Accuracy vs the exact tree kernels
// =====================================================================================================================
struct AccCase {
    Geo      g;
    Kind     kind;
    uint32_t pad;  // padding rows (n_nodes = 64 - pad, rows = 64)
    bool     split;
    bool     gated;
};

void acc_case(const AccCase& c, uint64_t seed) {
    Rng           r(seed);
    Fixture       f(c.g);
    MgTreeMetaDev tm = make_meta(c.kind, c.g.hist, r);
    tm.n_nodes       = int32_t(kMgTreeMaxNodes - c.pad);
    if (!f.ok()) {
        report(false, "acc case alloc");
        return;
    }
    f.fill(r, tm);
    const uint32_t    rows = kMgTreeMaxNodes;
    Managed<uint16_t> ref(rows * f.sq), got(rows * f.sq);
    std::memset(ref.p, 0xA5, ref.bytes());
    std::memset(got.p, 0x5A, got.bytes());
    const Status se = f.run(false, ref.p, rows, c.split, c.gated);
    const Status sm = f.run(true, got.p, rows, c.split, c.gated);
    const bool   ok = se.ok() && sm.ok() && dev_sync();
    if (!ok) std::printf("  exact: %s | mma: %s\n", se.message.c_str(), sm.message.c_str());
    const Cmp cm = ok ? compare(got.p, ref.p, got.n, c.gated ? 2.0 : 1.0) : Cmp{};
    report(ok && cm.nan_mis == 0u && cm.max_excess < 2e-3,
           "%s %s (hist %d, %u/%u heads, n %d + %u pad, split %d, gate %d%s%s, w %u cap %u pt %u): max|d| %.3g, "
           "beyond-%d-ulp %.3g (< 2e-3), %zu / %zu elements differ, NaN mismatch %zu",
           c.g.paged ? "full" : "SWA", kind_name(c.kind), c.g.hist, f.qh, c.g.kh, tm.n_nodes, c.pad, c.split ? 1 : 0,
           c.gated ? 1 : 0, c.g.hole ? ", hole" : "", c.g.short_table ? ", short table" : "", c.g.window,
           c.g.ring_cap, c.g.pt, cm.max_abs, c.gated ? 2 : 1, std::max(cm.max_excess, 0.0), cm.ndiff, got.n,
           cm.nan_mis);
}

// =====================================================================================================================
// 2. Rows-exactness across R
// =====================================================================================================================
struct RowsCase {
    Geo  g;
    Kind kind;
    bool split;
    bool gated;
};

void rows_case(const RowsCase& c, uint64_t seed) {
    Rng                 r(seed);
    Fixture             f(c.g);
    const MgTreeMetaDev tm = make_meta(c.kind, c.g.hist, r);  // n_nodes 64 => live rows = R
    if (!f.ok()) {
        report(false, "rows case alloc");
        return;
    }
    f.fill(r, tm);
    constexpr uint32_t kRs[] = {1u, 5u, 16u, 31u, 64u};
    constexpr uint32_t kNR   = sizeof(kRs) / sizeof(kRs[0]);
    std::vector<std::vector<uint16_t>> outs(kNR);
    Managed<uint16_t>  buf(kMgTreeMaxNodes * f.sq), rep(kMgTreeMaxNodes * f.sq);
    bool               ok = buf.p != nullptr && rep.p != nullptr;
    for (uint32_t i = 0; ok && i < kNR; ++i) {
        std::memset(buf.p, int(0x11 * (i + 1u)), buf.bytes());
        const Status s = f.run(true, buf.p, kRs[i], c.split, c.gated);
        ok             = s.ok() && dev_sync();
        if (!s.ok()) std::printf("  mma R=%u: %s\n", kRs[i], s.message.c_str());
        outs[i].assign(buf.p, buf.p + size_t(kRs[i]) * f.sq);
    }
    // R = 64 again (bitwise repeat)
    if (ok) {
        std::memset(rep.p, 0x77, rep.bytes());
        ok = f.run(true, rep.p, kMgTreeMaxNodes, c.split, c.gated).ok() && dev_sync();
    }
    bool     same     = ok;
    uint32_t bad_row  = 0u, bad_r = 0u;
    for (uint32_t i = 0; same && i + 1u < kNR; ++i) {
        for (uint32_t row = 0; same && row < kRs[i]; ++row) {
            same = std::memcmp(outs[i].data() + size_t(row) * f.sq, outs[kNR - 1u].data() + size_t(row) * f.sq,
                               f.sq * 2u) == 0;
            if (!same) {
                bad_row = row;
                bad_r   = kRs[i];
            }
        }
    }
    const bool repeat = ok && std::memcmp(rep.p, outs[kNR - 1u].data(), outs[kNR - 1u].size() * 2u) == 0;
    report(ok && same && repeat,
           "rows-exact %s %s (hist %d, %u/%u heads, split %d, gate %d): R = 1 / 5 / 16 / 31 / 64 rows bitwise equal "
           "(memcmp)%s; repeat bitwise %d",
           c.g.paged ? "full" : "SWA", kind_name(c.kind), c.g.hist, f.qh, c.g.kh, c.split ? 1 : 0, c.gated ? 1 : 0,
           same ? "" : " -- MISMATCH", repeat ? 1 : 0);
    if (!same && ok) std::printf("    first mismatch: row %u of the R = %u call vs R = 64\n", bad_row, bad_r);
}

// =====================================================================================================================
// 3. Guards + audit
// =====================================================================================================================
void guard_tests() {
    section("argument guards + resource audit");
    Managed<uint16_t>      buf(64u * 32u * 128u);
    Managed<int32_t>       tab(8);
    Managed<float>         part(mgk::mg_tree_attn_mma_partial_bytes(4, 16) / 4u);
    Managed<MgTreeMetaDev> meta(1);
    uint16_t*              b  = buf.p;
    const MgTreeMetaDev*   m  = meta.p;
    const auto             swa = [&](uint32_t rows, uint32_t qh, uint32_t kh, uint32_t hd, const uint16_t* ks,
                         const MgTreeMetaDev* mm, float* pp, uint64_t pb, const uint16_t* gt) {
        return mgk::mg_swa_attn_tree_mma(nullptr, b, ks, b + 8192, b + 16384, b + 24576, b + 32768, pp, pb, rows, qh,
                                         kh, hd, 2048, 2048, mm, mgk::kMgSoftmaxScale, gt)
            .code;
    };
    bool ok = true;
    ok      = ok && swa(4, 32, 4, 128, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;  // G = 8
    ok      = ok && swa(4, 16, 1, 64, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;   // head_dim
    ok      = ok && swa(4, 33, 2, 128, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;  // q % kv
    ok      = ok && swa(4, 16, 0, 128, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;  // kv 0
    ok      = ok && swa(4, 16, 1, 128, b + 4097, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;  // K align 2
    ok      = ok && swa(4, 16, 1, 128, b + 4100, m, nullptr, 0, nullptr) == ErrorCode::Unsupported;  // K align 8
    ok      = ok && swa(65, 16, 1, 128, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::InvalidArgument;
    ok      = ok && swa(0, 16, 1, 128, b + 4096, m, nullptr, 0, nullptr) == ErrorCode::Ok;
    const MgTreeMetaDev* mis = reinterpret_cast<const MgTreeMetaDev*>(reinterpret_cast<const char*>(meta.p) + 4);
    ok = ok && swa(4, 16, 1, 128, b + 4096, mis, nullptr, 0, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && swa(4, 16, 1, 128, b + 4096, m, nullptr, 0, b + 64) == ErrorCode::InvalidArgument;  // gate aliases q
    ok = ok && swa(4, 16, 1, 128, b + 4096, m, part.p, part.bytes() - 4u, nullptr) == ErrorCode::InvalidArgument;
    ok = ok && swa(4, 16, 1, 128, nullptr, m, nullptr, 0, nullptr) == ErrorCode::InvalidArgument;
    mgk::MgPagedKv kv{b + 8192, b + 16384, nullptr, nullptr, tab.p, 16, 8, 8, KVDtype::FP4_E2M1_G16};
    ok = ok && mgk::mg_full_attn_tree_mma(nullptr, b, b + 4096, b + 6144, kv, b + 32768, nullptr, 0, 4, 16, 1, 128, m)
                       .code == ErrorCode::Unsupported;
    kv.kv_dtype = KVDtype::BF16;
    kv.k_pool   = b + 8193;  // 2-byte aligned pool
    ok = ok && mgk::mg_full_attn_tree_mma(nullptr, b, b + 4096, b + 6144, kv, b + 32768, nullptr, 0, 4, 16, 1, 128, m)
                       .code == ErrorCode::Unsupported;
    kv.k_pool = b + 8192;
    ok = ok && mgk::mg_full_attn_tree_mma(nullptr, b, b + 4096, b + 6144, kv, b + 32768, nullptr, 0, 4, 32, 4, 128, m)
                       .code == ErrorCode::Unsupported;
    kv.page_tokens = 0;
    ok = ok && mgk::mg_full_attn_tree_mma(nullptr, b, b + 4096, b + 6144, kv, b + 32768, nullptr, 0, 4, 16, 1, 128, m)
                       .code == ErrorCode::InvalidArgument;
    report(ok, "guards: G != 16 / head_dim 64 / q %% kv / kv 0 / misaligned K, V => Unsupported; rows > 64, d_meta not "
               "8-byte aligned, gate aliasing q, short partial, null K, empty pool => InvalidArgument; FP4 pool => "
               "Unsupported; rows 0 no-op");

    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mgk::mg_tree_attn_mma_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == mgk::kMgTreeMmaNumKernels,
           "mg_tree_attn_mma_kernel_attrs_for_test: %u kernels (want %u), max localSizeBytes %u (want 0, STACK:0 "
           "LOCAL:0), max regs %u",
           nk, mgk::kMgTreeMmaNumKernels, lb, regs);
}

// =====================================================================================================================
// 5. Multi-slot launch == per-slot solo launches
// =====================================================================================================================
void batch_case(bool paged, uint32_t n_slots, uint32_t rows, uint32_t kh, bool split, bool gated, uint64_t seed) {
    Rng              r(seed);
    constexpr size_t kHd  = mgk::kMgHeadDim;
    const uint32_t   qh   = kh * mgk::kMgTreeMmaGroup, cap = 2048u, pt = 16u, blocks = 320u, pages = 4u * blocks;
    const size_t     sq   = qh * kHd, sk = kh * kHd;
    const size_t     nkv  = (paged ? size_t(pages) * pt : size_t(4u) * cap) * sk;
    const size_t     all  = kMgTreeMaxNodes;
    Managed<uint16_t>      q(all * sq), ks(all * sk), vs(all * sk), gate(all * sq), kk(nkv), vv(nkv), ref(all * sq),
        got(all * sq);
    Managed<int32_t>       table(size_t(4u) * blocks);
    Managed<float>         part(mgk::mg_tree_attn_mma_partial_bytes(kMgTreeMaxNodes, qh) / 4u);
    Managed<MgTreeMetaDev> meta(4);
    if (!q.p || !ks.p || !vs.p || !gate.p || !kk.p || !vv.p || !ref.p || !got.p || !table.p || !part.p || !meta.p) {
        report(false, "batch case alloc");
        return;
    }
    fill_bf16(q.p, q.n, r, 2.0f);
    fill_bf16(ks.p, ks.n, r, 1.0f);
    fill_bf16(vs.p, vs.n, r, 1.0f);
    fill_bf16(gate.p, gate.n, r, 4.0f);
    fill_bf16(kk.p, kk.n, r, 1.0f);
    fill_bf16(vv.p, vv.n, r, 1.0f);
    std::memset(ref.p, 0x5A, ref.bytes());
    std::memset(got.p, 0x5A, got.bytes());  // rows outside every slice must stay untouched
    for (size_t i = 0; i < table.n; ++i) table.p[i] = r.below(40u) == 0u ? -1 : int32_t(r.below(pages));

    constexpr int32_t       kHists[] = {0, 17, 128, 1023, 2048, 4095};
    mg::MgBatchTreeSlotDesc d[mg::kMgBatchTreeZ];
    for (uint32_t b = 0; b < n_slots; ++b) {
        const Kind kind   = b % 3u == 0u ? Kind::Comb : (b % 3u == 1u ? Kind::Chain : Kind::Random);
        meta.p[b]         = make_meta(kind, kHists[r.below(6u)], r);
        meta.p[b].n_nodes = int32_t(1u + r.below(rows));  // padding rows behind the live ones
        d[b].meta         = meta.p + b;
        d[b].row_off      = uint64_t(n_slots - 1u - b) * rows;  // descending slices: z order != row order
        d[b].k_ring       = paged ? nullptr : kk.p + size_t(b) * cap * sk;
        d[b].v_ring       = paged ? nullptr : vv.p + size_t(b) * cap * sk;
        d[b].block_table  = paged ? table.p + size_t(b) * blocks : nullptr;
    }
    float*          pp = split ? part.p : nullptr;
    const uint64_t  pb = split ? part.bytes() : 0u;
    const uint16_t* gt = gated ? gate.p : nullptr;
    const float     sc = mgk::kMgSoftmaxScale;
    mgk::MgPagedKv  kv{kk.p, vv.p, nullptr, nullptr, nullptr, pt, pages, blocks, KVDtype::BF16};
    bool            ok = true;
    for (uint32_t b = 0; ok && b < n_slots; ++b) {
        const size_t    o  = d[b].row_off;
        const uint16_t* gb = gated ? gate.p + o * sq : nullptr;
        kv.block_table     = d[b].block_table;
        const Status st =
            paged ? mgk::mg_full_attn_tree_mma(nullptr, q.p + o * sq, ks.p + o * sk, vs.p + o * sk, kv, ref.p + o * sq,
                                               pp, pb, rows, qh, kh, kHd, d[b].meta, sc, gb)
                  : mgk::mg_swa_attn_tree_mma(nullptr, q.p + o * sq, ks.p + o * sk, vs.p + o * sk, d[b].k_ring,
                                              d[b].v_ring, ref.p + o * sq, pp, pb, rows, qh, kh, kHd, cap, 2048u,
                                              d[b].meta, sc, gb);
        ok = st.ok() && dev_sync();
    }
    kv.block_table  = nullptr;
    const Status st = paged ? mgk::mg_full_attn_tree_mma_batch(nullptr, q.p, ks.p, vs.p, kv, d, n_slots, got.p, pp, pb,
                                                               rows, qh, kh, kHd, sc, gt)
                            : mgk::mg_swa_attn_tree_mma_batch(nullptr, q.p, ks.p, vs.p, d, n_slots, got.p, pp, pb, rows,
                                                              qh, kh, kHd, cap, 2048u, sc, gt);
    if (!st.ok()) std::printf("  batch: %s\n", st.message.c_str());
    ok = ok && st.ok() && dev_sync();
    report(ok && std::memcmp(ref.p, got.p, ref.bytes()) == 0,
           "%s batch of %u slots x %u rows (%u/%u heads, split %d, gate %d) == solo launches (memcmp)",
           paged ? "full" : "SWA", n_slots, rows, qh, kh, split ? 1 : 0, gated ? 1 : 0);
}

void batch_guards() {
    Managed<uint16_t>      b(size_t(64u) * 32u * 128u);
    Managed<MgTreeMetaDev> meta(1);
    mg::MgBatchTreeSlotDesc d[2];
    for (uint32_t i = 0; i < 2u; ++i) d[i] = {meta.p, b.p + 8192, b.p + 16384, nullptr, uint64_t(i) * 4u};
    const auto run = [&](const uint16_t* q, uint32_t n) {
        return mgk::mg_swa_attn_tree_mma_batch(nullptr, q, b.p + 4096, b.p + 6144, d, n, b.p + 32768, nullptr, 0, 4, 16,
                                               1, 128, 2048, 2048)
            .code;
    };
    bool ok = run(nullptr, 2) == ErrorCode::InvalidArgument && run(b.p, 5) == ErrorCode::InvalidArgument &&
              run(b.p, 0) == ErrorCode::Ok;
    d[1].row_off = 3;  // overlaps slot 0
    ok           = ok && run(b.p, 2) == ErrorCode::InvalidArgument;
    d[1].row_off = 61;  // ends past row 64
    ok           = ok && run(b.p, 2) == ErrorCode::InvalidArgument;
    d[1].row_off = 4;
    d[1].meta    = nullptr;
    ok           = ok && run(b.p, 2) == ErrorCode::InvalidArgument;
    d[1].meta    = meta.p;
    d[1].k_ring  = b.p + 8193;  // misaligned ring of one slot
    ok           = ok && run(b.p, 2) == ErrorCode::Unsupported;
    report(ok, "batch guards: null base / slot meta, > 4 slots, overlapping / out-of-range slices, misaligned ring");
}

// =====================================================================================================================
// 4. Microbench (informational)
// =====================================================================================================================
float time_ms(Fixture& f, bool mma, uint16_t* out, uint32_t rows, int iters) {
    for (int i = 0; i < 3; ++i) (void)f.run(mma, out, rows, true, true);
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0, nullptr);
    for (int i = 0; i < iters; ++i) (void)f.run(mma, out, rows, true, true);
    cudaEventRecord(e1, nullptr);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return ms / float(iters);
}

void microbench() {
    section("GB10 microbench: ms / call (16 q / 1 kv heads, split-KV, fused gate), exact vs MMA");
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("  device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    constexpr int32_t  kHists[] = {128, 512, 2048, 8192};
    constexpr uint32_t kRs[]    = {1u, 16u, 31u, 64u};
    for (int paged = 0; paged < 2; ++paged) {
        std::printf("  %-5s %6s %4s %12s %12s %8s\n", paged ? "full" : "SWA", "hist", "R", "exact ms", "mma ms",
                    "speedup");
        for (int32_t hist : kHists) {
            Geo g;
            g.paged = paged != 0;
            g.hist  = hist;
            g.kh    = 1;
            g.pt    = 64;
            Rng     r(0xBE7Cu + uint64_t(hist) * 2u + uint64_t(paged));
            Fixture f(g);
            if (!f.ok()) {
                report(false, "bench alloc");
                return;
            }
            f.fill(r, make_meta(Kind::Comb, hist, r));
            Managed<uint16_t> out(kMgTreeMaxNodes * f.sq);
            for (uint32_t R : kRs) {
                const float te = time_ms(f, false, out.p, R, 20);
                const float tm = time_ms(f, true, out.p, R, 50);
                std::printf("  %-5s %6d %4u %12.4f %12.4f %7.2fx\n", "", hist, R, double(te), double(tm),
                            tm > 0.0f ? double(te / tm) : 0.0);
            }
        }
    }
    report(dev_sync() && cudaGetLastError() == cudaSuccess, "microbench ran without CUDA errors");
}

} // namespace

int main() {
    std::printf("test_mg_tree_attn_mma — GQA-grouped m16n8k16 warp-MMA tree attention + fused gate (R = 1..64)\n");
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    uint64_t seed = 0x7EE3A77Au;

    section("accuracy vs mg_*_attn_tree_exact (same split mode)");
    const auto swa = [](int32_t hist, uint32_t kh, uint32_t window, uint32_t cap) {
        Geo g;
        g.hist     = hist;
        g.kh       = kh;
        g.window   = window;
        g.ring_cap = cap;
        return g;
    };
    const auto full = [](int32_t hist, uint32_t kh, uint32_t pt, bool hole, bool short_table) {
        Geo g;
        g.paged       = true;
        g.hist        = hist;
        g.kh          = kh;
        g.pt          = pt;
        g.hole        = hole;
        g.short_table = short_table;
        return g;
    };
    const AccCase acc[] = {
        {swa(0, 1, 2048, 2048), Kind::Comb, 0, false, false},
        {swa(0, 1, 2048, 2048), Kind::Chain, 3, true, true},
        {swa(17, 1, 2048, 2048), Kind::Chain, 0, true, true},
        {swa(128, 1, 2048, 2048), Kind::Random, 1, true, false},
        {swa(512, 1, 2048, 2048), Kind::Comb, 0, false, true},
        {swa(2048, 2, 2048, 2048), Kind::Chain, 0, true, true},  // TP=1 geometry (32 / 2)
        {swa(2030, 1, 2048, 2048), Kind::Random, 2, false, false},  // ring wrap inside the paths
        {swa(8192, 1, 2048, 2048), Kind::Random, 0, true, true},
        {swa(8192, 1, 2048, 2048), Kind::Comb, 0, false, false},
        {swa(300, 1, 7, 9), Kind::Comb, 0, true, false},     // window < depth, ring_cap > window
        {swa(301, 1, 7, 9), Kind::Chain, 0, false, true},
        {swa(3000, 1, 0, 2048), Kind::Random, 0, true, true},  // unbounded window, ring-limited
        {full(0, 1, 16, false, false), Kind::Comb, 0, true, false},
        {full(17, 1, 3, false, false), Kind::Chain, 0, false, true},
        {full(128, 1, 1, false, false), Kind::Random, 2, true, true},
        {full(512, 1, 256, false, false), Kind::Comb, 0, true, true},
        {full(2048, 2, 16, true, false), Kind::Chain, 0, true, false},
        {full(8192, 1, 64, false, false), Kind::Random, 0, true, true},
        {full(8192, 1, 16, false, false), Kind::Comb, 1, false, false},
        {full(1000, 1, 16, false, true), Kind::Comb, 0, false, true},  // short table: deep rows clamp to pool_cap
        {full(777, 1, 16, true, true), Kind::Random, 0, true, false},
    };
    for (const AccCase& c : acc) acc_case(c, seed++);

    section("strict rows-exactness across R (memcmp)");
    constexpr int32_t kHists[] = {0, 17, 128, 512, 2048, 8192};
    uint32_t          ki       = 0;
    for (int paged = 0; paged < 2; ++paged) {
        for (int32_t hist : kHists) {
            for (int split = 0; split < 2; ++split) {
                const Kind kind = ki % 3u == 0u ? Kind::Comb : (ki % 3u == 1u ? Kind::Chain : Kind::Random);
                const Geo  g    = paged ? full(hist, 1, 16, hist == 2048, false) : swa(hist, 1, 2048, 2048);
                rows_case(RowsCase{g, kind, split != 0, (ki & 1u) != 0u}, seed++);
                ++ki;
            }
        }
    }
    rows_case(RowsCase{swa(300, 1, 7, 9), Kind::Comb, true, true}, seed++);
    rows_case(RowsCase{full(777, 2, 3, true, true), Kind::Chain, true, false}, seed++);

    section("C2R2 multi-slot launch == solo launches (memcmp)");
    constexpr uint32_t kShapes[][2] = {{1, 16}, {2, 32}, {3, 20}, {4, 16}, {4, 5}};  // n_slots, rows per slot
    for (int paged = 0; paged < 2; ++paged) {
        for (const auto& sh : kShapes) {
            for (uint32_t m = 0; m < 4u; ++m)
                batch_case(paged != 0, sh[0], sh[1], 1u + (m >> 1), (m & 1u) != 0u, m != 1u, seed++);
        }
    }
    batch_guards();

    guard_tests();
    microbench();

    std::printf("\n=== test_mg_tree_attn_mma: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
