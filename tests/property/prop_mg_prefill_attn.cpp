// tests/property/prop_mg_prefill_attn.cpp — deterministic-seed randomized properties of the GQA-grouped flash prefill
// attention (src/models/muse_glimmer/kernels/mg_prefill_attn.hpp). Pure host C++20 (no CUDA headers): the GPU
// properties drive the public launchers through CudaDevice / CudaStream with managed buffers.
//
// CPU properties (always run):
//   C0 variant selection: mg_prefill_gqa_attn_warps in {4, 8}, == 8 iff the 8-warp grid has >= 96 CTAs, monotone in
//      t_rows; SMEM formula <= 99 KiB; 16-byte eligibility predicates == pointer alignment
// GPU properties (skipped with exit 77 when no CUDA device and every CPU property passed; min(trials, 16) each):
//   G1 SWA vs mg_swa_attn_exact: random G in {1, 2, 3, 4, 5, 8, 16, 32}, kv heads 1..2, T 1..700, hist_len around 0 /
//      the ring capacity / several wraps (up to 9000), window 2048 (ring 2048) or small windows with
//      ring_cap = window + 0..39 (p % ring_cap wrap-around), garbage in never-committed ring slots. Reference: the
//      exact decode / verify kernel on 16-row blocks [t0, t0 + R) (first, last, one random), with the ring built on the
//      host for hist' = hist_len + t0 (history + chunk rows [0, t0) committed through the ring model) and
//      pos0 = hist'. Since ring_cap >= window >= 1 the exact key range [max(0, p + 1 - window), p] equals the prefill
//      range. Tolerance atol 1.5e-2 + rtol 2e-2 (P is BF16 in the MMA). Also: GQA vs legacy mg_prefill_swa_attn on
//      every element, GQA repeat bitwise.
//   G2 Full paged vs mg_full_attn_exact: random G, page_tokens {1, 3, 16, 64, 256}, shuffled block table with spare
//      pages, masked entries (-1 / >= num_pages) on blocks > 0, max_blocks sometimes shorter than needed (trailing
//      keys masked), pos0 0..5000, T 1..700; reference blocks as G1 (pos0 + t0); + legacy, repeat bitwise.
//   G > 16 (G1 / G2): the exact kernels support q_heads / kv_heads <= 16 only, so the reference blocks are checked
//      against an FP64 host softmax-attention reference instead (first / last head of every kv group + 2 random
//      heads, same tolerance); GQA vs legacy on every element and repeat bitwise still apply.
//
// Seed: --seed N / --seed=N / STATOR_PROP_SEED; trials: --trials N / STATOR_PROP_TRIALS (prop_runner.hpp).
// Exit code: 0 = pass, 1 = failure, 77 = no usable CUDA device (CPU properties passed).

#include "models/muse_glimmer/kernels/mg_prefill_attn.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include "prop_runner.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using namespace stator;
using namespace stator::muse_glimmer::kernels;
namespace prop = stator::prop;

int g_failures = 0;

void tally(bool ok) {
    if (!ok) ++g_failures;
}

std::string fmt_u(const char* name, uint64_t v) { return std::string(name) + "=" + std::to_string(v) + " "; }

// ---------------------------------------------------------------------------------------------------------------------
// Host numerics
// ---------------------------------------------------------------------------------------------------------------------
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
// Uniform in [-sqrt(3), sqrt(3)) * scale (unit variance before scaling).
float unit(prop::Rng& r) {
    return float(double(r.next_u64() >> 11) * (3.4641016151377544 / 9007199254740992.0) - 1.7320508075688772);
}
template <size_t N>
uint32_t pick(prop::Rng& r, const uint32_t (&a)[N]) {
    return a[r.below(N)];
}

// =====================================================================================================================
// CPU properties
// =====================================================================================================================
struct CIn {
    uint32_t t = 0, qh = 0, kh = 0;
    uint64_t addr = 0;
};

bool cpu_props(const prop::Config& cfg) {
    bool all = true;
    all      = prop::check<CIn>(
              "C0 variant selection / SMEM / eligibility", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kG[] = {1, 2, 3, 4, 8, 16, 32};
                  CIn                   in;
                  in.t    = uint32_t(r.range(1, kMgMaxPrefillRows));
                  in.kh   = uint32_t(r.range(1, 4));
                  in.qh   = in.kh * pick(r, kG);
                  in.addr = r.next_u64() & ~uint64_t(1);  // BF16 pointers are >= 2-byte aligned
                  return in;
              },
              [](const CIn& in, std::string* why) {
                  const uint32_t w    = mg_prefill_gqa_attn_warps(in.t, in.qh, in.kh);
                  const uint64_t ctas = (uint64_t(in.t) * (in.qh / in.kh) + 127u) / 128u * in.kh;
                  if (w != 4u && w != 8u) return *why = "warps not in {4, 8}", false;
                  if ((w == 8u) != (ctas >= kMgGqaPrefillSmallGridCtas)) return *why = "8 warps iff >= 96 CTAs", false;
                  if (in.t < kMgMaxPrefillRows && w > mg_prefill_gqa_attn_warps(in.t + 1u, in.qh, in.kh))
                      return *why = "selection not monotone in t_rows", false;
                  if (mg_prefill_gqa_attn_smem_bytes(w) > 99u * 1024u) return *why = "SMEM > 99 KiB", false;
                  const auto* p  = reinterpret_cast<const uint16_t*>(static_cast<uintptr_t>(in.addr));
                  const bool  al = (in.addr & 15u) == 0u;
                  alignas(16) static uint16_t base[8];
                  if (mg_prefill_swa_attn_gqa_eligible(p, base, base, base, base, base) != al ||
                      mg_prefill_swa_attn_gqa_eligible(base, base, base, base, base, p) != al)
                      return *why = "eligibility != 16-byte alignment", false;
                  MgPagedKv kv{};
                  kv.k_pool = base;
                  kv.v_pool = const_cast<uint16_t*>(p);
                  if (mg_prefill_full_attn_gqa_eligible(base, kv, base) != al)
                      return *why = "full eligibility != 16-byte alignment", false;
                  (void)mg_prefill_attn_fast_enabled();
                  (void)mg_prefill_attn_gate_fuse_enabled();
                  return true;
              },
              [](const CIn& in) { return fmt_u("t", in.t) + fmt_u("qh", in.qh) + fmt_u("kh", in.kh) + fmt_u("addr", in.addr); }) &&
          all;
    return all;
}

// =====================================================================================================================
// GPU harness
// =====================================================================================================================
struct Ctx {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> s;
};
Ctx* g_ctx = nullptr;

cudaStream_t st() { return static_cast<cudaStream_t>(g_ctx->s->raw_stream()); }

struct HBuf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    template <typename T> T* h() const { return static_cast<T*>(cb.host_ptr); }
    template <typename T> T* d() const { return reinterpret_cast<T*>(static_cast<uintptr_t>(cb.dev_addr)); }
};

bool alloc(uint64_t bytes, HBuf* out) {
    const uint64_t b = std::max<uint64_t>(bytes, 16u);
    const Status   s = g_ctx->dev->alloc_managed((b + 255u) / 256u * 256u, 256, &out->cb);
    if (!s.ok() || out->cb.host_ptr == nullptr || out->cb.dev_addr == 0u) return false;
    out->bytes = b;
    std::memset(out->cb.host_ptr, 0, size_t(out->cb.size));
    return true;
}

void fill_bf16(uint16_t* p, uint64_t n, prop::Rng& r, float scale) {
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(unit(r) * scale);
}

bool sync(std::string* why) {
    const Status s = g_ctx->s->synchronize();
    if (!s.ok()) *why = "synchronize: " + s.message;
    return s.ok();
}

bool ok_or(const Status& s, std::string* why) {
    if (!s.ok()) *why = s.message;
    return s.ok();
}

// Every GPU input carries its own seed; the properties rebuild the random tensors from it.
struct GIn {
    uint64_t seed = 0;
    uint32_t kh = 0, G = 0, T = 0, hist = 0, window = 0, cap = 0, pt = 0, flags = 0;
};
std::string show_g(const GIn& in) {
    return fmt_u("seed", in.seed) + fmt_u("kh", in.kh) + fmt_u("G", in.G) + fmt_u("T", in.T) + fmt_u("hist", in.hist) +
           fmt_u("window", in.window) + fmt_u("cap", in.cap) + fmt_u("pt", in.pt) + fmt_u("flags", in.flags);
}

// Reference 16-row block starts: first, last, one random.
std::vector<uint32_t> ref_blocks(prop::Rng& r, uint32_t T) {
    const uint32_t        nb = (T + kMgMaxRows - 1u) / kMgMaxRows;
    std::vector<uint32_t> b  = {0u, (nb - 1u) * kMgMaxRows, uint32_t(r.below(nb)) * kMgMaxRows};
    std::sort(b.begin(), b.end());
    b.erase(std::unique(b.begin(), b.end()), b.end());
    return b;
}

// mg_swa_attn_exact / mg_full_attn_exact hold the G q heads of one kv head in shared memory and reject
// q_heads / kv_heads > 16 (Unsupported). Larger groups (G = 32: beyond the model's G = 16, kept for GQA-kernel
// coverage) are checked against the FP64 host reference below instead (plus legacy + repeat, as for every G).
constexpr uint32_t kExactMaxG = 16;

// Heads compared against the FP64 reference: first / last head of every kv group + 2 random (bounds the host cost).
std::vector<uint32_t> ref_heads(prop::Rng& r, uint32_t qh, uint32_t G) {
    std::vector<uint32_t> h;
    for (uint32_t g0 = 0; g0 < qh; g0 += G) {
        h.push_back(g0);
        h.push_back(g0 + G - 1u);
    }
    h.push_back(uint32_t(r.below(qh)));
    h.push_back(uint32_t(r.below(qh)));
    std::sort(h.begin(), h.end());
    h.erase(std::unique(h.begin(), h.end()), h.end());
    return h;
}

// FP64 reference of one output (row, q head): s_j = (q . k_j) * kMgSoftmaxScale over the visible keys p in [lo, hi)
// that `at(p, &k, &v)` resolves (false => masked key), o = sum_j softmax(s)_j v_j; no visible key => +0.
template <typename At>
void ref64_head(const uint16_t* qv, int64_t lo, int64_t hi, const At& at, double* o) {
    std::vector<double>          s;
    std::vector<const uint16_t*> vr;
    double                       m = -std::numeric_limits<double>::infinity();
    for (int64_t p = lo; p < hi; ++p) {
        const uint16_t* kp = nullptr;
        const uint16_t* vp = nullptr;
        if (!at(p, &kp, &vp)) continue;
        double d = 0.0;
        for (uint32_t e = 0; e < kMgHeadDim; ++e) d += double(bf2f(qv[e])) * double(bf2f(kp[e]));
        d *= double(kMgSoftmaxScale);
        s.push_back(d);
        vr.push_back(vp);
        m = std::max(m, d);
    }
    for (uint32_t e = 0; e < kMgHeadDim; ++e) o[e] = 0.0;
    if (s.empty()) return;
    double l = 0.0;
    for (size_t j = 0; j < s.size(); ++j) {
        const double w = std::exp(s[j] - m);
        l += w;
        for (uint32_t e = 0; e < kMgHeadDim; ++e) o[e] += w * double(bf2f(vr[j][e]));
    }
    for (uint32_t e = 0; e < kMgHeadDim; ++e) o[e] /= l;
}

// GQA rows [t0, t0 + R), sampled heads, vs the FP64 reference (same tolerance as vs exact). range(t, &lo, &hi) gives
// row t's visible key positions; at(p, kv_head, &k, &v) resolves one key.
template <typename Range, typename At>
bool compare_f64(const HBuf& gqa, const uint16_t* qh_host, uint32_t t0, uint32_t R, uint32_t G, uint64_t sq,
                 const std::vector<uint32_t>& heads, const Range& range, const At& at, std::string* why) {
    double ref[kMgHeadDim];
    for (uint32_t t = t0; t < t0 + R; ++t) {
        int64_t lo = 0, hi = 0;
        range(t, &lo, &hi);
        for (const uint32_t h : heads) {
            const uint32_t kvh = h / G;
            ref64_head(qh_host + uint64_t(t) * sq + uint64_t(h) * kMgHeadDim, lo, hi,
                       [&](int64_t p, const uint16_t** k, const uint16_t** v) { return at(p, kvh, k, v); }, ref);
            for (uint32_t e = 0; e < kMgHeadDim; ++e) {
                const double a = bf2f(gqa.h<uint16_t>()[uint64_t(t) * sq + uint64_t(h) * kMgHeadDim + e]);
                if (!(std::fabs(a - ref[e]) <= 1.5e-2 + 2e-2 * std::fabs(ref[e])))
                    return *why = "GQA vs FP64 reference (G " + std::to_string(G) + "): row " + std::to_string(t) +
                                  " head " + std::to_string(h) + " dim " + std::to_string(e) + " gqa " +
                                  std::to_string(a) + " fp64 " + std::to_string(ref[e]),
                           false;
            }
        }
    }
    return true;
}

// GQA output rows [t0, t0 + R) vs the exact reference rows (ref == nullptr => skipped: G > kExactMaxG, checked by
// compare_f64); whole tensor vs legacy; repeat bitwise.
bool compare(const HBuf& gqa, const HBuf& gqa2, const HBuf& leg, const HBuf* ref, uint32_t t0, uint32_t R, uint64_t sq,
             std::string* why) {
    if (std::memcmp(gqa.h<uint8_t>(), gqa2.h<uint8_t>(), size_t(gqa.bytes)) != 0)
        return *why = "GQA repeat launch not bitwise identical", false;
    const uint16_t* g = gqa.h<uint16_t>();
    const uint16_t* l = leg.h<uint16_t>();
    for (uint64_t i = 0; i < gqa.bytes / 2u; ++i) {
        const double a = bf2f(g[i]), b = bf2f(l[i]);
        if (!(std::fabs(a - b) <= 1.5e-2 + 2e-2 * std::fabs(b)))
            return *why = "GQA vs legacy prefill: elem " + std::to_string(i) + " gqa " + std::to_string(a) +
                          " legacy " + std::to_string(b),
                   false;
    }
    if (ref == nullptr) return true;
    const uint16_t* x = ref->h<uint16_t>();
    for (uint64_t i = uint64_t(t0) * sq; i < uint64_t(t0 + R) * sq; ++i) {
        const double a = bf2f(g[i]), b = bf2f(x[i]);
        if (!(std::fabs(a - b) <= 1.5e-2 + 2e-2 * std::fabs(b)))
            return *why = "GQA vs exact: row " + std::to_string(i / sq) + " col " + std::to_string(i % sq) + " gqa " +
                          std::to_string(a) + " exact " + std::to_string(b),
                   false;
    }
    return true;
}

// =====================================================================================================================
// G1: SWA vs mg_swa_attn_exact
// =====================================================================================================================
bool g_swa(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.kh, G = in.G, qh = kh * G, T = in.T, hist = in.hist, window = in.window, cap = in.cap;
    const uint32_t width = kh * kMgHeadDim;
    const uint64_t sq = uint64_t(qh) * kMgHeadDim, nq = uint64_t(T) * sq, nring = uint64_t(cap) * width;
    const uint64_t P  = uint64_t(hist) + T;  // positions [0, hist + T)
    HBuf           khs, vhs, q, kr, vr, kr2, vr2, o_gqa, o_gqa2, o_leg, o_ref;
    if (!alloc(P * width * 2u, &khs) || !alloc(P * width * 2u, &vhs) || !alloc(nq * 2u, &q) ||
        !alloc(nring * 2u, &kr) || !alloc(nring * 2u, &vr) || !alloc(nring * 2u, &kr2) || !alloc(nring * 2u, &vr2) ||
        !alloc(nq * 2u, &o_gqa) || !alloc(nq * 2u, &o_gqa2) || !alloc(nq * 2u, &o_leg) || !alloc(nq * 2u, &o_ref))
        return *why = "alloc", false;
    const uint64_t p_lo = hist > cap ? uint64_t(hist) - cap : 0u;  // only positions that ever reach a ring are random
    fill_bf16(khs.h<uint16_t>() + p_lo * width, (P - p_lo) * width, r, 1.0f);
    fill_bf16(vhs.h<uint16_t>() + p_lo * width, (P - p_lo) * width, r, 1.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    std::vector<uint16_t> ek(nring), ev(nring);
    for (uint64_t i = 0; i < nring; ++i) {  // garbage in never-committed slots
        ek[i] = f2bf(unit(r) * 50.0f);
        ev[i] = f2bf(unit(r) * 1000.0f);
    }
    auto commit = [&](std::vector<uint16_t>* ring, const HBuf& src, uint64_t p0, uint64_t p1) {
        for (uint64_t p = (p1 > p0 + cap ? p1 - cap : p0); p < p1; ++p)
            std::memcpy(ring->data() + (p % cap) * width, src.h<uint16_t>() + p * width, size_t(width) * 2u);
    };
    commit(&ek, khs, 0, hist);
    commit(&ev, vhs, 0, hist);
    std::memcpy(kr.h<uint8_t>(), ek.data(), size_t(nring * 2u));
    std::memcpy(vr.h<uint8_t>(), ev.data(), size_t(nring * 2u));
    const uint16_t* kc = khs.d<const uint16_t>() + uint64_t(hist) * width;
    const uint16_t* vc = vhs.d<const uint16_t>() + uint64_t(hist) * width;
    if (!ok_or(mg_prefill_swa_attn_gqa(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(),
                                       vr.d<const uint16_t>(), o_gqa.d<uint16_t>(), T, int32_t(hist), qh, kh,
                                       kMgHeadDim, cap, window),
               why) ||
        !ok_or(mg_prefill_swa_attn_gqa(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(),
                                       vr.d<const uint16_t>(), o_gqa2.d<uint16_t>(), T, int32_t(hist), qh, kh,
                                       kMgHeadDim, cap, window),
               why) ||
        !ok_or(mg_prefill_swa_attn(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(), vr.d<const uint16_t>(),
                                   o_leg.d<uint16_t>(), T, int32_t(hist), qh, kh, kMgHeadDim, cap, window),
               why) ||
        !sync(why))
        return false;
    const std::vector<uint32_t> blocks = ref_blocks(r, T);
    if (G > kExactMaxG) {
        // Row t (position p = hist + t) sees keys [key_lo(p + 1, window), p]; ring_cap >= window keeps all of them at
        // positions >= p_lo, i.e. in the host K / V history (ring + chunk rows hold exactly these bits).
        if (!sync(why)) return false;
        const std::vector<uint32_t> heads = ref_heads(r, qh, G);
        const auto range = [&](uint32_t t, int64_t* lo, int64_t* hi) {
            *hi = int64_t(hist) + t + 1;
            *lo = mg_attn_key_lo(int32_t(*hi), window);
        };
        const auto at = [&](int64_t p, uint32_t kvh, const uint16_t** k, const uint16_t** v) {
            *k = khs.h<uint16_t>() + uint64_t(p) * width + uint64_t(kvh) * kMgHeadDim;
            *v = vhs.h<uint16_t>() + uint64_t(p) * width + uint64_t(kvh) * kMgHeadDim;
            return true;
        };
        for (const uint32_t t0 : blocks) {
            const uint32_t R = std::min<uint32_t>(kMgMaxRows, T - t0);
            if (!compare(o_gqa, o_gqa2, o_leg, nullptr, t0, R, sq, why) ||
                !compare_f64(o_gqa, q.h<uint16_t>(), t0, R, G, sq, heads, range, at, why))
                return false;
        }
        return true;
    }
    for (const uint32_t t0 : blocks) {
        const uint32_t R = std::min<uint32_t>(kMgMaxRows, T - t0);
        // Ring for hist' = hist + t0: committed history + chunk rows [0, t0) (later writes win).
        std::vector<uint16_t> rk = ek, rv = ev;
        commit(&rk, khs, hist, uint64_t(hist) + t0);
        commit(&rv, vhs, hist, uint64_t(hist) + t0);
        std::memcpy(kr2.h<uint8_t>(), rk.data(), size_t(nring * 2u));
        std::memcpy(vr2.h<uint8_t>(), rv.data(), size_t(nring * 2u));
        if (!ok_or(mg_swa_attn_exact(st(), q.d<const uint16_t>() + t0 * sq, kc + uint64_t(t0) * width,
                                     vc + uint64_t(t0) * width, kr2.d<const uint16_t>(), vr2.d<const uint16_t>(),
                                     o_ref.d<uint16_t>() + t0 * sq, nullptr, 0, R, qh, kh, kMgHeadDim, cap, window,
                                     nullptr, int32_t(hist + t0)),
                   why) ||
            !sync(why))
            return false;
    }
    for (const uint32_t t0 : blocks) {
        if (!compare(o_gqa, o_gqa2, o_leg, &o_ref, t0, std::min<uint32_t>(kMgMaxRows, T - t0), sq, why)) return false;
    }
    return true;
}

// =====================================================================================================================
// G2: paged full vs mg_full_attn_exact
// =====================================================================================================================
// flags: bit 0 => mask some table entries (-1 / >= num_pages) on blocks > 0; bit 1 => truncate max_blocks by 1..2.
bool g_full(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.kh, G = in.G, qh = kh * G, T = in.T, pos0 = in.hist, pt = in.pt;
    const uint32_t width = kh * kMgHeadDim, L = pos0 + T;
    const uint64_t sq = uint64_t(qh) * kMgHeadDim, nq = uint64_t(T) * sq;
    const uint32_t nblk  = (L + pt - 1u) / pt;
    const uint32_t trunc = (in.flags & 2u) != 0u ? std::min<uint32_t>(nblk - 1u, 1u + uint32_t(r.below(2))) : 0u;
    const uint32_t max_blocks = nblk - trunc, pages = nblk + uint32_t(r.below(4));
    const uint64_t npool      = uint64_t(pages) * pt * width;
    HBuf           kh_, vh_, kp, vp, table, q, o_gqa, o_gqa2, o_leg, o_ref;
    if (!alloc(uint64_t(L) * width * 2u, &kh_) || !alloc(uint64_t(L) * width * 2u, &vh_) || !alloc(npool * 2u, &kp) ||
        !alloc(npool * 2u, &vp) || !alloc(uint64_t(max_blocks) * 4u, &table) || !alloc(nq * 2u, &q) ||
        !alloc(nq * 2u, &o_gqa) || !alloc(nq * 2u, &o_gqa2) || !alloc(nq * 2u, &o_leg) || !alloc(nq * 2u, &o_ref))
        return *why = "alloc", false;
    fill_bf16(kh_.h<uint16_t>(), uint64_t(L) * width, r, 1.0f);
    fill_bf16(vh_.h<uint16_t>(), uint64_t(L) * width, r, 1.0f);
    fill_bf16(kp.h<uint16_t>(), npool, r, 50.0f);
    fill_bf16(vp.h<uint16_t>(), npool, r, 1000.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    int32_t* tb = table.h<int32_t>();
    for (uint32_t b = 0; b < max_blocks; ++b) {
        tb[b] = perm[b];
        if ((in.flags & 1u) != 0u && b > 0u && r.chance(1, 5))
            tb[b] = r.chance(1, 2) ? -1 : int32_t(pages + uint32_t(r.below(3)));  // block 0 stays valid
    }
    for (uint32_t p = 0; p < L; ++p) {
        const uint32_t b = p / pt;
        if (b >= max_blocks || tb[b] < 0 || uint32_t(tb[b]) >= pages) continue;
        const uint64_t off = (uint64_t(tb[b]) * pt + p % pt) * width;
        std::memcpy(kp.h<uint16_t>() + off, kh_.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
        std::memcpy(vp.h<uint16_t>() + off, vh_.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
    }
    MgPagedKv kv{};
    kv.k_pool      = kp.d<void>();
    kv.v_pool      = vp.d<void>();
    kv.block_table = table.d<const int32_t>();
    kv.page_tokens = pt;
    kv.num_pages   = pages;
    kv.max_blocks  = max_blocks;
    kv.kv_dtype    = KVDtype::BF16;
    if (!ok_or(mg_prefill_full_attn_gqa(st(), q.d<const uint16_t>(), kv, o_gqa.d<uint16_t>(), T, int32_t(pos0), qh, kh,
                                        kMgHeadDim),
               why) ||
        !ok_or(mg_prefill_full_attn_gqa(st(), q.d<const uint16_t>(), kv, o_gqa2.d<uint16_t>(), T, int32_t(pos0), qh,
                                        kh, kMgHeadDim),
               why) ||
        !ok_or(mg_prefill_full_attn(st(), q.d<const uint16_t>(), kv, o_leg.d<uint16_t>(), T, int32_t(pos0), qh, kh,
                                    kMgHeadDim),
               why))
        return false;
    const std::vector<uint32_t> blocks = ref_blocks(r, T);
    if (G > kExactMaxG) {
        // Row t sees keys [0, min(pos0 + t + 1, max_blocks * pt)); a key is masked when its block's table entry is
        // invalid (-1 / >= pages), otherwise the pool holds exactly the host history bits of that position.
        if (!sync(why)) return false;
        const std::vector<uint32_t> heads = ref_heads(r, qh, G);
        const int64_t               cap   = int64_t(max_blocks) * pt;
        const auto range = [&](uint32_t t, int64_t* lo, int64_t* hi) {
            *lo = 0;
            *hi = std::min<int64_t>(int64_t(pos0) + t + 1, cap);
        };
        const auto at = [&](int64_t p, uint32_t kvh, const uint16_t** k, const uint16_t** v) {
            const uint64_t b = uint64_t(p) / pt;
            if (b >= max_blocks || tb[b] < 0 || uint32_t(tb[b]) >= pages) return false;
            *k = kh_.h<uint16_t>() + uint64_t(p) * width + uint64_t(kvh) * kMgHeadDim;
            *v = vh_.h<uint16_t>() + uint64_t(p) * width + uint64_t(kvh) * kMgHeadDim;
            return true;
        };
        for (const uint32_t t0 : blocks) {
            const uint32_t R = std::min<uint32_t>(kMgMaxRows, T - t0);
            if (!compare(o_gqa, o_gqa2, o_leg, nullptr, t0, R, sq, why) ||
                !compare_f64(o_gqa, q.h<uint16_t>(), t0, R, G, sq, heads, range, at, why))
                return false;
        }
        return true;
    }
    for (const uint32_t t0 : blocks) {
        const uint32_t R = std::min<uint32_t>(kMgMaxRows, T - t0);
        if (!ok_or(mg_full_attn_exact(st(), q.d<const uint16_t>() + t0 * sq, kv, o_ref.d<uint16_t>() + t0 * sq,
                                      nullptr, 0, R, qh, kh, kMgHeadDim, nullptr, int32_t(pos0 + t0)),
                   why))
            return false;
    }
    if (!sync(why)) return false;
    for (const uint32_t t0 : blocks) {
        if (!compare(o_gqa, o_gqa2, o_leg, &o_ref, t0, std::min<uint32_t>(kMgMaxRows, T - t0), sq, why)) return false;
    }
    return true;
}

uint32_t gen_T(prop::Rng& r) {
    static const uint32_t kT[] = {1u, 16u, 64u, 127u, 128u, 129u, 512u};
    switch (r.below(4)) {
        case 0: return uint32_t(r.range(1, 17));
        case 1: return uint32_t(r.range(60, 140));
        case 2: return uint32_t(r.range(1, 700));
        default: return pick(r, kT);
    }
}
uint32_t gen_G(prop::Rng& r) {
    static const uint32_t kG[] = {1u, 2u, 3u, 4u, 5u, 8u, 16u, 16u, 32u};
    return pick(r, kG);
}

bool compare_mma(const HBuf& mma, const HBuf& ref, const char* label, std::string* why) {
    const uint16_t* a = mma.h<uint16_t>();
    const uint16_t* b = ref.h<uint16_t>();
    for (uint64_t i = 0; i < mma.bytes / 2u; ++i) {
        const float fa = bf2f(a[i]), fb = bf2f(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb))
            return *why = std::string(label) + ": non-finite elem " + std::to_string(i), false;
        const double diff = std::fabs(double(fa) - double(fb));
        if (!(diff <= 1e-2 + 2e-2 * std::fabs(double(fb))))
            return *why = std::string(label) + ": elem " + std::to_string(i) + " mma " + std::to_string(fa) +
                          " ref " + std::to_string(fb) + " diff " + std::to_string(diff),
                   false;
    }
    return true;
}

bool g_swa_mma(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.kh, G = in.G, qh = kh * G, T = in.T, hist = in.hist, window = in.window, cap = in.cap;
    const uint32_t width = kh * kMgHeadDim;
    const uint64_t sq = uint64_t(qh) * kMgHeadDim, nq = uint64_t(T) * sq, nring = uint64_t(cap) * width;
    const uint64_t P  = uint64_t(hist) + T;
    HBuf           khs, vhs, q, g, kr, vr, o_ref, o_ref_g, o_mma, o_mma_g;
    if (!alloc(P * width * 2u, &khs) || !alloc(P * width * 2u, &vhs) || !alloc(nq * 2u, &q) ||
        !alloc(nq * 2u, &g) || !alloc(nring * 2u, &kr) || !alloc(nring * 2u, &vr) ||
        !alloc(nq * 2u, &o_ref) || !alloc(nq * 2u, &o_ref_g) || !alloc(nq * 2u, &o_mma) || !alloc(nq * 2u, &o_mma_g))
        return *why = "alloc", false;
    const uint64_t p_lo = hist > cap ? uint64_t(hist) - cap : 0u;
    fill_bf16(khs.h<uint16_t>() + p_lo * width, (P - p_lo) * width, r, 1.0f);
    fill_bf16(vhs.h<uint16_t>() + p_lo * width, (P - p_lo) * width, r, 1.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    fill_bf16(g.h<uint16_t>(), nq, r, 1.5f);
    std::vector<uint16_t> ek(nring), ev(nring);
    for (uint64_t i = 0; i < nring; ++i) {
        ek[i] = f2bf(unit(r) * 50.0f);
        ev[i] = f2bf(unit(r) * 1000.0f);
    }
    for (uint64_t p = p_lo; p < hist; ++p) {
        std::memcpy(ek.data() + (p % cap) * width, khs.h<uint16_t>() + p * width, size_t(width) * 2u);
        std::memcpy(ev.data() + (p % cap) * width, vhs.h<uint16_t>() + p * width, size_t(width) * 2u);
    }
    std::memcpy(kr.h<uint8_t>(), ek.data(), size_t(nring * 2u));
    std::memcpy(vr.h<uint8_t>(), ev.data(), size_t(nring * 2u));
    const uint16_t* kc = khs.d<const uint16_t>() + uint64_t(hist) * width;
    const uint16_t* vc = vhs.d<const uint16_t>() + uint64_t(hist) * width;
    if (!ok_or(mg_prefill_swa_attn_gqa(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(),
                                       vr.d<const uint16_t>(), o_ref.d<uint16_t>(), T, int32_t(hist), qh, kh,
                                       kMgHeadDim, cap, window),
               why) ||
        !ok_or(mg_attn_gate_exact(st(), o_ref.d<const uint16_t>(), g.d<const uint16_t>(), o_ref_g.d<uint16_t>(), T,
                                  qh * kMgHeadDim),
               why) ||
        !ok_or(mg_prefill_swa_attn_gqa_mma(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(),
                                           vr.d<const uint16_t>(), o_mma.d<uint16_t>(), T, int32_t(hist), qh, kh,
                                           kMgHeadDim, cap, window, kMgSoftmaxScale, nullptr),
               why) ||
        !ok_or(mg_prefill_swa_attn_gqa_mma(st(), q.d<const uint16_t>(), kc, vc, kr.d<const uint16_t>(),
                                           vr.d<const uint16_t>(), o_mma_g.d<uint16_t>(), T, int32_t(hist), qh, kh,
                                           kMgHeadDim, cap, window, kMgSoftmaxScale, g.d<const uint16_t>()),
               why) ||
        !sync(why))
        return false;
    return compare_mma(o_mma, o_ref, "swa_mma ungated", why) &&
           compare_mma(o_mma_g, o_ref_g, "swa_mma gated", why);
}

bool g_full_mma(const GIn& in, std::string* why) {
    prop::Rng      r(in.seed);
    const uint32_t kh = in.kh, G = in.G, qh = kh * G, T = in.T, pos0 = in.hist, pt = in.pt;
    const uint32_t width = kh * kMgHeadDim, L = pos0 + T;
    const uint64_t sq = uint64_t(qh) * kMgHeadDim, nq = uint64_t(T) * sq;
    const uint32_t nblk  = (L + pt - 1u) / pt;
    const uint32_t trunc = (in.flags & 2u) != 0u ? std::min<uint32_t>(nblk - 1u, 1u + uint32_t(r.below(2))) : 0u;
    const uint32_t max_blocks = nblk - trunc, pages = nblk + uint32_t(r.below(4));
    const uint64_t npool      = uint64_t(pages) * pt * width;
    HBuf           kh_, vh_, kp, vp, table, q, g, o_ref, o_ref_g, o_mma, o_mma_g;
    if (!alloc(uint64_t(L) * width * 2u, &kh_) || !alloc(uint64_t(L) * width * 2u, &vh_) || !alloc(npool * 2u, &kp) ||
        !alloc(npool * 2u, &vp) || !alloc(uint64_t(max_blocks) * 4u, &table) || !alloc(nq * 2u, &q) ||
        !alloc(nq * 2u, &g) || !alloc(nq * 2u, &o_ref) || !alloc(nq * 2u, &o_ref_g) || !alloc(nq * 2u, &o_mma) ||
        !alloc(nq * 2u, &o_mma_g))
        return *why = "alloc", false;
    fill_bf16(kh_.h<uint16_t>(), uint64_t(L) * width, r, 1.0f);
    fill_bf16(vh_.h<uint16_t>(), uint64_t(L) * width, r, 1.0f);
    fill_bf16(kp.h<uint16_t>(), npool, r, 50.0f);
    fill_bf16(vp.h<uint16_t>(), npool, r, 1000.0f);
    fill_bf16(q.h<uint16_t>(), nq, r, 2.0f);
    fill_bf16(g.h<uint16_t>(), nq, r, 1.5f);
    std::vector<int32_t> perm(pages);
    for (uint32_t i = 0; i < pages; ++i) perm[i] = int32_t(i);
    for (uint32_t i = pages; i > 1u; --i) std::swap(perm[i - 1u], perm[r.below(i)]);
    int32_t* tb = table.h<int32_t>();
    for (uint32_t b = 0; b < max_blocks; ++b) {
        tb[b] = perm[b];
        if ((in.flags & 1u) != 0u && b > 0u && r.chance(1, 5))
            tb[b] = r.chance(1, 2) ? -1 : int32_t(pages + uint32_t(r.below(3)));
    }
    for (uint32_t p = 0; p < L; ++p) {
        const uint32_t b = p / pt;
        if (b >= max_blocks || tb[b] < 0 || uint32_t(tb[b]) >= pages) continue;
        const uint64_t off = (uint64_t(tb[b]) * pt + p % pt) * width;
        std::memcpy(kp.h<uint16_t>() + off, kh_.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
        std::memcpy(vp.h<uint16_t>() + off, vh_.h<uint16_t>() + uint64_t(p) * width, size_t(width) * 2u);
    }
    MgPagedKv kv{};
    kv.k_pool      = kp.d<void>();
    kv.v_pool      = vp.d<void>();
    kv.block_table = table.d<const int32_t>();
    kv.page_tokens = pt;
    kv.num_pages   = pages;
    kv.max_blocks  = max_blocks;
    kv.kv_dtype    = KVDtype::BF16;
    if (!ok_or(mg_prefill_full_attn_gqa(st(), q.d<const uint16_t>(), kv, o_ref.d<uint16_t>(), T, int32_t(pos0), qh, kh,
                                        kMgHeadDim),
               why) ||
        !ok_or(mg_attn_gate_exact(st(), o_ref.d<const uint16_t>(), g.d<const uint16_t>(), o_ref_g.d<uint16_t>(), T,
                                  qh * kMgHeadDim),
               why) ||
        !ok_or(mg_prefill_full_attn_gqa_mma(st(), q.d<const uint16_t>(), kv, o_mma.d<uint16_t>(), T, int32_t(pos0), qh,
                                            kh, kMgHeadDim, kMgSoftmaxScale, nullptr),
               why) ||
        !ok_or(mg_prefill_full_attn_gqa_mma(st(), q.d<const uint16_t>(), kv, o_mma_g.d<uint16_t>(), T, int32_t(pos0), qh,
                                            kh, kMgHeadDim, kMgSoftmaxScale, g.d<const uint16_t>()),
               why) ||
        !sync(why))
        return false;
    return compare_mma(o_mma, o_ref, "full_mma ungated", why) &&
           compare_mma(o_mma_g, o_ref_g, "full_mma gated", why);
}

bool gpu_props(const prop::Config& base) {
    prop::Config cfg = base;
    cfg.trials       = std::min<uint32_t>(cfg.trials, 16u);
    bool all         = true;
    {
        uint32_t     lb = 0u, regs = 0u, nk = 0u;
        const Status st_a = mg_prefill_attn_gqa_mma_kernel_attrs_for_test(&lb, &regs, &nk);
        const bool   ok_a = st_a.ok() && lb == 0u && nk == 8u && regs <= 255u;
        if (!ok_a)
            std::fprintf(stderr, "FAIL G0 attrs: ok=%d lb=%u nk=%u regs=%u %s\n", ok_a, lb, nk, regs,
                         st_a.message.c_str());
        else
            std::printf("PASS G0 mg_prefill_attn_gqa_mma_kernel_attrs (nk=8, localSizeBytes=0, maxRegs=%u)\n", regs);
        all = ok_a && all;
    }
    all = prop::check<GIn>(
              "G1 prefill_swa_attn_gqa vs mg_swa_attn_exact (ring wrap) + legacy", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed = r.next_u64();
                  in.kh   = uint32_t(r.range(1, 2));
                  in.G    = gen_G(r);
                  in.T    = gen_T(r);
                  if (r.chance(6, 10)) {
                      in.window = kMgSlidingWindow;
                      in.cap    = kMgSwaRingCap;
                  } else {
                      in.window = uint32_t(r.range(1, 300));
                      in.cap    = in.window + uint32_t(r.below(40));
                  }
                  switch (r.below(4)) {
                      case 0: in.hist = uint32_t(r.below(40)); break;
                      case 1: in.hist = uint32_t(r.range(in.cap > 60u ? in.cap - 60u : 0u, in.cap + 60u)); break;
                      case 2:  // several wraps
                          in.hist = uint32_t(r.range(2u * in.cap > 30u ? 2u * in.cap - 30u : 0u, 3u * in.cap + 30u));
                          break;
                      default: in.hist = uint32_t(r.below(9000)); break;
                  }
                  return in;
              },
              g_swa, show_g) &&
          all;

    all = prop::check<GIn>(
              "G2 prefill_full_attn_gqa vs mg_full_attn_exact (paged, masked / truncated tables) + legacy", cfg,
              [](prop::Rng& r) {
                  static const uint32_t kPt[] = {1u, 3u, 16u, 64u, 256u};
                  GIn                   in;
                  in.seed  = r.next_u64();
                  in.kh    = uint32_t(r.range(1, 2));
                  in.G     = gen_G(r);
                  in.T     = gen_T(r);
                  in.pt    = pick(r, kPt);
                  in.hist  = r.chance(1, 3) ? uint32_t(r.below(50)) : uint32_t(r.range(200, 5000));
                  in.flags = uint32_t(r.below(4));
                  return in;
              },
              g_full, show_g) &&
          all;

    all = prop::check<GIn>(
              "G3 prefill_swa_attn_gqa_mma (ungated + fused gate) vs IEEE-strict gqa (+ mg_attn_gate_exact)", cfg,
              [](prop::Rng& r) {
                  GIn in;
                  in.seed   = r.next_u64();
                  in.kh     = uint32_t(r.range(1, 2));
                  in.G      = 16u;
                  in.T      = gen_T(r);
                  in.window = r.chance(5, 10) ? kMgSlidingWindow : uint32_t(r.range(16, 300));
                  in.cap    = in.window + uint32_t(r.below(32));
                  in.hist   = r.chance(1, 3) ? uint32_t(r.below(40)) : uint32_t(r.range(in.cap, 3u * in.cap + 64u));
                  return in;
              },
              g_swa_mma, show_g) &&
          all;

    all = prop::check<GIn>(
              "G4 prefill_full_attn_gqa_mma (ungated + fused gate, paged) vs IEEE-strict gqa (+ mg_attn_gate_exact)",
              cfg,
              [](prop::Rng& r) {
                  static const uint32_t kPt[] = {16u, 64u, 256u};
                  GIn                   in;
                  in.seed  = r.next_u64();
                  in.kh    = uint32_t(r.range(1, 2));
                  in.G     = 16u;
                  in.T     = gen_T(r);
                  in.pt    = pick(r, kPt);
                  in.hist  = r.chance(1, 3) ? uint32_t(r.below(50)) : uint32_t(r.range(200, 4000));
                  in.flags = uint32_t(r.below(4));
                  return in;
              },
              g_full_mma, show_g) &&
          all;
    return all;
}

} // namespace

int main(int argc, char** argv) {
    const prop::Config cfg = prop::config_from_args(argc, argv, 200);
    prop::print_banner("prop_mg_prefill_attn", cfg);

    tally(cpu_props(cfg));

    Ctx    ctx;
    Status s = CudaDevice::create(&ctx.dev, 0);
    if (!s.ok() || ctx.dev == nullptr || ctx.dev->caps().sm_major < 8) {
        std::printf("SKIP: no usable CUDA device (%s) -- GPU properties not run\n", s.ok() ? "sm < 8.0" : s.message.c_str());
        std::printf("%s\n", g_failures == 0 ? "CPU PROPERTIES PASS" : "FAILED");
        return g_failures != 0 ? 1 : 77;
    }
    s = CudaStream::create(*ctx.dev, &ctx.s);
    if (!s.ok()) {
        std::fprintf(stderr, "CudaStream::create failed: %s\n", s.message.c_str());
        return 1;
    }
    std::printf("Device: %s (sm_%d%d)\n", ctx.dev->caps().name.c_str(), ctx.dev->caps().sm_major, ctx.dev->caps().sm_minor);
    g_ctx = &ctx;
    tally(gpu_props(cfg));
    g_ctx = nullptr;
    ctx.s.reset();
    ctx.dev.reset();

    if (g_failures == 0) {
        std::printf("=== ALL MUSE-GLIMMER GQA PREFILL ATTENTION PROPERTIES PASSED ===\n");
        return 0;
    }
    std::fprintf(stderr, "=== %d PROPERTY GROUP FAILURE(S) ===\n", g_failures);
    return 1;
}
