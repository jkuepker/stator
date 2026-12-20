// tests/muse_glimmer/test_mg_dflash_tree.cu — Muse-Glimmer-1.5 DFlash-2 chain-preserving best-first tree selector (Wave
// D2 / E-A, kernels/mg_dflash_tree_exact.{hpp,cu}) against a CPU reference, plus end-to-end validity through
// mg_tree_build_general.
//
// CPU section (always runs): MgDfTreePackDev layout, mg_df_tree_better strict order.
// GPU section:
//   * 0-bit-diff sweep: k_draft {1, 4, 8, 15} x max_nodes {1, 2, 16, 24, 32} x sel_rank {16, 64, 256} x
//     min_branch_prob {0, 0.05} x 2 seeds (random hp / codebooks / candidate rows incl. absent / out-of-vocab /
//     duplicate ids, NaN / inf values, softcap on / off, d_params on / off): GPU pack == CPU reference pack (memcmp).
//     The CPU reference is the same TWO-PHASE algorithm (Phase 1 greedy main chain, Phase 2 best-first off-chain
//     branches) with an UNBOUNDED frontier (independently checks the device frontier trimming), replicating every
//     rounding with single-rounded host ops (std::fma, volatile mul / add / sub / div) and the 32-lane fma +
//     xor-butterfly order; its transcendentals (softcap tanhf, expf) come from tiny device oracle kernels compiled with
//     the same strict flags (host libm is not bitwise libdevice).
//   * every pack passes mg_tree_build_general (topological, unique siblings, depth <= k_draft, n <= max_nodes), its
//     max_depth matches, probabilities never increase along a path, nor in node order within Phase 2
//   * Phase 1 main chain == mg_df_candidate_selector_exact (k_draft = K) BITWISE: chain length == min(nk, max_nodes - 1),
//     ids[s + 1] == selector id s, parents[s + 1] == s, probs[s + 1] == probs[s] * selector prob s (__fmul_rn)
//   * shapes: peaked drafter => full 15-deep chain (+ improbable branches, or chain only with min_branch_prob 0.05);
//     uncertain early depths => the FULL 15-token chain is still kept and the 16 extra slots branch at depths 0..3;
//     node budgets 8 / 16 / 24 => 7-deep chain / pure 15-chain / 15-chain + 8 branches
//   * duplicate candidate ids (one child per id, best occurrence kept), single-node trees (root out of vocab, k_draft 0,
//     max_nodes 1, no valid candidate), d_params root == host root, argument rejection (pack untouched)
//   * resource audit: 1 kernel, localSizeBytes == 0
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (CPU section still runs and can fail with 1).

#include "models/muse_glimmer/kernels/mg_dflash_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_dflash_tree_exact.hpp"
#include "models/muse_glimmer/mg_tree_spec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <vector>

namespace kn = stator::muse_glimmer::kernels;
namespace mg = stator::muse_glimmer;
using kn::MgDfTreePackDev;
using stator::ErrorCode;
using stator::Status;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                                \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_fail;                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);   \
        }                                                                          \
    } while (0)

#define CHECK_OK(expr)                                                                                   \
    do {                                                                                                 \
        ++g_checks;                                                                                      \
        const Status _s = (expr);                                                                        \
        if (!_s.ok()) {                                                                                  \
            ++g_fail;                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
        }                                                                                                \
    } while (0)

// =====================================================================================================================
// Host numerics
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
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t h) {
    const uint32_t u = uint32_t(h) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
// Single-rounding host ops (volatile blocks FMA contraction; == the kernels' __f*_rn).
float fmul(float a, float b) {
    volatile float r = a * b;
    return r;
}
float fadd(float a, float b) {
    volatile float r = a + b;
    return r;
}
float fsub(float a, float b) {
    volatile float r = a - b;
    return r;
}
float fdiv(float a, float b) {
    volatile float r = a / b;
    return r;
}
float ninf() { return -std::numeric_limits<float>::infinity(); }
float sanitize(float v) { return v != v ? ninf() : v; }
bool  cand_better(float va, int32_t ia, float vb, int32_t ib) {
    if (ia < 0) return false;
    if (ib < 0) return true;
    return kn::mg_df_better(va, ia, vb, ib);
}

template <class T>
struct Dev {
    T*     p = nullptr;
    size_t n = 0;
    explicit Dev(size_t count) : n(count) {
        if (cudaMalloc(reinterpret_cast<void**>(&p), std::max<size_t>(count, 1) * sizeof(T)) != cudaSuccess) p = nullptr;
    }
    ~Dev() {
        if (p != nullptr) (void)cudaFree(p);
    }
    Dev(const Dev&)            = delete;
    Dev& operator=(const Dev&) = delete;
    void up(const std::vector<T>& h) {
        if (!h.empty()) (void)cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice);
    }
    std::vector<T> down() const {
        std::vector<T> h(n);
        if (n != 0u) (void)cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

// =====================================================================================================================
// Device math oracle (same strict compile flags as the selector TU: libdevice tanhf / expf, __f*_rn)
// =====================================================================================================================
__device__ __forceinline__ float d_sanitize(float v) { return v != v ? __uint_as_float(0xFF800000u) : v; }
__device__ __forceinline__ float d_sel_softcap(float v, float mult, float cap) {  // == mg_dflash_exact.cu sel_softcap
    const float x = __fmul_rn(v, mult);
    return cap > 0.0f ? __fmul_rn(cap, tanhf(__fdiv_rn(x, cap))) : x;
}
__global__ void mg_test_tree_softcap_kernel(const float* v, uint32_t n, float mult, float cap, float* out) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = d_sel_softcap(d_sanitize(v[i]), mult, cap);
}
__global__ void mg_test_tree_expf_kernel(const float* x, uint32_t n, float* y) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = expf(x[i]);
}

std::vector<float> dev_softcap(const std::vector<float>& v, float mult, float cap) {
    if (v.empty()) return {};
    Dev<float> dv(v.size()), dout(v.size());
    dv.up(v);
    mg_test_tree_softcap_kernel<<<uint32_t((v.size() + 255u) / 256u), 256>>>(dv.p, uint32_t(v.size()), mult, cap,
                                                                              dout.p);
    (void)cudaDeviceSynchronize();
    return dout.down();
}

struct ExpOracle {
    Dev<float> x{kn::kMgDfTopK}, y{kn::kMgDfTopK};
    std::vector<float> run(const std::vector<float>& a) {
        std::vector<float> in(kn::kMgDfTopK, 0.0f);
        std::copy(a.begin(), a.end(), in.begin());
        x.up(in);
        mg_test_tree_expf_kernel<<<1, kn::kMgDfTopK>>>(x.p, uint32_t(a.size()), y.p);
        (void)cudaDeviceSynchronize();
        std::vector<float> out = y.down();
        out.resize(a.size());
        return out;
    }
};

// =====================================================================================================================
// Problem + CPU reference
// =====================================================================================================================
struct Problem {
    uint32_t K = 0, max_nodes = kn::kMgDfTreeMaxNodes, V = 0, rank = 16;
    float    mult = 1.0f, cap = 0.0f, min_p = 0.0f;
    int32_t  anchor = 0;
    std::vector<float>    hp;   // [K, rank]
    std::vector<uint16_t> pcb;  // [V, rank]
    std::vector<uint16_t> scb;  // [V, rank]
    std::vector<int32_t>  cid;  // [K, 16]
    std::vector<float>    cv;   // [K, 16]
};

MgDfTreePackDev empty_pack() {
    MgDfTreePackDev pk{};
    pk.n_nodes   = 0;
    pk.max_depth = 0;
    for (uint32_t i = 0; i < kn::kMgDfTreeMaxNodes; ++i) {
        pk.ids[i]     = -1;
        pk.parents[i] = -1;
        pk.probs[i]   = 0.0f;
    }
    return pk;
}

struct Ent {
    float   p;
    int32_t par, j, id;
};

// Unbounded-frontier two-phase reference (contract: mg_dflash_tree_exact.hpp). *chain_len (optional) = Phase 1 length c.
MgDfTreePackDev cpu_ref(const Problem& P, int32_t root, ExpOracle* ex, uint32_t* chain_len = nullptr) {
    std::vector<int32_t> nid{root}, npar{-1}, ndep{0};
    std::vector<float>   np{1.0f};
    uint32_t             chain = 0;
    const bool grow = root >= 0 && uint32_t(root) < P.V && P.K > 0u && P.max_nodes > 1u;
    if (grow) {
        const std::vector<float> sc = dev_softcap(P.cv, P.mult, P.cap);  // [K, 16]
        std::vector<Ent>         fr;
        // Scores row ndep[e] from node e, pushes the qualifying children (Phase 1: minus the greedy winner's id) and
        // returns the winner id (-1: no valid candidate) with its probability 1 / sum.
        auto expand = [&](uint32_t e, bool phase1, float* win_prob) -> int32_t {
            const int32_t      idu = nid[e];
            const uint32_t     dep = uint32_t(ndep[e]);
            std::vector<float> ph(P.rank);
            for (uint32_t i = 0; i < P.rank; ++i)
                ph[i] = fmul(bf2f(P.pcb[size_t(idu) * P.rank + i]), P.hp[size_t(dep) * P.rank + i]);
            float   lj[16];
            int32_t lid[16];
            for (uint32_t j = 0; j < 16u; ++j) {
                const int32_t id = P.cid[size_t(dep) * 16u + j];
                const bool    ok = id >= 0 && uint32_t(id) < P.V;
                float         l  = ninf();
                if (ok) {
                    float acc[32];
                    for (uint32_t lane = 0; lane < 32u; ++lane) {
                        float d = 0.0f;
                        for (uint32_t i = lane; i < P.rank; i += 32u)
                            d = std::fma(bf2f(P.scb[size_t(id) * P.rank + i]), ph[i], d);
                        acc[lane] = d;
                    }
                    for (uint32_t off = 16u; off > 0u; off >>= 1) {
                        float nx[32];
                        for (uint32_t lane = 0; lane < 32u; ++lane) nx[lane] = fadd(acc[lane], acc[lane ^ off]);
                        std::memcpy(acc, nx, sizeof(acc));
                    }
                    l = fadd(sc[size_t(dep) * 16u + j], acc[0]);
                }
                lj[j]  = sanitize(l);
                lid[j] = ok ? id : -1;
            }
            float   bv = ninf();
            int32_t bi = -1;
            for (uint32_t j = 0; j < 16u; ++j) {
                if (cand_better(lj[j], lid[j], bv, bi)) {
                    bv = lj[j];
                    bi = lid[j];
                }
            }
            float                 le[16] = {};
            std::vector<float>    args;
            std::vector<uint32_t> which;
            for (uint32_t j = 0; j < 16u; ++j) {
                if (lid[j] < 0) le[j] = 0.0f;
                else if (lj[j] == bv) le[j] = 1.0f;
                else {
                    args.push_back(fsub(lj[j], bv));
                    which.push_back(j);
                }
            }
            if (!args.empty()) {
                const std::vector<float> y = ex->run(args);
                for (size_t k = 0; k < which.size(); ++k) le[which[k]] = y[k];
            }
            float sum = 0.0f;
            for (uint32_t j = 0; j < 16u; ++j)
                if (lid[j] >= 0) sum = fadd(sum, le[j]);
            for (uint32_t j = 0; j < 16u; ++j) {
                if (lid[j] < 0) continue;
                if (phase1 && lid[j] == bi) continue;  // the winner becomes the next main-chain node
                const float p = fmul(np[e], fdiv(le[j], sum));
                if (!(p > 0.0f)) continue;
                bool dup = false;
                for (uint32_t k2 = 0; k2 < 16u; ++k2) {
                    if (k2 == j || lid[k2] != lid[j]) continue;
                    if (lj[k2] > lj[j] || (lj[k2] == lj[j] && k2 < j)) dup = true;
                }
                if (!dup) fr.push_back(Ent{p, int32_t(e), int32_t(j), lid[j]});
            }
            *win_prob = bi >= 0 ? fdiv(1.0f, sum) : 0.0f;
            return bi;
        };
        // Phase 1: the greedy main chain (node s has depth s; its row-s winner becomes node s + 1).
        for (uint32_t s = 0;; ++s) {
            float         pr = 0.0f;
            const int32_t bi = expand(s, true, &pr);
            if (bi < 0) break;
            nid.push_back(bi);
            npar.push_back(int32_t(s));
            ndep.push_back(int32_t(s + 1u));
            np.push_back(fmul(np[s], pr));
            ++chain;
            if (!(s + 1u < P.K && nid.size() < P.max_nodes)) break;
        }
        // Phase 2: best-first off-chain branches with the remaining budget.
        while (nid.size() < P.max_nodes && !fr.empty()) {
            size_t b = 0;
            for (size_t k = 1; k < fr.size(); ++k)
                if (kn::mg_df_tree_better(fr[k].p, fr[k].par, fr[k].j, fr[b].p, fr[b].par, fr[b].j)) b = k;
            const Ent best = fr[b];
            if (best.p < P.min_p) break;
            fr.erase(fr.begin() + std::ptrdiff_t(b));
            bool dup = false;
            for (size_t i = 1; i < nid.size(); ++i) dup = dup || (npar[i] == best.par && nid[i] == best.id);
            if (dup) continue;
            nid.push_back(best.id);
            npar.push_back(best.par);
            ndep.push_back(ndep[size_t(best.par)] + 1);
            np.push_back(best.p);
            const uint32_t nn = uint32_t(nid.size()) - 1u;
            float          unused = 0.0f;
            if (uint32_t(ndep[nn]) < P.K && nid.size() < P.max_nodes) (void)expand(nn, false, &unused);
        }
    }
    if (chain_len != nullptr) *chain_len = chain;
    MgDfTreePackDev pk = empty_pack();
    pk.n_nodes         = int32_t(nid.size());
    for (size_t i = 0; i < nid.size(); ++i) {
        pk.ids[i]     = nid[i];
        pk.parents[i] = npar[i];
        pk.probs[i]   = np[i];
        pk.max_depth  = std::max(pk.max_depth, ndep[i]);
    }
    return pk;
}

// =====================================================================================================================
// GPU runner
// =====================================================================================================================
struct DevProblem {
    Dev<float>    hp, cv;
    Dev<uint16_t> pcb, scb;
    Dev<int32_t>  cid;
    explicit DevProblem(const Problem& P)
        : hp(P.hp.size()), cv(P.cv.size()), pcb(P.pcb.size()), scb(P.scb.size()), cid(P.cid.size()) {
        hp.up(P.hp);
        cv.up(P.cv);
        pcb.up(P.pcb);
        scb.up(P.scb);
        cid.up(P.cid);
    }
};

Status run_gpu(const Problem& P, const DevProblem& D, bool use_dp, MgDfTreePackDev* out) {
    Dev<MgDfTreePackDev>       dpk(1);
    Dev<kn::MgDfStepParamsDev> dsp(1);
    (void)cudaMemset(dpk.p, 0xA5, sizeof(MgDfTreePackDev));  // every field must be overwritten
    int32_t anchor = P.anchor;
    if (use_dp) {
        kn::MgDfStepParamsDev sp{};
        sp.ids[0] = P.anchor;
        (void)cudaMemcpy(dsp.p, &sp, sizeof(sp), cudaMemcpyHostToDevice);
        anchor = -12345;  // ignored when d_params is given
    }
    const Status s = kn::mg_df_tree_selector_exact(nullptr, D.hp.p, D.pcb.p, D.scb.p, D.cid.p, D.cv.p, anchor, P.K,
                                                   P.max_nodes, P.V, P.rank, P.mult, P.cap, P.min_p, dpk.p,
                                                   use_dp ? dsp.p : nullptr);
    if (!s.ok()) return s;
    const cudaError_t e = cudaDeviceSynchronize();
    if (e != cudaSuccess) return Status::Err(ErrorCode::BackendError, cudaGetErrorString(e));
    *out = dpk.down()[0];
    return Status::Ok();
}

// Length of the maximal prefix 1 .. c with parents[i] == i - 1 (the Phase 1 main chain).
uint32_t chain_prefix(const MgDfTreePackDev& pk) {
    uint32_t c = 0;
    while (int32_t(c + 1u) < pk.n_nodes && pk.parents[c + 1u] == int32_t(c)) ++c;
    return c;
}

// Structural validity (independent of the reference): mg_tree_build_general accepts it, depth / size / prob monotonicity.
bool pack_valid(const Problem& P, const MgDfTreePackDev& pk, std::string* why) {
    const uint32_t n = uint32_t(pk.n_nodes);
    if (pk.n_nodes < 1 || n > P.max_nodes) return *why = "n_nodes outside [1, max_nodes]", false;
    if (pk.parents[0] != -1 || pk.probs[0] != 1.0f) return *why = "root", false;
    for (uint32_t i = n; i < kn::kMgDfTreeMaxNodes; ++i)
        if (pk.ids[i] != -1 || pk.parents[i] != -1 || fbits(pk.probs[i]) != 0u) return *why = "unused slot", false;
    if (pk.ids[0] < 0 || uint32_t(pk.ids[0]) >= P.V) {
        if (n != 1u || pk.max_depth != 0) return *why = "invalid root must give a single node", false;
        return true;
    }
    mg::MgTreeBuildOptions opt;
    opt.vocab     = P.V;
    opt.max_nodes = P.max_nodes;
    mg::MgSpecTree t{};
    const Status   s = mg::mg_tree_build_general(pk.ids[0], n, pk.ids, pk.parents, 0, &t, opt);
    if (!s.ok()) return *why = "mg_tree_build_general rejects the pack: " + s.message, false;
    if (t.max_depth != uint32_t(pk.max_depth) || t.max_depth > P.K) return *why = "max_depth", false;
    // Phase 1 main chain = the maximal prefix with parents[i] == i - 1 (Phase 1 ends with no child of its last node:
    // no valid candidate, depth k_draft, or a full budget => node c + 1 is never a child of node c).
    const uint32_t c = chain_prefix(pk);
    for (uint32_t i = 1; i < n; ++i) {
        if (!(pk.probs[i] > 0.0f) || pk.probs[i] > pk.probs[pk.parents[i]]) return *why = "child prob > parent", false;
        if (i >= c + 2u && pk.probs[i] > pk.probs[i - 1u]) return *why = "Phase 2 pop order not best-first", false;
        if (i > c && pk.probs[i] < P.min_p) return *why = "branch below min_branch_prob", false;
    }
    return true;
}

Problem make_problem(Rng& r, uint32_t K, uint32_t max_nodes, uint32_t rank, float min_p) {
    Problem P;
    P.K         = K;
    P.max_nodes = max_nodes;
    P.rank      = rank;
    P.min_p     = min_p;
    P.V         = 257u;
    P.mult      = r.below(2) != 0u ? 0.19611613513818404f : 1.0f;
    P.cap       = r.below(2) != 0u ? 20.0f : 0.0f;
    P.anchor    = int32_t(r.below(P.V));
    P.hp.resize(size_t(K) * rank);
    for (auto& v : P.hp) v = r.gauss();
    P.pcb.resize(size_t(P.V) * rank);
    P.scb.resize(size_t(P.V) * rank);
    for (auto& v : P.pcb) v = f2bf(r.gauss() * 0.5f);
    for (auto& v : P.scb) v = f2bf(r.gauss() * 0.5f);
    P.cid.resize(size_t(K) * 16u);
    P.cv.resize(size_t(K) * 16u);
    for (uint32_t s = 0; s < K; ++s) {
        for (uint32_t j = 0; j < 16u; ++j) {
            int32_t& id = P.cid[size_t(s) * 16u + j];
            switch (r.below(24)) {
                case 0: id = -1; break;
                case 1: id = int32_t(P.V + r.below(3)); break;  // out of vocab => absent
                case 2:
                case 3: id = j > 0u ? P.cid[size_t(s) * 16u + r.below(j)] : int32_t(r.below(P.V)); break;  // duplicate
                default: id = int32_t(r.below(P.V)); break;
            }
            float& v = P.cv[size_t(s) * 16u + j];
            switch (r.below(80)) {
                case 0: v = std::numeric_limits<float>::quiet_NaN(); break;
                case 1: v = std::numeric_limits<float>::infinity(); break;
                case 2: v = -std::numeric_limits<float>::infinity(); break;
                default: v = r.gauss() * 3.0f; break;
            }
        }
    }
    return P;
}

std::string pack_str(const MgDfTreePackDev& pk) {
    std::string s = "n=" + std::to_string(pk.n_nodes) + " md=" + std::to_string(pk.max_depth) + " [";
    for (int32_t i = 0; i < pk.n_nodes && i < 32; ++i)
        s += std::to_string(pk.ids[i]) + "<" + std::to_string(pk.parents[i]) + " ";
    return s + "]";
}

// =====================================================================================================================
// Tests
// =====================================================================================================================
void test_cpu() {
    CHECK(sizeof(MgDfTreePackDev) == 392u);
    CHECK((std::is_trivially_copyable_v<MgDfTreePackDev> && std::is_standard_layout_v<MgDfTreePackDev>));
    CHECK(offsetof(MgDfTreePackDev, probs) == 264u);
    // Strict order: probability, then parent, then slot.
    CHECK(kn::mg_df_tree_better(0.5f, 9, 9, 0.25f, 0, 0));
    CHECK(!kn::mg_df_tree_better(0.25f, 0, 0, 0.5f, 9, 9));
    CHECK(kn::mg_df_tree_better(0.5f, 1, 9, 0.5f, 2, 0));
    CHECK(kn::mg_df_tree_better(0.5f, 2, 3, 0.5f, 2, 4));
    CHECK(!kn::mg_df_tree_better(0.5f, 2, 3, 0.5f, 2, 3));  // irreflexive
}

void test_sweep() {
    static const uint32_t kK[]     = {1, 4, 8, 15};
    static const uint32_t kNodes[] = {1, 2, 16, 24, 32};
    static const uint32_t kRank[]  = {16, 64, 256};
    static const float    kMinP[]  = {0.0f, 0.05f};
    ExpOracle             ex;
    uint32_t              cases = 0, bad_ref = 0, bad_valid = 0, bad_sel = 0, full_chain = 0, branched = 0;
    uint32_t              total_nodes = 0;
    uint64_t              seed  = 1000;
    for (uint32_t K : kK) {
        for (uint32_t mn : kNodes) {
            for (uint32_t rank : kRank) {
                for (float mp : kMinP) {
                    for (uint32_t rep = 0; rep < 2u; ++rep) {
                        Rng              r(++seed);
                        const Problem    P = make_problem(r, K, mn, rank, mp);
                        const DevProblem D(P);
                        const bool       use_dp = (seed & 1u) != 0u;
                        MgDfTreePackDev  g{};
                        const Status     s = run_gpu(P, D, use_dp, &g);
                        ++cases;
                        if (!s.ok()) {
                            ++bad_ref;
                            std::fprintf(stderr, "  launch failed: %s\n", s.message.c_str());
                            continue;
                        }
                        uint32_t              ref_chain = 0;
                        const MgDfTreePackDev ref       = cpu_ref(P, P.anchor, &ex, &ref_chain);
                        if (std::memcmp(&g, &ref, sizeof(g)) != 0) {
                            ++bad_ref;
                            if (bad_ref <= 3u)
                                std::fprintf(stderr, "  K %u max_nodes %u rank %u min_p %g: GPU %s != CPU %s\n", K, mn,
                                             rank, double(mp), pack_str(g).c_str(), pack_str(ref).c_str());
                        }
                        std::string why;
                        if (!pack_valid(P, g, &why)) {
                            ++bad_valid;
                            if (bad_valid <= 3u) std::fprintf(stderr, "  invalid pack: %s (%s)\n", why.c_str(),
                                                              pack_str(g).c_str());
                        }
                        total_nodes += uint32_t(g.n_nodes);
                        uint32_t root_children = 0;
                        for (int32_t i = 1; i < g.n_nodes; ++i) root_children += g.parents[i] == 0 ? 1u : 0u;
                        if (root_children >= 2u) ++branched;
                        // Phase 1 main chain == mg_df_candidate_selector_exact (k_draft = K) BITWISE: chain length
                        // min(nk, max_nodes - 1) (the anchor is always in vocab here), ids, parents, and cumulative
                        // probabilities probs[s + 1] == probs[s] * prob_s (__fmul_rn). Both pick the winner by
                        // (value, lower id), so no tie exemption is needed.
                        {
                            Dev<int32_t> dout(kn::kMgDfPackInts);
                            const Status s2 = kn::mg_df_candidate_selector_exact(
                                nullptr, D.hp.p, D.pcb.p, D.scb.p, D.cid.p, D.cv.p, P.anchor, P.K, P.V, P.rank, P.mult,
                                P.cap, dout.p);
                            (void)cudaDeviceSynchronize();
                            const std::vector<int32_t> o  = dout.down();
                            const uint32_t             nk = s2.ok() && o[0] >= 0 ? uint32_t(o[0]) : 0u;
                            const uint32_t want_c = std::min(nk, P.max_nodes - 1u);
                            const uint32_t c      = chain_prefix(g);
                            bool           chain_ok = s2.ok() && c == want_c && ref_chain == want_c;
                            for (uint32_t st = 0; chain_ok && st < c; ++st) {
                                float prob = 0.0f;
                                std::memcpy(&prob, &o[1u + kn::kMgDfTopK + st], 4);
                                chain_ok = g.ids[st + 1u] == o[1u + st] && g.parents[st + 1u] == int32_t(st) &&
                                           fbits(g.probs[st + 1u]) == fbits(fmul(g.probs[st], prob));
                            }
                            if (!chain_ok) {
                                ++bad_sel;
                                if (bad_sel <= 3u)
                                    std::fprintf(stderr, "  chain != selector: K %u max_nodes %u nk %u c %u: %s\n", K,
                                                 mn, nk, c, pack_str(g).c_str());
                            }
                            if (c == P.K) ++full_chain;
                        }
                    }
                }
            }
        }
    }
    CHECK(bad_ref == 0u);
    CHECK(bad_valid == 0u);
    CHECK(bad_sel == 0u);
    CHECK(branched > 0u);
    CHECK(full_chain > 0u);
    std::printf("[mg_dflash_tree] sweep: %u cases, %u GPU != CPU, %u invalid, %u chain != selector, %u full k_draft "
                "chains, %u branched at root, avg %.1f nodes\n",
                cases, bad_ref, bad_valid, bad_sel, full_chain, branched, double(total_nodes) / double(cases));
}

// Zero codebooks => pair scores exactly 0, logits == softcap(values) (cap 0, mult 1 => the values themselves).
Problem shaped_problem(uint32_t K, uint32_t uncertain_rows, float min_p) {
    Problem P;
    P.K         = K;
    P.max_nodes = 32;
    P.rank      = 16;
    P.V         = 64;
    P.min_p     = min_p;
    P.anchor    = 3;
    P.hp.assign(size_t(K) * P.rank, 1.0f);
    P.pcb.assign(size_t(P.V) * P.rank, 0);
    P.scb.assign(size_t(P.V) * P.rank, 0);
    P.cid.resize(size_t(K) * 16u);
    P.cv.resize(size_t(K) * 16u);
    for (uint32_t s = 0; s < K; ++s) {
        for (uint32_t j = 0; j < 16u; ++j) {
            P.cid[size_t(s) * 16u + j] = int32_t((s * 16u + j + 1u) % P.V);
            if (s < uncertain_rows) P.cv[size_t(s) * 16u + j] = j < 4u ? 0.0f : -10.0f;  // 4 equally likely tokens
            else P.cv[size_t(s) * 16u + j] = j == 0u ? 10.0f : -10.0f;                    // one dominant token
        }
    }
    return P;
}

void test_shapes() {
    ExpOracle ex;
    // Peaked: a 15-deep chain first, the leftover rows on improbable side branches (or nothing with min_p 0.05).
    for (float mp : {0.0f, 0.05f}) {
        const Problem    P = shaped_problem(15, 0, mp);
        const DevProblem D(P);
        MgDfTreePackDev  g{};
        CHECK_OK(run_gpu(P, D, false, &g));
        const MgDfTreePackDev ref = cpu_ref(P, P.anchor, &ex);
        CHECK(std::memcmp(&g, &ref, sizeof(g)) == 0);
        CHECK(g.max_depth == 15);
        bool chain = true;
        for (int32_t i = 1; i <= 15 && i < g.n_nodes; ++i)
            chain = chain && g.parents[i] == i - 1 && g.ids[i] == P.cid[size_t(i - 1) * 16u];
        CHECK(chain);
        CHECK(g.n_nodes == (mp > 0.0f ? 16 : 32));
        std::printf("[mg_dflash_tree] peaked (min_p %.2f): %s\n", double(mp), pack_str(g).c_str());
    }
    // Uncertain early depths 0..3 (4 equally likely tokens per row): the FULL 15-token greedy chain is still kept
    // (chain-preserving, Wave E-A) and the 16 extra slots branch at shallow depths 0..3.
    {
        const Problem    P = shaped_problem(15, 4, 0.0f);
        const DevProblem D(P);
        MgDfTreePackDev  g{};
        CHECK_OK(run_gpu(P, D, false, &g));
        const MgDfTreePackDev ref = cpu_ref(P, P.anchor, &ex);
        CHECK(std::memcmp(&g, &ref, sizeof(g)) == 0);
        uint32_t root_children = 0, shallow_branch = 0, off_chain = 0;
        int32_t  depth[32]     = {};
        uint32_t kids[32]      = {};
        for (int32_t i = 1; i < g.n_nodes; ++i) {
            depth[i] = depth[g.parents[i]] + 1;
            ++kids[g.parents[i]];
            root_children += g.parents[i] == 0 ? 1u : 0u;
        }
        bool chain = true, shallow = true;
        for (int32_t i = 1; i <= 15 && i < g.n_nodes; ++i)  // ties broken by lower id == slot 0 in every row
            chain = chain && g.parents[i] == i - 1 && g.ids[i] == P.cid[size_t(i - 1) * 16u];
        for (int32_t i = 0; i < g.n_nodes; ++i) {
            if (depth[i] <= 3 && kids[i] >= 2u) ++shallow_branch;
            if (i > 15) {
                ++off_chain;
                shallow = shallow && depth[i] <= 3;
            }
        }
        CHECK(g.n_nodes == 32);
        CHECK(g.max_depth == 15);
        CHECK(chain);
        CHECK(chain_prefix(g) == 15u);
        CHECK(off_chain == 16u);
        CHECK(shallow);                // every off-chain branch sits at depth 1..3
        CHECK(root_children == 4u);    // chain node 1 + the 3 tied runner-ups
        CHECK(shallow_branch >= 4u);   // the root, chain node 1 and popped depth-1 branches all branch
        std::printf("[mg_dflash_tree] uncertain early: %s\n", pack_str(g).c_str());
    }
    // Node budgets (STATOR_MG_TREE_NODES): 8 => 7-deep chain only; 16 => pure 1 + 15 chain; 24 => 1 + 15 + 8 branches.
    for (uint32_t mn : {8u, 16u, 24u}) {
        Problem P   = shaped_problem(15, 4, 0.0f);
        P.max_nodes = mn;
        const DevProblem D(P);
        MgDfTreePackDev  g{};
        CHECK_OK(run_gpu(P, D, false, &g));
        const MgDfTreePackDev ref = cpu_ref(P, P.anchor, &ex);
        CHECK(std::memcmp(&g, &ref, sizeof(g)) == 0);
        const uint32_t want_chain = std::min(15u, mn - 1u);
        CHECK(g.n_nodes == int32_t(mn));
        CHECK(chain_prefix(g) == want_chain);
        CHECK(g.max_depth == int32_t(want_chain));
        bool chain = true;
        for (uint32_t i = 1; i <= want_chain; ++i) chain = chain && g.ids[i] == P.cid[size_t(i - 1u) * 16u];
        CHECK(chain);
        uint32_t off_root = 0;
        for (int32_t i = 1; i < g.n_nodes; ++i) off_root += (g.parents[i] == 0 && i != 1) ? 1u : 0u;
        CHECK(off_root == (mn == 24u ? 3u : 0u));  // 24: the 3 root runner-ups come first (p 0.25)
        std::string why;
        CHECK(pack_valid(P, g, &why));
        std::printf("[mg_dflash_tree] budget %u: %s\n", mn, pack_str(g).c_str());
    }
}

void test_edges() {
    ExpOracle ex;
    // Duplicate ids in row 0: slots 0 and 3 carry id 5 (values 1.0 / 2.0) => one child, the slot-3 occurrence (best).
    {
        Problem P = shaped_problem(1, 0, 0.0f);
        for (uint32_t j = 0; j < 16u; ++j) P.cv[j] = -1.0f + 0.05f * float(j);  // all below 2.0
        P.cid[0] = 5;
        P.cid[3] = 5;
        P.cid[4] = 40;  // slot 4 would otherwise carry id 5 too (ids are slot + 1)
        P.cv[0]  = 1.0f;
        P.cv[3]  = 2.0f;
        const DevProblem D(P);
        MgDfTreePackDev  g{};
        CHECK_OK(run_gpu(P, D, false, &g));
        const MgDfTreePackDev ref = cpu_ref(P, P.anchor, &ex);
        CHECK(std::memcmp(&g, &ref, sizeof(g)) == 0);
        uint32_t fives = 0;
        for (int32_t i = 1; i < g.n_nodes; ++i) fives += g.ids[i] == 5 ? 1u : 0u;
        CHECK(fives == 1u);
        CHECK(g.n_nodes == 16 && g.ids[1] == 5 && g.max_depth == 1);
        std::string why;
        CHECK(pack_valid(P, g, &why));
        // Equal-logit duplicates: the lower slot wins (still one child).
        P.cv[0] = 2.0f;
        const DevProblem D2(P);
        CHECK_OK(run_gpu(P, D2, false, &g));
        const MgDfTreePackDev ref2 = cpu_ref(P, P.anchor, &ex);
        CHECK(std::memcmp(&g, &ref2, sizeof(g)) == 0);
        fives = 0;
        for (int32_t i = 1; i < g.n_nodes; ++i) fives += g.ids[i] == 5 ? 1u : 0u;
        CHECK(fives == 1u);
    }
    // Single-node trees.
    {
        Problem P = shaped_problem(4, 0, 0.0f);
        auto single = [&](const Problem& Q, int32_t want_root) {
            const DevProblem D(Q);
            MgDfTreePackDev  g{};
            const Status     s = run_gpu(Q, D, false, &g);
            MgDfTreePackDev  want = empty_pack();
            want.n_nodes          = 1;
            want.ids[0]           = want_root;
            want.probs[0]         = 1.0f;
            return s.ok() && std::memcmp(&g, &want, sizeof(g)) == 0;
        };
        Problem a = P;
        a.anchor  = int32_t(P.V);  // out of vocab
        CHECK(single(a, int32_t(P.V)));
        a.anchor = -7;
        CHECK(single(a, -7));
        Problem b   = P;
        b.max_nodes = 1;
        CHECK(single(b, P.anchor));
        Problem c = P;  // no valid candidate in row 0
        for (uint32_t j = 0; j < 16u; ++j) c.cid[j] = (j & 1u) != 0u ? -1 : int32_t(P.V + j);
        CHECK(single(c, P.anchor));
        Dev<MgDfTreePackDev> dpk(1);  // k_draft 0 with null data pointers
        CHECK_OK(kn::mg_df_tree_selector_exact(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 9, 0u, 32u, 64u,
                                               16u, 1.0f, 0.0f, 0.0f, dpk.p));
        (void)cudaDeviceSynchronize();
        const MgDfTreePackDev gz = dpk.down()[0];
        CHECK(gz.n_nodes == 1 && gz.ids[0] == 9 && gz.parents[0] == -1 && gz.probs[0] == 1.0f && gz.ids[1] == -1);
    }
    // d_params root == host root (bitwise).
    {
        const Problem    P = shaped_problem(15, 4, 0.0f);
        const DevProblem D(P);
        MgDfTreePackDev  a{}, b{};
        CHECK_OK(run_gpu(P, D, false, &a));
        CHECK_OK(run_gpu(P, D, true, &b));
        CHECK(std::memcmp(&a, &b, sizeof(a)) == 0);
    }
    // Argument rejection: InvalidArgument, nothing enqueued (pack untouched).
    {
        const Problem        P = shaped_problem(4, 0, 0.0f);
        const DevProblem     D(P);
        Dev<MgDfTreePackDev> dpk(1);
        (void)cudaMemset(dpk.p, 0x5A, sizeof(MgDfTreePackDev));
        const float nan = std::numeric_limits<float>::quiet_NaN();
        const float inf = std::numeric_limits<float>::infinity();
        auto rej = [&](uint32_t K, uint32_t mn, uint32_t V, uint32_t rank, float mult, float cap, float mp, bool null_hp,
                       bool null_out) {
            const Status s = kn::mg_df_tree_selector_exact(nullptr, null_hp ? nullptr : D.hp.p, D.pcb.p, D.scb.p,
                                                           D.cid.p, D.cv.p, 3, K, mn, V, rank, mult, cap, mp,
                                                           null_out ? nullptr : dpk.p);
            return !s.ok() && s.code == ErrorCode::InvalidArgument;
        };
        CHECK(rej(4, 32, 64, 16, 1.0f, 0.0f, 0.0f, false, true));        // null out
        CHECK(rej(16, 32, 64, 16, 1.0f, 0.0f, 0.0f, false, false));      // k_draft > 15
        CHECK(rej(4, 0, 64, 16, 1.0f, 0.0f, 0.0f, false, false));        // max_nodes 0
        CHECK(rej(4, 33, 64, 16, 1.0f, 0.0f, 0.0f, false, false));       // max_nodes 33
        CHECK(rej(4, 32, 64, 0, 1.0f, 0.0f, 0.0f, false, false));        // sel_rank 0
        CHECK(rej(4, 32, 64, 257, 1.0f, 0.0f, 0.0f, false, false));      // sel_rank 257
        CHECK(rej(4, 32, 0, 16, 1.0f, 0.0f, 0.0f, false, false));        // vocab 0
        CHECK(rej(4, 32, 0x80000000u, 16, 1.0f, 0.0f, 0.0f, false, false));  // vocab > INT32_MAX
        CHECK(rej(4, 32, 64, 16, nan, 0.0f, 0.0f, false, false));        // mult NaN
        CHECK(rej(4, 32, 64, 16, 1.0f, inf, 0.0f, false, false));        // cap inf
        CHECK(rej(4, 32, 64, 16, 1.0f, -1.0f, 0.0f, false, false));      // cap < 0
        CHECK(rej(4, 32, 64, 16, 1.0f, 0.0f, -0.5f, false, false));      // min_branch_prob < 0
        CHECK(rej(4, 32, 64, 16, 1.0f, 0.0f, nan, false, false));        // min_branch_prob NaN
        CHECK(rej(4, 32, 64, 16, 1.0f, 0.0f, inf, false, false));        // min_branch_prob inf
        CHECK(rej(4, 32, 64, 16, 1.0f, 0.0f, 0.0f, true, false));        // null hp with k_draft > 0, max_nodes > 1
        (void)cudaDeviceSynchronize();
        const std::vector<MgDfTreePackDev> h = dpk.down();
        std::vector<uint8_t>               want(sizeof(MgDfTreePackDev), 0x5A);
        CHECK(std::memcmp(&h[0], want.data(), sizeof(MgDfTreePackDev)) == 0);
        // max_nodes 1 needs no data pointers.
        CHECK_OK(kn::mg_df_tree_selector_exact(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, 3, 4u, 1u, 64u, 16u,
                                               1.0f, 0.0f, 0.0f, dpk.p));
        (void)cudaDeviceSynchronize();
    }
}

void test_audit() {
    uint32_t lb = 99, regs = 0, n = 0;
    CHECK_OK(kn::mg_df_tree_kernel_attrs_for_test(&lb, &regs, &n));
    CHECK(lb == 0u);
    CHECK(n == 1u);
    std::printf("[mg_dflash_tree] kernel audit: %u kernel(s), max localSizeBytes %u, max regs %u\n", n, lb, regs);
    CHECK(!kn::mg_df_tree_kernel_attrs_for_test(nullptr, &regs, &n).ok());
}

}  // namespace

int main() {
    test_cpu();
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("[mg_dflash_tree] no CUDA device: CPU section only (%d checks, %d failures)\n", g_checks, g_fail);
        return g_fail != 0 ? 1 : 77;
    }
    test_sweep();
    test_shapes();
    test_edges();
    test_audit();
    std::printf("[mg_dflash_tree] %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
