// tests/property/prop_dsv41_w7.cu — DeepSeek-V4.1 Wave 7 kernel properties (deterministic seeds, prop_runner.hpp Rng).
//   1. Tensor-core router vs the FP32 router: bit-equal ids and weights whenever both logit sums are exact (integer
//      inputs, with ties); on Gaussian inputs the selections differ only between near-tied experts.
//   2. 256-row L2-sliced mHC vs the original kernels: every output 0-bit identical (slice / tile edges, W = 1 / 2,
//      BF16 / F32 partials, optional tap and prev_pre).
//   3. Wave 7 EXL3 MoE decode engine vs the original (STATOR_NO_DSV41_W7_EXL3_OPT=1): 0-bit identical for R = 1..5 over
//      every K2, and row t of an R-row call == its 1-row call.
// Batched decode parity (captured B = 2..4 graphs vs serial) needs an engine: tests/deepseek_v41/test_dsv41_forward.cpp.
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "models/deepseek_v41/dsv41_constants.hpp"
#include "models/deepseek_v41/kernels/dsv41_kernels.hpp"
#include "prop_runner.hpp"
#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::deepseek_v41;
using namespace stator::deepseek_v41::kernels;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) ++g_failures;
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
}

void require(const Status& st, const char* what) {
    if (!st.ok()) {
        std::fprintf(stderr, "FATAL %s: %s\n", what, st.message.c_str());
        std::exit(1);
    }
}

struct Ctx {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;

    template <typename T>
    CudaBuffer alloc(uint64_t count) {
        CudaBuffer b;
        const uint64_t bytes = std::max<uint64_t>(count * sizeof(T), 16u);
        require(dev->alloc_managed(bytes, 256u, &b), "alloc_managed");
        std::memset(b.host_ptr, 0xA5, static_cast<size_t>(bytes));
        return b;
    }
    void sync() { require(stream->synchronize(), "synchronize"); }
};

template <typename T>
T* ptr(const CudaBuffer& b) {
    return static_cast<T*>(b.host_ptr);
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float uniform(prop::Rng& r, float lo, float hi) {
    return lo + (hi - lo) * (static_cast<float>(r.next_u32() >> 8) * (1.0f / 16777216.0f));
}

float gauss(prop::Rng& r) {
    float s = 0.0f;
    for (int i = 0; i < 12; ++i) s += uniform(r, 0.0f, 1.0f);
    return s - 6.0f;
}

class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        if (const char* o = std::getenv(name); o != nullptr) {
            had_ = true;
            old_ = o;
        }
        if (value != nullptr) {
            ::setenv(name, value, 1);
        } else {
            ::unsetenv(name);
        }
    }
    ~ScopedEnv() {
        if (had_) {
            ::setenv(name_.c_str(), old_.c_str(), 1);
        } else {
            ::unsetenv(name_.c_str());
        }
    }
    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

// ---------------------------------------------------------------------------------------------------------------------
// 1. Router
// ---------------------------------------------------------------------------------------------------------------------
void prop_router(Ctx& g) {
    std::printf("[1] tensor-core router vs FP32 router\n");
    struct Shape {
        uint32_t rows, E, K, topk;
    };
    const Shape shapes[] = {{1u, 384u, 512u, 6u},  {8u, 384u, 512u, 6u},   {9u, 384u, 512u, 6u},  {64u, 384u, 1024u, 6u},
                            {65u, 128u, 512u, 3u}, {130u, 384u, 512u, 8u}, {77u, 100u, 256u, 6u}, {33u, 5u, 256u, 5u},
                            {40u, 384u, 5120u, 6u}, {20u, 512u, 256u, 6u}};
    prop::Rng r(0xD541'0701ULL);
    for (const Shape& sh : shapes) {
        const uint64_t R = sh.rows, E = sh.E, K = sh.K, T = sh.topk;
        for (const bool integral : {true, false}) {
            auto x = g.alloc<uint16_t>(R * K), w = g.alloc<uint16_t>(E * K);
            auto b = g.alloc<float>(E), lg = g.alloc<float>(R * E);
            auto id0 = g.alloc<int32_t>(R * T), id1 = g.alloc<int32_t>(R * T);
            auto wt0 = g.alloc<float>(R * T), wt1 = g.alloc<float>(R * T);
            // Integral: products and all partial sums are multiples of 1/16 far below 2^19, so every summation order
            // gives the same F32 logit and exact ties are frequent.
            const float gs = 4.0f / std::sqrt(static_cast<float>(K));
            for (uint64_t i = 0; i < R * K; ++i) {
                ptr<uint16_t>(x)[i] = f2bf(integral ? static_cast<float>(int(r.below(3)) - 1) : gauss(r));
            }
            for (uint64_t i = 0; i < E * K; ++i) {
                ptr<uint16_t>(w)[i] = f2bf(integral ? static_cast<float>(int(r.below(3)) - 1) * 0.0625f : gauss(r) * gs);
            }
            for (uint64_t e = 0; e < E; ++e) {
                ptr<float>(b)[e] = integral ? static_cast<float>(r.below(3)) * 0.25f : gauss(r) * 0.05f;
            }
            const uint32_t rows = sh.rows;
            require(moe_route_sqrtsoftplus(*g.stream, x.view(0, R * K * 2u), w.view(0, E * K * 2u), b.view(0, E * 4u),
                                           id0.view(0, R * T * 4u), wt0.view(0, R * T * 4u), rows, sh.E, sh.topk),
                    "router");
            require(moe_route_sqrtsoftplus_tc(*g.stream, x.view(0, R * K * 2u), w.view(0, E * K * 2u),
                                              b.view(0, E * 4u), lg.view(0, R * E * 4u), id1.view(0, R * T * 4u),
                                              wt1.view(0, R * T * 4u), rows, sh.E, sh.topk),
                    "router_tc");
            g.sync();
            const std::string tag = "R=" + std::to_string(R) + " E=" + std::to_string(E) + " K=" + std::to_string(K) +
                                    " top" + std::to_string(T);
            const bool bits = std::memcmp(id0.host_ptr, id1.host_ptr, size_t(R * T) * 4u) == 0 &&
                              std::memcmp(wt0.host_ptr, wt1.host_ptr, size_t(R * T) * 4u) == 0;
            if (integral || rows <= kMaxTokensPerStep || sh.E > 384u) {
                check(bits, tag + (integral ? " exact logits: ids + weights 0-bit" : " forwarded: 0-bit"));
                continue;
            }
            // Gaussian: a differing expert must sit at the selection boundary (choice gap <= 1e-4).
            bool ok = true;
            float max_dw = 0.0f;
            uint32_t swaps = 0;
            for (uint64_t row = 0; row < R; ++row) {
                const int32_t* a = ptr<int32_t>(id0) + row * T;
                const int32_t* c = ptr<int32_t>(id1) + row * T;
                auto choice = [&](int32_t e) {
                    const double z = ptr<float>(lg)[row * E + uint64_t(e)];
                    return std::sqrt(std::log1p(std::exp(z))) + double(ptr<float>(b)[e]);
                };
                bool same_set = true;
                for (uint64_t s = 0; s < T && ok; ++s) {
                    ok = c[s] >= 0 && uint64_t(c[s]) < E && a[s] >= 0 && uint64_t(a[s]) < E;
                    if (ok && std::fabs(choice(a[s]) - choice(c[s])) > 1e-4) ok = false;
                    if (ok && std::find(c, c + T, a[s]) == c + T) same_set = false;
                }
                if (!ok) break;
                if (!same_set) {
                    ++swaps;
                    continue;
                }
                for (uint64_t s = 0; s < T; ++s) {
                    const auto k = std::find(c, c + T, a[s]) - c;
                    max_dw = std::max(max_dw, std::fabs(ptr<float>(wt0)[row * T + s] - ptr<float>(wt1)[row * T + uint64_t(k)]));
                }
            }
            check(ok && max_dw <= 1e-5f, tag + " gaussian: max |dw| = " + std::to_string(max_dw) +
                                             ", near-tie swaps = " + std::to_string(swaps));
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. mHC
// ---------------------------------------------------------------------------------------------------------------------
void prop_mhc(Ctx& g) {
    std::printf("[2] 256-row L2-sliced mHC vs original\n");
    struct Shape {
        uint32_t rows, D, W;
        bool     f32, tap, pre, site;
    };
    const Shape shapes[] = {
        {1u, 256u, 1u, false, false, true, false},  {9u, 256u, 2u, true, true, true, false},
        {255u, 256u, 2u, false, true, true, false}, {256u, 128u, 1u, true, false, false, false},
        {257u, 256u, 2u, true, true, true, false},  {515u, 130u, 2u, false, true, true, false},
        {259u, 256u, 1u, false, false, false, true}, {300u, 256u, 1u, false, false, true, true},
        {258u, 5120u, 2u, false, true, true, false},
    };
    prop::Rng r(0xD541'0702ULL);
    for (const Shape& sh : shapes) {
        const uint64_t R = sh.rows, D = sh.D, W = sh.W, F = 4u * D;
        auto x0 = g.alloc<uint16_t>(R * F), x1 = g.alloc<uint16_t>(R * F);
        auto part = g.alloc<float>(W * R * D);
        auto nw = g.alloc<float>(D), fn = g.alloc<float>(kHcMixDim * F), base = g.alloc<float>(kHcMixDim);
        auto scale = g.alloc<float>(3u), pre = g.alloc<float>(R * 4u), post = g.alloc<float>(R * 4u);
        auto comb = g.alloc<float>(R * 16u), rinv = g.alloc<float>(R);
        for (uint64_t i = 0; i < R * F; ++i) ptr<uint16_t>(x0)[i] = f2bf(uniform(r, -3.0f, 3.0f));
        std::memcpy(x1.host_ptr, x0.host_ptr, size_t(R * F) * 2u);
        for (uint64_t i = 0; i < W * R * D; ++i) {
            const float v = uniform(r, -1.0f, 1.0f);
            if (sh.f32) {
                ptr<float>(part)[i] = v;
            } else {
                ptr<uint16_t>(part)[i] = f2bf(v);
            }
        }
        for (uint64_t i = 0; i < D; ++i) ptr<float>(nw)[i] = uniform(r, 0.5f, 1.5f);
        for (uint64_t i = 0; i < kHcMixDim * F; ++i) ptr<float>(fn)[i] = uniform(r, -0.05f, 0.05f);
        for (uint64_t i = 0; i < kHcMixDim; ++i) ptr<float>(base)[i] = uniform(r, -1.0f, 1.0f);
        for (uint64_t i = 0; i < 3u; ++i) ptr<float>(scale)[i] = uniform(r, 0.2f, 1.0f);
        for (uint64_t i = 0; i < R * 4u; ++i) {
            ptr<float>(pre)[i] = uniform(r, 0.0f, 1.0f);
            ptr<float>(post)[i] = uniform(r, 0.0f, 2.0f);
        }
        for (uint64_t i = 0; i < R * 16u; ++i) ptr<float>(comb)[i] = uniform(r, 0.0f, 0.5f);

        CudaBuffer u[2], np[2], nq[2], nc[2], tap[2];
        for (int k = 0; k < 2; ++k) {
            u[k] = g.alloc<uint16_t>(R * D);
            np[k] = g.alloc<float>(R * 4u);
            nq[k] = g.alloc<float>(R * 4u);
            nc[k] = g.alloc<float>(R * 16u);
            tap[k] = g.alloc<uint16_t>(R * D);
            const BufferView xs = (k == 0 ? x0 : x1).view(0, R * F * 2u);
            const BufferView pv = sh.pre ? pre.view(0, R * 16u) : BufferView{};
            const BufferView rv = k == 0 ? BufferView{} : rinv.view(0, R * 4u);
            Status st;
            if (sh.site) {
                st = mhc_site_only(*g.stream, xs, pv, nw.view(0, D * 4u), fn.view(0, kHcMixDim * F * 4u),
                                   base.view(0, kHcMixDim * 4u), scale.view(0, 12u), u[k].view(0, R * D * 2u),
                                   np[k].view(0, R * 16u), nq[k].view(0, R * 16u), nc[k].view(0, R * 64u), sh.rows, rv);
            } else {
                st = mhc_boundary_fused(*g.stream, xs, part.view(0, W * R * D * (sh.f32 ? 4u : 2u)), pv,
                                        post.view(0, R * 16u), comb.view(0, R * 64u), nw.view(0, D * 4u),
                                        fn.view(0, kHcMixDim * F * 4u), base.view(0, kHcMixDim * 4u),
                                        scale.view(0, 12u), u[k].view(0, R * D * 2u), np[k].view(0, R * 16u),
                                        nq[k].view(0, R * 16u), nc[k].view(0, R * 64u),
                                        sh.tap ? tap[k].view(0, R * D * 2u) : BufferView{}, sh.rows, sh.W, sh.f32, rv);
            }
            require(st, "mhc");
            g.sync();
        }
        const auto same = [](const CudaBuffer& a, const CudaBuffer& b, uint64_t n) {
            return std::memcmp(a.host_ptr, b.host_ptr, static_cast<size_t>(n)) == 0;
        };
        bool finite = true;
        for (uint64_t i = 0; i < R * 16u; ++i) finite = finite && std::isfinite(ptr<float>(nc[1])[i]);
        const bool sx = same(x0, x1, R * F * 2u), su = same(u[0], u[1], R * D * 2u);
        const bool sp = same(np[0], np[1], R * 16u) && same(nq[0], nq[1], R * 16u), sc = same(nc[0], nc[1], R * 64u);
        const bool st = same(tap[0], tap[1], R * D * 2u);
        check(finite && sx && su && sp && sc && st,
              std::string(sh.site ? "site" : "boundary") + " R=" + std::to_string(R) + " D=" + std::to_string(D) +
                  " W=" + std::to_string(W) + (sh.f32 ? " f32" : " bf16") + ": 0-bit (streams " + std::to_string(sx) +
                  " u " + std::to_string(su) + " pre/post " + std::to_string(sp) + " comb " + std::to_string(sc) +
                  " tap " + std::to_string(st) + ")");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. EXL3 MoE decode
// ---------------------------------------------------------------------------------------------------------------------
struct Bank {
    CudaBuffer        t, su, sv;
    Exl3ExpertBankView v;
};

void make_bank(Ctx& g, prop::Rng& r, uint32_t E, uint32_t k, uint32_t n, uint32_t k2, Bank* out) {
    const uint64_t words = uint64_t(E) * (k / 16u) * (n / 16u) * 4u * k2;
    out->t = g.alloc<uint32_t>(words);
    out->su = g.alloc<uint16_t>(uint64_t(E) * k);
    out->sv = g.alloc<uint16_t>(uint64_t(E) * n);
    r.fill(out->t.host_ptr, static_cast<size_t>(words) * 4u);  // every bit pattern is a valid trellis stream
    auto scales = [&r](uint16_t* p, uint64_t c, uint32_t lo_exp) {
        for (uint64_t i = 0; i < c; ++i) {  // FP16 +-[2^(lo_exp - 15), 2^(lo_exp - 14))
            const uint32_t q = r.next_u32();
            p[i] = static_cast<uint16_t>((q & 0x8000u) | (lo_exp << 10) | (q & 0x3FFu));
        }
    };
    scales(ptr<uint16_t>(out->su), uint64_t(E) * k, 14u);
    scales(ptr<uint16_t>(out->sv), uint64_t(E) * n, 9u);
    out->v = Exl3ExpertBankView{};
    out->v.trellis = out->t.view(0, words * 4u);
    out->v.suh = out->su.view(0, uint64_t(E) * k * 2u);
    out->v.svh = out->sv.view(0, uint64_t(E) * n * 2u);
    out->v.num_experts = E;
    out->v.k = k;
    out->v.n = n;
    out->v.k2 = k2;
    out->v.mul1 = kExl3Mul1Const;
}

void prop_exl3(Ctx& g) {
    std::printf("[3] Wave 7 EXL3 MoE decode engine vs original\n");
    constexpr const char* kOpt = "STATOR_NO_DSV41_W7_EXL3_OPT";
    const ScopedEnv fused("STATOR_NO_DS41_EXL3_FUSED_GEMV", nullptr);
    struct Shape {
        uint32_t K, N, E, topk, k13, k2;
    };
    // Fused kernels need blocks x min(pairs, E) >= 24 CTAs: true for both from R = 1 on, except w2 of the last shape.
    const Shape shapes[] = {{768u, 512u, 8u, 6u, 5u, 5u},
                            {768u, 640u, 7u, 6u, 6u, 5u},
                            {640u, 512u, 9u, 8u, 10u, 6u},
                            {640u, 512u, 8u, 6u, 12u, 10u},
                            {128u, 1024u, 3u, 3u, 5u, 12u}};  // K / 16 = 8 k-tiles: one per warp (no look-ahead)
    prop::Rng r(0xD541'0703ULL);
    for (const Shape& sh : shapes) {
        Bank w1, w3, w2;
        make_bank(g, r, sh.E, sh.K, sh.N, sh.k13, &w1);
        make_bank(g, r, sh.E, sh.K, sh.N, sh.k13, &w3);
        make_bank(g, r, sh.E, sh.N, sh.K, sh.k2, &w2);
        constexpr uint32_t Rm = 5u;  // R = 5 uses MaxRows 8 (original engine): the transition must be seamless
        const uint64_t K = sh.K, T = sh.topk;
        auto x = g.alloc<uint16_t>(Rm * K);
        auto ids = g.alloc<int32_t>(Rm * T);
        auto wts = g.alloc<float>(Rm * T);
        for (uint64_t i = 0; i < Rm * K; ++i) ptr<uint16_t>(x)[i] = f2bf(uniform(r, -1.0f, 1.0f));
        for (uint64_t i = 0; i < Rm * T; ++i) {
            ptr<int32_t>(ids)[i] = static_cast<int32_t>(r.below(sh.E));
            ptr<float>(wts)[i] = uniform(r, 0.0f, 0.5f);
        }
        ptr<int32_t>(ids)[T + 1u] = -1;  // invalid id contributes nothing
        const uint64_t ws_bytes = exl3_moe_scratch_bytes(Rm, sh.K, sh.N, sh.topk);
        auto ws = g.alloc<uint8_t>(ws_bytes);
        const auto run = [&](uint32_t row0, uint32_t rows, const char* env, std::vector<float>* out) {
            const ScopedEnv e(kOpt, env);
            auto y = g.alloc<float>(uint64_t(rows) * K);
            require(exl3_moe_routed(*g.stream, x.view(row0 * K * 2u, rows * K * 2u), ids.view(row0 * T * 4u, rows * T * 4u),
                                    wts.view(row0 * T * 4u, rows * T * 4u), w1.v, w3.v, w2.v, y.view(0, rows * K * 4u),
                                    ws.view(0, ws_bytes), rows, sh.topk, kSwigluLimit, false, true),
                    "exl3_moe_routed");
            g.sync();
            out->assign(ptr<float>(y), ptr<float>(y) + uint64_t(rows) * K);
        };
        bool eq = true, g0 = true, live = false;
        std::vector<std::vector<float>> one(Rm);
        for (uint32_t t = 0; t < Rm; ++t) run(t, 1u, nullptr, &one[t]);
        for (uint32_t R = 1; R <= Rm; ++R) {
            std::vector<float> a, b;
            run(0u, R, nullptr, &a);
            run(0u, R, "1", &b);
            eq = eq && std::memcmp(a.data(), b.data(), a.size() * 4u) == 0;
            for (uint32_t t = 0; t < R; ++t) {
                g0 = g0 && std::memcmp(a.data() + uint64_t(t) * K, one[t].data(), size_t(K) * 4u) == 0;
            }
            for (const float v : a) live = live || (std::isfinite(v) && v != 0.0f);
        }
        check(eq && g0 && live, "K=" + std::to_string(sh.K) + " N=" + std::to_string(sh.N) + " K2=" +
                                    std::to_string(sh.k13) + "/" + std::to_string(sh.k2) + " R=1..5: opt == original " +
                                    std::to_string(eq) + ", rows-exact " + std::to_string(g0));
    }
}

} // namespace

int main() {
    std::printf("=== prop_dsv41_w7 ===\n");
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    Ctx g;
    if (!CudaDevice::create(&g.dev, 0).ok() || !g.dev || !CudaStream::create(*g.dev, &g.stream).ok() || !g.stream) {
        std::printf("SKIP: CudaDevice / CudaStream unavailable\n");
        return 77;
    }
    prop_router(g);
    prop_mhc(g);
    prop_exl3(g);
    g.stream.reset();
    g.dev.reset();
    std::printf("prop_dsv41_w7: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures != 0 ? 1 : 0;
}
