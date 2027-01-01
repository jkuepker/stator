// tests/property/prop_dsv41_w8.cu — DeepSeek-V4.1 Wave 8 GPU oracles (deterministic seeds): each optimisation vs its
// rollback path must be 0-bit identical.
//   1. CSA2 MQA-32 prefill softmax on 128 threads vs STATOR_NO_DS41_W8_CSA2_SOFTMAX=1 (SWA only, SWA + compressed top-k
//      with holes, partial last 16-key batch, partial last 32-head block).
//   2. EXL3 MMA tail-row skip vs STATOR_NO_DS41_W8_MMA_TAIL=1 (dense, grouped, routed / shared MoE; FP8 and FP16).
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

// ---------------------------------------------------------------------------------------------------------------------
// 1. CSA2 prefill
// ---------------------------------------------------------------------------------------------------------------------
void prop_csa2(Ctx& g) {
    std::printf("[1] CSA2 prefill softmax: 128-thread vs 32-thread\n");
    const ScopedEnv mma("STATOR_NO_DS41_CSA2_MMA", nullptr);
    constexpr uint32_t Ring = 256u, NComp = 768u;
    prop::Rng r(0xD541'0802ULL);
    float h_inv[32];
    compute_rope_inv_freq(true, h_inv);
    auto d_inv = g.alloc<float>(32u);
    std::memcpy(ptr<float>(d_inv), h_inv, 32u * 4u);

    const auto make_records = [&](uint32_t n, CudaBuffer* pool) {
        auto raw = g.alloc<uint16_t>(uint64_t(n) * 512u);
        auto pos = g.alloc<int32_t>(n), dst = g.alloc<int32_t>(n);
        for (uint64_t i = 0; i < uint64_t(n) * 512u; ++i) ptr<uint16_t>(raw)[i] = f2bf(uniform(r, -1.0f, 1.0f));
        for (uint32_t i = 0; i < n; ++i) {
            ptr<int32_t>(pos)[i] = static_cast<int32_t>(i);
            ptr<int32_t>(dst)[i] = static_cast<int32_t>(i);
        }
        *pool = g.alloc<uint8_t>(uint64_t(n) * kKvRecordBytes);
        require(kv_rope_and_quantize_584(*g.stream, raw.view(0, uint64_t(n) * 1024u), d_inv.view(0, 128u),
                                         pos.view(0, n * 4u), dst.view(0, n * 4u),
                                         pool->view(0, uint64_t(n) * kKvRecordBytes), n),
                "kv_rope_and_quantize_584");
        g.sync();
    };
    CudaBuffer ring, comp;
    make_records(Ring, &ring);
    make_records(NComp, &comp);

    struct Shape {
        uint32_t rows, heads, q0, keep_pct;  // keep_pct: valid top-k entries; 0 = no compressed pool
    };
    const Shape shapes[] = {{9u, 32u, 0u, 0u},    {16u, 32u, 140u, 100u}, {23u, 40u, 5u, 60u},
                            {33u, 8u, 300u, 2u},  {64u, 32u, 1000u, 90u}, {12u, 64u, 127u, 30u}};
    for (const Shape& sh : shapes) {
        const uint64_t R = sh.rows, H = sh.heads, out_elems = R * H * 512u;
        auto q = g.alloc<uint16_t>(out_elems);
        auto topk = g.alloc<int32_t>(R * kIndexTopK);
        auto sink = g.alloc<float>(H);
        auto qpos = g.alloc<int32_t>(R);
        for (uint64_t i = 0; i < out_elems; ++i) ptr<uint16_t>(q)[i] = f2bf(uniform(r, -2.0f, 2.0f));
        for (uint64_t i = 0; i < R * kIndexTopK; ++i) {
            ptr<int32_t>(topk)[i] = r.below(100u) < sh.keep_pct ? static_cast<int32_t>(r.below(NComp)) : -1;
        }
        for (uint64_t h = 0; h < H; ++h) ptr<float>(sink)[h] = uniform(r, -1.0f, 4.0f);
        for (uint64_t i = 0; i < R; ++i) ptr<int32_t>(qpos)[i] = static_cast<int32_t>(sh.q0 + i);
        const bool use_comp = sh.keep_pct != 0u;
        const auto run = [&](const char* env, std::vector<uint16_t>* out) {
            const ScopedEnv e("STATOR_NO_DS41_W8_CSA2_SOFTMAX", env);
            auto y = g.alloc<uint16_t>(out_elems);
            require(csa2_attention(*g.stream, q.view(0, out_elems * 2u), ring.view(0, uint64_t(Ring) * kKvRecordBytes),
                                   use_comp ? comp.view(0, uint64_t(NComp) * kKvRecordBytes) : BufferView{},
                                   use_comp ? topk.view(0, R * kIndexTopK * 4u) : BufferView{}, sink.view(0, H * 4u),
                                   d_inv.view(0, 128u), qpos.view(0, R * 4u), y.view(0, out_elems * 2u), sh.rows,
                                   sh.heads, Ring, 0, false, 0, 0u, false),
                    "csa2_attention");
            g.sync();
            out->assign(ptr<uint16_t>(y), ptr<uint16_t>(y) + out_elems);
        };
        std::vector<uint16_t> a, b;
        run(nullptr, &a);
        run("1", &b);
        uint64_t diff = 0, live = 0;
        for (uint64_t i = 0; i < out_elems; ++i) {
            diff += a[i] != b[i];
            live += (a[i] & 0x7FFFu) != 0u && (a[i] & 0x7F80u) != 0x7F80u;
        }
        check(diff == 0 && live > out_elems / 2u,
              "R=" + std::to_string(R) + " H=" + std::to_string(H) + " q0=" + std::to_string(sh.q0) + " topk%=" +
                  std::to_string(sh.keep_pct) + ": differing=" + std::to_string(diff));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. EXL3 MMA tail
// ---------------------------------------------------------------------------------------------------------------------
Exl3MatrixView single(const Bank& b) {
    Exl3MatrixView w;
    w.trellis = b.v.trellis;
    w.suh = b.v.suh;
    w.svh = b.v.svh;
    w.k = b.v.k;
    w.n = b.v.n;
    w.k2 = b.v.k2;
    w.mul1 = b.v.mul1;
    return w;
}

void prop_mma_tail(Ctx& g) {
    std::printf("[2] EXL3 MMA tail-row skip vs all row groups\n");
    constexpr uint32_t K = 768u, N = 640u, E = 11u, T = 6u, G = 4u;
    constexpr const char* kSkip = "STATOR_NO_DS41_W8_MMA_TAIL";
    prop::Rng r(0xD541'0803ULL);
    Bank w1, w3, w2, s1, s3, s2;
    make_bank(g, r, E, K, N, 5u, &w1);
    make_bank(g, r, E, K, N, 5u, &w3);
    make_bank(g, r, E, N, K, 5u, &w2);
    make_bank(g, r, 1u, K, N, 10u, &s1);
    make_bank(g, r, 1u, K, N, 10u, &s3);
    make_bank(g, r, 1u, N, K, 10u, &s2);
    Bank gb[G];
    Exl3MatrixView grp[G];
    for (uint32_t i = 0; i < G; ++i) {
        make_bank(g, r, 1u, K, N, 6u, &gb[i]);
        grp[i] = single(gb[i]);
    }

    // rows straddle the 16 / 32 / 48 / 64 row-group edges of the 64-row tile.
    const uint32_t rows_list[] = {9u, 16u, 17u, 33u, 49u, 64u, 65u, 70u, 130u};
    for (const char* fp8_off : {static_cast<const char*>(nullptr), "1"}) {
        const ScopedEnv fp8("STATOR_NO_DS41_FP8_MMA", fp8_off);
        for (const uint32_t R : rows_list) {
            auto x = g.alloc<uint16_t>(uint64_t(R) * G * K);
            auto ids = g.alloc<int32_t>(uint64_t(R) * T);
            auto wts = g.alloc<float>(uint64_t(R) * T);
            for (uint64_t i = 0; i < uint64_t(R) * G * K; ++i) ptr<uint16_t>(x)[i] = f2bf(uniform(r, -1.0f, 1.0f));
            for (uint64_t i = 0; i < uint64_t(R) * T; ++i) {
                ptr<int32_t>(ids)[i] = static_cast<int32_t>(r.below(E));  // uneven expert buckets -> partial tiles
                ptr<float>(wts)[i] = uniform(r, 0.0f, 0.5f);
            }
            const uint64_t ws_bytes = exl3_moe_scratch_bytes(R, K, N, T);
            auto ws = g.alloc<uint8_t>(ws_bytes);
            auto f16 = g.alloc<uint16_t>(uint64_t(R) * G * K);
            auto f32 = g.alloc<float>(uint64_t(R) * G * N);
            const auto run = [&](const char* env, std::vector<uint8_t>* out) {
                const ScopedEnv e(kSkip, env);
                out->clear();
                const auto append = [&](const CudaBuffer& b, uint64_t bytes) {
                    g.sync();
                    const uint8_t* p = static_cast<const uint8_t*>(b.host_ptr);
                    out->insert(out->end(), p, p + bytes);
                };
                auto yl = g.alloc<float>(uint64_t(R) * N);
                require(exl3_linear(*g.stream, x.view(0, uint64_t(R) * K * 2u), single(s1),
                                    yl.view(0, uint64_t(R) * N * 4u), f16.view(0, uint64_t(R) * K * 2u),
                                    f32.view(0, uint64_t(R) * N * 4u), R, true, false, false),
                        "exl3_linear");
                append(yl, uint64_t(R) * N * 4u);
                auto yg = g.alloc<uint16_t>(uint64_t(R) * G * N);
                require(exl3_grouped_linear(*g.stream, x.view(0, uint64_t(R) * G * K * 2u), grp, G,
                                            yg.view(0, uint64_t(R) * G * N * 2u),
                                            f16.view(0, uint64_t(R) * G * K * 2u),
                                            f32.view(0, uint64_t(R) * G * N * 4u), R, false),
                        "exl3_grouped_linear");
                append(yg, uint64_t(R) * G * N * 2u);
                auto ym = g.alloc<float>(uint64_t(R) * K);
                require(exl3_moe_shared(*g.stream, x.view(0, uint64_t(R) * K * 2u), single(s1), single(s3), single(s2),
                                        ym.view(0, uint64_t(R) * K * 4u), ws.view(0, ws_bytes), R, kSwigluLimit, false,
                                        false),
                        "exl3_moe_shared");
                require(exl3_moe_routed(*g.stream, x.view(0, uint64_t(R) * K * 2u), ids.view(0, uint64_t(R) * T * 4u),
                                        wts.view(0, uint64_t(R) * T * 4u), w1.v, w3.v, w2.v,
                                        ym.view(0, uint64_t(R) * K * 4u), ws.view(0, ws_bytes), R, T, kSwigluLimit,
                                        true, false),
                        "exl3_moe_routed");
                append(ym, uint64_t(R) * K * 4u);
            };
            std::vector<uint8_t> a, b;
            run(nullptr, &a);
            run("1", &b);
            bool live = false;
            for (const uint8_t v : a) live = live || (v != 0u && v != 0xA5u);
            check(a == b && live, std::string(fp8_off ? "FP16" : "FP8") + " rows=" + std::to_string(R) +
                                      ": dense / grouped / shared + routed MoE 0-bit");
        }
    }
}

} // namespace

int main() {
    std::printf("=== prop_dsv41_w8 ===\n");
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
    prop_csa2(g);
    prop_mma_tail(g);
    g.stream.reset();
    g.dev.reset();
    std::printf("prop_dsv41_w8: %d checks, %d failed\n", g_checks, g_failures);
    return g_failures != 0 ? 1 : 0;
}
