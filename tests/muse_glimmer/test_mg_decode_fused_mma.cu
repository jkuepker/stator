// tests/muse_glimmer/test_mg_decode_fused_mma.cu — Wave D lane 3c: R = 17..32 dual-m16 W4A16 MMA with q-streamed x
// (mg_decode_fused_mma.cu kM32 kP = 1 kernels + mg_mma.cu's 4 dual-m16 mg_nvfp4_w4a16_r16_mma kernels) at
// __launch_bounds__(256, kMgW4M32MinBlocks).
//
//   * BITWISE: r16 (R = 17..32, one dual-m16 pass) == r16 in <= 16-row passes; single == r16 (<= 16-row passes);
//     lm_head + argmax (R = 17..32) == mg_argmax_exact over r16 F32 logits (ids + value bits); every tiling
//     (kWN 1 / 2 / 4 / 8), K % 128 != 0 and a misaligned s_block (per-lane u16 scale path), ldo / ldx padding.
//     The paired-weight dual-m16 kernels (qkvg, gate_up_swiglu: unchanged code) re-checked at R = 32.
//   * resource audits: mg_decode_fused_kernel_attrs_for_test (18 kernels, localSizeBytes 0) and
//     mg_decode_fused_m32_occupancy_for_test (6 q-streamed kernels, localSizeBytes 0, >= kMgW4M32MinBlocks CTAs / SM)
//   * micro-benchmark (informational; skip with --no-bench): R = 1 / 16 / 32 ms and GB/s of lm_head + argmax
//     (N 101024, K 6656), o_proj (N 6656, K 2048) and mlp_down (N 6656, K 9984) through r16 and single.
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device.

#include "models/muse_glimmer/kernels/mg_decode_fused_mma.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer::kernels;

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
    uint64_t s = 0;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    uint32_t below(uint32_t n) { return n == 0u ? 0u : uint32_t(next() % n); }
    double   normal() {
        const double u1 = (double(next() >> 11) + 1.0) / 9007199254740993.0;
        const double u2 = double(next() >> 11) / 9007199254740992.0;
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};
Rng g_rng{0x3C3C4D3332ULL};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

cudaStream_t g_s = nullptr;

// Managed buffer; p == nullptr on allocation failure (callers check / skip).
template <typename T>
struct DBuf {
    T*     p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
        if (cudaMallocManaged(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            p = nullptr;
            return;
        }
        std::memset(static_cast<void*>(p), 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    size_t bytes() const { return std::max<size_t>(n, 1u) * sizeof(T); }
    void   fill_byte(uint8_t b) { std::memset(static_cast<void*>(p), b, bytes()); }
};

bool sync_ok(const char* what) {
    cudaError_t e = cudaStreamSynchronize(g_s);
    if (e == cudaSuccess) e = cudaGetLastError();
    if (e != cudaSuccess) {
        report(false, "%s: CUDA error: %s", what, cudaGetErrorString(e));
        return false;
    }
    return true;
}
bool st_ok(const Status& st, const char* what) {
    if (!st.ok()) report(false, "%s: %s", what, st.message.c_str());
    return st.ok();
}

constexpr uint32_t kXRows = kMgW4fMaxRows;  // 32

// Reference: mg_nvfp4_w4a16_r16_mma in passes of <= 16 rows (single m16 tile only, never the dual-m16 path).
Status r16_by16(const uint16_t* x, const MgNvfp4Weight& w, void* out, DType dt, uint32_t R, uint32_t ldo = 0,
                uint32_t ldx = 0) {
    const uint32_t lo = ldo == 0u ? w.n : ldo;
    const uint32_t lx = ldx == 0u ? w.k : ldx;
    const size_t   es = dt == DType::F32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < R; r0 += kMgMaxRows) {
        const uint32_t n = std::min(kMgMaxRows, R - r0);
        const Status   s = mg_nvfp4_w4a16_r16_mma(g_s, x + size_t(r0) * lx, w,
                                                  static_cast<uint8_t*>(out) + size_t(r0) * lo * es, dt, n, ldo, ldx);
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

// Random NVFP4 weight [N, K] (+ sb_off spare scale bytes in front: s_block = sb.p + sb_off). Random nibbles, mostly
// moderate positive E4M3 scales plus edge codes (0, -0, subnormal, negative, 448), never NaN.
struct HostWeight {
    DBuf<uint8_t> w, sb;
    MgNvfp4Weight W{};
    bool          ok = false;
    HostWeight(uint32_t N, uint32_t K, float s2, uint32_t sb_off = 0u)
        : w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u + sb_off) {
        if (w.p == nullptr || sb.p == nullptr) return;
        for (size_t i = 0; i < w.n; i += 8u) {
            const uint64_t v = g_rng.next();
            std::memcpy(w.p + i, &v, std::min<size_t>(8u, w.n - i));
        }
        static const uint8_t kEdge[] = {0x00u, 0x80u, 0x01u, 0x81u, 0x07u, 0x7Eu, 0xB8u};
        for (size_t i = 0; i < sb.n; ++i)
            sb.p[i] = g_rng.below(16) == 0u ? kEdge[g_rng.below(7)] : uint8_t(0x28u + g_rng.below(0x20));
        W  = MgNvfp4Weight{w.p, sb.p + sb_off, s2, N, K};
        ok = true;
    }
};

// x [32, ldx] BF16 gaussian with some +-0; NaN in the ldx padding (never read).
void fill_x(uint16_t* x, uint32_t K, uint32_t ldx) {
    for (uint32_t r = 0; r < kXRows; ++r)
        for (uint32_t c = 0; c < ldx; ++c) {
            uint16_t v = 0x7FC0u;
            if (c < K) {
                const double z = g_rng.normal();
                v = g_rng.below(16) == 0u ? (g_rng.below(2) != 0u ? uint16_t(0x8000u) : uint16_t(0u)) : f2bf(float(z));
            }
            x[size_t(r) * ldx + c] = v;
        }
}

// =====================================================================================================================
// 1. r16 / single dual-m16 == 16-row passes (bitwise)
// =====================================================================================================================
void test_linear_case(uint32_t N, uint32_t K, uint32_t ldo_pad, uint32_t ldx_pad, uint32_t sb_off) {
    const uint32_t ldx = K + ldx_pad, ldo = N + ldo_pad;
    HostWeight     hw(N, K, 0.37f, sb_off);
    DBuf<uint16_t> x(size_t(kXRows) * ldx);
    if (!hw.ok || x.p == nullptr) {
        report(false, "linear N %u K %u: alloc", N, K);
        return;
    }
    fill_x(x.p, K, ldx);
    static const uint32_t kRs[] = {17u, 20u, 24u, 31u, 32u};
    bool                  r16_ok = true, sgl_ok = true;
    for (int f32 = 0; f32 < 2; ++f32) {
        const DType    dt = f32 != 0 ? DType::F32 : DType::BF16;
        const uint64_t es = f32 != 0 ? 4u : 2u;
        DBuf<uint8_t>  ref(size_t(kXRows) * ldo * es), dual(ref.n), sgl(ref.n);
        if (sgl.p == nullptr) {
            report(false, "linear N %u K %u: alloc out", N, K);
            return;
        }
        for (const uint32_t R : kRs) {
            ref.fill_byte(0xA5u);
            dual.fill_byte(0xA5u);
            sgl.fill_byte(0xA5u);
            const bool ok = st_ok(r16_by16(x.p, hw.W, ref.p, dt, R, ldo, ldx), "r16 by 16") &&
                            st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, hw.W, dual.p, dt, R, ldo, ldx), "r16 dual") &&
                            st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p, hw.W, sgl.p, dt, R, ldo, ldx), "single dual") &&
                            sync_ok("linear");
            if (!ok) return;
            r16_ok = r16_ok && std::memcmp(ref.p, dual.p, ref.bytes()) == 0;
            sgl_ok = sgl_ok && std::memcmp(ref.p, sgl.p, ref.bytes()) == 0;
        }
    }
    report(r16_ok && sgl_ok,
           "N %u K %u (kWN %u) ldo +%u ldx +%u s_block +%u: r16 dual-m16 %s, single dual-m16 %s == 16-row r16 passes "
           "(R 17 / 20 / 24 / 31 / 32, BF16 + F32, bitwise)",
           N, K, mg_w4f_cfg_wn(N), ldo_pad, ldx_pad, sb_off, r16_ok ? "ok" : "MISMATCH", sgl_ok ? "ok" : "MISMATCH");
}

// =====================================================================================================================
// 2. lm_head + argmax dual-m16 == mg_argmax_exact(r16 F32 logits)
// =====================================================================================================================
void test_argmax_case(uint32_t N, uint32_t K) {
    HostWeight     hw(N, K, 0.11f);
    DBuf<uint16_t> x(size_t(kXRows) * K);
    DBuf<float>    logits(size_t(kXRows) * N);
    DBuf<uint8_t>  ws(mg_nvfp4_lm_head_argmax_workspace_bytes(N, kXRows));
    DBuf<int32_t>  ids_ref(kXRows), ids(kXRows);
    DBuf<float>    vals_ref(kXRows), vals(kXRows);
    if (!hw.ok || x.p == nullptr || logits.p == nullptr || ws.p == nullptr || vals.p == nullptr) {
        report(false, "argmax N %u K %u: alloc", N, K);
        return;
    }
    fill_x(x.p, K, K);
    const int32_t off = 7;
    bool          same = true;
    for (const uint32_t R : {17u, 25u, 32u}) {
        ids_ref.fill_byte(0xA5u);
        ids.fill_byte(0x5Au);
        vals_ref.fill_byte(0xA5u);
        vals.fill_byte(0x5Au);
        const bool ok = st_ok(r16_by16(x.p, hw.W, logits.p, DType::F32, R), "r16 F32 logits") &&
                        st_ok(mg_argmax_exact(g_s, logits.p, DType::F32, ids_ref.p, vals_ref.p, R, N, off), "argmax") &&
                        st_ok(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, hw.W, ids.p, vals.p, R, off, ws.p,
                                                                ws.bytes()),
                              "fused lm_head argmax") &&
                        sync_ok("argmax");
        if (!ok) return;
        same = same && std::memcmp(ids_ref.p, ids.p, size_t(R) * 4u) == 0 &&
               std::memcmp(vals_ref.p, vals.p, size_t(R) * 4u) == 0;
    }
    report(same, "lm_head + argmax N %u K %u (kWN %u), R 17 / 25 / 32: ids + value bits == mg_argmax_exact(r16 F32) %s",
           N, K, mg_w4f_cfg_wn(N), same ? "ok" : "MISMATCH");
}

// =====================================================================================================================
// 3. Paired-weight dual-m16 kernels (unchanged code path) at R = 32
// =====================================================================================================================
void test_paired_r32() {
    const uint32_t K = 2048, NQ = 4096, NK = 512, R = 32;
    HostWeight     wq(NQ, K, 0.5f), wk(NK, K, 0.25f), wv(NK, K, 0.75f), wg(NQ, K, 1.5f);
    DBuf<uint16_t> x(size_t(kXRows) * K);
    DBuf<uint16_t> q(size_t(R) * NQ), k(size_t(R) * NK), v(size_t(R) * NK), g(size_t(R) * NQ);
    DBuf<uint16_t> rq(q.n), rk(k.n), rv(v.n), rg(g.n), sw(q.n), rsw(q.n);
    if (!wq.ok || !wk.ok || !wv.ok || !wg.ok || x.p == nullptr || rsw.p == nullptr) {
        report(false, "paired R 32: alloc");
        return;
    }
    fill_x(x.p, K, K);
    const bool ok =
        st_ok(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, wq.W, wk.W, wv.W, wg.W, q.p, k.p, v.p, g.p, R), "qkvg") &&
        st_ok(r16_by16(x.p, wq.W, rq.p, DType::BF16, R), "rq") && st_ok(r16_by16(x.p, wk.W, rk.p, DType::BF16, R), "rk") &&
        st_ok(r16_by16(x.p, wv.W, rv.p, DType::BF16, R), "rv") && st_ok(r16_by16(x.p, wg.W, rg.p, DType::BF16, R), "rg") &&
        st_ok(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, wq.W, wg.W, sw.p, R), "gate_up_swiglu") &&
        st_ok(mg_swiglu_exact(g_s, rq.p, rg.p, rsw.p, R, NQ), "swiglu exact") && sync_ok("paired");
    if (!ok) return;
    const bool qkvg = std::memcmp(q.p, rq.p, q.bytes()) == 0 && std::memcmp(k.p, rk.p, k.bytes()) == 0 &&
                      std::memcmp(v.p, rv.p, v.bytes()) == 0 && std::memcmp(g.p, rg.p, g.bytes()) == 0;
    const bool swg = std::memcmp(sw.p, rsw.p, sw.bytes()) == 0;
    report(qkvg && swg, "paired dual-m16 (kP = 2, 1 CTA / SM) R 32: qkvg == 4 x r16 %s, gate_up_swiglu == r16 + swiglu %s",
           qkvg ? "ok" : "MISMATCH", swg ? "ok" : "MISMATCH");
}

// =====================================================================================================================
// 4. Audits
// =====================================================================================================================
void test_audits() {
    section("resource / occupancy audits");
    uint32_t lb = 0, regs = 0, nk = 0;
    Status   st = mg_decode_fused_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 18u,
           "mg_decode_fused_kernel_attrs_for_test: %u kernels (want 18), max localSizeBytes %u (want 0), max regs %u", nk,
           lb, regs);
    uint32_t mn = 0;
    st          = mg_decode_fused_m32_occupancy_for_test(&mn, &regs, &lb, &nk);
    report(st.ok() && lb == 0u && nk == kMgW4M32QsNumKernels && mn >= kMgW4M32MinBlocks && regs <= 255u,
           "q-streamed dual-m16 kernels: %u (want %u), min CTAs / SM %u (want >= %u), max regs %u, max localSizeBytes %u "
           "(want 0)",
           nk, kMgW4M32QsNumKernels, mn, kMgW4M32MinBlocks, regs, lb);
}

// =====================================================================================================================
// 5. Micro-benchmark (informational)
// =====================================================================================================================
double time_ms(int iters, const std::vector<Status (*)(void*)>& fns, void* ctx) {
    cudaEvent_t a = nullptr, b = nullptr;
    (void)cudaEventCreate(&a);
    (void)cudaEventCreate(&b);
    for (int i = 0; i < 3; ++i)
        for (auto f : fns) (void)f(ctx);
    (void)cudaEventRecord(a, g_s);
    for (int i = 0; i < iters; ++i)
        for (auto f : fns) (void)f(ctx);
    (void)cudaEventRecord(b, g_s);
    (void)cudaEventSynchronize(b);
    float ms = 0.0f;
    (void)cudaEventElapsedTime(&ms, a, b);
    (void)cudaEventDestroy(a);
    (void)cudaEventDestroy(b);
    return double(ms) / iters;
}

struct BenchCtx {
    const uint16_t*      x;
    const MgNvfp4Weight* w;
    void*                out;
    void*                ws;
    uint64_t             ws_bytes;
    int32_t*             ids;
    float*               vals;
    uint32_t             R;
};

Status run_r16(void* c) {
    const BenchCtx& b = *static_cast<const BenchCtx*>(c);
    return mg_nvfp4_w4a16_r16_mma(g_s, b.x, *b.w, b.out, DType::BF16, b.R);
}
Status run_single(void* c) {
    const BenchCtx& b = *static_cast<const BenchCtx*>(c);
    return mg_nvfp4_w4a16_single_mma(g_s, b.x, *b.w, b.out, DType::BF16, b.R);
}
Status run_argmax(void* c) {
    const BenchCtx& b = *static_cast<const BenchCtx*>(c);
    return mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, b.x, *b.w, b.ids, b.vals, b.R, 0, b.ws, b.ws_bytes);
}

void bench() {
    section("micro-benchmark: W4A16 MMA at R = 1 / 16 / 32 (q-streamed dual-m16 for R = 32)");
    struct Shape {
        const char* name;
        uint32_t    N, K;
        bool        head;
    };
    const Shape shapes[] = {
        {"lm_head + argmax", 101024u, 6656u, true},
        {"o_proj", 6656u, 2048u, false},
        {"mlp_down", 6656u, 9984u, false},
    };
    bool ran = false;
    for (const Shape& sh : shapes) {
        HostWeight     hw(sh.N, sh.K, 0.05f);
        DBuf<uint16_t> x(size_t(kXRows) * sh.K);
        DBuf<uint16_t> out(sh.head ? 1u : size_t(kXRows) * sh.N);
        DBuf<uint8_t>  ws(mg_nvfp4_lm_head_argmax_workspace_bytes(sh.N, kXRows));
        DBuf<int32_t>  ids(kXRows);
        DBuf<float>    vals(kXRows);
        if (!hw.ok || x.p == nullptr || out.p == nullptr || ws.p == nullptr || vals.p == nullptr) {
            std::printf("  SKIP %s: allocation failed\n", sh.name);
            continue;
        }
        fill_x(x.p, sh.K, sh.K);
        const double bytes = double(sh.N) * sh.K / 2.0 + double(sh.N) * sh.K / 16.0;
        for (const uint32_t R : {1u, 16u, 32u}) {
            BenchCtx c{x.p, &hw.W, out.p, ws.p, ws.bytes(), ids.p, vals.p, R};
            if (sh.head) {
                const double ms = time_ms(20, {run_argmax}, &c);
                if (!sync_ok("bench argmax")) return;
                std::printf("  %-18s N %6u K %5u R %2u: fused argmax %8.4f ms (%6.1f GB/s)\n", sh.name, sh.N, sh.K, R, ms,
                            bytes / (ms * 1.0e6));
            } else {
                const double ms_r = time_ms(50, {run_r16}, &c);
                const double ms_s = time_ms(50, {run_single}, &c);
                if (!sync_ok("bench linear")) return;
                std::printf("  %-18s N %6u K %5u R %2u: r16 %8.4f ms (%6.1f GB/s) | single %8.4f ms (%6.1f GB/s)\n",
                            sh.name, sh.N, sh.K, R, ms_r, bytes / (ms_r * 1.0e6), ms_s, bytes / (ms_s * 1.0e6));
            }
            ran = true;
        }
    }
    report(ran, "micro-benchmark ran (STATOR_MG_W4_M32_MIN_BLOCKS = %u)", kMgW4M32MinBlocks);
}

} // namespace

int main(int argc, char** argv) {
    std::printf("test_mg_decode_fused_mma — R <= 32 W4A16 MMA, q-streamed dual-m16 (Wave D 3c)\n");
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        std::printf("cudaStreamCreate failed\n");
        return 1;
    }

    section("dual-m16 r16 / single == 16-row passes (bitwise)");
    test_linear_case(512u, 2048u, 0u, 0u, 0u);    // kWN 1 (kWK 8)
    test_linear_case(2048u, 2048u, 8u, 16u, 0u);  // kWN 2, padded ldo / ldx
    test_linear_case(6656u, 2048u, 0u, 0u, 0u);   // kWN 4: o_proj
    test_linear_case(6656u, 9984u, 0u, 0u, 0u);   // kWN 4: mlp_down (TP = 2)
    test_linear_case(13000u, 6656u, 0u, 0u, 0u);  // kWN 8 (no K split), N % 64 != 0
    test_linear_case(1000u, 2080u, 0u, 0u, 0u);   // K % 128 != 0: per-lane scale path, partial last chunk
    test_linear_case(3100u, 4096u, 0u, 0u, 2u);   // misaligned s_block: per-lane scale path
    test_linear_case(777u, 96u, 3u, 8u, 0u);      // K < one chunk

    section("dual-m16 lm_head + argmax == mg_argmax_exact (bitwise)");
    test_argmax_case(13000u, 2048u);
    test_argmax_case(101024u, 6656u);  // TP = 2 vocab shard

    section("paired-weight dual-m16 kernels (unchanged) at R = 32");
    test_paired_r32();

    test_audits();
    if (do_bench) bench();

    (void)cudaStreamDestroy(g_s);
    std::printf("\n=== test_mg_decode_fused_mma: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
