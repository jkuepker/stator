// tests/muse_glimmer/test_mg_verify_mxf4.cu — Muse-Glimmer-1.5 native sm_121a small-M (R = 1..64) W4A4 verify GEMMs
// (src/models/muse_glimmer/kernels/mg_verify_mxf4.cu) against the prefill MXF4 GEMM and the exact epilogues.
//
// CPU section (always runs): tile / stage / occupancy arithmetic, per-(op, BM, T) warp-ring / CTA-ring routing, TP=2
// CTA counts, eligibility, env parsing.
// GPU section:
//   * mg_verify_mxf4_linear BITWISE == mg_nvfp4_prefill_mxf4_gemm (BF16 / F32 out, ldo gap untouched, N % 32 != 0,
//     N % 8 != 0, K 64 .. 9984, R 1 .. 64, T 1 / 2, edge rows: zero / BF16-subnormal / huge / non-finite).
//   * mg_verify_mxf4_qkvg BITWISE == 4 x prefill GEMM (BF16), incl. segment n not multiples of 32 and the MG TP=2
//     q / k / v / gate shape.
//   * mg_verify_mxf4_gate_up_swiglu BITWISE == prefill GEMM(gate, BF16) + prefill GEMM(up, BF16) + mg_swiglu_exact
//     (BNW 32 / 16 columns per CTA; fixed shapes incl. the TP=2 9984 x 6656 one, plus a randomized sweep over R 1..64
//     x T 1 / 2 with partial / odd N, partial last k-groups and odd / padded ldo).
//   * mg_verify_mxf4_lm_head_argmax ids + value bits == prefill GEMM(F32) + mg_argmax_exact (vocab % 64 != 0,
//     duplicated weight rows => exact ties, all-NaN row, zero row, negative scalar_scale (-0 logits), vocab_offset).
//   * strict rows-exact: rows of R = 1 / 16 / 31 / 64 calls (each on its own quantized prefix) are memcmp-identical
//     to the same rows of an R = 64 call, for every launcher and T.
//   * argument guards (nothing written on rejection), kernel resource audit (27 distinct kernels, localSizeBytes == 0,
//     static SMEM <= 48 KiB), occupancy report (every (op, BM, T) incl. qkvg's own BM 32 warp-ring kernel).
//   * micro-benchmark (skip with --no-bench): every MG-1.5 TP=2 verify shape (qkvg, o_proj, gate_up_swiglu, mlp_down,
//     lm_head + argmax) x T {1, 2} x R {1, 16, 31, 32, 64}: verify launcher vs prefill MXF4 GEMM(s) on the same quantized
//     activations vs the W4A16 fused decode kernels (mg_decode_fused_mma.hpp); plus the activation quantizer. Weights
//     are rotated over >= 64 MiB of copies so L2 never holds them. Each shape is also checked BITWISE at R = 31.
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device / device < sm_120 (the CPU section still runs and can fail).

#include "models/muse_glimmer/kernels/mg_decode_fused_mma.hpp"
#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_prefill_mxf4.hpp"
#include "models/muse_glimmer/kernels/mg_verify_mxf4.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::muse_glimmer::kernels;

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
void print_summary() { std::printf("\n=== test_mg_verify_mxf4: %d checks, %d failures ===\n", g_checks, g_failures); }

// =====================================================================================================================
// RNG + numerics
// =====================================================================================================================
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
Rng g_rng{0x7E21F1D3A5C02026ULL};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// =====================================================================================================================
// GPU harness (managed memory, one stream)
// =====================================================================================================================
cudaStream_t g_s = nullptr;

template <typename T>
struct DBuf {
    T*     p = nullptr;
    size_t n = 0;
    explicit DBuf(size_t count) : n(count) {
        const size_t bytes = std::max<size_t>(count, 1u) * sizeof(T);
        if (cudaMallocManaged(reinterpret_cast<void**>(&p), bytes) != cudaSuccess) {
            std::printf("cudaMallocManaged(%zu) failed\n", bytes);
            std::exit(1);
        }
        std::memset(static_cast<void*>(p), 0, bytes);
    }
    ~DBuf() {
        if (p != nullptr) (void)cudaFree(p);
    }
    DBuf(const DBuf&)            = delete;
    DBuf& operator=(const DBuf&) = delete;
    size_t bytes() const { return n * sizeof(T); }
    void   canary() { std::memset(static_cast<void*>(p), 0xA5, bytes()); }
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

// Random NVFP4 weight (managed): every E2M1 code; block scales normal UE4M3 0x28..0x4F, or with `subnormal_scales`
// 1 / 4 subnormal 0x01..0x07 and 1 / 16 zero.
struct HW {
    DBuf<uint8_t> q;
    DBuf<uint8_t> s;
    MgNvfp4Weight v{};
    HW(uint32_t N, uint32_t K, float ss, bool subnormal_scales = false)
        : q(size_t(N) * K / 2u), s(size_t(N) * K / 16u) {
        for (size_t i = 0; i < q.n; ++i) q.p[i] = uint8_t(g_rng.next() & 0xFFu);
        for (size_t i = 0; i < s.n; ++i) {
            const uint32_t r = g_rng.below(16);
            if (subnormal_scales && r < 4u) s.p[i] = uint8_t(1u + g_rng.below(7));
            else if (subnormal_scales && r == 4u) s.p[i] = 0u;
            else s.p[i] = uint8_t(0x28u + g_rng.below(0x28));
        }
        v.w            = q.p;
        v.s_block      = s.p;
        v.scalar_scale = ss;
        v.n            = N;
        v.k            = K;
    }
    // Weight row dst := weight row src (bytes and block scales) => bit-identical logits.
    void copy_row(uint32_t dst, uint32_t src) {
        std::memcpy(q.p + size_t(dst) * (v.k / 2u), q.p + size_t(src) * (v.k / 2u), v.k / 2u);
        std::memcpy(s.p + size_t(dst) * (v.k / 16u), s.p + size_t(src) * (v.k / 16u), v.k / 16u);
    }
};

// Activations [R][K] BF16: Gaussian, plus edge rows (zero, BF16-subnormal, huge) and optionally one +Inf / NaN row.
void fill_x(uint16_t* x, uint32_t R, uint32_t K, bool edges, bool nonfinite) {
    for (uint32_t r = 0; r < R; ++r) {
        double sc = 1.0;
        if (edges && r % 7u == 3u) sc = 0.0;
        if (edges && r % 11u == 5u) sc = 1.0e30;
        if (edges && r % 13u == 6u) sc = 1.0e-39;
        for (uint32_t k = 0; k < K; ++k) x[size_t(r) * K + k] = f2bf(float(g_rng.normal() * sc));
    }
    if (nonfinite && R >= 3u) {
        x[size_t(R - 2u) * K + K / 3u] = 0x7F80u;  // +Inf
        x[size_t(R - 1u) * K + 1u]     = 0x7FC1u;  // NaN
    }
}

struct QRows {
    DBuf<uint8_t> scratch;
    MgMxf4Rows    a{};
    explicit QRows(uint32_t R, uint32_t K) : scratch(mg_nvfp4_prefill_mxf4_scratch_bytes(std::max(R, 1u), K)) {}
    bool quant(const uint16_t* x, uint32_t R, uint32_t K, uint32_t T) {
        return st_ok(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x, R, K, T, scratch.p, scratch.bytes(), &a), "quant_rows");
    }
};

bool same(const void* a, const void* b, size_t bytes) { return std::memcmp(a, b, bytes) == 0; }

// =====================================================================================================================
// CPU section
// =====================================================================================================================
void test_cpu() {
    section("CPU: tiling / occupancy arithmetic, eligibility, env parsing");
    report(mg_verify_mxf4_bm(1) == 16u && mg_verify_mxf4_bm(16) == 16u && mg_verify_mxf4_bm(17) == 32u &&
               mg_verify_mxf4_bm(31) == 32u && mg_verify_mxf4_bm(32) == 32u && mg_verify_mxf4_bm(33) == 64u &&
               mg_verify_mxf4_bm(64) == 64u && mg_verify_mxf4_bm(0) == 0u && mg_verify_mxf4_bm(65) == 0u,
           "BM selection 16 / 32 / 64");
    const uint32_t qkvg = mg_verify_mxf4_qkvg_ctas(2048u, 128u, 128u, 2048u);
    const uint32_t oproj = mg_verify_mxf4_ctas(kMgHiddenSize, MgVerifyMxf4Op::Store);
    const uint32_t gu    = mg_verify_mxf4_ctas(kMgInterSize / 2u, MgVerifyMxf4Op::GateUpSwiglu);
    const uint32_t lm    = mg_verify_mxf4_ctas(kMgVocabSize / 2u, MgVerifyMxf4Op::LmHeadArgmax);
    report(qkvg == 136u && oproj == 208u && gu == 624u && lm == 1579u,
           "TP=2 CTA counts: qkvg %u (136), o_proj/down %u (208), gate_up %u (624 = 13 x 48), lm_head %u (1579)", qkvg,
           oproj, gu, lm);
    report(mg_verify_mxf4_bnw(MgVerifyMxf4Op::GateUpSwiglu) == 32u &&
               mg_verify_mxf4_out_cols(MgVerifyMxf4Op::GateUpSwiglu) == 16u &&
               mg_verify_mxf4_bnw(MgVerifyMxf4Op::Store) == 32u && mg_verify_mxf4_bnw(MgVerifyMxf4Op::Qkvg) == 32u &&
               mg_verify_mxf4_bnw(MgVerifyMxf4Op::LmHeadArgmax) == 64u &&
               mg_verify_mxf4_out_cols(MgVerifyMxf4Op::LmHeadArgmax) == 64u,
           "tile widths: gate_up BNW 32 (16 gate + 16 up rows) / 16 columns, linear / qkvg 32, lm_head 64");
    bool resident = true;
    for (uint32_t bnw = 32; bnw <= 64; bnw *= 2) {
        const uint32_t smem = mg_verify_mxf4_smem_bytes(bnw);
        const uint32_t mc   = mg_verify_mxf4_min_ctas(bnw);
        resident = resident && smem <= kMgVerifyMxf4StaticSmemMax &&
                   mc * (smem + kMgVerifyMxf4SmemReservedCta) <= kMgVerifyMxf4SmemPerSm && mc >= 3u;
        std::printf("    BNW %2u: warp stage %4u B x %u stages x 4 warps = %5u B, min CTAs / SM %u\n", bnw,
                    mg_verify_mxf4_warp_stage_bytes(bnw), mg_verify_mxf4_stages(bnw), smem, mc);
    }
    report(resident, "every warp-ring tile: static SMEM <= 48 KiB, min CTAs x (SMEM + 1 KiB) <= 100 KiB, >= 3 CTAs / SM");
    // Schedule routing (Wave G8b): BM 16 warp ring, BM 64 CTA ring; BM 32: CTA ring for linear and gate_up (T 1 / 2),
    // warp ring for qkvg / lm_head (T 1 / 2).
    using Op = MgVerifyMxf4Op;
    bool route = kMgVerifyMxf4Bm32CtaMask == 0x0Fu;
    for (Op op : {Op::Store, Op::GateUpSwiglu, Op::LmHeadArgmax, Op::Qkvg}) {
        for (uint32_t T = 1; T <= 2; ++T) {
            const bool want32 = op == Op::Store || op == Op::GateUpSwiglu;
            route = route && !mg_verify_mxf4_cta_ring(op, 16u, T) && mg_verify_mxf4_cta_ring(op, 64u, T) &&
                    mg_verify_mxf4_cta_ring(op, 32u, T) == want32;
        }
    }
    report(route, "schedule routing: BM 16 warp / BM 64 CTA ring; BM 32 CTA ring = linear + gate_up T1+T2");
    const uint32_t o32t1 = mg_verify_mxf4_min_ctas(Op::Store, 32u, 1u), o32t2 = mg_verify_mxf4_min_ctas(Op::Store, 32u, 2u);
    const uint32_t g32t1 = mg_verify_mxf4_min_ctas(Op::GateUpSwiglu, 32u, 1u);
    const uint32_t g32t2 = mg_verify_mxf4_min_ctas(Op::GateUpSwiglu, 32u, 2u);
    const uint32_t l32t1 = mg_verify_mxf4_min_ctas(Op::LmHeadArgmax, 32u, 1u);
    const uint32_t q32t2 = mg_verify_mxf4_min_ctas(Op::Qkvg, 32u, 2u);
    report(o32t1 == 5u && o32t2 == 3u && g32t1 == 5u && g32t2 == 3u && l32t1 == 3u && q32t2 == 5u &&
               mg_verify_mxf4_smem_bytes(Op::Store, 32u, 1u) == 19456u &&
               mg_verify_mxf4_smem_bytes(Op::GateUpSwiglu, 32u, 1u) == 19456u &&
               mg_verify_mxf4_smem_bytes(Op::GateUpSwiglu, 32u, 2u) == 29696u &&
               mg_verify_mxf4_smem_bytes(Op::GateUpSwiglu, 16u, 1u) == mg_verify_mxf4_smem_bytes(32u) &&
               mg_verify_mxf4_min_ctas(Op::GateUpSwiglu, 16u, 2u) == 5u &&
               mg_verify_mxf4_smem_bytes(Op::LmHeadArgmax, 32u, 1u) == mg_verify_mxf4_smem_bytes(64u) &&
               mg_verify_mxf4_smem_bytes(Op::LmHeadArgmax, 32u, 2u) == mg_verify_mxf4_smem_bytes(64u) &&
               mg_verify_mxf4_smem_bytes(Op::Qkvg, 32u, 1u) == mg_verify_mxf4_smem_bytes(32u),
           "BM 32 residency: linear T1 %u (5) / T2 %u (3), gate_up T1 %u (5, 19456 B) / T2 %u (3, 29696 B) CTAs / SM, "
           "lm_head T1 %u (3), qkvg T2 %u (5); gate_up BM 16 warp ring 18432 B / 5",
           o32t1, o32t2, g32t1, g32t2, l32t1, q32t2);
    report(mg_verify_mxf4_groups(64) == 1u && mg_verify_mxf4_groups(256) == 1u && mg_verify_mxf4_groups(320) == 2u &&
               mg_verify_mxf4_groups(kMgHiddenSize) == 26u && mg_verify_mxf4_groups(kMgInterSize / 2u) == 39u,
           "weight groups (4 k-tiles = 128 B per row)");
    MgNvfp4Weight w{};
    alignas(16) static uint8_t dummy[64];
    w.w = dummy;
    w.s_block = dummy;
    w.n = 100;
    w.k = 256;
    report(mg_verify_mxf4_eligible(1, 2, w) && mg_verify_mxf4_eligible(64, 1, w) && !mg_verify_mxf4_eligible(0, 2, w) &&
               !mg_verify_mxf4_eligible(65, 2, w) && !mg_verify_mxf4_eligible(8, 3, w),
           "eligibility: rows 1..64, terms 1 | 2");
    w.k = 96;
    report(!mg_verify_mxf4_eligible(8, 2, w), "eligibility: k %% 64 != 0 rejected");
    report(!mg_verify_mxf4_flag_set(nullptr) && !mg_verify_mxf4_flag_set("") && !mg_verify_mxf4_flag_set("0") &&
               mg_verify_mxf4_flag_set("1") && mg_verify_mxf4_flag_set("00") && mg_verify_mxf4_flag_set("yes"),
           "STATOR_NO_MG_VERIFY_MXF4 value rule");
    report(mg_verify_mxf4_parse_terms(nullptr) == 2u && mg_verify_mxf4_parse_terms("1") == 1u &&
               mg_verify_mxf4_parse_terms("2") == 2u && mg_verify_mxf4_parse_terms("3") == 2u &&
               mg_verify_mxf4_parse_terms("") == 2u && mg_verify_mxf4_parse_terms("12") == 2u,
           "STATOR_MG_VERIFY_MXF4_TERMS value rule");
}

// =====================================================================================================================
// GPU: bitwise equivalence vs the prefill GEMM / exact epilogues
// =====================================================================================================================
void test_linear(uint32_t R, uint32_t N, uint32_t K, uint32_t T, bool f32, uint32_t ldo_pad, bool nonfinite,
                 bool subnormal_scales) {
    HW             w(N, K, 0.37f, subnormal_scales);
    DBuf<uint16_t> x(size_t(R) * K);
    fill_x(x.p, R, K, true, nonfinite);
    QRows q(R, K);
    if (!q.quant(x.p, R, K, T)) return;
    const uint32_t ldo = N + ldo_pad;
    const size_t   es  = f32 ? 4u : 2u;
    DBuf<uint8_t>  ref(size_t(R) * ldo * es), out(size_t(R) * ldo * es);
    ref.canary();
    out.canary();
    const DType dt = f32 ? DType::F32 : DType::BF16;
    if (!st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, w.v, ref.p, dt, ldo), "prefill gemm")) return;
    if (!st_ok(mg_verify_mxf4_linear(g_s, q.a, w.v, out.p, dt, ldo), "verify linear")) return;
    if (!sync_ok("linear")) return;
    report(same(ref.p, out.p, ref.bytes()), "linear R %2u N %5u K %5u T%u %s ldo+%u%s%s == prefill gemm (bitwise)", R, N, K,
           T, f32 ? "F32 " : "BF16", ldo_pad, nonfinite ? " +nonfinite" : "", subnormal_scales ? " +subn-scales" : "");
}

void test_qkvg(uint32_t R, uint32_t nq, uint32_t nk, uint32_t nv, uint32_t ng, uint32_t K, uint32_t T) {
    HW             wq(nq, K, 0.5f), wk(nk, K, 1.25f), wv(nv, K, 0.75f), wg(ng, K, 2.0f);
    DBuf<uint16_t> x(size_t(R) * K);
    fill_x(x.p, R, K, true, false);
    QRows q(R, K);
    if (!q.quant(x.p, R, K, T)) return;
    DBuf<uint16_t> rq(size_t(R) * nq), rk(size_t(R) * nk), rv(size_t(R) * nv), rg(size_t(R) * ng);
    DBuf<uint16_t> oq(size_t(R) * nq), ok(size_t(R) * nk), ov(size_t(R) * nv), og(size_t(R) * ng);
    oq.canary();
    ok.canary();
    ov.canary();
    og.canary();
    bool good = st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wq.v, rq.p, DType::BF16), "gemm q") &&
                st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wk.v, rk.p, DType::BF16), "gemm k") &&
                st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wv.v, rv.p, DType::BF16), "gemm v") &&
                st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wg.v, rg.p, DType::BF16), "gemm g") &&
                st_ok(mg_verify_mxf4_qkvg(g_s, q.a, wq.v, wk.v, wv.v, wg.v, oq.p, ok.p, ov.p, og.p), "verify qkvg");
    if (!good || !sync_ok("qkvg")) return;
    report(same(rq.p, oq.p, rq.bytes()) && same(rk.p, ok.p, rk.bytes()) && same(rv.p, ov.p, rv.bytes()) &&
               same(rg.p, og.p, rg.bytes()),
           "qkvg R %2u [%u|%u|%u|%u] K %u T%u == 4 x prefill gemm (bitwise)", R, nq, nk, nv, ng, K, T);
}

// One gate_up case: false => a launcher / CUDA error (already reported); else *ok = bitwise == gemm + gemm +
// mg_swiglu_exact on columns [0, N) AND the ldo gap [N, ldo) untouched.
bool gate_up_case(uint32_t R, uint32_t N, uint32_t K, uint32_t T, uint32_t ldo_pad, bool nonfinite, bool* ok) {
    HW             wgt(N, K, 0.9f), wup(N, K, 0.6f);
    DBuf<uint16_t> x(size_t(R) * K);
    fill_x(x.p, R, K, true, nonfinite);
    QRows q(R, K);
    if (!q.quant(x.p, R, K, T)) return false;
    const uint32_t ldo = N + ldo_pad;
    DBuf<uint16_t> gb(size_t(R) * N), ub(size_t(R) * N), ref(size_t(R) * N), out(size_t(R) * ldo);
    out.canary();
    bool good = st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wgt.v, gb.p, DType::BF16), "gemm gate") &&
                st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, wup.v, ub.p, DType::BF16), "gemm up") &&
                st_ok(mg_swiglu_exact(g_s, gb.p, ub.p, ref.p, R, N), "swiglu exact") &&
                st_ok(mg_verify_mxf4_gate_up_swiglu(g_s, q.a, wgt.v, wup.v, out.p, ldo), "verify gate_up");
    if (!good || !sync_ok("gate_up")) return false;
    bool eq = true, gap = true;
    for (uint32_t r = 0; r < R; ++r) {
        eq = eq && same(ref.p + size_t(r) * N, out.p + size_t(r) * ldo, size_t(N) * 2u);
        for (uint32_t c = N; c < ldo; ++c) gap = gap && out.p[size_t(r) * ldo + c] == 0xA5A5u;
    }
    *ok = eq && gap;
    return true;
}

void test_gate_up(uint32_t R, uint32_t N, uint32_t K, uint32_t T, uint32_t ldo_pad, bool nonfinite) {
    bool ok = false;
    if (!gate_up_case(R, N, K, T, ldo_pad, nonfinite, &ok)) return;
    report(ok, "gate_up_swiglu R %2u N %u K %u T%u ldo+%u%s == gemm + gemm + mg_swiglu_exact (bitwise)", R, N, K, T,
           ldo_pad, nonfinite ? " +nonfinite" : "");
}

// Randomized gate_up property (Wave G8b BNW 32: 16 columns / CTA; BM 16 warp ring, BM 32 / 64 CTA ring): every
// R = 1..64 once per T, each with a random N (partial last CTA: N % 16 != 0, mostly odd => N % 2 != 0 and a lone last
// column; plus edge widths 1 / 2 / 7 / 8 / 15 / 16 / 17 / 24 / 31 / 33 / 1000 / 1001), random K = 64 nk with nk 1..11
// (odd nk and nk % 4 != 0 => partial last group on both rings), random ldo pad 0 / 1 / 3 / 6 (odd ldo => out_pair 0:
// scalar stores), edge rows (+ non-finite rows for 1 / 3 of the cases). Deterministic (g_rng).
void test_gate_up_random(uint32_t T) {
    static const uint32_t kEdgeN[] = {1u, 2u, 7u, 8u, 15u, 16u, 17u, 24u, 31u, 33u, 1000u, 1001u};
    static const uint32_t kPad[]   = {0u, 1u, 3u, 6u};
    constexpr uint32_t    kNEdge   = sizeof(kEdgeN) / sizeof(kEdgeN[0]);
    uint32_t              ran = 0, pass = 0, odd_n = 0, odd_ldo = 0;
    char                  first_fail[128] = "none";
    for (uint32_t R = 1; R <= kMgVerifyMxf4MaxRows; ++R) {
        const uint32_t N   = g_rng.below(3) == 0u ? kEdgeN[g_rng.below(kNEdge)] : 1u + 2u * g_rng.below(700u);
        const uint32_t K   = 64u * (1u + g_rng.below(11u));
        const uint32_t pad = kPad[g_rng.below(4u)];
        const bool     nf  = g_rng.below(3) == 0u;
        bool           ok  = false;
        if (!gate_up_case(R, N, K, T, pad, nf, &ok)) return;
        ++ran;
        odd_n += (N & 1u) != 0u ? 1u : 0u;
        odd_ldo += ((N + pad) & 1u) != 0u ? 1u : 0u;
        if (ok) {
            ++pass;
        } else if (pass + 1u == ran) {  // first failure only
            std::snprintf(first_fail, sizeof(first_fail), "R %u N %u K %u ldo+%u%s", R, N, K, pad, nf ? " +nonfinite" : "");
        }
    }
    report(ran == kMgVerifyMxf4MaxRows && pass == ran,
           "gate_up_swiglu randomized T%u: R 1..64 x random partial / odd N (%u odd), K 64..704, ldo pad 0/1/3/6 (%u odd "
           "ldo): %u / %u bitwise == gemm + gemm + mg_swiglu_exact (first failure: %s)",
           T, odd_n, odd_ldo, pass, ran, first_fail);
}

void test_lm_head(uint32_t R, uint32_t N, uint32_t K, uint32_t T, float ss, int32_t vocab_offset) {
    HW w(N, K, ss);
    for (uint32_t c = N / 2u; c < N; ++c) w.copy_row(c, c - N / 2u);  // exact ties: lower id must win
    DBuf<uint16_t> x(size_t(R) * K);
    fill_x(x.p, R, K, true, true);
    QRows q(R, K);
    if (!q.quant(x.p, R, K, T)) return;
    DBuf<float>   logits(size_t(R) * N);
    DBuf<int32_t> rid(R), oid(R);
    DBuf<float>   rval(R), oval(R);
    DBuf<uint8_t> ws(mg_verify_mxf4_lm_head_workspace_bytes(N, R));
    bool good = st_ok(mg_nvfp4_prefill_mxf4_gemm(g_s, q.a, w.v, logits.p, DType::F32), "gemm lm_head") &&
                st_ok(mg_argmax_exact(g_s, logits.p, DType::F32, rid.p, rval.p, R, N, vocab_offset), "argmax exact") &&
                st_ok(mg_verify_mxf4_lm_head_argmax(g_s, q.a, w.v, oid.p, oval.p, vocab_offset, ws.p, ws.bytes()),
                      "verify lm_head");
    if (!good || !sync_ok("lm_head")) return;
    uint32_t nan_rows = 0;
    for (uint32_t r = 0; r < R; ++r) nan_rows += std::isnan(rval.p[r]) ? 1u : 0u;
    report(same(rid.p, oid.p, rid.bytes()) && same(rval.p, oval.p, rval.bytes()),
           "lm_head+argmax R %2u N %u K %u T%u ss %+.2f off %d == gemm F32 + mg_argmax_exact (ids + value bits; %u NaN "
           "rows)",
           R, N, K, T, double(ss), vocab_offset, nan_rows);
}

// Rows of R-row calls (each on its own quantized prefix of the same activations) == rows of the R = 64 call.
void test_rows_exact(uint32_t T) {
    constexpr uint32_t K = 1024, N = 296, NV = 999;
    HW                 w(N, K, 0.8f), wu(N, K, 1.1f), wl(NV, K, 1.0f), wk(40, K, 1.5f);
    DBuf<uint16_t>     x(size_t(64) * K);
    fill_x(x.p, 64, K, true, true);
    struct Out {
        std::unique_ptr<DBuf<float>>    lin;
        std::unique_ptr<DBuf<uint16_t>> sw, q, k;
        std::unique_ptr<DBuf<int32_t>>  id;
        std::unique_ptr<DBuf<float>>    val;
    };
    const uint32_t Rs[] = {64, 1, 16, 31, 17, 33};
    Out            o64{};
    for (uint32_t R : Rs) {
        QRows q(R, K);
        if (!q.quant(x.p, R, K, T)) return;
        Out o{};
        o.lin = std::make_unique<DBuf<float>>(size_t(R) * N);
        o.sw  = std::make_unique<DBuf<uint16_t>>(size_t(R) * N);
        o.q   = std::make_unique<DBuf<uint16_t>>(size_t(R) * N);
        o.k   = std::make_unique<DBuf<uint16_t>>(size_t(R) * 40u);
        o.id  = std::make_unique<DBuf<int32_t>>(R);
        o.val = std::make_unique<DBuf<float>>(R);
        DBuf<uint16_t> vtmp(size_t(R) * 40u), gtmp(size_t(R) * N);
        DBuf<uint8_t>  ws(mg_verify_mxf4_lm_head_workspace_bytes(NV, R));
        bool good = st_ok(mg_verify_mxf4_linear(g_s, q.a, w.v, o.lin->p, DType::F32), "rows-exact linear") &&
                    st_ok(mg_verify_mxf4_gate_up_swiglu(g_s, q.a, w.v, wu.v, o.sw->p), "rows-exact gate_up") &&
                    st_ok(mg_verify_mxf4_qkvg(g_s, q.a, w.v, wk.v, wk.v, wu.v, o.q->p, o.k->p, vtmp.p, gtmp.p),
                          "rows-exact qkvg") &&
                    st_ok(mg_verify_mxf4_lm_head_argmax(g_s, q.a, wl.v, o.id->p, o.val->p, 7, ws.p, ws.bytes()),
                          "rows-exact lm_head");
        if (!good || !sync_ok("rows-exact")) return;
        if (R == 64u) {
            o64 = std::move(o);
            continue;
        }
        const bool eq = same(o.lin->p, o64.lin->p, o.lin->bytes()) && same(o.sw->p, o64.sw->p, o.sw->bytes()) &&
                        same(o.q->p, o64.q->p, o.q->bytes()) && same(o.k->p, o64.k->p, o.k->bytes()) &&
                        same(o.id->p, o64.id->p, o.id->bytes()) && same(o.val->p, o64.val->p, o.val->bytes());
        report(eq, "rows-exact T%u: R %2u rows == R 64 rows (linear F32, gate_up, qkvg, lm_head ids + values; memcmp)", T, R);
    }
}

// =====================================================================================================================
// GPU: guards, resource audit, occupancy
// =====================================================================================================================
void test_guards() {
    constexpr uint32_t K = 256, N = 64;
    HW                 w(N, K, 1.0f), w2(N + 8u, K, 1.0f), wk(N, 2u * K, 1.0f);
    DBuf<uint16_t>     x(size_t(65) * K);
    fill_x(x.p, 65, K, false, false);
    QRows q65(65, K), q8(8, K);
    if (!q65.quant(x.p, 65, K, 2) || !q8.quant(x.p, 8, K, 2)) return;
    DBuf<uint16_t> out(size_t(65) * (N + 8u));
    DBuf<uint8_t>  ws(mg_verify_mxf4_lm_head_workspace_bytes(N, 64));
    DBuf<int32_t>  ids(65);
    out.canary();
    ids.canary();
    const Status s1 = mg_verify_mxf4_linear(g_s, q65.a, w.v, out.p, DType::BF16);
    const Status s2 = mg_verify_mxf4_linear(g_s, q8.a, wk.v, out.p, DType::BF16);           // k mismatch
    const Status s3 = mg_verify_mxf4_linear(g_s, q8.a, w.v, out.p, DType::BF16, N - 1u);    // ldo < n
    const Status s4 = mg_verify_mxf4_linear(g_s, q8.a, w.v, out.p, DType::F16);             // dtype
    const Status s5 = mg_verify_mxf4_gate_up_swiglu(g_s, q8.a, w.v, w2.v, out.p);           // n mismatch
    const Status s6 = mg_verify_mxf4_lm_head_argmax(g_s, q8.a, w.v, ids.p, nullptr, 0, ws.p, 8u);  // ws too small
    const Status s7 = mg_verify_mxf4_lm_head_argmax(g_s, q8.a, w.v, ids.p, nullptr, -1, ws.p, ws.bytes());
    MgMxf4Rows   bad_layout = q8.a;
    bad_layout.layout.q_row_bytes += 16u;
    const Status s8 = mg_verify_mxf4_linear(g_s, bad_layout, w.v, out.p, DType::BF16);
    const Status s9 = mg_verify_mxf4_linear(g_s, q8.a, w.v, out.p + 1, DType::F32);         // misaligned F32
    MgNvfp4Weight wn = w.v;
    wn.w             = nullptr;
    const Status s10 = mg_verify_mxf4_qkvg(g_s, q8.a, w.v, wn, w.v, w.v, out.p, out.p + 1024, out.p + 2048, out.p + 3072);
    const Status s11 = mg_verify_mxf4_qkvg(g_s, q8.a, w.v, w.v, w.v, w.v, out.p, out.p + 8, out.p + 1024, out.p + 2048);
    if (!sync_ok("guards")) return;
    bool untouched = true;
    for (size_t i = 0; i < out.n; ++i) untouched = untouched && out.p[i] == 0xA5A5u;
    for (size_t i = 0; i < ids.n; ++i) untouched = untouched && uint32_t(ids.p[i]) == 0xA5A5A5A5u;
    report(!s1.ok() && !s2.ok() && !s3.ok() && !s4.ok() && !s5.ok() && !s6.ok() && !s7.ok() && !s8.ok() && !s9.ok() &&
               !s10.ok() && !s11.ok() && untouched,
           "guards: R 65 / k mismatch / ldo < n / dtype / gate-up n mismatch / small workspace / negative offset / bad "
           "layout / misaligned out / null weight / overlapping outputs rejected, nothing written");
    MgMxf4Rows empty = q8.a;
    empty.layout.rows = 0;
    report(mg_verify_mxf4_linear(g_s, empty, w.v, nullptr, DType::BF16).ok(), "rows == 0 => Ok no-op");
}

void test_attrs() {
    uint32_t     ml = 99, mr = 0, nk = 0, ms = 0;
    const Status st = mg_verify_mxf4_kernel_attrs_for_test(&ml, &mr, &nk, &ms);
    report(st.ok() && ml == 0u && nk == kMgVerifyMxf4NumKernels && ms <= kMgVerifyMxf4StaticSmemMax,
           "resource audit: %u kernels, max localSizeBytes %u (STACK:0 LOCAL:0), max regs %u, max static SMEM %u B", nk,
           ml, mr, ms);
    const char*           names[4] = {"store (linear)", "gate_up_swiglu", "lm_head_argmax", "qkvg"};
    const MgVerifyMxf4Op  ops[4]   = {MgVerifyMxf4Op::Store, MgVerifyMxf4Op::GateUpSwiglu, MgVerifyMxf4Op::LmHeadArgmax,
                                      MgVerifyMxf4Op::Qkvg};
    bool                  occ_ok   = true;
    for (uint32_t o = 0; o < 4; ++o) {
        for (uint32_t T = 1; T <= 2; ++T) {
            for (uint32_t R : {16u, 32u, 64u}) {
                uint32_t ctas = 0, regs = 0, smem = 0;
                if (!st_ok(mg_verify_mxf4_occupancy_for_test(ops[o], R, T, false, &ctas, &regs, &smem), "occupancy")) {
                    occ_ok = false;
                    continue;
                }
                const uint32_t bm = mg_verify_mxf4_bm(R);
                const uint32_t mc = mg_verify_mxf4_min_ctas(ops[o], bm, T);
                std::printf("    %-20s T%u BM %2u (%s ring): %u CTAs / SM (min %u), %3u regs, %5u B SMEM\n", names[o], T,
                            bm, mg_verify_mxf4_cta_ring(ops[o], bm, T) ? "CTA " : "warp", ctas, mc, regs, smem);
                occ_ok = occ_ok && ctas >= mc && smem == mg_verify_mxf4_smem_bytes(ops[o], bm, T);
            }
        }
    }
    report(occ_ok, "occupancy >= __launch_bounds__ minimum and static SMEM == header arithmetic for every (op, BM, T)");
}

// =====================================================================================================================
// Micro-benchmark: MG-1.5 TP=2 verify shapes
// =====================================================================================================================
__global__ void mg_test_verify_fill_kernel(uint8_t* p, uint64_t n, uint64_t seed, uint32_t scales) {
    for (uint64_t i = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += uint64_t(gridDim.x) * blockDim.x) {
        uint64_t z = seed + i * 0x9E3779B97F4A7C15ULL;
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        p[i] = scales != 0u ? uint8_t(0x28u + (z % 0x28u)) : uint8_t(z & 0xFFu);
    }
}

// Device-resident weight with `copies` rotated replicas (>= 64 MiB total => never L2-resident across iterations).
struct DevW {
    std::vector<uint8_t*> q, s;
    uint32_t              n = 0, k = 0;
    DevW(uint32_t N, uint32_t K, uint64_t seed) : n(N), k(K) {
        const uint64_t qb = uint64_t(N) * K / 2u, sbb = uint64_t(N) * K / 16u;
        const uint64_t cp = std::min<uint64_t>(10u, std::max<uint64_t>(1u, (64ull << 20) / (qb + sbb) + 1u));
        for (uint64_t c = 0; c < cp; ++c) {
            uint8_t *pq = nullptr, *ps = nullptr;
            if (cudaMalloc(reinterpret_cast<void**>(&pq), qb) != cudaSuccess ||
                cudaMalloc(reinterpret_cast<void**>(&ps), sbb) != cudaSuccess) {
                std::printf("cudaMalloc failed (bench weights)\n");
                std::exit(1);
            }
            mg_test_verify_fill_kernel<<<1024, 256, 0, g_s>>>(pq, qb, seed + c * 7919u, 0u);
            mg_test_verify_fill_kernel<<<1024, 256, 0, g_s>>>(ps, sbb, seed + c * 7919u + 1u, 1u);
            q.push_back(pq);
            s.push_back(ps);
        }
    }
    ~DevW() {
        for (uint8_t* p : q) (void)cudaFree(p);
        for (uint8_t* p : s) (void)cudaFree(p);
    }
    DevW(const DevW&)            = delete;
    DevW& operator=(const DevW&) = delete;
    MgNvfp4Weight v(size_t i, float ss = 0.5f) const {
        MgNvfp4Weight w{};
        w.w            = q[i % q.size()];
        w.s_block      = s[i % s.size()];
        w.scalar_scale = ss;
        w.n            = n;
        w.k            = k;
        return w;
    }
    size_t   copies() const { return q.size(); }
    uint64_t bytes() const { return uint64_t(n) * k / 2u + uint64_t(n) * k / 16u; }
};

struct Timer {
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    Timer() {
        (void)cudaEventCreate(&e0);
        (void)cudaEventCreate(&e1);
    }
    ~Timer() {
        (void)cudaEventDestroy(e0);
        (void)cudaEventDestroy(e1);
    }
    template <class F>
    double ms(int iters, F&& fn) {
        for (int i = 0; i < 3; ++i) fn(i);
        (void)cudaEventRecord(e0, g_s);
        for (int i = 0; i < iters; ++i) fn(i + 3);
        (void)cudaEventRecord(e1, g_s);
        float t = 0.0f;
        if (cudaEventSynchronize(e1) != cudaSuccess || cudaEventElapsedTime(&t, e0, e1) != cudaSuccess) return -1.0;
        return double(t) / iters;
    }
};

enum class Shape { Qkvg, OProj, GateUp, Down, LmHead };

void bench_shape(Shape sh, Timer& tm) {
    const char* name = sh == Shape::Qkvg ? "qkvg" : sh == Shape::OProj ? "o_proj" : sh == Shape::GateUp ? "gate_up_swiglu"
                                                                         : sh == Shape::Down ? "mlp_down" : "lm_head+argmax";
    const uint32_t K = sh == Shape::OProj ? 2048u : (sh == Shape::Down ? kMgInterSize / 2u : kMgHiddenSize);
    std::vector<std::unique_ptr<DevW>> ws;
    if (sh == Shape::Qkvg) {
        ws.push_back(std::make_unique<DevW>(2048u, K, 11u));
        ws.push_back(std::make_unique<DevW>(128u, K, 12u));
        ws.push_back(std::make_unique<DevW>(128u, K, 13u));
        ws.push_back(std::make_unique<DevW>(2048u, K, 14u));
    } else if (sh == Shape::GateUp) {
        ws.push_back(std::make_unique<DevW>(kMgInterSize / 2u, K, 21u));
        ws.push_back(std::make_unique<DevW>(kMgInterSize / 2u, K, 22u));
    } else if (sh == Shape::LmHead) {
        ws.push_back(std::make_unique<DevW>(kMgVocabSize / 2u, K, 31u));
    } else {
        ws.push_back(std::make_unique<DevW>(kMgHiddenSize, K, sh == Shape::OProj ? 41u : 51u));
    }
    uint64_t wbytes = 0, ntot = 0;
    for (auto& w : ws) {
        wbytes += w->bytes();
        ntot += w->n;
    }
    const size_t   cps = ws[0]->copies();
    const uint32_t N0  = ws[0]->n;
    DBuf<uint16_t> x(size_t(64) * K);
    fill_x(x.p, 64, K, false, false);
    QRows          q(64, K);
    DBuf<uint16_t> o16(size_t(64) * ntot * 2u), r16(size_t(64) * ntot * 2u), t16(size_t(64) * ntot * 2u);
    DBuf<float>    f32(sh == Shape::LmHead ? size_t(64) * N0 : 1u);
    DBuf<int32_t>  ids(64), rids(64);
    DBuf<float>    vals(64), rvals(64);
    DBuf<uint8_t>  wsp(std::max(mg_verify_mxf4_lm_head_workspace_bytes(N0, 64), mg_nvfp4_lm_head_argmax_workspace_bytes(N0, 64)));
    if (!sync_ok("bench setup")) return;
    const int iters = sh == Shape::LmHead ? 10 : 30;
    uint16_t* const ob[4] = {o16.p, o16.p + 64 * 2048, o16.p + 64 * (2048 + 128), o16.p + 64 * (2048 + 256)};
    uint16_t* const rb[4] = {r16.p, r16.p + 64 * 2048, r16.p + 64 * (2048 + 128), r16.p + 64 * (2048 + 256)};

    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t R : {1u, 16u, 31u, 32u, 64u}) {
            if (!q.quant(x.p, R, K, T) || !sync_ok("bench quant")) return;
            const MgMxf4Rows a = q.a;
            Status           st = Status::Ok();
            auto keep = [&](const Status& s) {
                if (st.ok() && !s.ok()) st = s;
            };
            auto verify = [&](int it) {
                const size_t i = size_t(it);
                switch (sh) {
                    case Shape::Qkvg:
                        keep(mg_verify_mxf4_qkvg(g_s, a, ws[0]->v(i), ws[1]->v(i), ws[2]->v(i), ws[3]->v(i), ob[0], ob[1],
                                                 ob[2], ob[3]));
                        break;
                    case Shape::GateUp: keep(mg_verify_mxf4_gate_up_swiglu(g_s, a, ws[0]->v(i), ws[1]->v(i, 0.7f), o16.p)); break;
                    case Shape::LmHead:
                        keep(mg_verify_mxf4_lm_head_argmax(g_s, a, ws[0]->v(i), ids.p, vals.p, 0, wsp.p, wsp.bytes()));
                        break;
                    default: keep(mg_verify_mxf4_linear(g_s, a, ws[0]->v(i), o16.p, DType::BF16)); break;
                }
            };
            auto prefill = [&](int it) {
                const size_t i = size_t(it);
                switch (sh) {
                    case Shape::Qkvg:
                        for (uint32_t s = 0; s < 4; ++s) keep(mg_nvfp4_prefill_mxf4_gemm(g_s, a, ws[s]->v(i), rb[s], DType::BF16));
                        break;
                    case Shape::GateUp:
                        keep(mg_nvfp4_prefill_mxf4_gemm(g_s, a, ws[0]->v(i), r16.p, DType::BF16));
                        keep(mg_nvfp4_prefill_mxf4_gemm(g_s, a, ws[1]->v(i, 0.7f), t16.p, DType::BF16));
                        keep(mg_swiglu_exact(g_s, r16.p, t16.p, r16.p, R, N0));
                        break;
                    case Shape::LmHead:
                        keep(mg_nvfp4_prefill_mxf4_gemm(g_s, a, ws[0]->v(i), f32.p, DType::F32));
                        keep(mg_argmax_exact(g_s, f32.p, DType::F32, rids.p, rvals.p, R, N0, 0));
                        break;
                    default: keep(mg_nvfp4_prefill_mxf4_gemm(g_s, a, ws[0]->v(i), r16.p, DType::BF16)); break;
                }
            };
            auto w4a16 = [&](int it) {
                const size_t i = size_t(it);
                switch (sh) {
                    case Shape::Qkvg:
                        keep(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, ws[0]->v(i), ws[1]->v(i), ws[2]->v(i), ws[3]->v(i), rb[0],
                                                     rb[1], rb[2], rb[3], R));
                        break;
                    case Shape::GateUp:
                        keep(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, ws[0]->v(i), ws[1]->v(i, 0.7f), t16.p, R));
                        break;
                    case Shape::LmHead:
                        keep(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, ws[0]->v(i), rids.p, rvals.p, R, 0, wsp.p,
                                                               wsp.bytes()));
                        break;
                    default: keep(mg_nvfp4_w4a16_single_mma(g_s, x.p, ws[0]->v(i), t16.p, DType::BF16, R)); break;
                }
            };
            // Bitwise check of this real shape at R = 31 (verify vs prefill reference on copy 0).
            if (R == 31u) {
                verify(0);
                prefill(0);
                if (!sync_ok("bench check")) return;
                bool eq = false;
                if (sh == Shape::Qkvg) {
                    eq = same(o16.p, r16.p, size_t(R) * 2048u * 2u) && same(ob[1], rb[1], size_t(R) * 128u * 2u) &&
                         same(ob[2], rb[2], size_t(R) * 128u * 2u) && same(ob[3], rb[3], size_t(R) * 2048u * 2u);
                } else if (sh == Shape::LmHead) {
                    eq = same(ids.p, rids.p, size_t(R) * 4u) && same(vals.p, rvals.p, size_t(R) * 4u);
                } else {
                    eq = same(o16.p, r16.p, size_t(R) * N0 * 2u);
                }
                report(st.ok() && eq, "TP=2 %s T%u R 31: verify == prefill reference (bitwise)", name, T);
            }
            const double tq = tm.ms(iters, [&](int) {
                keep(mg_nvfp4_prefill_mxf4_quant_rows(g_s, x.p, R, K, T, q.scratch.p, q.scratch.bytes(), &q.a));
            });
            const double tv = tm.ms(iters, verify);
            const double tp = tm.ms(iters, prefill);
            const double tw = T == 1u ? tm.ms(iters, w4a16) : -1.0;  // W4A16 baseline does not depend on T
            if (!st.ok()) {
                report(false, "bench %s T%u R %u: %s", name, T, R, st.message.c_str());
                return;
            }
            if (!sync_ok("bench")) return;
            char wbuf[32];
            if (tw > 0.0) std::snprintf(wbuf, sizeof(wbuf), "%8.4f ms", tw);
            else std::snprintf(wbuf, sizeof(wbuf), "%11s", "(T1 row)");
            std::printf("    %-15s T%u R %2u | verify %8.4f ms (%6.1f GB/s) | prefill-gemm %8.4f ms | w4a16 %s | quant "
                        "%7.4f ms | x%zu copies\n",
                        name, T, R, tv, double(wbytes) / (tv * 1.0e6), tp, wbuf, tq, cps);
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = true;
    for (int i = 1; i < argc; ++i)
        if (std::strcmp(argv[i], "--no-bench") == 0) do_bench = false;
    std::printf("=== stator Muse-Glimmer MXF4 verify (tests/muse_glimmer/test_mg_verify_mxf4) ===\n");
    test_cpu();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (!mg_nvfp4_prefill_mxf4_device_ok()) {
        std::printf("\nSKIP: device < sm_120 (no mxf4nvf4 mma.sync) -- GPU tests not run\n");
        print_summary();
        return g_failures != 0 ? 1 : 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        report(false, "cudaStreamCreate failed");
        print_summary();
        return 1;
    }

    section("linear == prefill MXF4 GEMM (bitwise)");
    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t R : {1u, 5u, 16u, 17u, 31u, 32u, 33u, 64u}) {
            test_linear(R, 200, 512, T, false, 0, false, false);  // N % 32 != 0 (partial CTA)
            test_linear(R, 1037, 2048, T, true, 3, R >= 3u, false);  // N % 8 != 0, F32, ldo gap, non-finite rows
        }
        test_linear(31, 6656, 2048, T, false, 0, false, false);  // TP=2 o_proj
        test_linear(64, 136, 9984, T, true, 0, true, true);      // TP=2 mlp_down K, subnormal weight scales
        test_linear(7, 64, 64, T, false, 1, false, false);       // smallest K
        test_linear(33, 200, 320, T, true, 0, false, false);     // BM 64 CTA ring: odd nk (partial last group)
        test_linear(20, 72, 64, T, false, 0, false, false);      // BM 32 CTA ring: nk 1 (single partial group)
        test_linear(20, 200, 320, T, true, 0, true, false);      // BM 32 CTA ring: odd nk, F32, non-finite rows
        test_linear(31, kMgHiddenSize, kMgInterSize / 2u, T, false, 0, false, false);  // TP=2 mlp_down (BM 32)
    }

    section("qkvg == 4 x prefill MXF4 GEMM (bitwise)");
    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t R : {1u, 16u, 31u, 64u}) test_qkvg(R, 200, 40, 24, 136, 512, T);
        test_qkvg(31, 2048, 128, 128, 2048, kMgHiddenSize, T);  // MG-1.5 TP=2
        test_qkvg(20, 72, 8, 16, 40, 320, T);                   // BM 32 warp ring: odd nk (partial last group)
    }

    section("gate_up_swiglu == 2 x prefill GEMM + mg_swiglu_exact (bitwise)");
    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t R : {1u, 16u, 31u, 64u}) test_gate_up(R, 1000, 1024, T, R == 31u ? 6u : 0u, R >= 16u);
        test_gate_up(17, 9984, 256, T, 0, false);   // TP=2 I_local columns (BM 32 CTA ring, 624 CTAs)
        test_gate_up(32, 9984, 6656, T, 0, false);  // TP=2 gate_up shape at R 32 (BM 32 CTA ring, nk 104)
        test_gate_up(20, 1001, 320, T, 1, true);    // BM 32 CTA ring: odd N, odd nk (partial group), odd ldo
        test_gate_up(5, 1001, 320, T, 1, true);     // BM 16 warp ring: odd N, nk % 4 != 0, odd ldo
        test_gate_up(40, 17, 64, T, 3, true);       // BM 64 CTA ring: 2 CTAs (16 + 1 column), nk 1
        test_gate_up_random(T);
    }

    section("lm_head + argmax == prefill GEMM F32 + mg_argmax_exact (ids + value bits)");
    for (uint32_t T = 1; T <= 2; ++T) {
        for (uint32_t R : {1u, 17u, 31u, 64u}) test_lm_head(R, 1037, 512, T, 0.75f, 12345);
        test_lm_head(31, 64, 256, T, -0.5f, 0);        // single CTA, negative scale (-0 logits on the zero row)
        test_lm_head(8, 4096 + 13, 1024, T, 1.0f, 101024);  // TP=2 rank-1 style offset
    }

    section("strict rows-exact (R = 1 / 16 / 17 / 31 / 33 rows == R = 64 rows, memcmp)");
    test_rows_exact(1);
    test_rows_exact(2);

    section("guards, resource audit, occupancy");
    test_guards();
    test_attrs();

    if (do_bench) {
        section("micro-benchmark: MG-1.5 TP=2 verify shapes (ms / call; GB/s = weight bytes / time)");
        Timer tm;
        for (Shape sh : {Shape::Qkvg, Shape::OProj, Shape::GateUp, Shape::Down, Shape::LmHead}) bench_shape(sh, tm);
    }

    (void)cudaStreamDestroy(g_s);
    print_summary();
    return g_failures != 0 ? 1 : 0;
}
