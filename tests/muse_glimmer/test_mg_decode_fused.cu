// tests/muse_glimmer/test_mg_decode_fused.cu — fused decode / verify W4A16 kernels (mg_decode_fused_mma.cu) against
// the unfused reference chain (mg_nvfp4_w4a16_r16_mma, mg_swiglu_exact, mg_argmax_exact) — all BITWISE (memcmp) —
// plus a micro-benchmark on the TP = 1 / TP = 2 Muse-Glimmer-1.5 decode shapes.
//
//   The reference "r16" below is mg_nvfp4_w4a16_r16_mma run in passes of <= 16 rows (single m16 tile only), so every
//   R = 17..32 check (dual-m16 pass) and R = 33..64 check (quad-m16 kM64 pass, weights streamed once) is against an
//   independent <= 4-chunk reference; the direct r16 call at R = 17..64 (its own dual / quad-m16 path) is checked
//   against it too.
//   * mg_nvfp4_w4a16_single_mma == r16 (BF16 / F32, ldo / ldx padding, every tiling incl. K % 128 tails, rows 133 =
//     64 + 64 + 5 passes vs 16-row passes); R-row == 1-row for R in {1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 32, 33, 46, 48,
//     60, 61, 64}
//   * block scales: coalesced uint2 + quad-transpose path (K % 128 == 0, 8-byte aligned s_block) == per-lane u16
//     fallback (the same scale bytes at a 2 / 4-byte aligned address) for r16, single, qkvg, gate_up_swiglu, lm_head
//   * mg_nvfp4_qkvg_w4a16_mma == 4 x r16 (TP = 1: 4096 / 256, TP = 2: 2048 / 128, small odd shapes); R-row == 1-row
//   * mg_nvfp4_gate_up_swiglu_w4a16_mma == r16(gate) -> r16(up) -> mg_swiglu_exact (ldo padding untouched); R-row ==
//     1-row; the SwiGLU epilogue == mg_swiglu_exact EXHAUSTIVELY over all 65536 BF16 gate values x 8 up values
//   * mg_nvfp4_lm_head_argmax_w4a16_mma ids AND value bits == mg_argmax_exact(r16 F32 logits): random rows, injected
//     exact ties (duplicated hot weight rows straddling CTA / n8 boundaries -> lowest id), NaN-scale rows (ignored),
//     all-NaN rows (id vocab_offset, NaN), all-zero rows (+-0 ties), every tiling (K split 8 / 4 / 2 / 1),
//     vocab_offset; R-row == 1-row
//   * guards (rows 0 no-op, Unsupported / InvalidArgument codes, nothing enqueued), resource audit (LOCAL 0; per
//     dual-m16 kernel regs / localSizeBytes / resident CTAs per SM vs its __launch_bounds__, [MG_W4F_M32_2CTA=v])
//   * micro-benchmark (informational): fused vs unfused at R = 1, 16, 32, 46, 61 and 64 on TP = 1 and TP = 2 shapes
//     (ms, GB/s), R = 32 single-pass vs two 16-row passes, R > 32 single kM64 pass vs a 32 + (R - 32) split, and the
//     +ms cost of R = 46 / 61 / 64 over R = 32 for qkvg, o_proj, gate_up_swiglu, mlp_down and lm_head+argmax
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
#include <string>
#include <utility>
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
Rng g_rng{0x6D6744656346ULL};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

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

const uint32_t kRs[] = {1u, 2u, 3u, 7u, 8u, 9u, 15u, 16u, 17u, 24u, 32u, 33u, 46u, 48u, 60u, 61u, 64u};
constexpr uint32_t kXRows = kMgW4fPassRows;  // 64: rows of every x / output test buffer
constexpr uint32_t kR32   = 2u * kMgMaxRows;  // 32: the dual-m16 pass (bench baseline row count)

// Reference: mg_nvfp4_w4a16_r16_mma in passes of <= 16 rows (single m16 tile only, never the dual-m16 path).
Status r16_by16(const uint16_t* x, const MgNvfp4Weight& w, void* out, DType dt, uint32_t R, uint32_t ldo = 0,
                uint32_t ldx = 0) {
    const uint32_t lo = ldo == 0u ? w.n : ldo;
    const uint32_t lx = ldx == 0u ? w.k : ldx;
    const size_t   es = dt == DType::F32 ? 4u : 2u;
    for (uint32_t r0 = 0; r0 < R; r0 += kMgMaxRows) {
        const uint32_t n = std::min(kMgMaxRows, R - r0);
        const Status   s = mg_nvfp4_w4a16_r16_mma(g_s, x + size_t(r0) * lx, w, static_cast<uint8_t*>(out) +
                                                                                 size_t(r0) * lo * es,
                                                  dt, n, ldo, ldx);
        if (!s.ok()) return s;
    }
    return Status::Ok();
}

// Random NVFP4 weight [N, K]: random nibbles, mostly moderate positive E4M3 scales plus edge scales (0, -0,
// subnormal, negative, 448) — never a NaN code unless the test injects one.
struct HostWeight {
    DBuf<uint8_t> w, sb;
    MgNvfp4Weight W{};
    HostWeight(uint32_t N, uint32_t K, float s2) : w(size_t(N) * K / 2u), sb(size_t(N) * K / 16u) {
        for (size_t i = 0; i < w.n; ++i) w.p[i] = uint8_t(g_rng.next());
        static const uint8_t kEdge[] = {0x00u, 0x80u, 0x01u, 0x81u, 0x07u, 0x7Eu, 0xB8u};
        for (size_t i = 0; i < sb.n; ++i)
            sb.p[i] = g_rng.below(16) == 0u ? kEdge[g_rng.below(7)] : uint8_t(0x28u + g_rng.below(0x20));
        W = MgNvfp4Weight{w.p, sb.p, s2, N, K};
    }
};

// x [32, ldx] BF16: gaussian, some +-0, NaN in the ldx padding (never read).
void fill_x(uint16_t* x, uint32_t K, uint32_t ldx, bool positive = false) {
    for (uint32_t r = 0; r < kXRows; ++r)
        for (uint32_t c = 0; c < ldx; ++c) {
            uint16_t v = 0x7FC0u;
            if (c < K) {
                const double z = g_rng.normal();
                v              = g_rng.below(16) == 0u ? (g_rng.below(2) != 0u ? uint16_t(0x8000u) : uint16_t(0u))
                                                      : f2bf(float(positive ? std::fabs(z) : z));
            }
            x[size_t(r) * ldx + c] = v;
        }
}

// =====================================================================================================================
// single
// =====================================================================================================================
void test_single_case(uint32_t N, uint32_t K, uint32_t ldo_pad, uint32_t ldx_pad) {
    const uint32_t ldx = K + ldx_pad, ldo = N + ldo_pad;
    HostWeight     hw(N, K, 0.37f);
    DBuf<uint16_t> x(size_t(kXRows) * ldx);
    fill_x(x.p, K, ldx);
    bool all = true, ones = true, dual = true;
    for (int f32 = 0; f32 < 2; ++f32) {
        const DType    dt = f32 != 0 ? DType::F32 : DType::BF16;
        const uint64_t es = f32 != 0 ? 4u : 2u;
        DBuf<uint8_t>  ref(size_t(kXRows) * ldo * es), got(ref.n), one(ref.n), dir(ref.n);
        for (const uint32_t R : kRs) {
            ref.fill_byte(0xA5u);
            got.fill_byte(0xA5u);
            one.fill_byte(0xA5u);
            dir.fill_byte(0xA5u);
            bool ok = st_ok(r16_by16(x.p, hw.W, ref.p, dt, R, ldo, ldx), "r16 by 16") &&
                      st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, hw.W, dir.p, dt, R, ldo, ldx), "r16") &&
                      st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p, hw.W, got.p, dt, R, ldo, ldx), "single");
            for (uint32_t t = 0; t < R && ok; ++t)
                ok = st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p + size_t(t) * ldx, hw.W, one.p + size_t(t) * ldo * es, dt,
                                                     1, ldo, ldx),
                           "single 1-row");
            if (!ok || !sync_ok("single")) return;
            all  = all && std::memcmp(ref.p, got.p, ref.bytes()) == 0;
            dual = dual && std::memcmp(ref.p, dir.p, ref.bytes()) == 0;
            ones = ones && std::memcmp(got.p, one.p, got.bytes()) == 0;
        }
    }
    report(all && ones && dual,
           "single N %u K %u ldo +%u ldx +%u: == r16 (<= 16-row passes) bitwise (BF16 / F32, padding untouched) %s, "
           "r16 R 17..64 dual / quad-m16 == 16-row r16 passes %s, R-row == 1-row (R <= 64) %s",
           N, K, ldo_pad, ldx_pad, all ? "ok" : "MISMATCH", dual ? "ok" : "MISMATCH", ones ? "ok" : "MISMATCH");
}

void test_single_many_rows() {
    const uint32_t N = 300, K = 256, T = 133;  // 64 + 64 + 5
    HostWeight     hw(N, K, 1.25f);
    DBuf<uint16_t> x(size_t(T) * K);
    for (size_t i = 0; i < x.n; ++i) x.p[i] = f2bf(float(g_rng.normal()));
    DBuf<float> a(size_t(T) * N), b(size_t(T) * N), c(size_t(T) * N);
    const bool  ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, hw.W, a.p, DType::F32, T), "r16 133") &&
                    st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p, hw.W, b.p, DType::F32, T), "single 133") &&
                    st_ok(r16_by16(x.p, hw.W, c.p, DType::F32, T), "r16 by 16 133") && sync_ok("single 133");
    if (ok)
        report(std::memcmp(a.p, b.p, a.bytes()) == 0 && std::memcmp(a.p, c.p, a.bytes()) == 0,
               "rows 133: single (64 + 64 + 5) == r16 (64 + 64 + 5) == r16 (8 x 16 + 5) bitwise");
}

// =====================================================================================================================
// Block-scale load paths: coalesced uint2 + quad transpose (K % 128 == 0, 8-byte aligned s_block) vs the per-lane u16
// fallback (identical scale bytes copied to s_block + sb_off, sb_off % 8 != 0). Every launcher, BITWISE.
// =====================================================================================================================
void test_scale_paths(uint32_t N, uint32_t K, uint32_t sb_off) {
    HostWeight    hw(N, K, 0.9f), hu(N, K, 0.4f);
    DBuf<uint8_t> sw2(hw.sb.n + 16u), su2(hu.sb.n + 16u);
    std::memcpy(sw2.p + sb_off, hw.sb.p, hw.sb.n);
    std::memcpy(su2.p + sb_off, hu.sb.p, hu.sb.n);
    MgNvfp4Weight w2 = hw.W;
    MgNvfp4Weight u2 = hu.W;
    w2.s_block       = sw2.p + sb_off;
    u2.s_block       = su2.p + sb_off;
    DBuf<uint16_t> x(size_t(kXRows) * K);
    fill_x(x.p, K, K);
    const uint64_t wsb = mg_nvfp4_lm_head_argmax_workspace_bytes(N, kXRows);
    DBuf<uint8_t>  ws(wsb);
    DBuf<float>    fa(size_t(kXRows) * N), fb(fa.n);
    DBuf<uint16_t> ha(size_t(kXRows) * N * 4u), hb(ha.n);
    DBuf<int32_t>  ia(kXRows), ib(kXRows);
    DBuf<float>    va(kXRows), vb(kXRows);
    const uint32_t Rs[] = {1u, 5u, 16u, 17u, 32u, 33u, 48u, 61u, 64u};
    bool           r16 = true, sgl = true, qkvg = true, swi = true, lmh = true, ok = true;
    for (const uint32_t R : Rs) {
        const size_t o = size_t(kXRows) * N;  // qkvg output slot stride
        fa.fill_byte(0x11u);
        fb.fill_byte(0x22u);
        ok = st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, hw.W, fa.p, DType::F32, R), "r16 s8") &&
             st_ok(mg_nvfp4_w4a16_r16_mma(g_s, x.p, w2, fb.p, DType::F32, R), "r16 u16") && sync_ok("scale r16");
        if (!ok) break;
        r16 = r16 && std::memcmp(fa.p, fb.p, size_t(R) * N * 4u) == 0;
        fa.fill_byte(0x11u);
        fb.fill_byte(0x22u);
        ok = st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p, hw.W, fa.p, DType::F32, R), "single s8") &&
             st_ok(mg_nvfp4_w4a16_single_mma(g_s, x.p, w2, fb.p, DType::F32, R), "single u16") &&
             sync_ok("scale single");
        if (!ok) break;
        sgl = sgl && std::memcmp(fa.p, fb.p, size_t(R) * N * 4u) == 0;
        ha.fill_byte(0x11u);
        hb.fill_byte(0x22u);
        ok = st_ok(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, hw.W, hu.W, hu.W, hw.W, ha.p, ha.p + o, ha.p + 2u * o,
                                           ha.p + 3u * o, R),
                   "qkvg s8") &&
             st_ok(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, w2, u2, u2, w2, hb.p, hb.p + o, hb.p + 2u * o, hb.p + 3u * o, R),
                   "qkvg u16") &&
             sync_ok("scale qkvg");
        if (!ok) break;
        for (uint32_t i = 0; i < 4u; ++i)
            qkvg = qkvg && std::memcmp(ha.p + i * o, hb.p + i * o, size_t(R) * N * 2u) == 0;
        ha.fill_byte(0x11u);
        hb.fill_byte(0x22u);
        ok = st_ok(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, hw.W, hu.W, ha.p, R), "swiglu s8") &&
             st_ok(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, w2, u2, hb.p, R), "swiglu u16") &&
             sync_ok("scale swiglu");
        if (!ok) break;
        swi = swi && std::memcmp(ha.p, hb.p, size_t(R) * N * 2u) == 0;
        ia.fill_byte(0x11u);
        ib.fill_byte(0x22u);
        ok = st_ok(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, hw.W, ia.p, va.p, R, 0, ws.p, wsb), "lm_head s8") &&
             st_ok(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, w2, ib.p, vb.p, R, 0, ws.p, wsb), "lm_head u16") &&
             sync_ok("scale lm_head");
        if (!ok) break;
        lmh = lmh && std::memcmp(ia.p, ib.p, size_t(R) * 4u) == 0 && std::memcmp(va.p, vb.p, size_t(R) * 4u) == 0;
    }
    if (ok)
        report(r16 && sgl && qkvg && swi && lmh,
               "scale paths N %u K %u: coalesced uint2 == u16 fallback (s_block +%u) bitwise: r16 %s, single %s, "
               "qkvg %s, gate_up_swiglu %s, lm_head %s (R 1 / 5 / 16 / 17 / 32 / 33 / 48 / 61 / 64)",
               N, K, sb_off, r16 ? "ok" : "MISMATCH", sgl ? "ok" : "MISMATCH", qkvg ? "ok" : "MISMATCH",
               swi ? "ok" : "MISMATCH", lmh ? "ok" : "MISMATCH");
}

// =====================================================================================================================
// qkvg
// =====================================================================================================================
void test_qkvg_case(uint32_t Nq, uint32_t Nkv, uint32_t K, uint32_t ldx_pad) {
    const uint32_t ldx = K + ldx_pad;
    HostWeight     q(Nq, K, 0.5f), k(Nkv, K, 1.5f), v(Nkv, K, 0.75f), gt(Nq, K, 2.0f);
    DBuf<uint16_t> x(size_t(kXRows) * ldx);
    fill_x(x.p, K, ldx);
    const uint32_t  Ns[4] = {Nq, Nkv, Nkv, Nq};
    const HostWeight* ws[4] = {&q, &k, &v, &gt};
    std::vector<DBuf<uint16_t>*> ref, got, one;
    for (uint32_t i = 0; i < 4u; ++i) {
        ref.push_back(new DBuf<uint16_t>(size_t(kXRows) * Ns[i]));
        got.push_back(new DBuf<uint16_t>(size_t(kXRows) * Ns[i]));
        one.push_back(new DBuf<uint16_t>(size_t(kXRows) * Ns[i]));
    }
    bool all = true, ones = true, ok = true;
    for (const uint32_t R : kRs) {
        for (uint32_t i = 0; i < 4u; ++i) {
            ref[i]->fill_byte(0xA5u);
            got[i]->fill_byte(0xA5u);
            one[i]->fill_byte(0xA5u);
            ok = ok && st_ok(r16_by16(x.p, ws[i]->W, ref[i]->p, DType::BF16, R, 0, ldx), "r16 by 16");
        }
        ok = ok && st_ok(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, q.W, k.W, v.W, gt.W, got[0]->p, got[1]->p, got[2]->p,
                                                 got[3]->p, R, ldx),
                         "qkvg");
        for (uint32_t t = 0; t < R && ok; ++t)
            ok = st_ok(mg_nvfp4_qkvg_w4a16_mma(g_s, x.p + size_t(t) * ldx, q.W, k.W, v.W, gt.W,
                                               one[0]->p + size_t(t) * Nq, one[1]->p + size_t(t) * Nkv,
                                               one[2]->p + size_t(t) * Nkv, one[3]->p + size_t(t) * Nq, 1, ldx),
                       "qkvg 1-row");
        if (!ok || !sync_ok("qkvg")) break;
        for (uint32_t i = 0; i < 4u; ++i) {
            all  = all && std::memcmp(ref[i]->p, got[i]->p, ref[i]->bytes()) == 0;
            ones = ones && std::memcmp(got[i]->p, one[i]->p, got[i]->bytes()) == 0;
        }
    }
    for (uint32_t i = 0; i < 4u; ++i) {
        delete ref[i];
        delete got[i];
        delete one[i];
    }
    if (ok)
        report(all && ones,
               "qkvg q/gate %u k/v %u K %u ldx +%u: == 4 x r16 (<= 16-row passes) bitwise %s, R-row == 1-row (R <= 64) "
               "%s",
               Nq, Nkv, K, ldx_pad, all ? "ok" : "MISMATCH", ones ? "ok" : "MISMATCH");
}

// =====================================================================================================================
// gate + up + SwiGLU
// =====================================================================================================================
void test_swiglu_case(uint32_t N, uint32_t K, uint32_t ldo_pad, uint32_t ldx_pad) {
    const uint32_t ldx = K + ldx_pad, ldo = N + ldo_pad;
    HostWeight     wg(N, K, 0.8f), wu(N, K, 0.3f);
    DBuf<uint16_t> x(size_t(kXRows) * ldx);
    fill_x(x.p, K, ldx);
    DBuf<uint16_t> mgp(size_t(kXRows) * N), mup(mgp.n), ref(mgp.n);
    DBuf<uint16_t> got(size_t(kXRows) * ldo), one(got.n);
    bool           all = true, ones = true, pad = true, ok = true;
    for (const uint32_t R : kRs) {
        got.fill_byte(0xA5u);
        one.fill_byte(0xA5u);
        ok = st_ok(r16_by16(x.p, wg.W, mgp.p, DType::BF16, R, 0, ldx), "r16 gate") &&
             st_ok(r16_by16(x.p, wu.W, mup.p, DType::BF16, R, 0, ldx), "r16 up") &&
             st_ok(mg_swiglu_exact(g_s, mgp.p, mup.p, ref.p, R, N), "swiglu_exact") &&
             st_ok(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, wg.W, wu.W, got.p, R, ldo, ldx), "fused");
        for (uint32_t t = 0; t < R && ok; ++t)
            ok = st_ok(mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p + size_t(t) * ldx, wg.W, wu.W, one.p + size_t(t) * ldo,
                                                         1, ldo, ldx),
                       "fused 1-row");
        if (!ok || !sync_ok("gate_up_swiglu")) break;
        for (uint32_t t = 0; t < R; ++t) {
            all = all && std::memcmp(ref.p + size_t(t) * N, got.p + size_t(t) * ldo, size_t(N) * 2u) == 0;
            for (uint32_t c = N; c < ldo; ++c) pad = pad && got.p[size_t(t) * ldo + c] == 0xA5A5u;
        }
        for (size_t i = size_t(R) * ldo; i < got.n; ++i) pad = pad && got.p[i] == 0xA5A5u;
        ones = ones && std::memcmp(got.p, one.p, got.bytes()) == 0;
    }
    if (ok)
        report(all && ones && pad,
               "gate_up_swiglu N %u K %u ldo +%u ldx +%u: == r16 -> r16 -> mg_swiglu_exact bitwise %s, R-row == 1-row "
               "(R <= 64) %s, padding untouched %s",
               N, K, ldo_pad, ldx_pad, all ? "ok" : "MISMATCH", ones ? "ok" : "MISMATCH", pad ? "ok" : "WRITTEN");
}

void test_swiglu_epilogue_exhaustive() {
    static const uint16_t kU[] = {0x3F80u, 0xBF80u, 0x0000u, 0x8000u, 0x7F80u, 0x7FC0u, 0x4049u, 0x0001u};
    constexpr uint32_t    kNU  = sizeof(kU) / sizeof(kU[0]);
    const uint32_t        n    = 65536u * kNU;
    DBuf<uint16_t>        g(n), u(n), a(n), b(n);
    for (uint32_t j = 0; j < kNU; ++j)
        for (uint32_t v = 0; v < 65536u; ++v) {
            g.p[size_t(j) * 65536u + v] = uint16_t(v);
            u.p[size_t(j) * 65536u + v] = kU[j];
        }
    a.fill_byte(0x11u);
    b.fill_byte(0x22u);
    const bool ok = st_ok(mg_swiglu_exact(g_s, g.p, u.p, a.p, 1, n), "swiglu_exact") &&
                    st_ok(mg_decode_fused_swiglu_epilogue_for_test(g_s, g.p, u.p, b.p, n), "epilogue") &&
                    sync_ok("swiglu epilogue");
    if (!ok) return;
    uint64_t bad = 0;
    uint32_t first = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < n; ++i)
        if (a.p[i] != b.p[i]) {
            if (bad == 0u) first = i;
            ++bad;
        }
    report(bad == 0u, "fused SwiGLU epilogue == mg_swiglu_exact over ALL 65536 BF16 gates x %u up values: %llu "
                      "mismatches%s (first gate 0x%04x up 0x%04x)",
           kNU, static_cast<unsigned long long>(bad), bad == 0u ? "" : " -- libdevice __nv_expf ftz assumption broken",
           bad == 0u ? 0u : unsigned(g.p[first]), bad == 0u ? 0u : unsigned(u.p[first]));
}

// =====================================================================================================================
// lm_head + argmax
// =====================================================================================================================
// mode 0: random weights / x. mode 1: positive x, duplicated hot rows (exact ties, lowest id must win), NaN-scale rows,
// x row 2 all zero (+-0 ties), x row 4 holds a NaN (all-NaN logits -> id vocab_offset, NaN).
void test_lmhead_case(uint32_t N, uint32_t K, int32_t off, int mode) {
    HostWeight     hw(N, K, mode == 1 ? 0.25f : 0.6f);
    DBuf<uint16_t> x(size_t(kXRows) * K);
    fill_x(x.p, K, K, mode == 1);
    std::vector<uint32_t> hot;
    if (mode == 1) {
        const uint32_t cand[] = {N - 1u, 64u, 63u, 200u, 9u, 8u};
        for (const uint32_t h : cand)
            if (h < N && std::find(hot.begin(), hot.end(), h) == hot.end()) hot.push_back(h);
        for (const uint32_t h : hot) {
            std::memset(hw.w.p + size_t(h) * K / 2u, 0x77, K / 2u);       // all +6
            std::memset(hw.sb.p + size_t(h) * K / 16u, 0x7E, K / 16u);    // all 448
        }
        const uint32_t nanrows[] = {5u, N / 2u};
        for (const uint32_t r : nanrows)
            if (r < N && std::find(hot.begin(), hot.end(), r) == hot.end()) hw.sb.p[size_t(r) * K / 16u] = 0x7Fu;
        // +-0 rows 2 and 34 (tile 0 / tile 2), all-NaN rows 4 and 52 (tile 0 / tile 3 of a kM64 pass).
        for (uint32_t c = 0; c < K; ++c) {
            x.p[size_t(2) * K + c]  = (c & 1u) != 0u ? 0x8000u : 0x0000u;
            x.p[size_t(34) * K + c] = (c & 1u) != 0u ? 0x0000u : 0x8000u;
        }
        x.p[size_t(4) * K + K / 3u]  = 0x7FC0u;
        x.p[size_t(52) * K + K / 5u] = 0x7FC0u;
    }
    const uint64_t ws_bytes = mg_nvfp4_lm_head_argmax_workspace_bytes(N, kXRows);
    DBuf<uint8_t>  ws(ws_bytes);
    DBuf<float>    logits(size_t(kXRows) * N);
    DBuf<int32_t>  id_ref(kXRows), id_got(kXRows), id_one(kXRows);
    DBuf<float>    v_ref(kXRows), v_got(kXRows), v_one(kXRows);
    bool           all = true, ones = true, lowest = true, ok = true;
    for (const uint32_t R : kRs) {
        id_got.fill_byte(0xA5u);
        v_got.fill_byte(0xA5u);
        ok = st_ok(r16_by16(x.p, hw.W, logits.p, DType::F32, R), "r16 logits") &&
             st_ok(mg_argmax_exact(g_s, logits.p, DType::F32, id_ref.p, v_ref.p, R, N, off), "argmax_exact") &&
             st_ok(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, hw.W, id_got.p, v_got.p, R, off, ws.p, ws_bytes),
                   "fused lm_head");
        for (uint32_t t = 0; t < R && ok; ++t)
            ok = st_ok(mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p + size_t(t) * K, hw.W, id_one.p + t, v_one.p + t, 1,
                                                         off, ws.p, ws_bytes),
                       "fused lm_head 1-row");
        if (!ok || !sync_ok("lm_head argmax")) break;
        all  = all && std::memcmp(id_ref.p, id_got.p, size_t(R) * 4u) == 0 &&
              std::memcmp(v_ref.p, v_got.p, size_t(R) * 4u) == 0;
        ones = ones && std::memcmp(id_got.p, id_one.p, size_t(R) * 4u) == 0 &&
               std::memcmp(v_got.p, v_one.p, size_t(R) * 4u) == 0;
        if (mode == 1) {
            const int32_t want = off + int32_t(*std::min_element(hot.begin(), hot.end()));
            for (uint32_t t = 0; t < R; ++t) {
                if (t == 2u || t == 4u || t == 34u || t == 52u) continue;
                lowest = lowest && id_got.p[t] == want;
            }
            if (R > 4u) lowest = lowest && id_got.p[4] == off && std::isnan(v_got.p[4]);
            if (R > 52u) lowest = lowest && id_got.p[52] == off && std::isnan(v_got.p[52]);
        }
    }
    if (ok)
        report(all && ones && lowest,
               "lm_head_argmax N %u K %u off %d mode %d: == mg_argmax_exact(r16 F32) ids + value bits %s, R-row == "
               "1-row (R <= 64) %s%s",
               N, K, off, mode, all ? "ok" : "MISMATCH", ones ? "ok" : "MISMATCH",
               mode == 1 ? (lowest ? ", exact ties -> lowest id, all-NaN row -> (offset, NaN) ok" : ", TIE-BREAK WRONG")
                         : "");
}

// =====================================================================================================================
// Guards + resource audit
// =====================================================================================================================
void test_guards() {
    section("guards");
    DBuf<uint8_t>  w(size_t(64) * 288 / 2u), sb(size_t(64) * 288 / 16u);
    DBuf<uint16_t> x(size_t(16) * 288 + 64), o(size_t(16) * 300);
    DBuf<uint8_t>  ws(4096);
    DBuf<int32_t>  ids(16);
    const MgNvfp4Weight W{w.p, sb.p, 1.0f, 64, 256}, W272{w.p, sb.p, 1.0f, 64, 272}, W32{w.p, sb.p, 1.0f, 32, 256};
    const Status s0 = mg_nvfp4_w4a16_single_mma(g_s, nullptr, W, nullptr, DType::F32, 0);
    const Status s1 = mg_nvfp4_w4a16_single_mma(g_s, x.p, W272, o.p, DType::BF16, 1);
    const Status s2 = mg_nvfp4_w4a16_single_mma(g_s, x.p + 1, W, o.p, DType::BF16, 1);
    const Status s3 = mg_nvfp4_w4a16_single_mma(g_s, x.p, W, o.p, DType::I32, 1);
    const Status s4 = mg_nvfp4_w4a16_single_mma(g_s, x.p, W, x.p + 64, DType::BF16, 2);
    const Status s5 = mg_nvfp4_qkvg_w4a16_mma(g_s, x.p, W, W, W, W32, o.p, o.p + 1024, o.p + 2048, o.p + 3072, 1);
    const Status s6 = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, W, W32, o.p, 1);
    const Status s7 = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, W, ids.p, nullptr, 65, 0, ws.p, ws.bytes());
    const Status s8 = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, W, ids.p, nullptr, 1, 0, ws.p, 8);
    const Status s9 = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, W, W, o.p, 2, 32);
    const Status sA = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, x.p, W, W, o.p, 17, 0, (1u << 30) + 8u);
    report(s0.ok() && s1.code == ErrorCode::Unsupported && s2.code == ErrorCode::Unsupported &&
               s3.code == ErrorCode::Unsupported && s4.code == ErrorCode::InvalidArgument &&
               s5.code == ErrorCode::Unsupported && s6.code == ErrorCode::Unsupported &&
               s7.code == ErrorCode::InvalidArgument && s8.code == ErrorCode::InvalidArgument &&
               s9.code == ErrorCode::InvalidArgument && sA.code == ErrorCode::Unsupported && sync_ok("guards"),
           "rows 0 no-op; K %% 32 / misaligned x / I32 out / q.n != gate.n / gate.n != up.n / ldx > 2^30 -> "
           "Unsupported; out aliases x / lm_head rows 65 / short workspace / ldo < N -> InvalidArgument");
    // lm_head: a workspace sized for 16 rows serves R <= 16 but not R = 17 (the [rows][G] partial layout); the default
    // (32-row) workspace does not serve R = 33.
    DBuf<uint8_t> ws16(mg_nvfp4_lm_head_argmax_workspace_bytes(64u, 16u));
    DBuf<uint8_t> ws32(mg_nvfp4_lm_head_argmax_workspace_bytes(64u));
    const Status  s10 = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, W, ids.p, nullptr, 17, 0, ws16.p, ws16.bytes());
    const Status  s11 = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, x.p, W, ids.p, nullptr, 33, 0, ws32.p, ws32.bytes());
    report(s10.code == ErrorCode::InvalidArgument && s11.code == ErrorCode::InvalidArgument && sync_ok("guards ws16"),
           "lm_head rows 17 with a 16-row workspace / rows 33 with the default 32-row workspace -> InvalidArgument");
    report(mg_nvfp4_lm_head_argmax_workspace_bytes(101024u) == 8ull * 32u * 1579u &&
               mg_nvfp4_lm_head_argmax_workspace_bytes(202048u) == 8ull * 32u * 3157u &&
               mg_nvfp4_lm_head_argmax_workspace_bytes(101024u, 16u) == 8ull * 16u * 1579u &&
               mg_nvfp4_lm_head_argmax_workspace_bytes(202048u, kMgW4fPassRows) == 8ull * 64u * 3157u &&
               mg_w4f_cfg_wn(9984u) == 4u && mg_w4f_cfg_wn(2048u) == 2u && mg_w4f_cfg_wn(128u) == 1u &&
               mg_w4f_cfg_wn(12288u) == 8u && kMgW4fMaxRows == 32u && kMgW4fPassRows == 64u &&
               mg_w4f_ctas(9984u) == 312u && mg_w4f_ctas(2048u) == 128u && mg_w4f_ctas(128u) == 16u,
           "tiling / workspace helpers (lm_head TP=2 1579 CTAs, TP=1 3157; TP=2 gate_up 312 CTAs, qkvg 128 + 16; "
           "32-row default workspace, 64-row passes)");
}

void test_attrs() {
    section("kernel resource audit");
    uint32_t     lb = 0, regs = 0, nk = 0;
    const Status st = mg_decode_fused_kernel_attrs_for_test(&lb, &regs, &nk);
    report(st.ok() && lb == 0u && nk == 26u,
           "mg_decode_fused_kernel_attrs_for_test: %u kernels (want 26 = 14 fused + 4 fused quad-m16 + 4 r16 dual-m16 "
           "+ 4 r16 quad-m16), max localSizeBytes %u (want 0), max regs %u [%s]%s%s",
           nk, lb, regs, mg_decode_fused_load_config_for_test(), st.ok() ? "" : " -- ",
           st.ok() ? "" : st.message.c_str());

    // Dual-m16 (kM32, R = 17..32) kernels one by one: LOCAL 0, the __launch_bounds__ CTAs / SM actually resident
    // (MG_W4F_M32_2CTA=1: 2 CTAs = 16 warps / SM => <= 128 registers on GB10's 65536-register SM; 0: 1 CTA / SM).
    static const char* const kM32Names[kMgW4fM32Kernels] = {"single", "qkvg", "gate_up_swiglu", "lm_head_argmax"};
    MgW4fM32Attrs            m{};
    const Status             sm = mg_decode_fused_m32_attrs_for_test(&m);
    bool                     ok = sm.ok() && (m.two_cta == 0u || m.two_cta == 1u);
    for (uint32_t k = 0; k < kMgW4fM32Kernels && sm.ok(); ++k) {
        const uint32_t reg_cap = m.min_ctas[k] >= 2u ? 128u : 255u;
        const bool     kok     = m.local_bytes[k] == 0u && m.regs[k] <= reg_cap &&
                         m.min_ctas[k] == (m.q_pipe[k] != 0u ? 2u : 1u) && m.ctas_per_sm[k] >= m.min_ctas[k] &&
                         (m.two_cta != 0u || m.q_pipe[k] == 0u);
        ok = ok && kok;
        std::printf("    [MG_W4F_M32_2CTA=%u] kM32 %-15s q-pipe %u: regs %3u (cap %u), localSizeBytes %u, "
                    "__launch_bounds__ min %u CTAs / SM, resident %u CTAs / SM%s\n",
                    m.two_cta, kM32Names[k], m.q_pipe[k], m.regs[k], reg_cap, m.local_bytes[k], m.min_ctas[k],
                    m.ctas_per_sm[k], kok ? "" : "  <-- FAIL");
    }
    report(ok,
           "[MG_W4F_M32_2CTA=%u] kM32 (R 17..32) kernels: localSizeBytes == 0, regs within the launch-bounds cap, "
           "resident CTAs / SM >= launch-bounds min (gate_up_swiglu: regs %u, localSizeBytes %u, %u CTAs / SM)%s%s",
           m.two_cta, m.regs[2], m.local_bytes[2], m.ctas_per_sm[2], sm.ok() ? "" : " -- ",
           sm.ok() ? "" : sm.message.c_str());
}

// =====================================================================================================================
// Micro-benchmark
// =====================================================================================================================
// Effective bytes = packed FP4 + E4M3 scales of every weight read + x + the FINAL outputs (the same denominator for
// the unfused and the fused path, so GB/s compare directly).
struct Bench {
    uint8_t*       w   = nullptr;  // 202048 x 6656 packed (one region reused for every shape)
    uint8_t*       sb  = nullptr;
    uint16_t*      x   = nullptr;  // [32, 19968]
    void*          out = nullptr;  // [32, 202048] F32
    uint16_t*      t0  = nullptr;  // unfused intermediates [32, 19968]
    uint16_t*      t1  = nullptr;
    uint16_t*      t2  = nullptr;
    uint16_t*      t3  = nullptr;
    uint8_t*       ws  = nullptr;
    int32_t*       ids = nullptr;
    float*         vals = nullptr;
    cudaEvent_t    e0 = nullptr, e1 = nullptr;
    bool           ok  = false;

    MgNvfp4Weight weight(uint32_t N, uint32_t K, uint64_t slot) const {  // slot: N * K / 2 byte units
        const uint64_t wo = slot, so = slot / 8u;
        return MgNvfp4Weight{w + wo, sb + so, 1.0f, N, K};
    }
    template <class F>
    double time_ms(F&& fn, int iters) {
        for (int i = 0; i < 2 && ok; ++i) ok = fn().ok();
        ok = ok && cudaEventRecord(e0, g_s) == cudaSuccess;
        for (int i = 0; i < iters && ok; ++i) ok = fn().ok();
        float ms = 0.0f;
        ok       = ok && cudaEventRecord(e1, g_s) == cudaSuccess && cudaEventSynchronize(e1) == cudaSuccess &&
             cudaEventElapsedTime(&ms, e0, e1) == cudaSuccess;
        return ok ? double(ms) / iters : 0.0;
    }
};

double wbytes(uint32_t N, uint32_t K) { return double(N) * K / 2.0 + double(N) * K / 16.0; }

void bench_line(const char* tp, const char* what, uint32_t R, const char* base_name, double base_ms, double fused_ms,
                double bytes) {
    std::printf("  [%s] %-22s R %2u: %-18s %8.4f ms (%6.1f GB/s) | fused %8.4f ms (%6.1f GB/s) | speedup %5.2fx\n", tp,
                what, R, base_name, base_ms, bytes / (base_ms * 1e6), fused_ms, bytes / (fused_ms * 1e6),
                base_ms / fused_ms);
}

void bench() {
    section("micro-benchmark: fused decode / verify W4A16 vs unfused (r16 MMA chain)");
    const uint32_t K = kMgHiddenSize, Vmax = kMgVocabSize;
    Bench          b;
    const size_t   wb = size_t(Vmax) * K / 2u, sbb = size_t(Vmax) * K / 16u;
    b.ok = cudaMalloc(reinterpret_cast<void**>(&b.w), wb) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.sb), sbb) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.x), size_t(kXRows) * kMgInterSize * 2u) == cudaSuccess &&
           cudaMalloc(&b.out, size_t(kXRows) * Vmax * 4u) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.t0), size_t(kXRows) * kMgInterSize * 2u) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.t1), size_t(kXRows) * kMgInterSize * 2u) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.t2), size_t(kXRows) * kMgInterSize * 2u) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.t3), size_t(kXRows) * kMgInterSize * 2u) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.ws), mg_nvfp4_lm_head_argmax_workspace_bytes(Vmax, kXRows)) ==
               cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.ids), 4u * kXRows) == cudaSuccess &&
           cudaMalloc(reinterpret_cast<void**>(&b.vals), 4u * kXRows) == cudaSuccess &&
           cudaEventCreate(&b.e0) == cudaSuccess && cudaEventCreate(&b.e1) == cudaSuccess;
    const bool have = b.ok;
    if (!have) std::printf("  SKIP: could not allocate the ~820 MB benchmark buffers\n");
    if (b.ok) {
        std::vector<uint16_t> hx(size_t(kXRows) * kMgInterSize);
        for (uint16_t& v : hx) v = f2bf(float(g_rng.normal()));
        b.ok = cudaMemsetAsync(b.w, 0x5A, wb, g_s) == cudaSuccess && cudaMemsetAsync(b.sb, 0x38, sbb, g_s) == cudaSuccess &&
               cudaMemcpyAsync(b.x, hx.data(), hx.size() * 2u, cudaMemcpyHostToDevice, g_s) == cudaSuccess &&
               cudaStreamSynchronize(g_s) == cudaSuccess;
    }
    struct Tp {
        const char* name;
        uint32_t    qh, kvh, inter, vocab;
    };
    const Tp       tps[2] = {{"TP=1", 32u, 2u, kMgInterSize, kMgVocabSize}, {"TP=2", 16u, 1u, kMgInterSize / 2u,
                                                                         kMgVocabSize / 2u}};
    const uint32_t Rs[6]  = {1u, 16u, 32u, 46u, 61u, 64u};
    // +ms cost of R = 46 / 61 / 64 (one kM64 pass) over R = 32 (one dual-m16 pass), per (TP, op).
    std::vector<std::pair<std::string, double>> r32_ms;
    auto track = [&](const char* tpn, const char* what, uint32_t R, double ms) {
        if (!b.ok) return;
        const std::string key = std::string(tpn) + " " + what;
        if (R == kR32) {
            r32_ms.emplace_back(key, ms);
            return;
        }
        if (R < kR32) return;
        for (const auto& e : r32_ms)
            if (e.first == key && e.second > 0.0)
                std::printf("    [%s] %-30s R %2u vs R 32: %+8.4f ms (%+6.1f%%)\n", tpn, what, R, ms - e.second,
                            100.0 * (ms - e.second) / e.second);
    };
    for (const Tp& tp : tps) {
        const uint32_t Nq = tp.qh * 128u, Nkv = tp.kvh * 128u, I = tp.inter, V = tp.vocab;
        // Disjoint weight regions (byte offsets in units of the packed array; scales follow at offset / 8).
        const uint64_t oq = 0, og = uint64_t(Nq) * K / 2u, ok_ = 2u * og, ov = ok_ + uint64_t(Nkv) * K / 2u;
        const MgNvfp4Weight wq = b.weight(Nq, K, oq), wg = b.weight(Nq, K, og), wk = b.weight(Nkv, K, ok_),
                            wv = b.weight(Nkv, K, ov);
        const MgNvfp4Weight wgate = b.weight(I, K, 0), wup = b.weight(I, K, uint64_t(I) * K / 2u);
        const MgNvfp4Weight wo = b.weight(kMgHiddenSize, Nq, 0), wd = b.weight(kMgHiddenSize, I, 0);
        const MgNvfp4Weight wl = b.weight(V, K, 0);
        auto* const         o16 = static_cast<uint16_t*>(b.out);
        for (const uint32_t R : Rs) {
            if (!b.ok) break;
            const double xb = double(R) * K * 2.0;
            // qkvg
            {
                const double base = b.time_ms(
                    [&]() {
                        Status s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wq, b.t0, DType::BF16, R);
                        if (s.ok()) s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wk, b.t1, DType::BF16, R);
                        if (s.ok()) s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wv, b.t2, DType::BF16, R);
                        if (s.ok()) s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wg, b.t3, DType::BF16, R);
                        return s;
                    },
                    50);
                const double fused = b.time_ms(
                    [&]() { return mg_nvfp4_qkvg_w4a16_mma(g_s, b.x, wq, wk, wv, wg, b.t0, b.t1, b.t2, b.t3, R); }, 50);
                const double bytes =
                    2.0 * wbytes(Nq, K) + 2.0 * wbytes(Nkv, K) + xb + double(R) * (2.0 * Nq + 2.0 * Nkv) * 2.0;
                if (b.ok) bench_line(tp.name, "qkvg", R, "4 x r16", base, fused, bytes);
                track(tp.name, "qkvg fused", R, fused);
                if (R > kR32) {  // one quad-m16 pass vs a dual-m16 pass + a (R - 32)-row pass
                    const double split = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_qkvg_w4a16_mma(g_s, b.x, wq, wk, wv, wg, b.t0, b.t1, b.t2, b.t3, kR32);
                            if (s.ok())
                                s = mg_nvfp4_qkvg_w4a16_mma(g_s, b.x + size_t(kR32) * K, wq, wk, wv, wg,
                                                            b.t0 + size_t(kR32) * Nq, b.t1 + size_t(kR32) * Nkv,
                                                            b.t2 + size_t(kR32) * Nkv, b.t3 + size_t(kR32) * Nq,
                                                            R - kR32);
                            return s;
                        },
                        50);
                    if (b.ok) bench_line(tp.name, "qkvg", R, "32 + rest fused", split, fused, bytes);
                }
                if (R == kR32) {  // one dual-m16 pass vs two 16-row passes
                    const double two = b.time_ms(
                        [&]() {
                            Status s = Status::Ok();
                            for (uint32_t r0 = 0; r0 < kR32 && s.ok(); r0 += kMgMaxRows)
                                s = mg_nvfp4_qkvg_w4a16_mma(g_s, b.x + size_t(r0) * K, wq, wk, wv, wg,
                                                            b.t0 + size_t(r0) * Nq, b.t1 + size_t(r0) * Nkv,
                                                            b.t2 + size_t(r0) * Nkv, b.t3 + size_t(r0) * Nq,
                                                            kMgMaxRows);
                            return s;
                        },
                        50);
                    if (b.ok) bench_line(tp.name, "qkvg", R, "2 x 16-row fused", two, fused, bytes);
                }
            }
            // gate + up + SwiGLU
            {
                const double base = b.time_ms(
                    [&]() {
                        Status s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wgate, b.t0, DType::BF16, R);
                        if (s.ok()) s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wup, b.t1, DType::BF16, R);
                        if (s.ok()) s = mg_swiglu_exact(g_s, b.t0, b.t1, b.t0, R, I);
                        return s;
                    },
                    50);
                const double fused =
                    b.time_ms([&]() { return mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, b.x, wgate, wup, b.t2, R); }, 50);
                const double bytes = 2.0 * wbytes(I, K) + xb + double(R) * I * 2.0;
                if (b.ok) bench_line(tp.name, "gate_up_swiglu", R, "2 x r16 + swiglu", base, fused, bytes);
                track(tp.name, "gate_up_swiglu fused", R, fused);
                if (R > kR32) {
                    const double split = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, b.x, wgate, wup, b.t2, kR32);
                            if (s.ok())
                                s = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, b.x + size_t(kR32) * K, wgate, wup,
                                                                      b.t2 + size_t(kR32) * I, R - kR32);
                            return s;
                        },
                        50);
                    if (b.ok) bench_line(tp.name, "gate_up_swiglu", R, "32 + rest fused", split, fused, bytes);
                }
                if (R == kR32) {
                    const double two = b.time_ms(
                        [&]() {
                            Status s = Status::Ok();
                            for (uint32_t r0 = 0; r0 < kR32 && s.ok(); r0 += kMgMaxRows)
                                s = mg_nvfp4_gate_up_swiglu_w4a16_mma(g_s, b.x + size_t(r0) * K, wgate, wup,
                                                                      b.t2 + size_t(r0) * I, kMgMaxRows);
                            return s;
                        },
                        50);
                    if (b.ok) bench_line(tp.name, "gate_up_swiglu", R, "2 x 16-row fused", two, fused, bytes);
                }
            }
            // lm_head + argmax
            {
                const uint64_t wsb  = mg_nvfp4_lm_head_argmax_workspace_bytes(V, kXRows);
                const double   base = b.time_ms(
                    [&]() {
                        Status s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, wl, b.out, DType::F32, R);
                        if (s.ok()) s = mg_argmax_exact(g_s, b.out, DType::F32, b.ids, b.vals, R, V, 0);
                        return s;
                    },
                    10);
                const double fused = b.time_ms(
                    [&]() { return mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, b.x, wl, b.ids, b.vals, R, 0, b.ws, wsb); },
                    10);
                if (b.ok)
                    bench_line(tp.name, "lm_head+argmax", R, "r16 F32 + argmax", base, fused,
                               wbytes(V, K) + xb + double(R) * 8.0);
                track(tp.name, "lm_head+argmax fused", R, fused);
                if (R > kR32) {
                    const double split = b.time_ms(
                        [&]() {
                            Status s =
                                mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, b.x, wl, b.ids, b.vals, kR32, 0, b.ws, wsb);
                            if (s.ok())
                                s = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, b.x + size_t(kR32) * K, wl, b.ids + kR32,
                                                                      b.vals + kR32, R - kR32, 0, b.ws, wsb);
                            return s;
                        },
                        10);
                    if (b.ok)
                        bench_line(tp.name, "lm_head+argmax", R, "32 + rest fused", split, fused,
                                   wbytes(V, K) + xb + double(R) * 8.0);
                }
                if (R == kR32) {
                    const double two = b.time_ms(
                        [&]() {
                            Status s = Status::Ok();
                            for (uint32_t r0 = 0; r0 < kR32 && s.ok(); r0 += kMgMaxRows)
                                s = mg_nvfp4_lm_head_argmax_w4a16_mma(g_s, b.x + size_t(r0) * K, wl, b.ids + r0,
                                                                      b.vals + r0, kMgMaxRows, 0, b.ws, wsb);
                            return s;
                        },
                        10);
                    if (b.ok)
                        bench_line(tp.name, "lm_head+argmax", R, "2 x 16-row fused", two, fused,
                                   wbytes(V, K) + xb + double(R) * 8.0);
                }
                if (R == 1u) {
                    const double exact = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_gemv_exact(g_s, b.x, wl, b.out, DType::F32, R);
                            if (s.ok()) s = mg_argmax_exact(g_s, b.out, DType::F32, b.ids, b.vals, R, V, 0);
                            return s;
                        },
                        10);
                    if (b.ok)
                        bench_line(tp.name, "lm_head+argmax", R, "exact gemv+argmax", exact, fused,
                                   wbytes(V, K) + xb + double(R) * 8.0);
                }
            }
            // single: o_proj, mlp_down, q / gate-sized, lm_head
            const struct {
                const char*          name;
                const MgNvfp4Weight* w;
                DType                dt;
            } singles[] = {{"single o_proj", &wo, DType::F32},
                           {"single mlp_down", &wd, DType::F32},
                           {"single q-sized", &wq, DType::BF16},
                           {"single gate-sized", &wgate, DType::BF16},
                           {"single lm_head", &wl, DType::F32}};
            for (const auto& sgl : singles) {
                if (!b.ok) break;
                const int    it   = sgl.w->n >= 100000u ? 10 : 50;
                const double base = b.time_ms(
                    [&]() { return mg_nvfp4_w4a16_r16_mma(g_s, b.x, *sgl.w, o16, sgl.dt, R); }, it);
                const double fused = b.time_ms(
                    [&]() { return mg_nvfp4_w4a16_single_mma(g_s, b.x, *sgl.w, o16, sgl.dt, R); }, it);
                const double es = sgl.dt == DType::F32 ? 4.0 : 2.0;
                char         label[64];
                std::snprintf(label, sizeof(label), "%s [%u,%u]", sgl.name, sgl.w->n, sgl.w->k);
                const double bytes =
                    wbytes(sgl.w->n, sgl.w->k) + double(R) * sgl.w->k * 2.0 + double(R) * sgl.w->n * es;
                if (b.ok) bench_line(tp.name, label, R, "r16", base, fused, bytes);
                {
                    const std::string kr = std::string(sgl.name) + " r16";
                    const std::string ks = std::string(sgl.name) + " fused";
                    track(tp.name, kr.c_str(), R, base);
                    track(tp.name, ks.c_str(), R, fused);
                }
                if (R > kR32) {  // r16 / single: one quad-m16 pass vs a dual-m16 pass + a (R - 32)-row pass
                    const size_t ob = size_t(kR32) * sgl.w->n * (sgl.dt == DType::F32 ? 4u : 2u);
                    const double split_r16 = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, *sgl.w, o16, sgl.dt, kR32);
                            if (s.ok())
                                s = mg_nvfp4_w4a16_r16_mma(g_s, b.x + size_t(kR32) * sgl.w->k, *sgl.w,
                                                           static_cast<uint8_t*>(b.out) + ob, sgl.dt, R - kR32);
                            return s;
                        },
                        it);
                    const double split_sgl = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_w4a16_single_mma(g_s, b.x, *sgl.w, o16, sgl.dt, kR32);
                            if (s.ok())
                                s = mg_nvfp4_w4a16_single_mma(g_s, b.x + size_t(kR32) * sgl.w->k, *sgl.w,
                                                              static_cast<uint8_t*>(b.out) + ob, sgl.dt, R - kR32);
                            return s;
                        },
                        it);
                    if (b.ok) {
                        bench_line(tp.name, label, R, "32 + rest r16", split_r16, base, bytes);
                        bench_line(tp.name, label, R, "32 + rest single", split_sgl, fused, bytes);
                    }
                }
                if (R == kR32) {  // r16 / single: one dual-m16 pass vs two 16-row passes of the same launcher
                    const size_t ob = size_t(kMgMaxRows) * sgl.w->n * (sgl.dt == DType::F32 ? 4u : 2u);
                    const double two_r16 = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_w4a16_r16_mma(g_s, b.x, *sgl.w, o16, sgl.dt, kMgMaxRows);
                            if (s.ok())
                                s = mg_nvfp4_w4a16_r16_mma(g_s, b.x + size_t(kMgMaxRows) * sgl.w->k, *sgl.w,
                                                           static_cast<uint8_t*>(b.out) + ob, sgl.dt, kMgMaxRows);
                            return s;
                        },
                        it);
                    const double two_sgl = b.time_ms(
                        [&]() {
                            Status s = mg_nvfp4_w4a16_single_mma(g_s, b.x, *sgl.w, o16, sgl.dt, kMgMaxRows);
                            if (s.ok())
                                s = mg_nvfp4_w4a16_single_mma(g_s, b.x + size_t(kMgMaxRows) * sgl.w->k, *sgl.w,
                                                              static_cast<uint8_t*>(b.out) + ob, sgl.dt, kMgMaxRows);
                            return s;
                        },
                        it);
                    if (b.ok) {
                        bench_line(tp.name, label, R, "2 x 16-row r16", two_r16, base, bytes);
                        bench_line(tp.name, label, R, "2 x 16-row single", two_sgl, fused, bytes);
                    }
                }
            }
        }
    }
    const bool ran = b.ok;
    if (b.e0 != nullptr) (void)cudaEventDestroy(b.e0);
    if (b.e1 != nullptr) (void)cudaEventDestroy(b.e1);
    void* bufs[] = {b.w, b.sb, b.x, b.out, b.t0, b.t1, b.t2, b.t3, b.ws, b.ids, b.vals};
    for (void* p : bufs)
        if (p != nullptr) (void)cudaFree(p);
    (void)cudaGetLastError();
    if (have) report(ran, "fused decode micro-benchmark ran (TP=1 / TP=2 shapes, R in {1, 16, 32, 46, 61, 64})");
}

} // namespace

int main() {
    std::printf("=== stator Muse-Glimmer fused decode kernels (tests/muse_glimmer/test_mg_decode_fused) ===\n");
    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        return 77;
    }
    if (cudaStreamCreate(&g_s) != cudaSuccess) {
        report(false, "cudaStreamCreate failed");
        return 1;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) == cudaSuccess)
        std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    section("mg_nvfp4_w4a16_single_mma == mg_nvfp4_w4a16_r16_mma");
    test_single_case(37, 96, 0, 0);       // 1x8 tiling, K % 128 tail, N % 8 != 0
    test_single_case(100, 160, 3, 8);
    test_single_case(1024, 2048, 0, 16);  // 2x4
    test_single_case(kMgHiddenSize, 2048, 5, 0);  // TP=2 o_proj, 4x2
    test_single_case(kMgHiddenSize, 9984, 0, 0);  // TP=2 mlp_down
    test_single_case(12296, 256, 1, 8);   // 8x1, partial last tile
    test_single_case(3328, 1152, 2, 0);   // 4x2, K % 128 == 0 with C = 9 (scale groups 4 + 4 + 1)
    test_single_many_rows();

    section("block-scale loads: coalesced uint2 + quad transpose == per-lane u16 fallback");
    test_scale_paths(37, 256, 2);                 // 1x8, C = 2 (warps 2..7 own no chunk)
    test_scale_paths(1000, 384, 4);               // 2x4, C = 3 (partial scale group)
    test_scale_paths(3328, 1152, 2);              // 4x2, C = 9
    test_scale_paths(12296, 512, 6);              // 8x1, C = 4, partial last n8 tile
    test_scale_paths(2048, kMgHiddenSize, 2);     // TP=2 q-sized, 2x4

    section("mg_nvfp4_qkvg_w4a16_mma == 4 x r16");
    test_qkvg_case(4096, 256, kMgHiddenSize, 0);  // TP=1
    test_qkvg_case(2048, 128, kMgHiddenSize, 8);  // TP=2
    test_qkvg_case(40, 24, 224, 0);               // odd tiles, K % 128 tail
    test_qkvg_case(3072, 800, 352, 0);            // 4x2 + 2x4 segments

    section("mg_nvfp4_gate_up_swiglu_w4a16_mma == r16 -> r16 -> mg_swiglu_exact");
    test_swiglu_epilogue_exhaustive();
    test_swiglu_case(9984, kMgHiddenSize, 0, 0);  // TP=2
    test_swiglu_case(37, 96, 3, 8);
    test_swiglu_case(800, 160, 0, 0);
    test_swiglu_case(12290, 256, 2, 0);

    section("mg_nvfp4_lm_head_argmax_w4a16_mma == mg_argmax_exact(r16 F32 logits)");
    test_lmhead_case(37, 256, 0, 0);        // 1x8 (K split 8)
    test_lmhead_case(1000, 256, 7, 1);      // 2x4
    test_lmhead_case(5000, 352, 101024, 1); // 4x2
    test_lmhead_case(12345, 256, 0, 1);     // 8x1
    test_lmhead_case(101024, kMgHiddenSize, 101024, 0);  // TP=2 shard
    test_lmhead_case(101024, kMgHiddenSize, 0, 1);

    test_guards();
    test_attrs();
    bench();

    (void)cudaStreamDestroy(g_s);
    std::printf("\n=== test_mg_decode_fused: %d checks, %d failures ===\n", g_checks, g_failures);
    return g_failures != 0 ? 1 : 0;
}
