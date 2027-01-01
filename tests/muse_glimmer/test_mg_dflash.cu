// tests/muse_glimmer/test_mg_dflash.cu — Muse-Glimmer DFlash-2 drafter kernels (mg_dflash_exact.cu / mg_dflash_mma.cu)
// against CPU references, and the drafter runtime (mg_dflash.cpp) on a synthetic tiny DFlash-2 safetensors checkpoint.
//
// CPU section (always runs): mg_df_ctx_lo / mg_df_attn_visible (non-causal block, window edge) / split cover /
// mg_df_better / MgDfStepParamsDev layout.
// GPU section:
//   * tap capture (interleaved [rows, T * H], other columns untouched)
//   * grouped dynamic conv: side 0 / 1, out / fused BF16 residual, BF16 and F32 (TP = 2 AllReduce) inputs — BITWISE
//     vs a host replica of the documented rounding order
//   * weighted q / k RMSNorm + NeoX RoPE + KV ring write (ring wrap at 2112, V raw copy, untouched rows, q_heads 0
//     ingest mode, d_params == host pos0 bitwise) vs FP64 (<= 1 BF16 ulp)
//   * NON-causal (and causal) split-KV block attention over the ring (window edge, ring wrap) vs FP64; d_params == host
//   * BF16 linear (bitwise host replica of the lane order) and the warp-MMA BF16 linear (vs FP64); W4A16 NVFP4 GEMV as
//     the drafter uses it (R = 15 rows == 15 x R = 1 bitwise, vs FP64)
//   * top-16 (NaN, ties -> lowest id, vocab offset) and the two-list TP merge — exact vs a host sort
//   * fused W4A16 drafter kernels: Q|K|V (bitwise == 3 W4A16 GEMVs, every tiling, Q-absent ingest mode), gate + up +
//     SwiGLU (<= 1 BF16 ulp vs W4A16 + mg_swiglu_exact), lm_head -> top-16 (bitwise == W4A16 F32 logits +
//     mg_df_top16_exact for N >= 12288 incl. ties / NaN / two-level merge; consistent for small N / N < 16)
//   * microbench at the real TP = 1 shapes (fused vs unfused; printed only) + the all-ties fused-head id order
//   * candidate selector (softcapped candidate logits + codebook pair scores, chain from the anchor, d_params anchor)
//   * spill audit: every mg_df_* / mg_dfm_* kernel has localSizeBytes == 0
//   * drafter runtime on a synthetic 2-layer DFlash-2 checkpoint (U8 / F8_E4M3 / F32 / BF16 tensors, "model." prefix,
//     two safetensors files): load, chunked ingest, propose (graphs on == off == repeated replays, bitwise), skip_to /
//     ingest_append window rules, ingest refusals, suffix bypass; fused paths on by default, and a fused-off drafter
//     (STATOR_NO_MG_DFLASH_FUSED=1 + STATOR_NO_MG_DF_FUSED_HEAD=1) still proposes in-vocab chains.
//   * Wave G6a: w4f gate / up / SwiGLU on (default) == STATOR_NO_MG_DF_W4F=1 == + STATOR_MG_DF_W4F_LINEAR=1, every
//     proposal field BITWISE (two slots, warm-up / capture / replay, k_req 15 and 5).
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/muse_glimmer/kernels/mg_dflash_kernels.hpp"
#include "models/muse_glimmer/kernels/mg_kernels.hpp"
#include "models/muse_glimmer/mg_c2r1_helpers.hpp"
#include "models/muse_glimmer/mg_dflash.hpp"
#include "models/muse_glimmer/mg_r1_helpers.hpp"

#include "format/json_meta.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace kn = stator::muse_glimmer::kernels;
namespace mg = stator::muse_glimmer;
namespace dd = stator::muse_glimmer::mg_df_detail;
using stator::DType;
using stator::Status;

namespace {

int g_checks = 0;
int g_fail   = 0;

#define CHECK(cond)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(cond)) {                                                           \
            ++g_fail;                                                            \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        }                                                                        \
    } while (0)

#define CHECK_OK(expr)                                                                                     \
    do {                                                                                                   \
        ++g_checks;                                                                                        \
        const Status _s = (expr);                                                                          \
        if (!_s.ok()) {                                                                                    \
            ++g_fail;                                                                                      \
            std::fprintf(stderr, "FAIL %s:%d: %s -> %s\n", __FILE__, __LINE__, #expr, _s.message.c_str()); \
        }                                                                                                  \
    } while (0)

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z          = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z          = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float    uni() { return float(next() >> 40) * (1.0f / 16777216.0f); }
    float    sym(float a) { return (uni() * 2.0f - 1.0f) * a; }
    uint32_t below(uint32_t n) { return uint32_t(next() % n); }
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
float bfr(float x) { return bf2f(f2bf(x)); }
// Single-rounding host ops (volatile blocks FMA contraction, matching the kernels' __f*_rn).
float fmul(float a, float b) {
    volatile float r = a * b;
    return r;
}
float fadd(float a, float b) {
    volatile float r = a + b;
    return r;
}
uint32_t fbits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}
bool close_bf(float gpu, double ref, double rel, double abs_tol) { return std::fabs(double(gpu) - ref) <= abs_tol + rel * std::fabs(ref); }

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
    void up(const std::vector<T>& h) { (void)cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice); }
    std::vector<T> down() const {
        std::vector<T> h(n);
        (void)cudaDeviceSynchronize();
        (void)cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost);
        return h;
    }
};

std::vector<uint16_t> rand_bf(Rng& r, size_t n, float a) {
    std::vector<uint16_t> v(n);
    for (auto& x : v) x = f2bf(r.sym(a));
    return v;
}

// =====================================================================================================================
// CPU section
// =====================================================================================================================
void test_cpu() {
    CHECK(kn::mg_df_ctx_lo(0u, 2048u) == 0u && kn::mg_df_ctx_lo(5000u, 2048u) == 2953u && kn::mg_df_ctx_lo(7u, 0u) == 7u);
    // Non-causal: row 0 sees every block key; causal does not see later block keys.
    CHECK(kn::mg_df_attn_visible(105u, 100u, 0u, 2048u, false) && !kn::mg_df_attn_visible(105u, 100u, 0u, 2048u, true));
    CHECK(kn::mg_df_attn_visible(100u, 100u, 5u, 2048u, true) && kn::mg_df_attn_visible(115u, 100u, 5u, 2048u, false));
    // Window edge for row 0 (query position 3000): key 3000 - 2047 visible, 3000 - 2048 not.
    CHECK(kn::mg_df_attn_visible(953u, 3000u, 0u, 2048u, false) && !kn::mg_df_attn_visible(952u, 3000u, 0u, 2048u, false));
    // Row r of a non-causal block sees context only inside its own window.
    CHECK(!kn::mg_df_attn_visible(953u, 3000u, 1u, 2048u, false) && kn::mg_df_attn_visible(954u, 3000u, 1u, 2048u, false));
    for (uint32_t tot = 1; tot <= 4200u; tot += 7u) {
        const uint32_t len = kn::mg_df_attn_split_len(tot);
        CHECK(uint64_t(len) * kn::kMgDfAttnSplits >= tot && uint64_t(len - 1u) * kn::kMgDfAttnSplits < tot);
    }
    CHECK(kn::mg_df_better(1.0f, 5, 1.0f, 6) && !kn::mg_df_better(1.0f, 6, 1.0f, 5) && kn::mg_df_better(2.0f, 9, 1.0f, 0));
    CHECK(sizeof(kn::MgDfStepParamsDev) == 80u && kn::kMgDfPackInts == 33u);
    CHECK(kn::mg_df_attn_partial_bytes(16u, 16u) == 4ull * 16u * kn::kMgDfAttnSplits * 16u * 130u);
}

// =====================================================================================================================
// GPU kernels
// =====================================================================================================================
void test_tap() {
    Rng            r(11);
    const uint32_t R = 5, H = 64, T = 3;
    const auto     h = rand_bf(r, size_t(R) * H, 1.0f);
    std::vector<uint16_t> init(size_t(R) * T * H, 0x7777u);
    Dev<uint16_t>  dh(h.size()), dt(init.size());
    dh.up(h);
    dt.up(init);
    CHECK_OK(kn::mg_df_capture_tap_exact(nullptr, dh.p, dt.p, R, H, 1u, T));
    const auto out = dt.down();
    bool ok = true;
    for (uint32_t i = 0; i < R; ++i) {
        for (uint32_t c = 0; c < T * H; ++c) {
            const uint16_t want = (c >= H && c < 2u * H) ? h[size_t(i) * H + (c - H)] : uint16_t(0x7777u);
            ok = ok && out[size_t(i) * T * H + c] == want;
        }
    }
    CHECK(ok);
    CHECK(!kn::mg_df_capture_tap_exact(nullptr, dh.p, dt.p, R, H, 3u, T).ok());
}

// Campaign 2 Round 1 tap clip (rollback STATOR_NO_MG_C2R1_TAP_CLIP=1): capturing only the clipped span is bit-identical
// to the full capture on every row the ingest reads and leaves the earlier rows untouched.
void test_tap_clip() {
    Rng            r(0xC2);
    const uint32_t R = 96, H = 64, T = 3;
    const auto     h = rand_bf(r, size_t(R) * H, 1.0f);
    const std::vector<uint16_t> init(size_t(R) * T * H, 0x7777u);
    Dev<uint16_t>  dh(h.size()), full(init.size()), clip(init.size());
    dh.up(h);
    for (const uint32_t first : {0u, 1u, 31u, 64u, 95u, 96u, 200u}) {
        full.up(init);
        clip.up(init);
        CHECK_OK(kn::mg_df_capture_tap_exact(nullptr, dh.p, full.p, R, H, 2u, T));
        const auto sp = stator::muse_glimmer::mg_c2r1_tap_span(0u, R, first);
        if (sp.rows != 0u) {
            CHECK_OK(kn::mg_df_capture_tap_exact(nullptr, dh.p + size_t(sp.r0) * H, clip.p + size_t(sp.r0) * T * H,
                                                 sp.rows, H, 2u, T));
        }
        const auto a = full.down(), b = clip.down();
        bool       ok = true;
        for (size_t i = 0; i < a.size(); ++i) ok = ok && b[i] == (i / (size_t(T) * H) >= first ? a[i] : init[i]);
        CHECK(ok);
    }
}

void test_conv() {
    Rng            r(21);
    const uint32_t R = 16, H = 64, cg = 16, G = H / cg, Kc = 2, kpn = 2u * Kc * G;
    const auto     x    = rand_bf(r, size_t(R) * H, 2.0f);
    const auto     kp   = rand_bf(r, size_t(R) * kpn, 0.5f);
    const auto     base = rand_bf(r, size_t(2) * Kc * H, 1.0f);
    const auto     res0 = rand_bf(r, size_t(R) * H, 3.0f);
    std::vector<float> xf(size_t(R) * H);
    for (auto& v : xf) v = r.sym(2.0f);
    Dev<uint16_t> dx(x.size()), dkp(kp.size()), db(base.size()), dout(x.size()), dres(res0.size());
    Dev<float>    dxf(xf.size());
    dx.up(x);
    dkp.up(kp);
    db.up(base);
    dxf.up(xf);
    for (uint32_t side = 0; side < 2u; ++side) {
        for (uint32_t mode = 0; mode < 3u; ++mode) {  // 0: BF16 x -> out, 1: BF16 x -> residual, 2: F32 x -> residual
            const bool f32 = mode == 2u, res = mode >= 1u;
            dres.up(res0);
            if (res) {
                CHECK_OK(kn::mg_df_dyn_conv_exact(nullptr, f32 ? static_cast<const void*>(dxf.p) : dx.p,
                                                  f32 ? DType::F32 : DType::BF16, dkp.p, db.p, nullptr, dres.p, R, H, Kc,
                                                  cg, side));
            } else {
                CHECK_OK(kn::mg_df_dyn_conv_exact(nullptr, dx.p, DType::BF16, dkp.p, db.p, dout.p, nullptr, R, H, Kc, cg,
                                                  side));
            }
            const auto got = res ? dres.down() : dout.down();
            bool       ok  = true;
            for (uint32_t t = 0; t < R; ++t) {
                for (uint32_t c = 0; c < H; ++c) {
                    const auto xv = [&](uint32_t tt) {
                        return f32 ? bfr(xf[size_t(tt) * H + c]) : bf2f(x[size_t(tt) * H + c]);
                    };
                    const uint32_t g  = c / cg;
                    const float    w0 = fadd(bf2f(base[size_t(side * Kc) * H + c]), bf2f(kp[size_t(t) * kpn + (side * Kc) * G + g]));
                    float          y  = fmul(w0, xv(t));
                    if (t > 0u) {
                        const float w1 = fadd(bf2f(base[size_t(side * Kc + 1u) * H + c]),
                                              bf2f(kp[size_t(t) * kpn + (side * Kc + 1u) * G + g]));
                        y = fadd(y, fmul(w1, xv(t - 1u)));
                    }
                    const uint16_t want =
                        res ? f2bf(fadd(bf2f(res0[size_t(t) * H + c]), bfr(y))) : f2bf(y);
                    ok = ok && got[size_t(t) * H + c] == want;
                }
            }
            CHECK(ok);
        }
    }
    // Guards: x aliasing the output, bad conv_k.
    CHECK(!kn::mg_df_dyn_conv_exact(nullptr, dx.p, DType::BF16, dkp.p, db.p, dx.p, nullptr, R, H, Kc, cg, 0u).ok());
    CHECK(!kn::mg_df_dyn_conv_exact(nullptr, dx.p, DType::BF16, dkp.p, db.p, dout.p, nullptr, R, H, 3u, cg, 0u).ok());
}

void test_qk_rope_ring() {
    Rng            r(31);
    const uint32_t R = 16, Hq = 2, Hkv = 2, hd = 128, cap = 2112;
    const int32_t  pos0 = 2100;  // wraps the ring
    const float    eps  = 1e-5f;
    const auto     q  = rand_bf(r, size_t(R) * Hq * hd, 2.0f);
    const auto     k  = rand_bf(r, size_t(R) * Hkv * hd, 2.0f);
    const auto     v  = rand_bf(r, size_t(R) * Hkv * hd, 2.0f);
    std::vector<uint16_t> qw(hd), kw(hd);
    for (auto& w : qw) w = f2bf(1.0f + r.sym(0.3f));
    for (auto& w : kw) w = f2bf(1.0f + r.sym(0.3f));
    float inv[64] = {};
    kn::mg_rope_inv_freq_host(500000.0f, hd, inv);
    std::vector<uint16_t> ring0(size_t(cap) * Hkv * hd, 0x7777u);
    Dev<uint16_t> dq(q.size()), dk(k.size()), dv(v.size()), dqw(hd), dkw(hd), dqo(q.size()), dkr(ring0.size()),
        dvr(ring0.size());
    Dev<float> dinv(64);
    dq.up(q);
    dk.up(k);
    dv.up(v);
    dqw.up(qw);
    dkw.up(kw);
    dinv.up(std::vector<float>(inv, inv + 64));
    dkr.up(ring0);
    dvr.up(ring0);
    CHECK_OK(kn::mg_df_qk_norm_rope_ring_exact(nullptr, dq.p, dk.p, dv.p, dqw.p, dkw.p, dinv.p, dqo.p, dkr.p, dvr.p, R, 0u,
                                               Hq, Hkv, cap, eps, nullptr, pos0));
    const auto qo = dqo.down(), kr = dkr.down(), vr = dvr.down();
    const auto ref_head = [&](const uint16_t* x, const uint16_t* w, int32_t pos, uint32_t d) {
        double ss = 0.0;
        for (uint32_t i = 0; i < hd; ++i) ss += double(bf2f(x[i])) * bf2f(x[i]);
        const double invr = 1.0 / std::sqrt(ss / hd + eps);
        const auto   xn   = [&](uint32_t i) { return double(bf2f(x[i])) * invr * bf2f(w[i]); };
        const float  ang  = fmul(float(pos), inv[d & 63u]);
        float        sn = 0.0f, cs = 0.0f;
        kn::mg_sincosf_bits_exact(ang, fbits(ang), &sn, &cs);
        return d < 64u ? xn(d) * cs - xn(d + 64u) * sn : xn(d) * cs + xn(d - 64u) * sn;
    };
    bool ok_q = true, ok_k = true, ok_v = true;
    for (uint32_t row = 0; row < R; ++row) {
        const int32_t  pos  = pos0 + int32_t(row);
        const uint32_t slot = uint32_t(pos) % cap;
        for (uint32_t h = 0; h < Hq; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                const double ref = ref_head(&q[(size_t(row) * Hq + h) * hd], qw.data(), pos, d);
                ok_q = ok_q && close_bf(bf2f(qo[(size_t(row) * Hq + h) * hd + d]), ref, 1.0 / 128.0, 1e-5);
            }
        }
        for (uint32_t h = 0; h < Hkv; ++h) {
            for (uint32_t d = 0; d < hd; ++d) {
                const double ref = ref_head(&k[(size_t(row) * Hkv + h) * hd], kw.data(), pos, d);
                ok_k = ok_k && close_bf(bf2f(kr[(size_t(slot) * Hkv + h) * hd + d]), ref, 1.0 / 128.0, 1e-5);
                ok_v = ok_v && vr[(size_t(slot) * Hkv + h) * hd + d] == v[(size_t(row) * Hkv + h) * hd + d];
            }
        }
    }
    CHECK(ok_q);
    CHECK(ok_k);
    CHECK(ok_v);
    // Rows outside [2100, 2116) mod 2112 untouched.
    bool untouched = true;
    for (uint32_t s = 4; s < 2100u; ++s) untouched = untouched && kr[size_t(s) * Hkv * hd] == 0x7777u && vr[size_t(s) * Hkv * hd] == 0x7777u;
    CHECK(untouched);
    // d_params == host pos0 (bitwise), and the q_heads == 0 ingest form writes identical K / V.
    kn::MgDfStepParamsDev sp{};
    sp.anchor_pos = pos0;
    Dev<kn::MgDfStepParamsDev> dp(1);
    (void)cudaMemcpy(dp.p, &sp, sizeof(sp), cudaMemcpyHostToDevice);
    Dev<uint16_t> dqo2(q.size()), dkr2(ring0.size()), dvr2(ring0.size());
    dkr2.up(ring0);
    dvr2.up(ring0);
    CHECK_OK(kn::mg_df_qk_norm_rope_ring_exact(nullptr, dq.p, dk.p, dv.p, dqw.p, dkw.p, dinv.p, dqo2.p, dkr2.p, dvr2.p, R,
                                               0u, Hq, Hkv, cap, eps, dp.p, -1));
    CHECK(dqo2.down() == qo && dkr2.down() == kr && dvr2.down() == vr);
    Dev<uint16_t> dkr3(ring0.size()), dvr3(ring0.size());
    dkr3.up(ring0);
    dvr3.up(ring0);
    CHECK_OK(kn::mg_df_qk_norm_rope_ring_exact(nullptr, nullptr, dk.p, dv.p, nullptr, dkw.p, dinv.p, nullptr, dkr3.p, dvr3.p,
                                               R, 0u, 0u, Hkv, cap, eps, nullptr, pos0));
    CHECK(dkr3.down() == kr && dvr3.down() == vr);
    // Guards: rows > ring_cap, negative host position.
    CHECK(!kn::mg_df_qk_norm_rope_ring_exact(nullptr, nullptr, dk.p, dv.p, nullptr, dkw.p, dinv.p, nullptr, dkr3.p, dvr3.p, R,
                                             0u, 0u, Hkv, 8u, eps, nullptr, 0).ok());
    CHECK(!kn::mg_df_qk_norm_rope_ring_exact(nullptr, nullptr, dk.p, dv.p, nullptr, dkw.p, dinv.p, nullptr, dkr3.p, dvr3.p, R,
                                             0u, 0u, Hkv, cap, eps, nullptr, -3).ok());
}

void test_block_attn() {
    Rng            r(41);
    const uint32_t Hq = 4, Hkv = 2, hd = 128, cap = 2112, R = 16;
    const float    scale = 0.08838834764831845f;
    const auto     kr    = rand_bf(r, size_t(cap) * Hkv * hd, 1.0f);
    const auto     vr    = rand_bf(r, size_t(cap) * Hkv * hd, 1.0f);
    const auto     q     = rand_bf(r, size_t(R) * Hq * hd, 1.0f);
    Dev<uint16_t>  dkr(kr.size()), dvr(vr.size()), dq(q.size()), dout(q.size()), dout2(q.size());
    Dev<float>     dpart(kn::mg_df_attn_partial_bytes(Hq, R) / 4u);
    dkr.up(kr);
    dvr.up(vr);
    dq.up(q);
    const uint32_t anchors[] = {0u, 5u, 100u, 2200u};
    const uint32_t windows[] = {64u, 2048u};
    for (const uint32_t window : windows) {
        for (const uint32_t pos0 : anchors) {
            for (int causal = 0; causal < 2; ++causal) {
                CHECK_OK(kn::mg_df_block_attn_exact(nullptr, dq.p, dkr.p, dvr.p, dout.p, dpart.p, dpart.n * 4u, R, Hq, Hkv,
                                                    cap, window, causal != 0, nullptr, int32_t(pos0), scale));
                const auto got = dout.down();
                bool       ok  = true;
                const uint32_t lo = kn::mg_df_ctx_lo(pos0, window);
                for (uint32_t row = 0; row < R; ++row) {
                    for (uint32_t h = 0; h < Hq; ++h) {
                        const uint32_t kvh = h / (Hq / Hkv);
                        std::vector<double> s;
                        std::vector<uint32_t> keys;
                        for (uint32_t kp = lo; kp < pos0 + R; ++kp) {
                            if (!kn::mg_df_attn_visible(kp, pos0, row, window, causal != 0)) continue;
                            const uint16_t* kk = &kr[(size_t(kp % cap) * Hkv + kvh) * hd];
                            double          dot = 0.0;
                            for (uint32_t d = 0; d < hd; ++d) dot += double(bf2f(q[(size_t(row) * Hq + h) * hd + d])) * bf2f(kk[d]);
                            s.push_back(dot * scale);
                            keys.push_back(kp);
                        }
                        const double mx = *std::max_element(s.begin(), s.end());
                        double       l  = 0.0;
                        for (double& e : s) l += (e = std::exp(e - mx));
                        for (uint32_t d = 0; d < hd; ++d) {
                            double o = 0.0;
                            for (size_t i = 0; i < keys.size(); ++i) o += s[i] * bf2f(vr[(size_t(keys[i] % cap) * Hkv + kvh) * hd + d]);
                            ok = ok && close_bf(bf2f(got[(size_t(row) * Hq + h) * hd + d]), o / l, 1.0 / 64.0, 2e-3);
                        }
                    }
                }
                CHECK(ok);
                kn::MgDfStepParamsDev sp{};
                sp.anchor_pos = int32_t(pos0);
                Dev<kn::MgDfStepParamsDev> dp(1);
                (void)cudaMemcpy(dp.p, &sp, sizeof(sp), cudaMemcpyHostToDevice);
                CHECK_OK(kn::mg_df_block_attn_exact(nullptr, dq.p, dkr.p, dvr.p, dout2.p, dpart.p, dpart.n * 4u, R, Hq, Hkv,
                                                    cap, window, causal != 0, dp.p, -1, scale));
                CHECK(dout2.down() == got);
            }
        }
    }
    // Guards: window + rows - 1 > ring_cap, partial too small.
    CHECK(!kn::mg_df_block_attn_exact(nullptr, dq.p, dkr.p, dvr.p, dout.p, dpart.p, dpart.n * 4u, R, Hq, Hkv, cap, 2100u, false,
                                      nullptr, 0, scale).ok());
    CHECK(!kn::mg_df_block_attn_exact(nullptr, dq.p, dkr.p, dvr.p, dout.p, dpart.p, 64u, R, Hq, Hkv, cap, 64u, false, nullptr, 0,
                                      scale).ok());
}

void test_linear() {
    Rng            r(51);
    const uint32_t R = 15, N = 40, K = 96;
    const auto     x = rand_bf(r, size_t(R) * K, 1.0f);
    const auto     w = rand_bf(r, size_t(N) * K, 1.0f);
    Dev<uint16_t>  dx(x.size()), dw(w.size()), dob(size_t(R) * N);
    Dev<float>     dof(size_t(R) * N), dom(size_t(R) * N);
    dx.up(x);
    dw.up(w);
    CHECK_OK(kn::mg_df_linear_bf16_exact(nullptr, dx.p, dw.p, dof.p, DType::F32, R, N, K));
    CHECK_OK(kn::mg_df_linear_bf16_exact(nullptr, dx.p, dw.p, dob.p, DType::BF16, R, N, K));
    CHECK_OK(kn::mg_dfm_linear_bf16_mma(nullptr, dx.p, dw.p, dom.p, DType::F32, R, N, K));
    const auto gf = dof.down();
    const auto gb = dob.down();
    const auto gm = dom.down();
    bool ok_exact = true, ok_mma = true;
    for (uint32_t row = 0; row < R; ++row) {
        for (uint32_t n = 0; n < N; ++n) {
            float lane[32] = {};
            for (uint32_t l = 0; l < 32u; ++l) {
                float a = 0.0f;
                for (uint32_t c = l; c < K / 8u; c += 32u) {
                    for (uint32_t e = 0; e < 8u; ++e) {
                        a = std::fma(bf2f(x[size_t(row) * K + c * 8u + e]), bf2f(w[size_t(n) * K + c * 8u + e]), a);
                    }
                }
                lane[l] = a;
            }
            for (uint32_t off = 16; off > 0u; off >>= 1) {
                float t[32];
                for (uint32_t l = 0; l < 32u; ++l) t[l] = fadd(lane[l], lane[l ^ off]);
                std::memcpy(lane, t, sizeof(t));
            }
            ok_exact = ok_exact && fbits(gf[size_t(row) * N + n]) == fbits(lane[0]) && gb[size_t(row) * N + n] == f2bf(lane[0]);
            double ref = 0.0;
            for (uint32_t kk = 0; kk < K; ++kk) ref += double(bf2f(x[size_t(row) * K + kk])) * bf2f(w[size_t(n) * K + kk]);
            ok_mma = ok_mma && close_bf(gm[size_t(row) * N + n], ref, 1e-4, 1e-4);
        }
    }
    CHECK(ok_exact);
    CHECK(ok_mma);

    // W4A16 NVFP4 GEMV as the drafter uses it: R = 15 rows == 15 single-row calls (bitwise), vs FP64.
    const uint32_t NN = 48, KK = 64;
    std::vector<uint8_t> wq(size_t(NN) * KK / 2u), ws(size_t(NN) * KK / 16u);
    for (auto& b : wq) b = uint8_t(r.below(256));
    for (auto& b : ws) b = uint8_t(0x30u + r.below(9));
    const auto    xx = rand_bf(r, size_t(R) * KK, 1.0f);
    Dev<uint8_t>  dwq(wq.size()), dws(ws.size());
    Dev<uint16_t> dxx(xx.size());
    Dev<float>    dy(size_t(R) * NN), dy1(size_t(R) * NN);
    dwq.up(wq);
    dws.up(ws);
    dxx.up(xx);
    kn::MgNvfp4Weight nw{};
    nw.w = dwq.p;
    nw.s_block = dws.p;
    nw.scalar_scale = 0.03f;
    nw.n = NN;
    nw.k = KK;
    CHECK_OK(kn::mg_nvfp4_gemv_exact(nullptr, dxx.p, nw, dy.p, DType::F32, R));
    for (uint32_t row = 0; row < R; ++row) {
        CHECK_OK(kn::mg_nvfp4_gemv_exact(nullptr, dxx.p + size_t(row) * KK, nw, dy1.p + size_t(row) * NN, DType::F32, 1u));
    }
    const auto y = dy.down(), y1 = dy1.down();
    bool       rows_exact = true, ok_ref = true;
    for (uint32_t row = 0; row < R; ++row) {
        for (uint32_t n = 0; n < NN; ++n) {
            rows_exact = rows_exact && fbits(y[size_t(row) * NN + n]) == fbits(y1[size_t(row) * NN + n]);
            double ref = 0.0;
            for (uint32_t kk = 0; kk < KK; ++kk) {
                const uint8_t b    = wq[size_t(n) * KK / 2u + kk / 2u];
                const uint32_t nib = (kk & 1u) ? (b >> 4) : (b & 15u);
                ref += double(bf2f(xx[size_t(row) * KK + kk])) * kn::mg_e2m1_value(nib) *
                       kn::mg_e4m3_value(ws[size_t(n) * KK / 16u + kk / 16u]);
            }
            ok_ref = ok_ref && close_bf(y[size_t(row) * NN + n], ref * 0.03, 1e-4, 1e-5);
        }
    }
    CHECK(rows_exact);
    CHECK(ok_ref);
}

// Host top-16 of a candidate list under mg_df_better with NaN -> -inf.
void host_top16(std::vector<std::pair<float, int32_t>> c, int32_t* ids, float* vals) {
    for (auto& e : c) {
        if (std::isnan(e.first)) e.first = -INFINITY;
    }
    std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return kn::mg_df_better(a.first, a.second, b.first, b.second); });
    for (uint32_t j = 0; j < 16u; ++j) {
        ids[j]  = j < c.size() ? c[j].second : -1;
        vals[j] = j < c.size() ? c[j].first : -INFINITY;
    }
}

void test_top16() {
    Rng            r(61);
    const uint32_t R = 3, V = 5000, ld = 5008;
    std::vector<float> lg(size_t(R) * ld, 99.0f);  // padding columns must be ignored
    for (uint32_t row = 0; row < R; ++row) {
        for (uint32_t i = 0; i < V; ++i) lg[size_t(row) * ld + i] = float(r.below(400)) * 0.25f - 50.0f;  // many ties
        lg[size_t(row) * ld + 17u] = NAN;
        lg[size_t(row) * ld + 4999u] = 60.0f;
        lg[size_t(row) * ld + 3u]    = 60.0f;  // tie with 4999: lower id first
    }
    Dev<float>   dl(lg.size()), dvals(size_t(R) * 16u), dv2(size_t(R) * 16u);
    Dev<int32_t> dids(size_t(R) * 16u), di2(size_t(R) * 16u);
    Dev<uint8_t> scr(kn::mg_df_top16_scratch_bytes(R));
    dl.up(lg);
    const int32_t off = 101024;
    CHECK_OK(kn::mg_df_top16_exact(nullptr, dl.p, R, V, ld, off, scr.p, scr.n, dids.p, dvals.p));
    const auto gi = dids.down();
    const auto gv = dvals.down();
    bool       ok = true;
    for (uint32_t row = 0; row < R; ++row) {
        std::vector<std::pair<float, int32_t>> c;
        for (uint32_t i = 0; i < V; ++i) c.emplace_back(lg[size_t(row) * ld + i], int32_t(i) + off);
        int32_t ids[16];
        float   vals[16];
        host_top16(c, ids, vals);
        for (uint32_t j = 0; j < 16u; ++j) ok = ok && gi[row * 16u + j] == ids[j] && fbits(gv[row * 16u + j]) == fbits(vals[j]);
    }
    CHECK(ok);
    CHECK(gi[0] == 3 + off && gi[1] == 4999 + off);

    // Two-list merge in the engine's TP packing [ids (R x 16) | vals (R x 16)] per rank.
    const uint64_t     ne = uint64_t(R) * 16u;
    std::vector<float> lg2(size_t(R) * V);
    for (auto& v : lg2) v = float(r.below(400)) * 0.25f - 50.0f;
    Dev<float> dl2(lg2.size());
    dl2.up(lg2);
    Dev<int32_t> dpack(4u * ne);
    CHECK_OK(kn::mg_df_top16_exact(nullptr, dl.p, R, V, ld, 0, scr.p, scr.n, dpack.p, reinterpret_cast<float*>(dpack.p + ne)));
    CHECK_OK(kn::mg_df_top16_exact(nullptr, dl2.p, R, V, 0u, int32_t(V), scr.p, scr.n, dpack.p + 2u * ne,
                                   reinterpret_cast<float*>(dpack.p + 3u * ne)));
    CHECK_OK(kn::mg_df_top16_merge_exact(nullptr, dpack.p, reinterpret_cast<const float*>(dpack.p + ne), 2u, 2u * ne, R, di2.p,
                                         dv2.p));
    const auto mi = di2.down();
    const auto mv = dv2.down();
    bool       ok2 = true;
    for (uint32_t row = 0; row < R; ++row) {
        std::vector<std::pair<float, int32_t>> c;
        for (uint32_t i = 0; i < V; ++i) c.emplace_back(lg[size_t(row) * ld + i], int32_t(i));
        for (uint32_t i = 0; i < V; ++i) c.emplace_back(lg2[size_t(row) * V + i], int32_t(V + i));
        int32_t ids[16];
        float   vals[16];
        host_top16(c, ids, vals);
        for (uint32_t j = 0; j < 16u; ++j) ok2 = ok2 && mi[row * 16u + j] == ids[j] && fbits(mv[row * 16u + j]) == fbits(vals[j]);
    }
    CHECK(ok2);
    CHECK(!kn::mg_df_top16_exact(nullptr, dl.p, R, V, ld, off, scr.p, 16u, dids.p, dvals.p).ok());
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused W4A16 drafter kernels (mg_dflash_mma.cu) vs the unfused reference launchers
// ---------------------------------------------------------------------------------------------------------------------
struct NvW {
    std::unique_ptr<Dev<uint8_t>> w, s;
    kn::MgNvfp4Weight             v{};
};
NvW make_nvw(const std::vector<uint8_t>& wq, const std::vector<uint8_t>& ws, uint32_t N, uint32_t K, float s2) {
    NvW o;
    o.w = std::make_unique<Dev<uint8_t>>(wq.size());
    o.s = std::make_unique<Dev<uint8_t>>(ws.size());
    o.w->up(wq);
    o.s->up(ws);
    o.v.w            = o.w->p;
    o.v.s_block      = o.s->p;
    o.v.scalar_scale = s2;
    o.v.n            = N;
    o.v.k            = K;
    return o;
}
void rand_nvfp4(Rng& r, uint32_t N, uint32_t K, std::vector<uint8_t>* wq, std::vector<uint8_t>* ws) {
    wq->assign(size_t(N) * K / 2u, 0u);
    ws->assign(size_t(N) * K / 16u, 0u);
    for (auto& b : *wq) b = uint8_t(r.below(256));
    for (auto& b : *ws) b = uint8_t(0x30u + r.below(9));
}
NvW rand_nvw(Rng& r, uint32_t N, uint32_t K, float s2) {
    std::vector<uint8_t> wq, ws;
    rand_nvfp4(r, N, K, &wq, &ws);
    return make_nvw(wq, ws, N, K, s2);
}

// Q | K | V in one launch == three mg_nvfp4_w4a16_r16_mma(BF16) calls, BITWISE (every per-segment tiling: N >= 12288
// (8, 1), >= 3072 (4, 2), >= 768 (2, 4), small (1, 8); N tails; R = 15 and R = 1; Q absent == context ingest).
void test_fused_qkv() {
    Rng            r(81);
    const uint32_t K = 256;
    struct Case {
        uint32_t nq, nk, nv;
    };
    for (const Case cs : {Case{12296u, 3080u, 776u}, Case{0u, 100u, 136u}, Case{4096u, 1024u, 1024u}}) {
        for (const uint32_t R : {15u, 1u}) {
            const auto    x = rand_bf(r, size_t(R) * K, 1.0f);
            Dev<uint16_t> dx(x.size());
            dx.up(x);
            const uint32_t ns[3] = {cs.nq, cs.nk, cs.nv};
            NvW            w[3];
            std::unique_ptr<Dev<uint16_t>> of[3], ou[3];
            for (int i = 0; i < 3; ++i) {
                if (ns[i] == 0u) continue;
                w[i]  = rand_nvw(r, ns[i], K, 0.02f + 0.01f * float(i));
                of[i] = std::make_unique<Dev<uint16_t>>(size_t(R) * ns[i]);
                ou[i] = std::make_unique<Dev<uint16_t>>(size_t(R) * ns[i]);
                CHECK_OK(kn::mg_nvfp4_w4a16_r16_mma(nullptr, dx.p, w[i].v, ou[i]->p, DType::BF16, R));
            }
            const kn::MgNvfp4Weight none{};
            CHECK_OK(kn::mg_df_qkv_w4a16_mma(nullptr, dx.p, ns[0] ? w[0].v : none, ns[0] ? of[0]->p : nullptr,
                                             w[1].v, of[1]->p, w[2].v, of[2]->p, R));
            bool same = true;
            for (int i = 0; i < 3; ++i) {
                if (ns[i] != 0u) same = same && of[i]->down() == ou[i]->down();
            }
            CHECK(same);
        }
    }
    // Refusals: mismatched K, aliasing, rows > 16.
    NvW            a = rand_nvw(r, 64u, K, 1.0f), b = rand_nvw(r, 64u, 2u * K, 1.0f);
    Dev<uint16_t>  dx(size_t(16) * 2u * K), o1(16u * 64u), o2(16u * 64u);
    CHECK(!kn::mg_df_qkv_w4a16_mma(nullptr, dx.p, a.v, o1.p, b.v, o2.p, a.v, o2.p, 4u).ok());
    CHECK(!kn::mg_df_qkv_w4a16_mma(nullptr, dx.p, a.v, dx.p, a.v, o1.p, a.v, o2.p, 4u).ok());
    CHECK(!kn::mg_df_qkv_w4a16_mma(nullptr, dx.p, a.v, o1.p, a.v, o2.p, a.v, o2.p, 17u).ok());
}

// gate + up + SwiGLU fused vs W4A16 gate / up (BF16) -> mg_swiglu_exact: within 1 BF16 ulp (fast-math exp).
void test_fused_gate_up() {
    Rng            r(83);
    const uint32_t K = 256;
    for (const uint32_t N : {12304u, 3080u, 520u}) {
        for (const uint32_t R : {15u, 1u}) {
            const auto    x = rand_bf(r, size_t(R) * K, 1.0f);
            Dev<uint16_t> dx(x.size()), dg(size_t(R) * N), du(size_t(R) * N), dref(size_t(R) * N), dout(size_t(R) * N);
            dx.up(x);
            NvW wg = rand_nvw(r, N, K, 0.05f), wu = rand_nvw(r, N, K, 0.04f);
            CHECK_OK(kn::mg_nvfp4_w4a16_r16_mma(nullptr, dx.p, wg.v, dg.p, DType::BF16, R));
            CHECK_OK(kn::mg_nvfp4_w4a16_r16_mma(nullptr, dx.p, wu.v, du.p, DType::BF16, R));
            CHECK_OK(kn::mg_swiglu_exact(nullptr, dg.p, du.p, dref.p, R, N));
            CHECK_OK(kn::mg_df_gate_up_swiglu_w4a16_mma(nullptr, dx.p, wg.v, wu.v, dout.p, R));
            const auto ref = dref.down(), got = dout.down();
            bool       ok  = true;
            size_t     eq  = 0;
            for (size_t i = 0; i < ref.size(); ++i) {
                const float a = bf2f(got[i]), b = bf2f(ref[i]);
                eq += got[i] == ref[i] ? 1u : 0u;
                ok = ok && std::fabs(double(a) - double(b)) <= std::ldexp(std::fmax(std::fabs(double(a)), std::fabs(double(b))), -7) + 1e-30;
            }
            CHECK(ok);
            if (R == 15u) {
                std::printf("[mg_dflash] fused gate/up/SwiGLU N=%u: %.4f%% bitwise == unfused (rest <= 1 BF16 ulp)\n", N,
                            100.0 * double(eq) / double(ref.size()));
            }
        }
    }
    NvW           a = rand_nvw(r, 64u, K, 1.0f), b = rand_nvw(r, 72u, K, 1.0f);
    Dev<uint16_t> dx(size_t(16) * K), o(16u * 72u);
    CHECK(!kn::mg_df_gate_up_swiglu_w4a16_mma(nullptr, dx.p, a.v, b.v, o.p, 4u).ok());  // gate / up shape mismatch
    CHECK(!kn::mg_df_gate_up_swiglu_w4a16_mma(nullptr, dx.p, a.v, a.v, dx.p, 4u).ok());  // out aliases x
}

// Fused lm_head -> top-16 vs mg_nvfp4_w4a16_r16_mma(F32) + mg_df_top16_exact: BITWISE for N >= 12288 (incl. the
// > 64-list two-level merge, exact-tie duplicate rows, a NaN column, a zero tile, vocab offset); sorted / consistent
// with the unfused logits for small N (incl. N < 16 => (-1, -inf) slots).
void test_fused_head() {
    Rng            r(87);
    const uint32_t K = 256, R = 15;
    const int32_t  off = 101024;
    const auto     x   = rand_bf(r, size_t(R) * K, 1.0f);
    Dev<uint16_t>  dx(x.size());
    dx.up(x);
    {
        const uint32_t       N = 12328;  // 193 tiles => 96 CTAs => two-level merge; N % 64 tail
        std::vector<uint8_t> wq, ws;
        rand_nvfp4(r, N, K, &wq, &ws);
        const size_t rb = K / 2u, sbn = K / 16u;
        for (const uint32_t big : {5u, 9000u, 12327u}) {  // identical heavy rows => exact ties among top candidates
            for (size_t j = 0; j < rb; ++j) wq[big * rb + j] = wq[5u * rb + j];
            for (size_t j = 0; j < sbn; ++j) ws[big * sbn + j] = 0x7Eu;  // 448
        }
        ws[77u * sbn] = 0x7Fu;                                                  // NaN scale => NaN logit (-> -inf)
        for (size_t n = 640; n < 704; ++n) std::fill_n(wq.begin() + n * rb, rb, uint8_t(0u));  // zero tile
        NvW            w = make_nvw(wq, ws, N, K, 0.03f);
        Dev<float>     lg(size_t(R) * N);
        Dev<uint8_t>   scr(kn::mg_df_top16_scratch_bytes(R)), hscr(kn::mg_df_lm_head_top16_scratch_bytes(R));
        Dev<int32_t>   ri(R * 16u), fi(R * 16u), f1(16u);
        Dev<float>     rv(R * 16u), fv(R * 16u), v1(16u);
        CHECK_OK(kn::mg_nvfp4_w4a16_r16_mma(nullptr, dx.p, w.v, lg.p, DType::F32, R));
        CHECK_OK(kn::mg_df_top16_exact(nullptr, lg.p, R, N, 0u, off, scr.p, scr.n, ri.p, rv.p));
        CHECK_OK(kn::mg_df_lm_head_top16_mma(nullptr, dx.p, w.v, R, off, hscr.p, hscr.n, fi.p, fv.p));
        const auto gi = fi.down();
        const auto gv = fv.down();
        const auto ei = ri.down();
        const auto ev = rv.down();
        bool       same = true;
        for (size_t i = 0; i < gi.size(); ++i) same = same && gi[i] == ei[i] && fbits(gv[i]) == fbits(ev[i]);
        CHECK(same);
        bool tie_seen = false;  // the duplicate rows tie exactly: lower id first wherever two of them are adjacent
        for (uint32_t row = 0; row < R; ++row) {
            for (uint32_t j = 1; j < 16u; ++j) {
                if (fbits(gv[row * 16u + j]) == fbits(gv[row * 16u + j - 1u])) {
                    tie_seen = true;
                    same     = same && gi[row * 16u + j] > gi[row * 16u + j - 1u];
                }
            }
        }
        CHECK(same);
        CHECK(tie_seen);
        // R = 1 == row 0 of the R = 15 call (rows-exact).
        CHECK_OK(kn::mg_df_lm_head_top16_mma(nullptr, dx.p, w.v, 1u, off, hscr.p, hscr.n, f1.p, v1.p));
        const auto g1 = f1.down();
        const auto gv1 = v1.down();
        bool       r1 = true;
        for (uint32_t j = 0; j < 16u; ++j) r1 = r1 && g1[j] == gi[j] && fbits(gv1[j]) == fbits(gv[j]);
        CHECK(r1);
        CHECK(!kn::mg_df_lm_head_top16_mma(nullptr, dx.p, w.v, R, off, hscr.p, 64u, fi.p, fv.p).ok());   // scratch
        CHECK(!kn::mg_df_lm_head_top16_mma(nullptr, dx.p, w.v, 17u, off, hscr.p, hscr.n, fi.p, fv.p).ok());  // rows
    }
    for (const uint32_t N : {200u, 8u}) {  // small N (single-level merge; N < 16 leaves absent slots)
        NvW          w = rand_nvw(r, N, K, 0.03f);
        Dev<float>   lg(size_t(R) * N);
        Dev<uint8_t> hscr(kn::mg_df_lm_head_top16_scratch_bytes(R));
        Dev<int32_t> fi(R * 16u);
        Dev<float>   fv(R * 16u);
        CHECK_OK(kn::mg_nvfp4_w4a16_r16_mma(nullptr, dx.p, w.v, lg.p, DType::F32, R));
        CHECK_OK(kn::mg_df_lm_head_top16_mma(nullptr, dx.p, w.v, R, 7, hscr.p, hscr.n, fi.p, fv.p));
        const auto l = lg.down();
        const auto gi = fi.down();
        const auto gv = fv.down();
        bool       ok = true;
        for (uint32_t row = 0; row < R; ++row) {
            std::vector<float> s(l.begin() + row * N, l.begin() + (row + 1u) * N);
            std::sort(s.begin(), s.end(), std::greater<float>());
            for (uint32_t j = 0; j < 16u; ++j) {
                const int32_t id = gi[row * 16u + j];
                const float   v  = gv[row * 16u + j];
                if (j >= N) {
                    ok = ok && id == -1 && std::isinf(v) && v < 0.0f;
                    continue;
                }
                ok = ok && id >= 7 && id < int32_t(N) + 7;
                if (id < 7 || id >= int32_t(N) + 7) break;
                const float ref = l[size_t(row) * N + uint32_t(id - 7)];
                ok = ok && close_bf(v, ref, 1e-4, 1e-5) && close_bf(v, s[j], 1e-4, 1e-5);  // value + rank
                if (j > 0u) ok = ok && kn::mg_df_better(gv[row * 16u + j - 1u], gi[row * 16u + j - 1u], v, id);
            }
        }
        CHECK(ok);
    }
}

// Drafter microbench at the real Muse-Glimmer-1.5 TP = 1 layer shapes (H 6656, I 19968, 32 / 8 heads; head = one
// 101024-row vocab shard, i.e. the TP = 2 shard / half of the TP = 1 head,
// B - 1 = 15 head rows, 16 body rows): fused vs unfused, printed only. Constant weights => every logit ties: the fused
// head must return ids vocab_offset + 0..15 (exact-tie rule at scale).
void test_bench() {
    const uint32_t H = 6656, I = 19968, QD = 4096, KVD = 1024, V = 101024, R = 16, Hr = 15;
    const int32_t  off = 101024;
    const auto     mk = [](uint32_t N, uint32_t K) {
        NvW o;
        o.w = std::make_unique<Dev<uint8_t>>(size_t(N) * K / 2u);
        o.s = std::make_unique<Dev<uint8_t>>(size_t(N) * K / 16u);
        (void)cudaMemset(o.w->p, 0x22, o.w->n);  // E2M1 1.0 everywhere
        (void)cudaMemset(o.s->p, 0x38, o.s->n);  // E4M3 1.0
        o.v.w = o.w->p;
        o.v.s_block = o.s->p;
        o.v.scalar_scale = 1.0f / 1024.0f;
        o.v.n = N;
        o.v.k = K;
        return o;
    };
    NvW q = mk(QD, H), k = mk(KVD, H), v = mk(KVD, H), gt = mk(I, H), up = mk(I, H), lm = mk(V, H);
    if (q.w->p == nullptr || gt.w->p == nullptr || lm.w->p == nullptr) {
        std::printf("[mg_dflash] SKIP microbench (allocation failed)\n");
        return;
    }
    std::vector<uint16_t> xh(size_t(R) * H, f2bf(0.5f));
    Dev<uint16_t> x(xh.size()), qo(size_t(R) * QD), ko(size_t(R) * KVD), vo(size_t(R) * KVD), go(size_t(R) * I),
        uo(size_t(R) * I);
    x.up(xh);
    Dev<float>   lg(size_t(Hr) * V);
    Dev<uint8_t> scr(kn::mg_df_top16_scratch_bytes(Hr)), hscr(kn::mg_df_lm_head_top16_scratch_bytes(Hr));
    Dev<int32_t> ids(Hr * 16u);
    Dev<float>   vals(Hr * 16u);
    cudaEvent_t  e0, e1;
    (void)cudaEventCreate(&e0);
    (void)cudaEventCreate(&e1);
    const auto time_us = [&](auto&& fn) {
        constexpr int kIters = 20;
        fn();  // warm-up
        (void)cudaEventRecord(e0);
        for (int i = 0; i < kIters; ++i) fn();
        (void)cudaEventRecord(e1);
        (void)cudaEventSynchronize(e1);
        float ms = 0.0f;
        (void)cudaEventElapsedTime(&ms, e0, e1);
        return double(ms) * 1000.0 / kIters;
    };
    const auto gbs = [](double bytes, double us) { return bytes / (us * 1e3); };
    const double qkv_b = double(QD + 2u * KVD) * H * (0.5 + 1.0 / 16.0);
    const double gu_b  = double(2u * I) * H * (0.5 + 1.0 / 16.0);
    const double lm_b  = double(V) * H * (0.5 + 1.0 / 16.0);
    const double t_qkv_u = time_us([&] {
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p, q.v, qo.p, DType::BF16, R);
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p, k.v, ko.p, DType::BF16, R);
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p, v.v, vo.p, DType::BF16, R);
    });
    const double t_qkv_f = time_us([&] { (void)kn::mg_df_qkv_w4a16_mma(nullptr, x.p, q.v, qo.p, k.v, ko.p, v.v, vo.p, R); });
    const double t_gu_u  = time_us([&] {
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p, gt.v, go.p, DType::BF16, R);
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p, up.v, uo.p, DType::BF16, R);
        (void)kn::mg_swiglu_exact(nullptr, go.p, uo.p, go.p, R, I);
    });
    const double t_gu_f  = time_us([&] { (void)kn::mg_df_gate_up_swiglu_w4a16_mma(nullptr, x.p, gt.v, up.v, go.p, R); });
    const double t_lm_u  = time_us([&] {
        (void)kn::mg_nvfp4_w4a16_r16_mma(nullptr, x.p + H, lm.v, lg.p, DType::F32, Hr);
        (void)kn::mg_df_top16_exact(nullptr, lg.p, Hr, V, 0u, off, scr.p, scr.n, ids.p, vals.p);
    });
    const double t_lm_f  = time_us([&] {
        (void)kn::mg_df_lm_head_top16_mma(nullptr, x.p + H, lm.v, Hr, off, hscr.p, hscr.n, ids.p, vals.p);
    });
    CHECK(cudaGetLastError() == cudaSuccess);
    const auto gi  = ids.down();
    bool       tie = true;
    for (uint32_t row = 0; row < Hr; ++row) {
        for (uint32_t j = 0; j < 16u; ++j) tie = tie && gi[row * 16u + j] == off + int32_t(j);
    }
    CHECK(tie);
    std::printf("[mg_dflash] microbench (TP=1 layer shapes, head = one 101024-row vocab shard (TP=2 / half of TP=1), "
                "us; eff. GB/s of the weight stream):\n");
    std::printf("[mg_dflash]   q|k|v   unfused %8.1f (%6.1f)  fused %8.1f (%6.1f)\n", t_qkv_u, gbs(qkv_b, t_qkv_u),
                t_qkv_f, gbs(qkv_b, t_qkv_f));
    std::printf("[mg_dflash]   gate/up unfused %8.1f (%6.1f)  fused %8.1f (%6.1f)\n", t_gu_u, gbs(gu_b, t_gu_u), t_gu_f,
                gbs(gu_b, t_gu_f));
    std::printf("[mg_dflash]   lm+top16 unfused %7.1f (%6.1f)  fused %8.1f (%6.1f)\n", t_lm_u, gbs(lm_b, t_lm_u), t_lm_f,
                gbs(lm_b, t_lm_f));
    std::printf("[mg_dflash]   est. 5-layer + one-shard head saving %.1f us / step\n",
                5.0 * ((t_qkv_u - t_qkv_f) + (t_gu_u - t_gu_f)) + (t_lm_u - t_lm_f));
    (void)cudaEventDestroy(e0);
    (void)cudaEventDestroy(e1);
}

void test_selector() {
    Rng            r(71);
    const uint32_t K = 15, V = 200, rank = 32;
    const float    mult = 0.19611613513818404f, cap = 20.0f;
    const int32_t  anchor = 7;
    std::vector<float> hp(size_t(K) * rank);
    for (auto& v : hp) v = r.sym(1.0f);
    const auto pcb = rand_bf(r, size_t(V) * rank, 0.5f);
    const auto scb = rand_bf(r, size_t(V) * rank, 0.5f);
    std::vector<int32_t> cid(size_t(K) * 16u);
    std::vector<float>   cv(size_t(K) * 16u);
    for (uint32_t s = 0; s < K; ++s) {
        for (uint32_t j = 0; j < 16u; ++j) {
            cid[s * 16u + j] = (j == 5u) ? -1 : int32_t((s * 37u + j * 11u) % V);  // one absent slot per row
            cv[s * 16u + j]  = r.sym(10.0f);
        }
    }
    Dev<float>    dhp(hp.size()), dcv(cv.size());
    Dev<uint16_t> dp(pcb.size()), ds(scb.size());
    Dev<int32_t>  dci(cid.size()), dout(kn::kMgDfPackInts), dout2(kn::kMgDfPackInts);
    dhp.up(hp);
    dcv.up(cv);
    dp.up(pcb);
    ds.up(scb);
    dci.up(cid);
    CHECK_OK(kn::mg_df_candidate_selector_exact(nullptr, dhp.p, dp.p, ds.p, dci.p, dcv.p, anchor, K, V, rank, mult, cap,
                                                dout.p));
    const auto out = dout.down();
    CHECK(out[0] == int32_t(K));
    int32_t prev  = anchor;
    bool    ok    = true;
    for (uint32_t s = 0; s < K && ok; ++s) {
        double best = -INFINITY, second = -INFINITY;
        int32_t bi = -1;
        std::vector<double> l(16, -INFINITY);
        for (uint32_t j = 0; j < 16u; ++j) {
            const int32_t id = cid[s * 16u + j];
            if (id < 0) continue;
            double d = 0.0;
            for (uint32_t i = 0; i < rank; ++i) {
                d += double(bf2f(scb[size_t(id) * rank + i])) * double(fmul(bf2f(pcb[size_t(prev) * rank + i]), hp[s * rank + i]));
            }
            l[j] = double(cap) * std::tanh(double(cv[s * 16u + j]) * mult / cap) + d;
            if (l[j] > best || (l[j] == best && id < bi)) {
                second = best;
                best   = l[j];
                bi     = id;
            } else if (l[j] > second) {
                second = l[j];
            }
        }
        double sum = 0.0;
        for (uint32_t j = 0; j < 16u; ++j) {
            if (cid[s * 16u + j] >= 0) sum += std::exp(l[j] - best);
        }
        if (best - second < 1e-3) break;  // near tie: FP order may pick either; the chain diverges from here
        float prob = 0.0f;
        std::memcpy(&prob, &out[1u + 16u + s], 4);
        ok   = out[1u + s] == bi && std::fabs(double(prob) - 1.0 / sum) <= 1e-4;
        prev = bi;
    }
    CHECK(ok);
    // d_params anchor (ids[0]) == host anchor argument, bitwise.
    kn::MgDfStepParamsDev sp{};
    sp.ids[0] = anchor;
    Dev<kn::MgDfStepParamsDev> dsp(1);
    (void)cudaMemcpy(dsp.p, &sp, sizeof(sp), cudaMemcpyHostToDevice);
    CHECK_OK(kn::mg_df_candidate_selector_exact(nullptr, dhp.p, dp.p, ds.p, dci.p, dcv.p, -1, K, V, rank, mult, cap,
                                                dout2.p, dsp.p));
    CHECK(dout2.down() == out);
    // A row without any valid candidate ends the chain.
    std::vector<int32_t> cid2 = cid;
    for (uint32_t j = 0; j < 16u; ++j) cid2[3u * 16u + j] = -1;
    dci.up(cid2);
    CHECK_OK(kn::mg_df_candidate_selector_exact(nullptr, dhp.p, dp.p, ds.p, dci.p, dcv.p, anchor, K, V, rank, mult, cap,
                                                dout.p));
    const auto out3 = dout.down();
    CHECK(out3[0] == 3 && out3[1u + 3u] == 0);
}

void test_audit() {
    uint32_t lb = 99, regs = 0, n = 0;
    CHECK_OK(kn::mg_df_kernel_attrs_for_test(&lb, &regs, &n));
    CHECK(lb == 0u);
    CHECK(n == 13u);  // 9 exact + 4 mma (linear, fused qkv, fused gate/up/SwiGLU, fused lm_head -> top-16)
    std::printf("[mg_dflash] kernel audit: %u kernels, max localSizeBytes %u, max regs %u\n", n, lb, regs);
}

// =====================================================================================================================
// Drafter runtime on a synthetic checkpoint
// =====================================================================================================================
struct Fixture {
    mg::MgDFlashConfig cfg;
    std::string        dir;
};

std::string shape_json(const dd::StSpec& s) {
    std::string o = "[";
    for (uint32_t d = 0; d < s.rank; ++d) o += (d ? "," : "") + std::to_string(s.dims[d]);
    return o + "]";
}

bool write_fixture(const std::string& dir, const mg::MgDFlashConfig& c) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(dir, ec);
    for (const auto& e : fs::directory_iterator(dir, ec)) fs::remove(e.path(), ec);
    std::string ids;
    for (size_t i = 0; i < c.target_layer_ids.size(); ++i) ids += (i ? "," : "") + std::to_string(c.target_layer_ids[i]);
    std::ofstream cf(dir + "/config.json");
    cf << "{\"architectures\":[\"DFlash2DraftModel\"],\"model_type\":\"qwen3\",\"hidden_size\":" << c.hidden_size
       << ",\"num_hidden_layers\":" << c.num_layers << ",\"num_attention_heads\":" << c.num_q_heads
       << ",\"num_key_value_heads\":" << c.num_kv_heads << ",\"head_dim\":128,\"intermediate_size\":" << c.intermediate_size
       << ",\"rms_norm_eps\":1e-05,\"rope_theta\":500000.0,\"sliding_window\":" << c.sliding_window
       << ",\"is_causal\":false,\"vocab_size\":" << c.vocab_size << ",\"dflash_config\":{\"block_size\":16,\"mask_token_id\":"
       << c.mask_token_id << ",\"target_layer_ids\":[" << ids << "],\"conv_kernel_size\":2,\"conv_group_size\":16,"
       << "\"selector_rank\":" << c.selector_rank << ",\"selector_top_k\":16}}";
    cf.close();
    // Two files (even / odd tensors), odd file with the "model." prefix.
    const std::vector<dd::StSpec> specs = dd::expected_tensors(c, c.vocab_size);
    Rng                           r(81);
    for (uint32_t f = 0; f < 2u; ++f) {
        std::string          hdr = "{\"__metadata__\":{\"format\":\"pt\"}";
        std::vector<uint8_t> data;
        for (size_t i = f; i < specs.size(); i += 2u) {
            const dd::StSpec& s = specs[i];
            uint64_t numel = 1;
            for (uint32_t d = 0; d < s.rank; ++d) numel *= s.dims[d];
            const uint64_t b = data.size();
            data.resize(b + numel * dd::st_dtype_bytes(s.dtype));
            uint8_t* p = data.data() + b;
            for (uint64_t e = 0; e < numel; ++e) {
                switch (s.dtype) {
                    case dd::StDtype::U8: p[e] = uint8_t(r.below(256)); break;
                    case dd::StDtype::F8E4M3: p[e] = uint8_t(0x30u + r.below(9)); break;
                    case dd::StDtype::F32: {
                        const float v = 0.02f;
                        std::memcpy(p + 4u * e, &v, 4);
                        break;
                    }
                    case dd::StDtype::BF16: {
                        const bool  norm = s.name.find("norm") != std::string::npos;
                        const float v    = norm ? 1.0f + r.sym(0.1f) : r.sym(0.2f);
                        const uint16_t h = f2bf(v);
                        std::memcpy(p + 2u * e, &h, 2);
                        break;
                    }
                }
            }
            hdr += ",\"" + std::string(f == 1u ? "model." : "") + s.name + "\":{\"dtype\":\"" + dd::st_dtype_name(s.dtype) +
                   "\",\"shape\":" + shape_json(s) + ",\"data_offsets\":[" + std::to_string(b) + "," +
                   std::to_string(data.size()) + "]}";
        }
        hdr += "}";
        while (hdr.size() % 8u != 0u) hdr += ' ';
        std::ofstream of(dir + "/model-0000" + std::to_string(f + 1u) + "-of-00002.safetensors", std::ios::binary);
        uint8_t       len8[8];
        uint64_t      len = hdr.size();
        for (int i = 0; i < 8; ++i) len8[i] = uint8_t(len >> (8 * i));
        of.write(reinterpret_cast<const char*>(len8), 8);
        of.write(hdr.data(), std::streamsize(hdr.size()));
        of.write(reinterpret_cast<const char*>(data.data()), std::streamsize(data.size()));
        if (!of) return false;
    }
    return true;
}

// Field-wise BITWISE equality of two proposals (memcmp per field: no struct padding compared).
bool same_proposal(const mg::MgDFlashProposal& a, const mg::MgDFlashProposal& b) {
    return a.k == b.k && a.from_suffix == b.from_suffix && std::memcmp(a.ids, b.ids, sizeof(a.ids)) == 0 &&
           std::memcmp(a.probs, b.probs, sizeof(a.probs)) == 0 && std::memcmp(a.alt_ids, b.alt_ids, sizeof(a.alt_ids)) == 0 &&
           std::memcmp(a.alt_probs, b.alt_probs, sizeof(a.alt_probs)) == 0 &&
           std::memcmp(a.alt2_ids, b.alt2_ids, sizeof(a.alt2_ids)) == 0 &&
           std::memcmp(a.alt3_ids, b.alt3_ids, sizeof(a.alt3_ids)) == 0 && a.has_tree == b.has_tree &&
           a.tree_n_nodes == b.tree_n_nodes && a.tree_max_depth == b.tree_max_depth &&
           std::memcmp(a.tree_ids, b.tree_ids, sizeof(a.tree_ids)) == 0 &&
           std::memcmp(a.tree_parents, b.tree_parents, sizeof(a.tree_parents)) == 0;
}

// Sets (value != nullptr) or unsets env var `name` for the scope; restores the previous state on exit.
struct ScopedEnv {
    const char* name;
    bool        had;
    std::string prev;
    ScopedEnv(const char* n, const char* value) : name(n), had(std::getenv(n) != nullptr) {
        if (had) prev = std::getenv(n);
        if (value != nullptr) setenv(n, value, 1);
        else unsetenv(n);
    }
    ~ScopedEnv() {
        if (had) setenv(name, prev.c_str(), 1);
        else unsetenv(name);
    }
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;
};

// Wave G6a: the w4f gate / up / SwiGLU fusion (default on; STATOR_NO_MG_DF_W4F=1 rollback) and the opt-in w4f single
// linear (STATOR_MG_DF_W4F_LINEAR=1: o_proj / down / NVFP4 kp) are BITWISE == the r16 W4A16 path, so every proposal
// field (ids, probs, alternates, tree) must be identical across the three drafters, eager warm-up / capture / replay.
void test_drafter_w4f(stator::CudaDevice& dev, stator::CudaStream& st, const std::string& dir,
                      const mg::MgDFlashTarget& t, uint32_t V) {
    constexpr const char* kNoW4f     = "STATOR_NO_MG_DF_W4F";      // == mg_dflash.cpp kMgDfNoW4fEnv
    constexpr const char* kW4fLinear = "STATOR_MG_DF_W4F_LINEAR";  // == mg_dflash.cpp kMgDfW4fLinearEnv
    const bool w4 = !dd::env_flag_disables(std::getenv(kn::kMgNoW4a16MmaEnv)) &&
                    !dd::env_flag_disables(std::getenv(mg::kMgDfNoMmaEnv));
    if (!w4) std::printf("[mg_dflash] NOTE w4f bitwise check vacuous (W4A16 MMA rolled back: w4f latches off)\n");
    constexpr int kProps = 5;  // slot 0: warm-up, capture, replay, k_req 5; slot 1: other anchor / window
    // mode 0: w4f default (on), 1: STATOR_NO_MG_DF_W4F=1, 2: w4f + opt-in single linear.
    mg::MgDFlashProposal res[3][kProps];
    for (int mode = 0; mode < 3; ++mode) {
        ScopedEnv no_w4f(kNoW4f, mode == 1 ? "1" : nullptr);
        ScopedEnv w4f_lin(kW4fLinear, mode == 2 ? "1" : nullptr);
        // Opt-ins that take gate / up off the W4A16 r16 path in every mode would make the check vacuous.
        ScopedEnv no_fused_mlp("STATOR_MG_DFLASH_FUSED_MLP", nullptr);  // == mg_dflash.cpp kMgDfFusedMlpEnv
        ScopedEnv no_mxf4_body("STATOR_NO_MG_DF_MXF4_BODY", "1");  // == mg_dflash_mxf4.hpp kMgNoDfMxf4BodyEnv
        mg::MgDFlashOptions o{};
        o.num_slots          = 2;
        o.enable_cuda_graphs = true;
        std::unique_ptr<mg::MgDFlashDrafter> d;
        CHECK_OK(mg::MgDFlashDrafter::create(dev, st, dir, o, t, &d));
        if (!d) return;
        CHECK_OK(d->ingest(st, 0u, 0u, 40u, 0u));
        for (int i = 0; i < 3; ++i) CHECK_OK(d->propose(st, 0u, 7, 40u, 15u, &res[mode][i]));
        CHECK_OK(d->propose(st, 0u, 7, 40u, 5u, &res[mode][3]));
        CHECK_OK(d->ingest(st, 1u, 0u, 64u, 0u));
        CHECK_OK(d->propose(st, 1u, 3, 64u, 15u, &res[mode][4]));
        bool in_vocab = true;
        for (int i = 0; i < kProps; ++i) {
            in_vocab = in_vocab && res[mode][i].k <= 15u;
            for (uint32_t j = 0; j < res[mode][i].k; ++j)
                in_vocab = in_vocab && res[mode][i].ids[j] >= 0 && uint32_t(res[mode][i].ids[j]) < V;
        }
        CHECK(in_vocab);
        CHECK(same_proposal(res[mode][1], res[mode][0]) && same_proposal(res[mode][2], res[mode][0]));
    }
    bool on_off = true, lin_on = true;
    for (int i = 0; i < kProps; ++i) {
        on_off = on_off && same_proposal(res[0][i], res[1][i]);
        lin_on = lin_on && same_proposal(res[2][i], res[0][i]);
    }
    CHECK(on_off);  // w4f gate / up / SwiGLU on == STATOR_NO_MG_DF_W4F=1 (bitwise)
    CHECK(lin_on);  // + STATOR_MG_DF_W4F_LINEAR=1 single linear == default (bitwise)
}

void test_drafter() {
    if (!stator::format::json_meta_backend_available()) {
        std::printf("[mg_dflash] SKIP drafter runtime (no simdjson backend)\n");
        return;
    }
    mg::MgDFlashConfig c;
    c.num_layers        = 2;
    c.hidden_size       = 64;
    c.intermediate_size = 128;
    c.num_q_heads       = 2;
    c.num_kv_heads      = 2;
    c.vocab_size        = 96;
    c.sliding_window    = 64;
    c.selector_rank     = 32;
    c.mask_token_id     = 95;
    c.target_layer_ids  = {0u, 1u};
    CHECK(dd::expected_tensors(c, c.vocab_size).size() == 8u + 29u * 2u);
    const std::string dir = "./mg_dflash_fixture";
    CHECK(write_fixture(dir, c));
    mg::MgDFlashConfig parsed;
    {
        std::ifstream     f(dir + "/config.json");
        const std::string text((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        CHECK_OK(dd::parse_config_json(text, &parsed));
    }
    CHECK(parsed.hidden_size == 64u && parsed.num_layers == 2u && parsed.target_layer_ids.size() == 2u && !parsed.is_causal);

    std::unique_ptr<stator::CudaDevice> dev;
    std::unique_ptr<stator::CudaStream> st;
    CHECK_OK(stator::CudaDevice::create(&dev, 0));
    if (!dev) return;
    CHECK_OK(stator::CudaStream::create(*dev, &st));
    if (!st) return;

    Rng            r(91);
    const uint32_t V = c.vocab_size, H = c.hidden_size, T = 2, taps_rows = 64;
    std::vector<uint8_t> ew(size_t(V) * H / 2u), es(size_t(V) * H / 16u), lw(ew.size()), ls(es.size());
    for (auto& b : ew) b = uint8_t(r.below(256));
    for (auto& b : lw) b = uint8_t(r.below(256));
    for (auto& b : es) b = uint8_t(0x30u + r.below(9));
    for (auto& b : ls) b = uint8_t(0x30u + r.below(9));
    const auto    taps = rand_bf(r, size_t(taps_rows) * T * H, 1.0f);
    Dev<uint8_t>  dew(ew.size()), des(es.size()), dlw(lw.size()), dls(ls.size());
    Dev<uint16_t> dtaps(taps.size());
    dew.up(ew);
    des.up(es);
    dlw.up(lw);
    dls.up(ls);
    dtaps.up(taps);
    mg::MgDFlashTarget t{};
    t.embed_w             = dew.p;
    t.embed_s             = des.p;
    t.embed_scale2        = 0.05f;
    t.lm_w                = dlw.p;
    t.lm_s                = dls.p;
    t.lm_scale2           = 0.05f;
    t.vocab_size          = V;
    t.vocab_local         = V;
    t.vocab_lo            = 0;
    t.hidden_size         = H;
    t.output_multiplier   = 0.19611613513818404f;
    t.final_logit_softcap = 20.0f;
    t.taps                = dtaps.p;
    t.taps_rows           = taps_rows;

    mg::MgDFlashProposal props[4];
    for (int graphs = 1; graphs >= 0; --graphs) {
        mg::MgDFlashOptions o{};
        o.num_slots          = 3;
        o.enable_cuda_graphs = graphs != 0;
        std::unique_ptr<mg::MgDFlashDrafter> d;
        CHECK_OK(mg::MgDFlashDrafter::create(*dev, *st, dir, o, t, &d));
        if (!d) return;
        CHECK(d->num_taps() == T && d->config().block_size == 16u);
        {
            const bool w4 = !dd::env_flag_disables(std::getenv(kn::kMgNoW4a16MmaEnv)) &&
                            !dd::env_flag_disables(std::getenv(mg::kMgDfNoMmaEnv));
            CHECK(d->fused_enabled() == (w4 && !dd::env_flag_disables(std::getenv(mg::kMgDfNoFusedEnv))));
            CHECK(d->fused_head_enabled() == (w4 && !dd::env_flag_disables(std::getenv(mg::kMgDfNoFusedHeadEnv))));
            CHECK(!d->bf16_allreduce_enabled());  // TP = 1
        }
        CHECK_OK(d->ingest(*st, 0u, 0u, 40u, 0u));  // 3 chunks (16, 16, 8)
        CHECK(d->slot_kv_len(0u) == 40u);
        // graphs on: eager warm-up, capture, replay (same state each time => identical proposals).
        const int reps = graphs != 0 ? 3 : 1;
        for (int i = 0; i < reps; ++i) {
            mg::MgDFlashProposal p{};
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &p));
            CHECK(d->slot_kv_len(0u) == 40u);
            CHECK(p.k <= 15u);
            bool in_vocab = true;
            for (uint32_t j = 0; j < p.k; ++j) in_vocab = in_vocab && p.ids[j] >= 0 && uint32_t(p.ids[j]) < V;
            CHECK(in_vocab);
            props[graphs != 0 ? i : 3] = p;
        }
        if (graphs != 0) {
            CHECK(d->graph_captures() + (d->graphs_enabled() ? 0u : 1u) >= 1u);
        }
        // Shorter k_req returns the prefix of the same chain.
        mg::MgDFlashProposal p5{};
        CHECK_OK(d->propose(*st, 0u, 7, 40u, 5u, &p5));
        bool prefix = p5.k <= 5u;
        for (uint32_t j = 0; j < p5.k; ++j) prefix = prefix && p5.ids[j] == props[graphs != 0 ? 0 : 3].ids[j];
        CHECK(prefix);
        // Wave G8a: need_host_pack = false (TP = 2 rank 1) runs the same device step + kv_len clamp with NO read-back
        // (no D2H / synchronize / host decode: k = k_req, everything else default). Unsynchronized proposals with
        // varying params (more than the 8-slot pinned param ring) leave the drafter state intact: the next full
        // propose reproduces the reference chain bit for bit.
        {
            const mg::MgDFlashProposal& ref = props[graphs != 0 ? 0 : 3];
            mg::MgDFlashProposal        pn{};
            pn.ids[0] = 12345;  // reset by propose
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &pn, /*need_host_pack=*/false));
            CHECK(pn.k == 15u && !pn.from_suffix && pn.ids[0] == 0 && pn.alt_ids[0] == -1 && !pn.has_tree);
            CHECK(d->slot_kv_len(0u) == 40u);
            CHECK_OK(st->synchronize());
            mg::MgDFlashProposal pf{};
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &pf));
            CHECK(pf.k == ref.k && std::memcmp(pf.ids, ref.ids, sizeof(ref.ids)) == 0 &&
                  std::memcmp(pf.probs, ref.probs, sizeof(ref.probs)) == 0);
            for (uint32_t i = 0; i < 12u; ++i) {
                CHECK_OK(d->propose(*st, 0u, int32_t(1u + i % 5u), 40u, 1u + i % 15u, &pn, /*need_host_pack=*/false));
                CHECK(pn.k == 1u + i % 15u && d->slot_kv_len(0u) == 40u);
            }
            mg::MgDFlashProposal pg{};
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &pg));
            CHECK(pg.k == ref.k && std::memcmp(pg.ids, ref.ids, sizeof(ref.ids)) == 0 &&
                  std::memcmp(pg.probs, ref.probs, sizeof(ref.probs)) == 0);
        }
        // Round 1 lazy ingest: segments replayed through MgPendingTaps leave the drafter in the same state as eager ingests
        // (same proposal bits), for mixed <= 16-row (merged) and > 16-row (batched path) segments.
        for (const std::vector<uint32_t>& segs :
             {std::vector<uint32_t>{5u, 3u, 7u, 9u, 1u}, std::vector<uint32_t>{4u, 20u, 2u, 6u}, std::vector<uint32_t>{33u, 7u}}) {
            d->reset_slot(0u);
            d->reset_slot(2u);
            mg::MgPendingTaps pt{};
            uint32_t          pos = 0u;
            for (const uint32_t n : segs) {
                CHECK_OK(d->ingest(*st, 0u, pos, n, pos));  // eager: tap row == position
                CHECK(pt.can_append(pos, n) && pt.append(pos, n) == pos);
                pos += n;
            }
            while (!pt.empty()) {
                const mg::MgPendingTaps::Call pc = pt.next();
                CHECK(pc.n > 0u);
                if (pc.n == 0u) break;
                CHECK_OK(d->ingest(*st, 2u, pc.pos, pc.n, pc.row));
                pt.advance(pc.n);
            }
            CHECK(d->slot_kv_len(0u) == pos && d->slot_kv_len(2u) == pos);
            mg::MgDFlashProposal pe{}, pl{};
            CHECK_OK(d->propose(*st, 0u, 7, pos, 15u, &pe));
            CHECK_OK(d->propose(*st, 2u, 7, pos, 15u, &pl));
            CHECK(pe.k == pl.k && std::memcmp(pe.ids, pl.ids, sizeof(pe.ids)) == 0 &&
                  std::memcmp(pe.probs, pl.probs, sizeof(pe.probs)) == 0 &&
                  std::memcmp(pe.alt_probs, pl.alt_probs, sizeof(pe.alt_probs)) == 0);
        }
        d->reset_slot(2u);
        // Long-prompt skip: window rules (window 64).
        CHECK_OK(d->skip_to(1u, 100u));
        CHECK_OK(d->ingest_append(*st, 1u, 100u, 10u, 0u));
        mg::MgDFlashProposal pw{};
        CHECK(!d->propose(*st, 1u, 3, 110u, 4u, &pw).ok());  // window [47, 110) not resident
        CHECK_OK(d->ingest_append(*st, 1u, 110u, 54u, 10u));
        CHECK_OK(d->propose(*st, 1u, 3, 164u, 4u, &pw));     // window [101, 164) resident
        CHECK(!d->ingest(*st, 2u, 5u, 4u, 0u).ok());          // hole: kv_len 0 < pos0 5
        CHECK(!d->ingest_append(*st, 2u, 3u, 4u, 0u).ok());   // pos0 != kv_len
        CHECK(!d->ingest(*st, 2u, 0u, 70u, 0u).ok());         // beyond the tap buffer
        CHECK(!d->propose(*st, 2u, 3, 0u, 16u, &pw).ok());    // k_req > 15
        // Suffix bypass: [1..11, 1..6] => the 6-gram 1..6 recurs, continuation 7, 8, ... capped by match_len 6.
        std::vector<int32_t> hist = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 1, 2, 3, 4, 5, 6};
        mg::MgDFlashProposal sp{};
        if (d->suffix_enabled()) {
            CHECK(d->try_suffix_propose(hist, 15u, &sp) && sp.from_suffix && sp.k == 6u && sp.ids[0] == 7 && sp.ids[5] == 1);
        }
    }
    bool same = true;
    for (int i = 1; i < 3; ++i) {
        same = same && props[i].k == props[0].k && std::memcmp(props[i].ids, props[0].ids, sizeof(props[0].ids)) == 0 &&
               std::memcmp(props[i].probs, props[0].probs, sizeof(props[0].probs)) == 0;
    }
    CHECK(same);  // eager warm-up == capture == replay
    CHECK(props[3].k == props[0].k && std::memcmp(props[3].ids, props[0].ids, sizeof(props[0].ids)) == 0 &&
          std::memcmp(props[3].probs, props[0].probs, sizeof(props[0].probs)) == 0);  // graphs on == off

    // Rollback flags (cached at create()): fused q|k|v + gate/up and the fused head off => per-projection GEMVs, the
    // logits buffer and mg_df_top16_exact. Not bitwise vs fused (fast-math SwiGLU; the V = 96 head's K order).
    {
        const char* prev_f = std::getenv(mg::kMgDfNoFusedEnv);
        const char* prev_h = std::getenv(mg::kMgDfNoFusedHeadEnv);
        const std::string keep_f = prev_f != nullptr ? prev_f : "", keep_h = prev_h != nullptr ? prev_h : "";
        setenv(mg::kMgDfNoFusedEnv, "1", 1);
        setenv(mg::kMgDfNoFusedHeadEnv, "1", 1);
        mg::MgDFlashOptions o{};
        o.num_slots = 1;
        std::unique_ptr<mg::MgDFlashDrafter> d;
        CHECK_OK(mg::MgDFlashDrafter::create(*dev, *st, dir, o, t, &d));
        if (d) {
            CHECK(!d->fused_enabled() && !d->fused_head_enabled());
            CHECK_OK(d->ingest(*st, 0u, 0u, 40u, 0u));
            mg::MgDFlashProposal a{}, b{};
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &a));  // eager warm-up
            CHECK_OK(d->propose(*st, 0u, 7, 40u, 15u, &b));  // capture
            bool in_vocab = a.k <= 15u;
            for (uint32_t j = 0; j < a.k; ++j) in_vocab = in_vocab && a.ids[j] >= 0 && uint32_t(a.ids[j]) < V;
            CHECK(in_vocab);
            CHECK(a.k == b.k && std::memcmp(a.ids, b.ids, sizeof(a.ids)) == 0);
        }
        if (prev_f != nullptr) setenv(mg::kMgDfNoFusedEnv, keep_f.c_str(), 1);
        else unsetenv(mg::kMgDfNoFusedEnv);
        if (prev_h != nullptr) setenv(mg::kMgDfNoFusedHeadEnv, keep_h.c_str(), 1);
        else unsetenv(mg::kMgDfNoFusedHeadEnv);
    }

    test_drafter_w4f(*dev, *st, dir, t, V);
}

} // namespace

int main() {
    test_cpu();
    int n_dev = 0;
    const cudaError_t pe = cudaGetDeviceCount(&n_dev);
    if (pe != cudaSuccess || n_dev == 0) {
        (void)cudaGetLastError();
        std::printf("[mg_dflash] no CUDA device: CPU section only (%d checks, %d failures)\n", g_checks, g_fail);
        return g_fail != 0 ? 1 : 77;
    }
    test_tap();
    test_tap_clip();
    test_conv();
    test_qk_rope_ring();
    test_block_attn();
    test_linear();
    test_top16();
    test_fused_qkv();
    test_fused_gate_up();
    test_fused_head();
    test_selector();
    test_audit();
    test_drafter();
    test_bench();
    std::printf("[mg_dflash] %d checks, %d failures\n", g_checks, g_fail);
    return g_fail != 0 ? 1 : 0;
}
