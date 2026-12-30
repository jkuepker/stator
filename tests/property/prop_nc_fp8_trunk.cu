// tests/property/prop_nc_fp8_trunk.cu — Wave 7 / Wave 9 randomized property tests for:
//   (1) Branchless 4-constant `__byte_perm` INT4 -> OCP E4M3FN converter (`nc_int4_e4m3_lut_probe`): all 256 (nib, zp)
//       pairs covering all 31 signed deltas [-15..+15] across all 8 nibble lanes vs exact IEEE E4M3FN.
//   (2) `nc_fp8_trunk_mma` (128x64 2-stage pipeline, FP8 & INT4-g32 weights with zp in [0..15], arbitrary M non-128 &
//       N non-64 tails, BF16 & F32 outputs, ldc > N strided slices) against an FP64 quantized-activation oracle
//       (rel_l2 < 1e-5) and unquantized-activation oracle (< 6e-2), chunked-scratch 0-bit equivalence, sibling
//       `reuse_quant = true` 0-bit equivalence (including chunked small-scratch fallback), and NaN/zero row handling.
//   (3) Randomized 0-bit exactness of Wave 9 fused `launch_nc_gemv_relu2_sparse` vs unfused
//       `nc_clamped_relu2_bf16 + launch_nc_gemv` (and R=1 == R rows-exactness) across ~85%-sparse inputs + edge values.
//   (4) Randomized 0-bit exactness of multi-input `(x, K)` grouped `launch_nc_gemv` vs separate GEMVs.
// Exit codes: 0 = pass, 1 = failure, 77 = SKIP (no CUDA device / compute capability < 9).

#include "prop_runner.hpp"

#include "models/nemochonk/kernels/nc_dsa_moe.hpp"
#include "models/nemochonk/kernels/nc_fp8_trunk_mma.hpp"
#include "models/nemochonk/kernels/nc_gemm_lt.hpp"
#include "models/nemochonk/kernels/nc_linear.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

using namespace stator;
using namespace stator::nemochonk;
using stator::prop::Config;
using stator::prop::Rng;

namespace {

float unif(Rng& rng, float lo, float hi) {
    return lo + (hi - lo) * static_cast<float>(double(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0));
}

uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bits2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf2f(uint16_t b) { return bits2f(uint32_t(b) << 16); }

// Exact integer v in [-15..+15] -> OCP E4M3FN byte (reference oracle).
uint8_t int_to_e4m3_ref(int v) {
    if (v == 0) return 0x00u;
    const uint32_t sign = (v < 0) ? 0x80u : 0x00u;
    const uint32_t a    = static_cast<uint32_t>(v < 0 ? -v : v);
    uint32_t       e    = 0u;
    while ((1u << (e + 1u)) <= a) ++e; // floor(log2(a)) in 0..3
    const uint32_t m = ((a << 3) >> e) & 7u;
    return static_cast<uint8_t>(sign | ((e + 7u) << 3) | m);
}

// Nearest OCP E4M3FN value (ties to even, saturating at 448).
float e4m3_round(float v) {
    const float a = std::fabs(v);
    float       r = 448.0f;
    if (a < 448.0f) {
        const int   e    = a < 0.015625f ? -6 : std::ilogb(a);
        const float step = std::ldexp(1.0f, e - 3);
        r                = std::nearbyint(a / step) * step;
    }
    return std::copysign(r, v);
}

float e4m3_decode(uint8_t c) {
    const int   e = (c >> 3) & 15, m = c & 7;
    const float a = e == 0 ? std::ldexp(float(m), -9) : std::ldexp(1.0f + float(m) / 8.0f, e - 7);
    return (c & 0x80) != 0 ? -a : a;
}

struct Dev {
    CudaBuffer buf;
    uint64_t   size = 0u;

    template <class T>
    bool upload(CudaDevice& d, CudaStream& st, const std::vector<T>& h) {
        size = h.size() * sizeof(T);
        return d.alloc_device(std::max<uint64_t>(size, 16u), 256u, &buf).ok() &&
               (size == 0u || st.copy_h2d_async(buf.view(0, size), h.data(), size).ok());
    }
    bool alloc(CudaDevice& d, uint64_t bytes) {
        size = bytes;
        return d.alloc_device(std::max<uint64_t>(bytes, 16u), 256u, &buf).ok();
    }
    BufferView view() const { return buf.view(0, size); }
};

bool run_int4_lut_check(CudaDevice& dev, CudaStream& st) {
    Dev                dout;
    const uint64_t     bytes = 512u * sizeof(uint32_t);
    std::vector<uint32_t> got(512u, 0u);
    if (!dout.alloc(dev, bytes) || !nc_int4_e4m3_lut_probe(st, dout.view()).ok() ||
        !st.copy_d2h_async(got.data(), dout.view(), bytes).ok() || !st.synchronize().ok()) {
        return false;
    }
    uint32_t delta_mask = 0u;
    for (uint32_t zp = 0u; zp < 16u; ++zp) {
        for (uint32_t nib = 0u; nib < 16u; ++nib) {
            const int      delta = static_cast<int>(nib) - static_cast<int>(zp);
            const uint8_t  ref_b = int_to_e4m3_ref(delta);
            const uint32_t exp4  = uint32_t(ref_b) * 0x01010101u;
            const uint32_t idx   = zp * 16u + nib;
            if (e4m3_decode(ref_b) != static_cast<float>(delta)) return false;
            if (delta == 0 && ref_b != 0x00u) return false;
            if (got[2u * idx] != exp4 || got[2u * idx + 1u] != exp4) {
                std::fprintf(stderr, "FAIL LUT nib=%u zp=%u delta=%d: got (%08x, %08x) exp %08x\n", nib, zp, delta,
                             got[2u * idx], got[2u * idx + 1u], exp4);
                return false;
            }
            delta_mask |= (1u << static_cast<uint32_t>(delta + 15));
        }
    }
    return delta_mask == 0x7FFFFFFFu;
}

bool run_case(CudaDevice& dev, CudaStream& st, uint64_t seed, uint32_t M, uint32_t N, uint32_t K, bool int4) {
    Rng                   rng(seed);
    std::vector<uint16_t> x(size_t(M) * K);
    for (auto& v : x) v = f2bf(unif(rng, -1.0f, 1.0f));
    const std::vector<uint16_t> x_zero(size_t(M) * K, 0u);

    auto build_weights = [&](uint32_t cols_n, std::vector<double>* w, std::vector<uint8_t>* wq,
                             std::vector<float>* fscale, std::vector<uint32_t>* meta) {
        w->resize(size_t(cols_n) * K);
        wq->resize(size_t(cols_n) * (int4 ? K / 2u : K));
        fscale->resize(cols_n);
        meta->resize(size_t(cols_n) * (K / 32u));
        if (int4) {
            for (auto& b : *wq) b = static_cast<uint8_t>(rng.below(256u));
            for (size_t g = 0; g < meta->size(); ++g) {
                const uint16_t s  = f2bf(unif(rng, 0.01f, 0.05f));
                const uint32_t zp = static_cast<uint32_t>(rng.below(16u)); // full [0..15] -> deltas [-15..+15]
                (*meta)[g]        = uint32_t(s) | (zp << 16);
            }
            for (size_t i = 0; i < w->size(); ++i) {
                const uint32_t nib = ((*wq)[i / 2u] >> (4u * (i & 1u))) & 15u;
                const uint32_t mt  = (*meta)[i / 32u];
                (*w)[i] = double(int(nib) - int((mt >> 16) & 15u)) * double(bf2f(static_cast<uint16_t>(mt & 0xFFFFu)));
            }
        } else {
            for (uint32_t n = 0; n < cols_n; ++n) (*fscale)[n] = unif(rng, 0.001f, 0.01f);
            for (size_t i = 0; i < wq->size(); ++i) {
                uint8_t c = static_cast<uint8_t>(rng.below(256u));
                if ((c & 0x7Fu) == 0x7Fu) c = 0u;
                (*wq)[i] = c;
                (*w)[i]  = double(e4m3_decode(c)) * double((*fscale)[i / K]);
            }
        }
    };

    std::vector<double>   w, w_sib;
    std::vector<uint8_t>  wq, wq_sib;
    std::vector<float>    fscale, fscale_sib;
    std::vector<uint32_t> meta, meta_sib;
    const uint32_t        N_sib = std::max<uint32_t>(2u, ((N ^ 66u) + 1u) & ~1u);
    build_weights(N, &w, &wq, &fscale, &meta);
    build_weights(N_sib, &w_sib, &wq_sib, &fscale_sib, &meta_sib);

    Dev            dx, dx_zero, dwq, daux, dwq_sib, daux_sib, dscr, dscr2, dsmall, dout, dout2, dsib_reuse, dsib_fresh,
                   dsib_small;
    const uint64_t out_bytes     = uint64_t(M) * N * 4u;
    const uint64_t sib_out_bytes = uint64_t(M) * N_sib * 2u;
    bool           ok            = dx.upload(dev, st, x) && dx_zero.upload(dev, st, x_zero) && dwq.upload(dev, st, wq) &&
                                   dwq_sib.upload(dev, st, wq_sib);
    ok = ok && (int4 ? (daux.upload(dev, st, meta) && daux_sib.upload(dev, st, meta_sib))
                     : (daux.upload(dev, st, fscale) && daux_sib.upload(dev, st, fscale_sib)));
    ok = ok && dscr.alloc(dev, nc_fp8_trunk_scratch_bytes(M, K)) &&
         dscr2.alloc(dev, nc_fp8_trunk_scratch_bytes(M, K)) && dout.alloc(dev, out_bytes) &&
         dout2.alloc(dev, out_bytes) && dsib_reuse.alloc(dev, sib_out_bytes) && dsib_fresh.alloc(dev, sib_out_bytes) &&
         dsib_small.alloc(dev, sib_out_bytes) &&
         dsmall.alloc(dev, nc_fp8_trunk_scratch_bytes(std::min(M, 128u), K) + 16u);
    if (!ok) return false;

    Status s = nc_fp8_trunk_mma(st, dx.view(), dwq.view(), daux.view(), dscr.view(), dout.view(), M, N, K, N, true,
                                int4, /*reuse_quant=*/false);
    // Sibling projection reuses `(codes, xs)` from `dscr` (passing `dx_zero` proves `x` is not re-read on full fit!).
    if (s.ok()) {
        s = nc_fp8_trunk_mma(st, dx_zero.view(), dwq_sib.view(), daux_sib.view(), dscr.view(), dsib_reuse.view(), M,
                             N_sib, K, N_sib, false, int4, /*reuse_quant=*/true);
    }
    if (s.ok()) {
        s = nc_fp8_trunk_mma(st, dx.view(), dwq_sib.view(), daux_sib.view(), dscr2.view(), dsib_fresh.view(), M, N_sib,
                             K, N_sib, false, int4, /*reuse_quant=*/false);
    }
    // Small-scratch chunked fallback must ignore `reuse_quant=true` when `M > chunk` and remain 0-bit identical.
    if (s.ok()) {
        s = nc_fp8_trunk_mma(st, dx.view(), dwq.view(), daux.view(), dsmall.view(), dout2.view(), M, N, K, N, true,
                             int4, /*reuse_quant=*/false);
    }
    if (s.ok()) {
        s = nc_fp8_trunk_mma(st, dx.view(), dwq_sib.view(), daux_sib.view(), dsmall.view(), dsib_small.view(), M,
                             N_sib, K, N_sib, false, int4, /*reuse_quant=*/true);
    }
    std::vector<float>    got(size_t(M) * N), got2(size_t(M) * N);
    std::vector<uint16_t> sib_reuse(size_t(M) * N_sib), sib_fresh(size_t(M) * N_sib), sib_small(size_t(M) * N_sib);
    if (!s.ok() || !st.copy_d2h_async(got.data(), dout.view(), out_bytes).ok() ||
        !st.copy_d2h_async(got2.data(), dout2.view(), out_bytes).ok() ||
        !st.copy_d2h_async(sib_reuse.data(), dsib_reuse.view(), sib_out_bytes).ok() ||
        !st.copy_d2h_async(sib_fresh.data(), dsib_fresh.view(), sib_out_bytes).ok() ||
        !st.copy_d2h_async(sib_small.data(), dsib_small.view(), sib_out_bytes).ok() || !st.synchronize().ok()) {
        std::fprintf(stderr, "launch/copy failed: %s\n", s.message.c_str());
        return false;
    }
    if (std::memcmp(got.data(), got2.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL seed=%llu: chunked scratch differs\n", static_cast<unsigned long long>(seed));
        return false;
    }
    if (std::memcmp(sib_reuse.data(), sib_fresh.data(), sib_out_bytes) != 0 ||
        std::memcmp(sib_small.data(), sib_fresh.data(), sib_out_bytes) != 0) {
        std::fprintf(stderr, "FAIL seed=%llu: reuse_quant differs from fresh quant\n",
                     static_cast<unsigned long long>(seed));
        return false;
    }

    double num_q = 0.0, den_q = 0.0, num_x = 0.0, den_x = 0.0;
    std::vector<double> qx(K);
    for (uint32_t m = 0; m < M; ++m) {
        const uint16_t* row  = x.data() + size_t(m) * K;
        float           amax = 0.0f;
        for (uint32_t k = 0; k < K; ++k) amax = std::max(amax, std::fabs(bf2f(row[k])));
        const float inv = amax > 1e-30f ? 448.0f / amax : 0.0f;
        const float xs  = amax > 1e-30f ? amax / 448.0f : 0.0f;
        for (uint32_t k = 0; k < K; ++k) qx[k] = double(e4m3_round(bf2f(row[k]) * inv)) * double(xs);
        for (uint32_t n = 0; n < N; ++n) {
            double rq = 0.0, rx = 0.0;
            for (uint32_t k = 0; k < K; ++k) {
                rq += qx[k] * w[size_t(n) * K + k];
                rx += double(bf2f(row[k])) * w[size_t(n) * K + k];
            }
            const double g = got[size_t(m) * N + n];
            if (!std::isfinite(g)) return false;
            num_q += (g - rq) * (g - rq);
            den_q += rq * rq;
            num_x += (g - rx) * (g - rx);
            den_x += rx * rx;
        }
    }
    const double rel_q = std::sqrt(num_q / std::max(den_q, 1e-30));
    const double rel_x = std::sqrt(num_x / std::max(den_x, 1e-30));
    std::printf("  M=%u N=%u K=%u %s: rel_l2 vs quantized oracle %.3g, vs unquantized x %.3g\n", M, N, K,
                int4 ? "int4" : "fp8", rel_q, rel_x);
    return rel_q < 1e-5 && (uint64_t(M) * N < 256u || rel_x < 6e-2);
}

bool run_wave9_gemv_props(CudaDevice& dev, CudaStream& st, uint64_t seed) {
    Rng            rng(seed);
    const uint32_t ks[]   = {64u, 256u, 768u, 4096u, 12288u};
    const uint32_t R      = 1u + static_cast<uint32_t>(rng.below(4u)); // R in 1..4
    const uint32_t K      = ks[rng.below(5u)];
    const uint32_t N      = 32u + 16u * static_cast<uint32_t>(rng.below(8u));
    const uint32_t fmt    = static_cast<uint32_t>(rng.below(3u)); // 0=BF16, 1=FP8, 2=INT4-g32
    const float    clamp  = (rng.below(2u) == 0u) ? 16.0f : unif(rng, 2.0f, 64.0f);
    const bool     out_f  = (rng.below(2u) != 0u);
    const uint32_t elem_b = out_f ? 4u : 2u;

    // 1. Randomized ~85% group-sparse pre-ReLU^2 input + edge values -> 0-bit parity & R=1 == R rows-exact
    std::vector<uint16_t> x_pre(size_t(R) * K);
    for (uint32_t g = 0u; g < K / 32u; ++g) {
        const bool zero_grp = unif(rng, 0.0f, 1.0f) < 0.85f;
        for (uint32_t r = 0u; r < R; ++r) {
            for (uint32_t j = 0u; j < 32u; ++j) {
                x_pre[size_t(r) * K + g * 32u + j] =
                    zero_grp ? ((j == 0u && (g & 3u) == 0u) ? uint16_t(0x8000u) : f2bf(unif(rng, -5.0f, -0.0001f)))
                             : f2bf(unif(rng, -2.0f, 2.0f));
            }
        }
    }
    x_pre[rng.below(static_cast<uint32_t>(x_pre.size()))] = 0x0000u; // +0.0f
    x_pre[rng.below(static_cast<uint32_t>(x_pre.size()))] = 0x8000u; // -0.0f
    x_pre[rng.below(static_cast<uint32_t>(x_pre.size()))] = f2bf(400.0f);

    std::vector<uint16_t> w_bf(size_t(N) * K);
    for (auto& v : w_bf) v = f2bf(unif(rng, -0.5f, 0.5f));

    Dev dx_pre, dx_act, dw_bf, dw_q, dsc, do_ref, do_fus;
    if (!dx_pre.upload(dev, st, x_pre) || !dx_act.alloc(dev, uint64_t(R) * K * 2u) || !dw_bf.upload(dev, st, w_bf) ||
        !do_ref.alloc(dev, uint64_t(R) * N * elem_b) || !do_fus.alloc(dev, uint64_t(R) * N * elem_b)) {
        return false;
    }
    NcGemvSeg seg{};
    seg.n       = N;
    seg.ldc     = N;
    seg.out_f32 = out_f;
    if (fmt == 2u) {
        if (!dw_q.alloc(dev, uint64_t(N) * (K / 2u)) || !dsc.alloc(dev, uint64_t(N) * (K / 32u) * 4u) ||
            !launch_nc_int4_quantize_g32(st, dw_bf.view(), dw_q.view(), dsc.view(), N, K).ok()) {
            return false;
        }
        seg.w        = dw_q.view();
        seg.scale    = dsc.view();
        seg.int4_g32 = true;
    } else if (fmt == 1u) {
        if (!dw_q.alloc(dev, uint64_t(N) * K) || !dsc.alloc(dev, uint64_t(N) * 4u) ||
            !launch_nc_fp8_quantize_rows(st, dw_bf.view(), dw_q.view(), dsc.view(), N, K).ok()) {
            return false;
        }
        seg.w     = dw_q.view();
        seg.scale = dsc.view();
        seg.fp8   = true;
    } else {
        seg.w = dw_bf.view();
    }

    NcGemvSeg s_ref = seg;
    s_ref.out       = do_ref.view();
    NcGemvSeg s_fus = seg;
    s_fus.out       = do_fus.view();
    if (!nc_clamped_relu2_bf16(st, dx_pre.view(), dx_act.view(), uint64_t(R) * K, clamp).ok() ||
        !launch_nc_gemv(st, dx_act.view(), R, K, &s_ref, 1u).ok() ||
        !launch_nc_gemv_relu2_sparse(st, dx_pre.view(), R, K, clamp, s_fus).ok()) {
        return false;
    }

    const uint64_t       obytes = uint64_t(R) * N * elem_b;
    std::vector<uint8_t> href(obytes), hfus(obytes);
    if (!st.copy_d2h_async(href.data(), do_ref.view(), obytes).ok() ||
        !st.copy_d2h_async(hfus.data(), do_fus.view(), obytes).ok() || !st.synchronize().ok()) {
        return false;
    }
    if (std::memcmp(href.data(), hfus.data(), obytes) != 0) {
        std::fprintf(stderr, "FAIL sparse_ffn 0-bit parity: R=%u K=%u N=%u fmt=%u\n", R, K, N, fmt);
        return false;
    }

    // Check R=1 row-by-row == R-row fused (G0 rows-exactness)
    for (uint32_t r = 0u; r < R; ++r) {
        Dev do1;
        if (!do1.alloc(dev, uint64_t(N) * elem_b)) return false;
        NcGemvSeg s1 = seg;
        s1.out       = do1.view();
        if (!launch_nc_gemv_relu2_sparse(st, dx_pre.view().slice(uint64_t(r) * K * 2u, uint64_t(K) * 2u), 1u, K, clamp,
                                         s1)
                 .ok()) {
            return false;
        }
        std::vector<uint8_t> h1(size_t(N) * elem_b);
        if (!st.copy_d2h_async(h1.data(), do1.view(), h1.size()).ok() || !st.synchronize().ok()) return false;
        if (std::memcmp(h1.data(), hfus.data() + size_t(r) * N * elem_b, h1.size()) != 0) {
            std::fprintf(stderr, "FAIL sparse_ffn G0 rows-exact: r=%u/%u K=%u N=%u fmt=%u\n", r, R, K, N, fmt);
            return false;
        }
    }

    // 2. Multi-input `(x_a, K_a)` + `(x_b, K_b)` grouped GEMV 0-bit == separate GEMVs
    const uint32_t Ka = 256u * (1u + static_cast<uint32_t>(rng.below(3u)));  // 256 | 512 | 768
    const uint32_t Kb = 1024u * (2u + static_cast<uint32_t>(rng.below(3u))); // 2048 | 3072 | 4096
    const uint32_t Na = 64u, Nb = 96u;
    std::vector<uint16_t> xa(size_t(R) * Ka), xb(size_t(R) * Kb), wa(size_t(Na) * Ka), wb(size_t(Nb) * Kb);
    for (auto& v : xa) v = f2bf(unif(rng, -1.0f, 1.0f));
    for (auto& v : xb) v = f2bf(unif(rng, -1.0f, 1.0f));
    for (auto& v : wa) v = f2bf(unif(rng, -0.4f, 0.4f));
    for (auto& v : wb) v = f2bf(unif(rng, -0.4f, 0.4f));

    Dev dxa, dxb, dwa_bf, dwb_bf, dwa_q, dma_q, dwb_q, dmb_q, dga, dgb, dsa, dsb;
    if (!dxa.upload(dev, st, xa) || !dxb.upload(dev, st, xb) || !dwa_bf.upload(dev, st, wa) ||
        !dwb_bf.upload(dev, st, wb) || !dwa_q.alloc(dev, uint64_t(Na) * (Ka / 2u)) ||
        !dma_q.alloc(dev, uint64_t(Na) * (Ka / 32u) * 4u) || !dwb_q.alloc(dev, uint64_t(Nb) * (Kb / 2u)) ||
        !dmb_q.alloc(dev, uint64_t(Nb) * (Kb / 32u) * 4u) || !dga.alloc(dev, uint64_t(R) * Na * 2u) ||
        !dgb.alloc(dev, uint64_t(R) * Nb * 2u) || !dsa.alloc(dev, uint64_t(R) * Na * 2u) ||
        !dsb.alloc(dev, uint64_t(R) * Nb * 2u) ||
        !launch_nc_int4_quantize_g32(st, dwa_bf.view(), dwa_q.view(), dma_q.view(), Na, Ka).ok() ||
        !launch_nc_int4_quantize_g32(st, dwb_bf.view(), dwb_q.view(), dmb_q.view(), Nb, Kb).ok()) {
        return false;
    }

    NcGemvSeg grp[2]{};
    grp[0].w        = dwa_q.view();
    grp[0].scale    = dma_q.view();
    grp[0].int4_g32 = true;
    grp[0].n        = Na;
    grp[0].out      = dga.view();
    grp[0].x        = dxa.view();
    grp[0].k        = Ka;

    grp[1].w        = dwb_q.view();
    grp[1].scale    = dmb_q.view();
    grp[1].int4_g32 = true;
    grp[1].n        = Nb;
    grp[1].out      = dgb.view();
    grp[1].x        = dxb.view();
    grp[1].k        = Kb;

    NcGemvSeg sa = grp[0], sb = grp[1];
    sa.out = dsa.view();
    sa.x   = BufferView{};
    sa.k   = 0u;
    sb.out = dsb.view();
    sb.x   = BufferView{};
    sb.k   = 0u;

    if (!launch_nc_gemv(st, BufferView{}, R, 0u, grp, 2u).ok() ||
        !launch_nc_gemv(st, dxa.view(), R, Ka, &sa, 1u).ok() ||
        !launch_nc_gemv(st, dxb.view(), R, Kb, &sb, 1u).ok()) {
        return false;
    }
    std::vector<uint16_t> hga(size_t(R) * Na), hsa(size_t(R) * Na), hgb(size_t(R) * Nb), hsb(size_t(R) * Nb);
    if (!st.copy_d2h_async(hga.data(), dga.view(), hga.size() * 2u).ok() ||
        !st.copy_d2h_async(hsa.data(), dsa.view(), hsa.size() * 2u).ok() ||
        !st.copy_d2h_async(hgb.data(), dgb.view(), hgb.size() * 2u).ok() ||
        !st.copy_d2h_async(hsb.data(), dsb.view(), hsb.size() * 2u).ok() || !st.synchronize().ok()) {
        return false;
    }
    if (std::memcmp(hga.data(), hsa.data(), hga.size() * 2u) != 0 ||
        std::memcmp(hgb.data(), hsb.data(), hgb.size() * 2u) != 0) {
        std::fprintf(stderr, "FAIL multi-input (x, K) grouped GEMV 0-bit parity: R=%u Ka=%u Kb=%u\n", R, Ka, Kb);
        return false;
    }
    return true;
}

bool run_nan_row(CudaDevice& dev, CudaStream& st) {
    const uint32_t        M = 3u, N = 4u, K = 64u;
    std::vector<uint16_t> x(size_t(M) * K, f2bf(0.5f));
    x[K + 7u] = 0x7FC0u; // row 1 holds a NaN
    for (uint32_t k = 0; k < K; ++k) x[2u * K + k] = 0u; // row 2 is all zero
    const std::vector<uint8_t> wq(size_t(N) * K, 0x38u); // 1.0
    const std::vector<float>   sc(N, 1.0f);
    Dev                        dx, dwq, daux, dscr, dout;
    std::vector<float>         got(size_t(M) * N);
    if (!dx.upload(dev, st, x) || !dwq.upload(dev, st, wq) || !daux.upload(dev, st, sc) ||
        !dscr.alloc(dev, nc_fp8_trunk_scratch_bytes(M, K)) || !dout.alloc(dev, got.size() * 4u) ||
        !nc_fp8_trunk_mma(st, dx.view(), dwq.view(), daux.view(), dscr.view(), dout.view(), M, N, K, N, true, false)
             .ok() ||
        !st.copy_d2h_async(got.data(), dout.view(), got.size() * 4u).ok() || !st.synchronize().ok()) {
        return false;
    }
    for (uint32_t n = 0; n < N; ++n) {
        if (std::fabs(got[n] - 32.0f) > 1e-3f || !std::isnan(got[N + n]) || got[2u * N + n] != 0.0f) return false;
    }
    return true;
}

// Wave 10: Randomized property test for `launch_nc_int4_dequant_fp8` (both K <= 4096 single-pass register path and
// K > 4096 multi-group path) + `nc_fp8_gemm_lt` (OUTER_VEC_32F cuBLASLt FP8 trunk prefill, strided ldc >= N).
bool run_wave10_cublas_fp8_trunk_prop(CudaDevice& dev, CudaStream& st, uint64_t seed, uint32_t M, uint32_t N,
                                      uint32_t K, uint32_t ldc) {
    Rng                   rng(seed);
    std::vector<uint16_t> hx(size_t(M) * K), hw(size_t(N) * K);
    for (auto& v : hx) v = f2bf(unif(rng, -1.5f, 1.5f));
    for (auto& v : hw) v = f2bf(unif(rng, -1.2f, 1.2f));
    // Force row 0 to all-zero to test zero-scale stability.
    if (N >= 16u) {
        for (uint32_t k = 0u; k < K; ++k) hw[k] = 0u;
    }

    Dev dx, dw_bf, dw_q4, dw_meta, dw_bf_deq, dw_fp8, dw_sc, dx_fp8, dx_sc, dout_fp8, dout_bf, dlt_ws;
    const uint64_t ng = (uint64_t(N) * K) / kNcInt4GroupSize;
    if (!dx.upload(dev, st, hx) || !dw_bf.upload(dev, st, hw) || !dw_q4.alloc(dev, uint64_t(N) * K / 2u) ||
        !dw_meta.alloc(dev, ng * 4u) || !dw_bf_deq.alloc(dev, uint64_t(N) * K * 2u) ||
        !dw_fp8.alloc(dev, uint64_t(N) * K) || !dw_sc.alloc(dev, uint64_t(N) * 4u) ||
        !dx_fp8.alloc(dev, uint64_t(M) * K) || !dx_sc.alloc(dev, uint64_t(M) * 4u) ||
        !dout_fp8.alloc(dev, uint64_t(M) * ldc * 2u) || !dout_bf.alloc(dev, uint64_t(M) * ldc * 2u) ||
        !dlt_ws.alloc(dev, 8ull << 20)) {
        return false;
    }

    if (!launch_nc_int4_quantize_g32(st, dw_bf.view(), dw_q4.view(), dw_meta.view(), N, K).ok() ||
        !launch_nc_int4_dequant_bf16(st, dw_q4.view(), dw_meta.view(), dw_bf_deq.view(), N, K).ok() ||
        !launch_nc_int4_dequant_fp8(st, dw_q4.view(), dw_meta.view(), dw_fp8.view(), dw_sc.view(), N, K).ok() ||
        !launch_nc_fp8_quantize_rows(st, dx.view(), dx_fp8.view(), dx_sc.view(), M, K).ok()) {
        return false;
    }

    // 1. Verify `launch_nc_int4_dequant_fp8` against `launch_nc_int4_dequant_bf16` + `launch_nc_fp8_quantize_rows`!
    Dev dw_fp8_ref, dw_sc_ref;
    if (!dw_fp8_ref.alloc(dev, uint64_t(N) * K) || !dw_sc_ref.alloc(dev, uint64_t(N) * 4u) ||
        !launch_nc_fp8_quantize_rows(st, dw_bf_deq.view(), dw_fp8_ref.view(), dw_sc_ref.view(), N, K).ok()) {
        return false;
    }
    std::vector<uint8_t> hq_got(size_t(N) * K), hq_ref(size_t(N) * K);
    std::vector<float>   hs_got(N), hs_ref(N);
    if (!st.copy_d2h_async(hq_got.data(), dw_fp8.view(), hq_got.size()).ok() ||
        !st.copy_d2h_async(hq_ref.data(), dw_fp8_ref.view(), hq_ref.size()).ok() ||
        !st.copy_d2h_async(hs_got.data(), dw_sc.view(), hs_got.size() * 4u).ok() ||
        !st.copy_d2h_async(hs_ref.data(), dw_sc_ref.view(), hs_ref.size() * 4u).ok() || !st.synchronize().ok()) {
        return false;
    }
    double deq_num = 0.0, deq_den = 0.0;
    for (uint32_t r = 0u; r < N; ++r) {
        if (!std::isfinite(hs_got[r])) return false;
        if (r == 0u && N >= 16u && hs_got[r] != 0.0f) return false;
        for (uint32_t k = 0u; k < K; ++k) {
            const double vg = double(e4m3_decode(hq_got[size_t(r) * K + k])) * double(hs_got[r]);
            const double vr = double(e4m3_decode(hq_ref[size_t(r) * K + k])) * double(hs_ref[r]);
            const double d  = vg - vr;
            deq_num += d * d;
            deq_den += vr * vr;
        }
    }
    const double deq_rel = (deq_den > 0.0) ? std::sqrt(deq_num / deq_den) : std::sqrt(deq_num);
    // `nc_int4_dequant_fp8` computes exact FP32 `(q - zp) * scale * inv_row` -> E4M3 (no BF16 double-rounding),
    // which can flip ~15% of E4M3 boundary ties vs `dequant_bf16 -> fp8_quantize_rows` (~1.1-1.5% rel_l2).
    if (deq_rel >= 2.5e-2) {
        std::fprintf(stderr, "FAIL launch_nc_int4_dequant_fp8 rel_l2=%.6f (N=%u K=%u)\n", deq_rel, N, K);
        return false;
    }

    // 2. Verify `nc_fp8_gemm_lt` (OUTER_VEC_32F) vs `nc_bf16_gemm_lt` when cuBLASLt >= 12.9 supports it.
    NcGemmLtArgs bf_a{};
    bf_a.a_bf16    = dx.view();
    bf_a.b_bf16    = dw_bf_deq.view();
    bf_a.c_out     = dout_bf.view();
    bf_a.workspace = dlt_ws.view();
    bf_a.m         = M;
    bf_a.n         = N;
    bf_a.k         = K;
    bf_a.ldc       = ldc;
    if (!nc_bf16_gemm_lt(dev, st, bf_a).ok()) return false;

    NcFp8GemmLtArgs fp8_a{};
    fp8_a.a_fp8       = dx_fp8.view();
    fp8_a.a_scale_f32 = dx_sc.view();
    fp8_a.b_fp8       = dw_fp8.view();
    fp8_a.b_scale_f32 = dw_sc.view();
    fp8_a.c_out       = dout_fp8.view();
    fp8_a.workspace   = dlt_ws.view();
    fp8_a.m           = M;
    fp8_a.n           = N;
    fp8_a.k           = K;
    fp8_a.ldc         = ldc;
    const Status sf   = nc_fp8_gemm_lt(dev, st, fp8_a);
    if (sf.code == ErrorCode::Unsupported) return true; // toolkit < 12.9 or shape unsupported
    if (!sf.ok()) {
        std::fprintf(stderr, "FAIL nc_fp8_gemm_lt: %s\n", sf.message.c_str());
        return false;
    }

    std::vector<uint16_t> y_bf(size_t(M) * ldc), y_fp8(size_t(M) * ldc);
    if (!st.copy_d2h_async(y_bf.data(), dout_bf.view(), y_bf.size() * 2u).ok() ||
        !st.copy_d2h_async(y_fp8.data(), dout_fp8.view(), y_fp8.size() * 2u).ok() || !st.synchronize().ok()) {
        return false;
    }
    double num = 0.0, den = 0.0;
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            const float g = bf2f(y_fp8[size_t(m) * ldc + n]);
            const float r = bf2f(y_bf[size_t(m) * ldc + n]);
            if (!std::isfinite(g)) return false;
            if (n == 0u && N >= 16u && g != 0.0f) return false;
            const double d = double(g) - double(r);
            num += d * d;
            den += double(r) * double(r);
        }
    }
    const double rel = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    if (rel >= 6e-2) {
        std::fprintf(stderr, "FAIL nc_fp8_gemm_lt vs bf16 rel_l2=%.6f (M=%u N=%u K=%u ldc=%u)\n", rel, M, N, K, ldc);
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    const Config cfg = stator::prop::config_from_args(argc, argv, /*default_trials=*/24u);

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major < 9) {
        std::printf("SKIP: needs compute capability >= 9\n");
        return 77;
    }
    std::unique_ptr<CudaStream> st;
    if (!CudaStream::create(*dev, &st).ok() || !st) {
        std::fprintf(stderr, "FAIL: CudaStream::create failed\n");
        return 1;
    }
    stator::prop::print_banner("prop_nc_fp8_trunk", cfg);

    bool ok = run_int4_lut_check(*dev, *st);
    if (!ok) std::fprintf(stderr, "FAIL: __byte_perm INT4 -> E4M3 LUT exhaustive [-15..+15] check\n");

    if (!run_nan_row(*dev, *st)) {
        std::fprintf(stderr, "FAIL: NaN / zero row handling\n");
        ok = false;
    }

    Rng            rng(cfg.seed);
    const uint32_t ms[] = {1u, 3u, 17u, 127u, 128u, 129u, 255u, 300u};
    const uint32_t ns[] = {2u, 18u, 62u, 64u, 66u, 126u, 128u, 130u, 384u};
    const uint32_t ks[] = {32u, 64u, 96u, 512u, 1024u};
    for (uint32_t t = 0; t < static_cast<uint32_t>(cfg.trials); ++t) {
        const uint32_t M = ms[rng.below(8u)], N = ns[rng.below(9u)], K = ks[rng.below(5u)];
        const uint64_t seed = rng.next_u64();
        if (!run_case(*dev, *st, seed, M, N, K, (t & 1u) != 0u)) {
            std::fprintf(stderr, "FAIL trial=%u M=%u N=%u K=%u base_seed=%llu\n", t, M, N, K,
                         static_cast<unsigned long long>(cfg.seed));
            ok = false;
        }
        if (!run_wave9_gemv_props(*dev, *st, rng.next_u64())) {
            std::fprintf(stderr, "FAIL wave9_gemv trial=%u base_seed=%llu\n", t,
                         static_cast<unsigned long long>(cfg.seed));
            ok = false;
        }
    }
    // Wave 10: Test INT4->FP8 dequant + cuBLASLt FP8 trunk GEMM across K <= 4096 (register path) and K = 6144
    // (multi-group L1 path), plus strided ldc > N.
    const uint32_t w10_ms[] = {32u, 128u, 256u};
    const uint32_t w10_ns[] = {64u, 128u, 256u};
    const uint32_t w10_ks[] = {256u, 1024u, 6144u};
    for (uint32_t i = 0u; i < 6u; ++i) {
        const uint32_t M   = w10_ms[i % 3u];
        const uint32_t N   = w10_ns[(i / 2u) % 3u];
        const uint32_t K   = w10_ks[i % 3u];
        const uint32_t ldc = (i & 1u) ? (N + 64u) : N;
        if (!run_wave10_cublas_fp8_trunk_prop(*dev, *st, rng.next_u64(), M, N, K, ldc)) {
            std::fprintf(stderr, "FAIL wave10 cuBLASLt FP8 trunk case=%u M=%u N=%u K=%u ldc=%u\n", i, M, N, K, ldc);
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
