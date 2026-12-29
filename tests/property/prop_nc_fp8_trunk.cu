// tests/property/prop_nc_fp8_trunk.cu — nc_fp8_trunk_mma (FP8 and INT4-g32 weights) against an FP64 oracle.
//
//   (1) Kernel correctness: oracle with the SAME per-row E4M3 activation quantization (rel_l2 < 1e-5).
//   (2) Model accuracy: oracle with unquantized activations. Single-pass FP8 activations cost a few percent, which is
//       why both paths are opt-in; the bound here (< 6e-2) only guards against gross regressions.
//   (3) Splitting M to fit a small scratch is bit-identical; non-finite activation rows yield non-finite outputs.
// Exit codes: 0 = pass, 1 = failure, 77 = SKIP (no CUDA device / compute capability < 9).

#include "prop_runner.hpp"

#include "models/nemochonk/kernels/nc_fp8_trunk_mma.hpp"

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
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bits2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float bf2f(uint16_t b) { return bits2f(uint32_t(b) << 16); }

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
        return d.alloc_device(size, 256u, &buf).ok() && st.copy_h2d_async(buf.view(0, size), h.data(), size).ok();
    }
    bool alloc(CudaDevice& d, uint64_t bytes) {
        size = bytes;
        return d.alloc_device(bytes, 256u, &buf).ok();
    }
    BufferView view() const { return buf.view(0, size); }
};

bool run_case(CudaDevice& dev, CudaStream& st, uint64_t seed, uint32_t M, uint32_t N, uint32_t K, bool int4) {
    Rng                   rng(seed);
    std::vector<uint16_t> x(size_t(M) * K);
    for (auto& v : x) v = f2bf(unif(rng, -1.0f, 1.0f));

    std::vector<double>   w(size_t(N) * K);
    std::vector<uint8_t>  wq(size_t(N) * (int4 ? K / 2u : K));
    std::vector<float>    fscale(N);
    std::vector<uint32_t> meta(size_t(N) * (K / 32u));
    if (int4) {
        for (auto& b : wq) b = static_cast<uint8_t>(rng.below(256u));
        for (size_t g = 0; g < meta.size(); ++g) {
            const uint16_t s  = f2bf(unif(rng, 0.01f, 0.05f));
            const uint32_t zp = static_cast<uint32_t>(rng.range(6u, 9u));
            meta[g]           = uint32_t(s) | (zp << 16);
        }
        for (size_t i = 0; i < w.size(); ++i) {
            const uint32_t nib = (wq[i / 2u] >> (4u * (i & 1u))) & 15u;
            const uint32_t mt  = meta[i / 32u];
            w[i] = double(int(nib) - int((mt >> 16) & 15u)) * double(bf2f(static_cast<uint16_t>(mt & 0xFFFFu)));
        }
    } else {
        for (uint32_t n = 0; n < N; ++n) fscale[n] = unif(rng, 0.001f, 0.01f);
        for (size_t i = 0; i < wq.size(); ++i) {
            uint8_t c = static_cast<uint8_t>(rng.below(256u));
            if ((c & 0x7Fu) == 0x7Fu) c = 0u;
            wq[i] = c;
            w[i]  = double(e4m3_decode(c)) * double(fscale[i / K]);
        }
    }

    Dev dx, dwq, daux, dscr, dsmall, dout, dout2;
    const uint64_t out_bytes = uint64_t(M) * N * 4u;
    bool           ok        = dx.upload(dev, st, x) && dwq.upload(dev, st, wq);
    ok                       = ok && (int4 ? daux.upload(dev, st, meta) : daux.upload(dev, st, fscale));
    ok = ok && dscr.alloc(dev, nc_fp8_trunk_scratch_bytes(M, K)) && dout.alloc(dev, out_bytes) &&
         dout2.alloc(dev, out_bytes) &&
         dsmall.alloc(dev, nc_fp8_trunk_scratch_bytes(std::min(M, 128u), K) + 16u);
    if (!ok) return false;

    Status s = nc_fp8_trunk_mma(st, dx.view(), dwq.view(), daux.view(), dscr.view(), dout.view(), M, N, K, N, true,
                                int4);
    if (s.ok()) {
        s = nc_fp8_trunk_mma(st, dx.view(), dwq.view(), daux.view(), dsmall.view(), dout2.view(), M, N, K, N, true,
                             int4);
    }
    std::vector<float> got(size_t(M) * N), got2(size_t(M) * N);
    if (!s.ok() || !st.copy_d2h_async(got.data(), dout.view(), out_bytes).ok() ||
        !st.copy_d2h_async(got2.data(), dout2.view(), out_bytes).ok() || !st.synchronize().ok()) {
        std::fprintf(stderr, "launch/copy failed: %s\n", s.message.c_str());
        return false;
    }
    if (std::memcmp(got.data(), got2.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL seed=%llu: chunked scratch differs\n", static_cast<unsigned long long>(seed));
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
    // Tiny outputs have noisy relative error: only gate the model-accuracy bound with enough samples.
    return rel_q < 1e-5 && (uint64_t(M) * N < 256u || rel_x < 6e-2);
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

} // namespace

int main(int argc, char** argv) {
    const Config cfg = stator::prop::config_from_args(argc, argv, /*default_trials=*/16u);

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

    bool ok = run_nan_row(*dev, *st);
    if (!ok) std::fprintf(stderr, "FAIL: NaN / zero row handling\n");

    Rng            rng(cfg.seed);
    const uint32_t ms[] = {1u, 17u, 128u, 129u, 300u};
    const uint32_t ns[] = {2u, 64u, 130u, 384u};
    const uint32_t ks[] = {32u, 96u, 512u, 1024u};
    for (uint32_t t = 0; t < static_cast<uint32_t>(cfg.trials); ++t) {
        const uint32_t M = ms[rng.below(5u)], N = ns[rng.below(4u)], K = ks[rng.below(4u)];
        const uint64_t seed = rng.next_u64();
        if (!run_case(*dev, *st, seed, M, N, K, (t & 1u) != 0u)) {
            std::fprintf(stderr, "FAIL trial=%u M=%u N=%u K=%u base_seed=%llu\n", t, M, N, K,
                         static_cast<unsigned long long>(cfg.seed));
            ok = false;
        }
    }
    return ok ? 0 : 1;
}
