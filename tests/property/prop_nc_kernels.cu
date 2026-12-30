// tests/property/prop_nc_kernels.cu — Deterministic-seed randomized property suite for NemoChonk (`nc_*`) CUDA kernels.
//
// Uses `prop_runner.hpp` (`--seed`, `--trials`, `STATOR_PROP_SEED`, `STATOR_PROP_TRIALS`).
// Exit codes: 0 = all pass, 1 = failure, 77 = SKIP (no CUDA device).
//
// Properties:
//   1. Rows-exact (`G0`, R = 1..4): `launch_nc_gemv`, `launch_wide_residual_fused`, `nc_mxfp4_moe_forward` +
//      `nc_mxfp4_moe_small_dedup`, `nc_dsa_sparse_mqa_splitk`, and `launch_gdp_householder_step` produce 0-bit
//      identical outputs for row `t` inside an R-row launch vs a 1-row launch.
//   2. Fused wide residual == unfused across randomized (T, D, S, has_write, extra, num_reads, chain_prev).
//   3. Conv1D `T >= 64` chunk-parallel == serial 1-by-1 (0-bit identical on outputs AND final conv state).
//   4. MXFP4 MoE small-dedup == SIMT (0-bit identical across randomized duplicate expert histograms, T=2..16).
//   5. Router top-K tie-break & weight normalization (`sum(weights) ~= routed_scale`, lower ID wins exact ties).
//   6. Argmax NaN / -inf / exact tie-break (lowest ID wins ties, NaN treated as -inf, padding ignored).

#include "prop_runner.hpp"

#include "models/nemochonk/kernels/nc_dsa_moe.hpp"
#include "models/nemochonk/kernels/nc_linear.hpp"
#include "models/nemochonk/kernels/nc_wide_gdp.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <vector>

using namespace stator;
using namespace stator::nemochonk;
using stator::prop::Config;
using stator::prop::Rng;

namespace {

inline uint16_t f2bf(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

inline float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint32_t f2u(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

inline float u2f(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline int bf16_ulp(uint16_t a, uint16_t b) {
    const bool na = (a & 0x7FFFu) > 0x7F80u;
    const bool nb = (b & 0x7FFFu) > 0x7F80u;
    if (na || nb) return (na && nb) ? 0 : (1 << 20);
    auto ord = [](uint16_t v) -> int { return (v & 0x8000u) ? -int(v & 0x7FFFu) : int(v); };
    return std::abs(ord(a) - ord(b));
}

inline double unit_d(Rng& rng) { return double(rng.next_u64() >> 11) * (1.0 / 9007199254740992.0); }
inline float  unif(Rng& rng, float lo, float hi) { return lo + (hi - lo) * static_cast<float>(unit_d(rng)); }

std::vector<uint16_t> rand_bf16(Rng& rng, size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<uint16_t> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = f2bf(unif(rng, lo, hi));
    return v;
}

std::vector<float> rand_f32(Rng& rng, size_t n, float lo = -1.2f, float hi = 1.2f) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = unif(rng, lo, hi);
    return v;
}

void rand_mxfp4_raw(Rng& rng, uint64_t rows, uint64_t cols, std::vector<uint8_t>* packed,
                    std::vector<uint8_t>* scales) {
    packed->resize(size_t(rows * (cols / 2u)));
    scales->resize(size_t(rows * (cols / 32u)));
    rng.fill(packed->data(), packed->size());
    for (size_t i = 0; i < scales->size(); ++i) {
        (*scales)[i] = static_cast<uint8_t>(121u + rng.below(6u));
    }
}

class DevBuf {
public:
    Status alloc(CudaDevice& dev, uint64_t bytes) {
        return dev.alloc_device(std::max<uint64_t>(bytes, 16u), 256u, &buf_);
    }
    template <class T>
    Status upload(CudaDevice& dev, CudaStream& st, const std::vector<T>& host) {
        const uint64_t bytes = uint64_t(host.size()) * sizeof(T);
        Status         s     = alloc(dev, bytes);
        if (!s.ok()) return s;
        if (bytes == 0u) return Status::Ok();
        return st.copy_h2d_async(buf_.view(0, bytes), host.data(), bytes);
    }
    Status alloc_zero(CudaDevice& dev, CudaStream& st, uint64_t bytes) {
        Status s = alloc(dev, bytes);
        if (!s.ok()) return s;
        return st.memset_async(buf_.view(0, buf_.size), 0, buf_.size);
    }
    Status alloc_fill(CudaDevice& dev, CudaStream& st, uint64_t bytes, int byte_val) {
        Status s = alloc(dev, bytes);
        if (!s.ok()) return s;
        return st.memset_async(buf_.view(0, buf_.size), byte_val, buf_.size);
    }
    template <class T>
    Status download(CudaStream& st, std::vector<T>* host, size_t count) const {
        host->resize(count);
        if (count == 0u) return st.synchronize();
        Status s = st.copy_d2h_async(host->data(), buf_.view(0, uint64_t(count) * sizeof(T)),
                                     uint64_t(count) * sizeof(T));
        if (!s.ok()) return s;
        return st.synchronize();
    }
    BufferView view(uint64_t off = 0, uint64_t len = UINT64_MAX) const noexcept { return buf_.view(off, len); }

private:
    CudaBuffer buf_;
};

#define PROP_OK(expr)                                          \
    do {                                                       \
        const ::stator::Status _ps = (expr);                   \
        if (!_ps.ok()) {                                       \
            if (why != nullptr) *why = _ps.message;            \
            return false;                                      \
        }                                                      \
    } while (0)

// =====================================================================================================================
// Property 1a: Rows-exact (G0, R=1..4) for launch_nc_gemv
// =====================================================================================================================
bool prop_gemv_rows_exact(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R = 2, K = 256, N0 = 32, LDC0 = 32, N1 = 32, LDC1 = 32;
        bool     fp8_0 = false, f32_0 = false, fp8_1 = true, f32_1 = true;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "g0_rows_exact_gemv", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kKs = {128u, 256u, 512u, 768u, 1536u};
            In in;
            in.R         = static_cast<uint32_t>(r.range(2u, 4u));
            in.K         = r.pick(kKs);
            in.N0        = static_cast<uint32_t>(r.range(16u, 96u));
            in.LDC0      = in.N0 + static_cast<uint32_t>(r.below(17u));
            in.N1        = static_cast<uint32_t>(r.range(16u, 96u));
            in.LDC1      = in.N1 + static_cast<uint32_t>(r.below(17u));
            in.fp8_0     = r.chance(1, 2);
            in.f32_0     = r.chance(1, 2);
            in.fp8_1     = r.chance(1, 2);
            in.f32_1     = r.chance(1, 2);
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng  dr(in.data_seed);
            auto x   = rand_bf16(dr, size_t(in.R) * in.K, -0.5f, 0.5f);
            auto w0b = rand_bf16(dr, size_t(in.N0) * in.K, -0.3f, 0.3f);
            auto w1b = rand_bf16(dr, size_t(in.N1) * in.K, -0.3f, 0.3f);

            DevBuf dx, dw0b, dw1b, dw0q, ds0, dw1q, ds1;
            PROP_OK(dx.upload(dev, st, x));
            PROP_OK(dw0b.upload(dev, st, w0b));
            PROP_OK(dw1b.upload(dev, st, w1b));
            if (in.fp8_0) {
                PROP_OK(dw0q.alloc(dev, uint64_t(in.N0) * in.K));
                PROP_OK(ds0.alloc(dev, uint64_t(in.N0) * 4u));
                PROP_OK(launch_nc_fp8_quantize_rows(st, dw0b.view(), dw0q.view(), ds0.view(), in.N0, in.K));
            }
            if (in.fp8_1) {
                PROP_OK(dw1q.alloc(dev, uint64_t(in.N1) * in.K));
                PROP_OK(ds1.alloc(dev, uint64_t(in.N1) * 4u));
                PROP_OK(launch_nc_fp8_quantize_rows(st, dw1b.view(), dw1q.view(), ds1.view(), in.N1, in.K));
            }

            const uint64_t es0 = in.f32_0 ? 4u : 2u;
            const uint64_t es1 = in.f32_1 ? 4u : 2u;
            DevBuf         do0_r, do1_r, do0_1, do1_1;
            PROP_OK(do0_r.alloc_fill(dev, st, uint64_t(in.R) * in.LDC0 * es0, 0xCC));
            PROP_OK(do1_r.alloc_fill(dev, st, uint64_t(in.R) * in.LDC1 * es1, 0xCC));
            PROP_OK(do0_1.alloc_fill(dev, st, uint64_t(in.LDC0) * es0, 0xCC));
            PROP_OK(do1_1.alloc_fill(dev, st, uint64_t(in.LDC1) * es1, 0xCC));

            NcGemvSeg segs_r[2] = {
                {in.fp8_0 ? dw0q.view() : dw0b.view(), in.fp8_0 ? ds0.view() : BufferView{}, do0_r.view(), in.N0,
                 in.LDC0, in.fp8_0, false, in.f32_0, {}, 0u},
                {in.fp8_1 ? dw1q.view() : dw1b.view(), in.fp8_1 ? ds1.view() : BufferView{}, do1_r.view(), in.N1,
                 in.LDC1, in.fp8_1, false, in.f32_1, {}, 0u},
            };
            PROP_OK(launch_nc_gemv(st, dx.view(), in.R, in.K, segs_r, 2u));
            std::vector<uint8_t> r_o0, r_o1;
            PROP_OK(do0_r.download(st, &r_o0, size_t(uint64_t(in.R) * in.LDC0 * es0)));
            PROP_OK(do1_r.download(st, &r_o1, size_t(uint64_t(in.R) * in.LDC1 * es1)));

            for (uint32_t t = 0; t < in.R; ++t) {
                DevBuf                dx1;
                std::vector<uint16_t> xt(x.begin() + size_t(t) * in.K, x.begin() + size_t(t + 1u) * in.K);
                PROP_OK(dx1.upload(dev, st, xt));
                NcGemvSeg segs_1[2] = {segs_r[0], segs_r[1]};
                segs_1[0].out       = do0_1.view();
                segs_1[1].out       = do1_1.view();
                PROP_OK(launch_nc_gemv(st, dx1.view(), 1u, in.K, segs_1, 2u));
                std::vector<uint8_t> s_o0, s_o1;
                PROP_OK(do0_1.download(st, &s_o0, size_t(in.LDC0 * es0)));
                PROP_OK(do1_1.download(st, &s_o1, size_t(in.LDC1 * es1)));
                if (std::memcmp(&r_o0[size_t(t) * in.LDC0 * es0], s_o0.data(), size_t(in.N0 * es0)) != 0 ||
                    std::memcmp(&r_o1[size_t(t) * in.LDC1 * es1], s_o1.data(), size_t(in.N1 * es1)) != 0) {
                    if (why != nullptr) *why = "row " + std::to_string(t) + " bit mismatch between R-row and 1-row GEMV";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " K=" + std::to_string(in.K) + " N0=" + std::to_string(in.N0) +
                   " N1=" + std::to_string(in.N1);
        });
}

// =====================================================================================================================
// Property 1b: Rows-exact (G0, R=1..4) for launch_wide_residual_fused
// =====================================================================================================================
bool prop_wide_rows_exact(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R = 2, D = 256, S = 3, num_reads = 2;
        bool     has_extra = false, chain_prev = false;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "g0_rows_exact_wide_residual_fused", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDs = {64u, 128u, 250u, 256u, 512u};
            In in;
            in.R          = static_cast<uint32_t>(r.range(2u, 4u));
            in.D          = r.pick(kDs);
            in.S          = static_cast<uint32_t>(r.range(1u, 4u));
            in.num_reads  = static_cast<uint32_t>(r.range(1u, 2u));
            in.has_extra  = r.chance(1, 2);
            in.chain_prev = (in.num_reads == 2u) && r.chance(1, 2);
            in.data_seed  = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng        dr(in.data_seed);
            const auto s_init = rand_bf16(dr, size_t(in.R) * in.S * in.D);
            const auto upd    = rand_bf16(dr, size_t(in.R) * in.D);
            const auto ext    = rand_bf16(dr, size_t(in.R) * in.D);
            const auto wl     = rand_f32(dr, in.S);
            const auto kl     = rand_f32(dr, in.S);
            const auto rl0    = rand_f32(dr, in.S);
            const auto rl1    = rand_f32(dr, in.S);
            const auto nw0    = rand_bf16(dr, in.D, 0.5f, 1.5f);
            const auto nw1    = rand_bf16(dr, in.D, 0.5f, 1.5f);

            DevBuf ds_r, dup_r, dex_r, dwl, dkl, drl0, drl1, dnw0, dnw1, do0_r, do1_r;
            PROP_OK(ds_r.upload(dev, st, s_init));
            PROP_OK(dup_r.upload(dev, st, upd));
            PROP_OK(dex_r.upload(dev, st, ext));
            PROP_OK(dwl.upload(dev, st, wl));
            PROP_OK(dkl.upload(dev, st, kl));
            PROP_OK(drl0.upload(dev, st, rl0));
            PROP_OK(drl1.upload(dev, st, rl1));
            PROP_OK(dnw0.upload(dev, st, nw0));
            PROP_OK(dnw1.upload(dev, st, nw1));
            PROP_OK(do0_r.alloc_fill(dev, st, uint64_t(in.R) * in.D * 2u, 0xFF));
            PROP_OK(do1_r.alloc_fill(dev, st, uint64_t(in.R) * in.D * 2u, 0xFF));

            NcWideWrite wr{dup_r.view(), in.has_extra ? dex_r.view() : BufferView{}, dwl.view(), dkl.view(), 0.1f};
            NcWideRead  rds[2] = {
                {drl0.view(), dnw0.view(), do0_r.view(), false},
                {in.chain_prev ? BufferView{} : drl1.view(), dnw1.view(), do1_r.view(), in.chain_prev},
            };
            PROP_OK(launch_wide_residual_fused(st, ds_r.view(), &wr, rds, in.num_reads, in.R, in.S, in.D, 1e-5f));
            std::vector<uint16_t> rs, ro0, ro1;
            PROP_OK(ds_r.download(st, &rs, size_t(in.R) * in.S * in.D));
            PROP_OK(do0_r.download(st, &ro0, size_t(in.R) * in.D));
            if (in.num_reads == 2u) PROP_OK(do1_r.download(st, &ro1, size_t(in.R) * in.D));

            for (uint32_t t = 0; t < in.R; ++t) {
                DevBuf ds1, dup1, dex1, do0_1, do1_1;
                PROP_OK(ds1.upload(dev, st,
                                   std::vector<uint16_t>(s_init.begin() + size_t(t) * in.S * in.D,
                                                         s_init.begin() + size_t(t + 1u) * in.S * in.D)));
                PROP_OK(dup1.upload(dev, st,
                                    std::vector<uint16_t>(upd.begin() + size_t(t) * in.D,
                                                          upd.begin() + size_t(t + 1u) * in.D)));
                PROP_OK(dex1.upload(dev, st,
                                    std::vector<uint16_t>(ext.begin() + size_t(t) * in.D,
                                                          ext.begin() + size_t(t + 1u) * in.D)));
                PROP_OK(do0_1.alloc_fill(dev, st, uint64_t(in.D) * 2u, 0xFF));
                PROP_OK(do1_1.alloc_fill(dev, st, uint64_t(in.D) * 2u, 0xFF));

                NcWideWrite wr1{dup1.view(), in.has_extra ? dex1.view() : BufferView{}, dwl.view(), dkl.view(), 0.1f};
                NcWideRead  rds1[2] = {
                    {drl0.view(), dnw0.view(), do0_1.view(), false},
                    {in.chain_prev ? BufferView{} : drl1.view(), dnw1.view(), do1_1.view(), in.chain_prev},
                };
                PROP_OK(launch_wide_residual_fused(st, ds1.view(), &wr1, rds1, in.num_reads, 1u, in.S, in.D, 1e-5f));
                std::vector<uint16_t> ss, so0, so1;
                PROP_OK(ds1.download(st, &ss, size_t(in.S) * in.D));
                PROP_OK(do0_1.download(st, &so0, in.D));
                if (in.num_reads == 2u) PROP_OK(do1_1.download(st, &so1, in.D));

                if (std::memcmp(&rs[size_t(t) * in.S * in.D], ss.data(), size_t(in.S) * in.D * 2u) != 0 ||
                    std::memcmp(&ro0[size_t(t) * in.D], so0.data(), size_t(in.D) * 2u) != 0 ||
                    (in.num_reads == 2u && std::memcmp(&ro1[size_t(t) * in.D], so1.data(), size_t(in.D) * 2u) != 0)) {
                    if (why != nullptr) *why = "row " + std::to_string(t) + " wide_residual_fused rows-exact mismatch";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " D=" + std::to_string(in.D) + " S=" + std::to_string(in.S) +
                   " nr=" + std::to_string(in.num_reads) + " chain=" + std::to_string(in.chain_prev);
        });
}

// =====================================================================================================================
// Property 1c: Rows-exact (G0, R=1..4) for nc_mxfp4_moe_forward + nc_mxfp4_moe_small_dedup
// =====================================================================================================================
bool prop_moe_rows_exact(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R = 2, E = 16, topk = 4, k_in = 64, n_inter = 64;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "g0_rows_exact_mxfp4_moe_and_dedup", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDims = {64u, 128u};
            static const std::vector<uint32_t> kEs   = {8u, 16u, 32u};
            In in;
            in.R         = static_cast<uint32_t>(r.range(2u, 4u));
            in.E         = r.pick(kEs);
            in.topk      = static_cast<uint32_t>(r.range(1u, 4u));
            in.k_in      = r.pick(kDims);
            in.n_inter   = r.pick(kDims);
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                  dr(in.data_seed);
            std::vector<uint8_t> w1p, w1s, w2p, w2s;
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.n_inter, in.k_in, &w1p, &w1s);
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.k_in, in.n_inter, &w2p, &w2s);
            const auto           x = rand_bf16(dr, size_t(in.R) * in.k_in, -0.5f, 0.5f);
            std::vector<int32_t> ids(size_t(in.R) * in.topk);
            std::vector<float>   wts(size_t(in.R) * in.topk);
            for (uint32_t t = 0; t < in.R; ++t) {
                for (uint32_t k = 0; k < in.topk; ++k) {
                    // Skew toward first 4 experts so dedup has collisions across rows
                    ids[size_t(t) * in.topk + k] = static_cast<int32_t>(dr.below(std::min<uint32_t>(in.E, 6u)));
                    wts[size_t(t) * in.topk + k] = unif(dr, 0.1f, 1.5f);
                }
            }
            DevBuf dw1p, dw1s, dw2p, dw2s, dx, dids, dwts, dws, dded, do_r, do_dd, do_1;
            PROP_OK(dw1p.upload(dev, st, w1p));
            PROP_OK(dw1s.upload(dev, st, w1s));
            PROP_OK(dw2p.upload(dev, st, w2p));
            PROP_OK(dw2s.upload(dev, st, w2s));
            PROP_OK(dx.upload(dev, st, x));
            PROP_OK(dids.upload(dev, st, ids));
            PROP_OK(dwts.upload(dev, st, wts));
            PROP_OK(dws.alloc(dev, nc_mxfp4_moe_workspace_bytes(in.R, in.topk, in.n_inter, in.k_in)));
            PROP_OK(dded.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(in.R, in.topk)));
            PROP_OK(do_r.alloc_fill(dev, st, uint64_t(in.R) * in.k_in * 2u, 0xFF));
            PROP_OK(do_dd.alloc_fill(dev, st, uint64_t(in.R) * in.k_in * 2u, 0xFF));
            PROP_OK(do_1.alloc_fill(dev, st, uint64_t(in.k_in) * 2u, 0xFF));

            PROP_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                         dids.view(), dwts.view(), dws.view(), do_r.view(), in.R, in.E, in.topk,
                                         in.k_in, in.n_inter, 16.0f));
            nc_set_moe_dedup_override_for_test(1);
            const Status sd = nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(),
                                                       dw2s.view(), dids.view(), dwts.view(), dws.view(), dded.view(),
                                                       do_dd.view(), in.R, in.E, in.topk, in.k_in, in.n_inter, 16.0f);
            nc_set_moe_dedup_override_for_test(-1);
            PROP_OK(sd);

            std::vector<uint16_t> out_r, out_dd;
            PROP_OK(do_r.download(st, &out_r, size_t(in.R) * in.k_in));
            PROP_OK(do_dd.download(st, &out_dd, size_t(in.R) * in.k_in));
            if (out_r != out_dd) {
                if (why != nullptr) *why = "small_dedup != SIMT on R-row launch";
                return false;
            }

            for (uint32_t t = 0; t < in.R; ++t) {
                DevBuf dx1, di1, dw1;
                PROP_OK(dx1.upload(dev, st,
                                   std::vector<uint16_t>(x.begin() + size_t(t) * in.k_in,
                                                         x.begin() + size_t(t + 1u) * in.k_in)));
                PROP_OK(di1.upload(dev, st,
                                   std::vector<int32_t>(ids.begin() + size_t(t) * in.topk,
                                                        ids.begin() + size_t(t + 1u) * in.topk)));
                PROP_OK(dw1.upload(dev, st,
                                   std::vector<float>(wts.begin() + size_t(t) * in.topk,
                                                      wts.begin() + size_t(t + 1u) * in.topk)));
                PROP_OK(nc_mxfp4_moe_forward(st, dx1.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                             di1.view(), dw1.view(), dws.view(), do_1.view(), 1u, in.E, in.topk,
                                             in.k_in, in.n_inter, 16.0f));
                std::vector<uint16_t> out_1;
                PROP_OK(do_1.download(st, &out_1, in.k_in));
                if (std::memcmp(&out_r[size_t(t) * in.k_in], out_1.data(), size_t(in.k_in) * 2u) != 0) {
                    if (why != nullptr) *why = "row " + std::to_string(t) + " MoE rows-exact mismatch";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " E=" + std::to_string(in.E) + " topk=" + std::to_string(in.topk) +
                   " k=" + std::to_string(in.k_in) + " I=" + std::to_string(in.n_inter);
        });
}

// =====================================================================================================================
// Property 1d: Rows-exact (G0, R=1..4) for nc_dsa_sparse_mqa_splitk
// =====================================================================================================================
bool prop_mqa_splitk_rows_exact(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R = 2, hq = 4, hd = 128, topk = 8;
        bool     fp8 = false, sparse = true;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "g0_rows_exact_dsa_sparse_mqa_splitk", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kHqs = {2u, 4u, 8u};
            static const std::vector<uint32_t> kHds = {128u, 256u};
            In in;
            in.R         = static_cast<uint32_t>(r.range(2u, 4u));
            in.hq        = r.pick(kHqs);
            in.hd        = r.pick(kHds);
            in.topk      = static_cast<uint32_t>(r.range(4u, 12u));
            in.fp8       = r.chance(1, 2);
            in.sparse    = r.chance(1, 2);
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng            dr(in.data_seed);
            const uint32_t max_pages = 3u, page_tokens = 16u, num_pages = 3u, L = 40u;
            const std::vector<int32_t> pt = {2, 0, 1};

            const auto           k_in = rand_bf16(dr, size_t(L) * in.hd, -0.8f, 0.8f);
            const auto           v_in = rand_bf16(dr, size_t(L) * in.hd, -0.8f, 0.8f);
            const auto           ik   = rand_bf16(dr, size_t(L) * 64u, -0.8f, 0.8f);
            std::vector<int32_t> ws(L, 0), wp(L);
            std::iota(wp.begin(), wp.end(), 0);

            DevBuf dk_i, dv_i, dik_i, dpt, dws_i, dwp_i, dk_s, dv_s, dik_s, dk_sc, dv_sc, dik_sc;
            PROP_OK(dk_i.upload(dev, st, k_in));
            PROP_OK(dv_i.upload(dev, st, v_in));
            PROP_OK(dik_i.upload(dev, st, ik));
            PROP_OK(dpt.upload(dev, st, pt));
            PROP_OK(dws_i.upload(dev, st, ws));
            PROP_OK(dwp_i.upload(dev, st, wp));

            const uint64_t rows = uint64_t(num_pages) * page_tokens;
            const uint64_t esz  = in.fp8 ? 1u : 2u;
            PROP_OK(dk_s.alloc_zero(dev, st, rows * in.hd * esz));
            PROP_OK(dv_s.alloc_zero(dev, st, rows * in.hd * esz));
            PROP_OK(dik_s.alloc_zero(dev, st, rows * 64u * esz));
            if (in.fp8) {
                PROP_OK(dk_sc.alloc_zero(dev, st, rows * 4u));
                PROP_OK(dv_sc.alloc_zero(dev, st, rows * 4u));
                PROP_OK(dik_sc.alloc_zero(dev, st, rows * 4u));
            }
            PROP_OK(nc_dsa_kv_cache_write(st, dk_i.view(), dv_i.view(), dik_i.view(), dk_s.view(), dv_s.view(),
                                          dik_s.view(), dpt.view(), dws_i.view(), dwp_i.view(), L, max_pages,
                                          page_tokens, in.hd, 64u, in.fp8 ? dk_sc.view() : BufferView{},
                                          in.fp8 ? dv_sc.view() : BufferView{}, in.fp8 ? dik_sc.view() : BufferView{}));

            const auto           q = rand_bf16(dr, size_t(in.R) * in.hq * in.hd, -0.5f, 0.5f);
            std::vector<int32_t> qslot(in.R, 0), qpos(in.R), tk(size_t(in.R) * in.topk, -1);
            for (uint32_t t = 0; t < in.R; ++t) {
                qpos[t] = static_cast<int32_t>(dr.range(0u, L - 1u));
                std::vector<int32_t> cand(size_t(qpos[t] + 1));
                std::iota(cand.begin(), cand.end(), 0);
                for (size_t i = cand.size(); i > 1u; --i) std::swap(cand[i - 1u], cand[dr.below(i)]);
                const uint32_t take = std::min<uint32_t>(in.topk, static_cast<uint32_t>(cand.size()));
                std::sort(cand.begin(), cand.begin() + take);
                for (uint32_t i = 0; i < take; ++i) tk[size_t(t) * in.topk + i] = cand[i];
            }

            DevBuf dq, dqsl, dqpo, dtk, dscr, do_r, do_1;
            PROP_OK(dq.upload(dev, st, q));
            PROP_OK(dqsl.upload(dev, st, qslot));
            PROP_OK(dqpo.upload(dev, st, qpos));
            PROP_OK(dtk.upload(dev, st, tk));
            PROP_OK(dscr.alloc(dev, nc_dsa_mqa_splitk_scratch_bytes(in.R, in.hq, in.hd)));
            PROP_OK(do_r.alloc_fill(dev, st, uint64_t(in.R) * in.hq * in.hd * 2u, 0xFF));
            PROP_OK(do_1.alloc_fill(dev, st, uint64_t(in.hq) * in.hd * 2u, 0xFF));

            const float scale = 1.0f / std::sqrt(float(in.hd));
            nc_set_mqa_splitk_override_for_test(1);
            const Status sr = nc_dsa_sparse_mqa_splitk(
                st, dq.view(), dk_s.view(), dv_s.view(), dpt.view(), dqsl.view(), dqpo.view(),
                in.sparse ? dtk.view() : BufferView{}, dscr.view(), do_r.view(), in.R, max_pages, page_tokens, in.hq,
                in.hd, in.topk, scale, in.fp8 ? dk_sc.view() : BufferView{}, in.fp8 ? dv_sc.view() : BufferView{});
            nc_set_mqa_splitk_override_for_test(-1);
            PROP_OK(sr);
            std::vector<uint16_t> out_r;
            PROP_OK(do_r.download(st, &out_r, size_t(in.R) * in.hq * in.hd));

            for (uint32_t t = 0; t < in.R; ++t) {
                DevBuf dq1, ds1, dp1, dtk1;
                const size_t row_e = size_t(in.hq) * in.hd;
                PROP_OK(dq1.upload(dev, st, std::vector<uint16_t>(q.begin() + t * row_e, q.begin() + (t + 1u) * row_e)));
                PROP_OK(ds1.upload(dev, st, std::vector<int32_t>{qslot[t]}));
                PROP_OK(dp1.upload(dev, st, std::vector<int32_t>{qpos[t]}));
                PROP_OK(dtk1.upload(dev, st,
                                    std::vector<int32_t>(tk.begin() + size_t(t) * in.topk,
                                                         tk.begin() + size_t(t + 1u) * in.topk)));
                nc_set_mqa_splitk_override_for_test(1);
                const Status s1 = nc_dsa_sparse_mqa_splitk(
                    st, dq1.view(), dk_s.view(), dv_s.view(), dpt.view(), ds1.view(), dp1.view(),
                    in.sparse ? dtk1.view() : BufferView{}, dscr.view(), do_1.view(), 1u, max_pages, page_tokens, in.hq,
                    in.hd, in.topk, scale, in.fp8 ? dk_sc.view() : BufferView{}, in.fp8 ? dv_sc.view() : BufferView{});
                nc_set_mqa_splitk_override_for_test(-1);
                PROP_OK(s1);
                std::vector<uint16_t> out_1;
                PROP_OK(do_1.download(st, &out_1, row_e));
                if (std::memcmp(&out_r[t * row_e], out_1.data(), row_e * 2u) != 0) {
                    if (why != nullptr) *why = "row " + std::to_string(t) + " splitk MQA rows-exact mismatch";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " hq=" + std::to_string(in.hq) + " hd=" + std::to_string(in.hd) +
                   " fp8=" + std::to_string(in.fp8) + " sparse=" + std::to_string(in.sparse);
        });
}

// =====================================================================================================================
// Property 1e: Rows-exact (G0, R=1..4) for launch_gdp_householder_step (R-row == R sequential 1-row steps)
// =====================================================================================================================
bool prop_gdp_hh_rows_exact(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R = 2, nh = 2, hr = 3;
        bool     nonzero_init = false;
        uint64_t data_seed    = 0;
    };
    return stator::prop::check<In>(
        "g0_rows_exact_gdp_householder", cfg,
        [](Rng& r) {
            In in;
            in.R            = static_cast<uint32_t>(r.range(2u, 4u));
            in.nh           = static_cast<uint32_t>(r.range(1u, 4u));
            in.hr           = static_cast<uint32_t>(r.range(1u, 3u));
            in.nonzero_init = r.chance(1, 2);
            in.data_seed    = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng            dr(in.data_seed);
            const uint32_t dk = 128u, dv = 64u;
            const auto     q     = rand_bf16(dr, size_t(in.R) * in.nh * dk, -0.5f, 0.5f);
            const auto     k     = rand_bf16(dr, size_t(in.R) * in.nh * in.hr * dk, -0.5f, 0.5f);
            const auto     v     = rand_bf16(dr, size_t(in.R) * in.nh * in.hr * dv, -0.5f, 0.5f);
            const auto     decay = rand_bf16(dr, size_t(in.R) * in.nh, -1.0f, 1.0f);
            const auto     beta  = rand_bf16(dr, size_t(in.R) * in.nh * in.hr, -1.0f, 1.0f);
            const auto     alog  = rand_f32(dr, in.nh, -0.5f, 1.0f);
            const auto     dtb   = rand_f32(dr, in.nh, -2.0f, 0.5f);

            const uint64_t     rec_f    = uint64_t(in.nh) * dv * dk;
            const uint64_t     stride_b = rec_f * 4u;
            std::vector<float> init_s(size_t(rec_f), 0.0f);
            if (in.nonzero_init) init_s = rand_f32(dr, size_t(rec_f), -0.2f, 0.2f);

            DevBuf dq, dk_b, dv_b, ddec, dbeta, dal, ddt, dcu_r, dsin_r, dtot_r, dst_r, do_r;
            PROP_OK(dq.upload(dev, st, q));
            PROP_OK(dk_b.upload(dev, st, k));
            PROP_OK(dv_b.upload(dev, st, v));
            PROP_OK(ddec.upload(dev, st, decay));
            PROP_OK(dbeta.upload(dev, st, beta));
            PROP_OK(dal.upload(dev, st, alog));
            PROP_OK(ddt.upload(dev, st, dtb));
            PROP_OK(dcu_r.upload(dev, st, std::vector<int32_t>{0, int32_t(in.R)}));
            PROP_OK(dsin_r.upload(dev, st, std::vector<int32_t>{in.nonzero_init ? 0 : -1}));
            std::vector<int32_t> tot_r(in.R, -1);
            tot_r[in.R - 1u] = 0;
            PROP_OK(dtot_r.upload(dev, st, tot_r));
            PROP_OK(dst_r.upload(dev, st, init_s));
            PROP_OK(do_r.alloc_fill(dev, st, uint64_t(in.R) * in.nh * dv * 2u, 0xFF));

            SlotStateView sv_r{dst_r.view(), stride_b};
            PROP_OK(launch_gdp_householder_step(st, dq.view(), dk_b.view(), dv_b.view(), ddec.view(), dbeta.view(),
                                                dal.view(), ddt.view(), sv_r, dcu_r.view(), dsin_r.view(),
                                                dtot_r.view(), do_r.view(), in.R, 1u, in.nh, in.hr, dk, dv, 1e-6f));
            std::vector<uint16_t> out_r;
            std::vector<float>    st_r;
            PROP_OK(do_r.download(st, &out_r, size_t(in.R) * in.nh * dv));
            PROP_OK(dst_r.download(st, &st_r, size_t(rec_f)));

            // Run R sequential 1-row steps carrying state in record 0
            DevBuf dst_s, dcu1, dtot1, do1;
            PROP_OK(dst_s.upload(dev, st, init_s));
            PROP_OK(dcu1.upload(dev, st, std::vector<int32_t>{0, 1}));
            PROP_OK(dtot1.upload(dev, st, std::vector<int32_t>{0}));
            PROP_OK(do1.alloc_fill(dev, st, uint64_t(in.nh) * dv * 2u, 0xFF));
            SlotStateView         sv_s{dst_s.view(), stride_b};
            std::vector<uint16_t> out_s(size_t(in.R) * in.nh * dv);
            for (uint32_t t = 0; t < in.R; ++t) {
                DevBuf dsin1;
                PROP_OK(dsin1.upload(dev, st, std::vector<int32_t>{(t == 0u && !in.nonzero_init) ? -1 : 0}));
                const uint64_t qsz = uint64_t(in.nh) * dk * 2u;
                const uint64_t ksz = uint64_t(in.nh) * in.hr * dk * 2u;
                const uint64_t vsz = uint64_t(in.nh) * in.hr * dv * 2u;
                const uint64_t dsz = uint64_t(in.nh) * 2u;
                const uint64_t bsz = uint64_t(in.nh) * in.hr * 2u;
                PROP_OK(launch_gdp_householder_step(st, dq.view(t * qsz, qsz), dk_b.view(t * ksz, ksz),
                                                    dv_b.view(t * vsz, vsz), ddec.view(t * dsz, dsz),
                                                    dbeta.view(t * bsz, bsz), dal.view(), ddt.view(), sv_s, dcu1.view(),
                                                    dsin1.view(), dtot1.view(), do1.view(), 1u, 1u, in.nh, in.hr, dk,
                                                    dv, 1e-6f));
                std::vector<uint16_t> o1;
                PROP_OK(do1.download(st, &o1, size_t(in.nh) * dv));
                std::copy(o1.begin(), o1.end(), out_s.begin() + size_t(t) * in.nh * dv);
            }
            std::vector<float> st_s;
            PROP_OK(dst_s.download(st, &st_s, size_t(rec_f)));
            if (out_r != out_s || std::memcmp(st_r.data(), st_s.data(), size_t(rec_f) * 4u) != 0) {
                if (why != nullptr) *why = "R-row GDP Householder != sequential 1-row (output or final state)";
                return false;
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " nh=" + std::to_string(in.nh) + " hr=" + std::to_string(in.hr);
        });
}

// =====================================================================================================================
// Property 2: Fused wide residual == unfused
// =====================================================================================================================
bool prop_wide_fused_eq_unfused(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t T = 3, D = 256, S = 3, num_reads = 2;
        bool     has_write = true, has_extra = false, chain_prev = false;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "wide_residual_fused_eq_unfused", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDs = {32u, 64u, 128u, 250u, 256u, 384u, 512u};
            In in;
            in.T          = static_cast<uint32_t>(r.range(1u, 8u));
            in.D          = r.pick(kDs);
            in.S          = static_cast<uint32_t>(r.range(1u, 4u));
            in.has_write  = r.chance(3, 4);
            in.num_reads  = in.has_write ? static_cast<uint32_t>(r.range(0u, 2u)) : static_cast<uint32_t>(r.range(1u, 2u));
            in.has_extra  = in.has_write && r.chance(1, 2);
            in.chain_prev = (in.num_reads == 2u) && r.chance(1, 2);
            in.data_seed  = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng        dr(in.data_seed);
            const auto s_init = rand_bf16(dr, size_t(in.T) * in.S * in.D);
            const auto upd    = rand_bf16(dr, size_t(in.T) * in.D);
            const auto ext    = rand_bf16(dr, size_t(in.T) * in.D);
            const auto wl     = rand_f32(dr, in.S);
            const auto kl     = rand_f32(dr, in.S);
            const auto rl0    = rand_f32(dr, in.S);
            const auto rl1    = rand_f32(dr, in.S);
            const auto nw0    = rand_bf16(dr, in.D, 0.5f, 1.5f);
            const auto nw1    = rand_bf16(dr, in.D, 0.5f, 1.5f);

            DevBuf ds_f, ds_u, dup, dex, dwl, dkl, drl0, drl1, dnw0, dnw1, do0_f, do1_f, do0_u, do1_u;
            PROP_OK(ds_f.upload(dev, st, s_init));
            PROP_OK(ds_u.upload(dev, st, s_init));
            PROP_OK(dup.upload(dev, st, upd));
            PROP_OK(dex.upload(dev, st, ext));
            PROP_OK(dwl.upload(dev, st, wl));
            PROP_OK(dkl.upload(dev, st, kl));
            PROP_OK(drl0.upload(dev, st, rl0));
            PROP_OK(drl1.upload(dev, st, rl1));
            PROP_OK(dnw0.upload(dev, st, nw0));
            PROP_OK(dnw1.upload(dev, st, nw1));
            PROP_OK(do0_f.alloc_fill(dev, st, uint64_t(in.T) * in.D * 2u, 0xFF));
            PROP_OK(do1_f.alloc_fill(dev, st, uint64_t(in.T) * in.D * 2u, 0xFF));
            PROP_OK(do0_u.alloc_fill(dev, st, uint64_t(in.T) * in.D * 2u, 0xFF));
            PROP_OK(do1_u.alloc_fill(dev, st, uint64_t(in.T) * in.D * 2u, 0xFF));

            NcWideWrite wr{dup.view(), in.has_extra ? dex.view() : BufferView{}, dwl.view(), dkl.view(), 0.1f};
            NcWideRead  rds[2] = {
                {drl0.view(), dnw0.view(), do0_f.view(), false},
                {in.chain_prev ? BufferView{} : drl1.view(), dnw1.view(), do1_f.view(), in.chain_prev},
            };
            PROP_OK(launch_wide_residual_fused(st, ds_f.view(), in.has_write ? &wr : nullptr,
                                               in.num_reads > 0u ? rds : nullptr, in.num_reads, in.T, in.S, in.D,
                                               1e-5f));

            if (in.has_write) {
                PROP_OK(launch_wide_residual_write(st, ds_u.view(), dup.view(),
                                                   in.has_extra ? dex.view() : BufferView{}, dwl.view(), dkl.view(),
                                                   0.1f, in.T, in.S, in.D));
            }
            if (in.num_reads >= 1u) {
                PROP_OK(launch_wide_residual_read_rmsnorm(st, ds_u.view(), drl0.view(), dnw0.view(), do0_u.view(), in.T,
                                                          in.S, in.D, 1e-5f));
            }
            if (in.num_reads == 2u) {
                if (in.chain_prev) {
                    PROP_OK(launch_rmsnorm_bf16(st, do0_u.view(), dnw1.view(), do1_u.view(), in.T, in.D, 1e-5f));
                } else {
                    PROP_OK(launch_wide_residual_read_rmsnorm(st, ds_u.view(), drl1.view(), dnw1.view(), do1_u.view(),
                                                              in.T, in.S, in.D, 1e-5f));
                }
            }

            std::vector<uint16_t> sf, su, o0f, o0u, o1f, o1u;
            PROP_OK(ds_f.download(st, &sf, size_t(in.T) * in.S * in.D));
            PROP_OK(ds_u.download(st, &su, size_t(in.T) * in.S * in.D));
            if (sf != su) {
                if (why != nullptr) *why = "updated streams bit mismatch";
                return false;
            }
            if (in.num_reads >= 1u) {
                PROP_OK(do0_f.download(st, &o0f, size_t(in.T) * in.D));
                PROP_OK(do0_u.download(st, &o0u, size_t(in.T) * in.D));
                if (o0f != o0u) {
                    if (why != nullptr) *why = "read 0 bit mismatch";
                    return false;
                }
            }
            if (in.num_reads == 2u) {
                PROP_OK(do1_f.download(st, &o1f, size_t(in.T) * in.D));
                PROP_OK(do1_u.download(st, &o1u, size_t(in.T) * in.D));
                if (!in.chain_prev || (in.D % 8u != 0u)) {
                    if (o1f != o1u) {
                        if (why != nullptr) *why = "read 1 bit mismatch";
                        return false;
                    }
                } else {
                    for (size_t i = 0; i < o1f.size(); ++i) {
                        if (bf16_ulp(o1f[i], o1u[i]) > 1) {
                            if (why != nullptr) *why = "chained read 1 > 1 BF16 ULP vs standalone rmsnorm";
                            return false;
                        }
                    }
                }
            }
            return true;
        },
        [](const In& in) {
            return "T=" + std::to_string(in.T) + " D=" + std::to_string(in.D) + " S=" + std::to_string(in.S) +
                   " w=" + std::to_string(in.has_write) + " ext=" + std::to_string(in.has_extra) +
                   " nr=" + std::to_string(in.num_reads) + " chain=" + std::to_string(in.chain_prev);
        });
}

// =====================================================================================================================
// Property 3: Conv1D T >= 64 chunk-parallel == serial 1-by-1 (0-bit identical on output AND final conv state)
// =====================================================================================================================
bool prop_conv1d_parallel_eq_serial(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t             nseq = 2, qd = 32, kd = 64, vd = 32;
        std::vector<uint32_t> lens;
        uint64_t             data_seed = 0;
    };
    return stator::prop::check<In>(
        "conv1d_parallel_eq_serial_1by1", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDs = {16u, 32u, 48u, 64u};
            In in;
            in.nseq = static_cast<uint32_t>(r.range(1u, 4u));
            in.qd   = r.pick(kDs);
            in.kd   = r.pick(kDs);
            in.vd   = r.pick(kDs);
            uint32_t tot = 0u;
            in.lens.resize(in.nseq);
            for (uint32_t s = 0; s < in.nseq; ++s) {
                in.lens[s] = static_cast<uint32_t>(r.range(1u, 45u));
                tot += in.lens[s];
            }
            if (tot < 64u) in.lens[0] += (64u - tot);
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng            dr(in.data_seed);
            const uint32_t C = in.qd + in.kd + in.vd;
            uint32_t       T = 0u;
            std::vector<int32_t> cu = {0};
            for (uint32_t l : in.lens) {
                T += l;
                cu.push_back(int32_t(T));
            }
            const auto in_qkv = rand_bf16(dr, size_t(T) * C, -1.0f, 1.0f);
            const auto wq     = rand_bf16(dr, size_t(in.qd) * 4u, -0.5f, 0.5f);
            const auto wk     = rand_bf16(dr, size_t(in.kd) * 4u, -0.5f, 0.5f);
            const auto wv     = rand_bf16(dr, size_t(in.vd) * 4u, -0.5f, 0.5f);

            const uint64_t        rec_e    = 3u * C;
            const uint64_t        stride_b = ((rec_e * 2u + 15u) & ~uint64_t(15u));
            const uint64_t        stride_e = stride_b / 2u;
            std::vector<uint16_t> init_st(size_t(in.nseq * stride_e), 0u);
            std::vector<int32_t>  seq_in(in.nseq);
            std::vector<int32_t>  tok_out(T, -1);
            for (uint32_t s = 0; s < in.nseq; ++s) {
                const bool has_prior = dr.chance(1, 2);
                seq_in[s]            = has_prior ? int32_t(s) : -1;
                if (has_prior) {
                    for (uint64_t i = 0; i < rec_e; ++i) init_st[size_t(s) * stride_e + i] = f2bf(unif(dr, -1.0f, 1.0f));
                }
                tok_out[size_t(cu[s + 1] - 1)] = int32_t(s);
            }

            DevBuf din, dwq, dwk, dwv, dcu, dsin, dtot, dst_p, doq_p, dok_p, dov_p;
            PROP_OK(din.upload(dev, st, in_qkv));
            PROP_OK(dwq.upload(dev, st, wq));
            PROP_OK(dwk.upload(dev, st, wk));
            PROP_OK(dwv.upload(dev, st, wv));
            PROP_OK(dcu.upload(dev, st, cu));
            PROP_OK(dsin.upload(dev, st, seq_in));
            PROP_OK(dtot.upload(dev, st, tok_out));
            PROP_OK(dst_p.upload(dev, st, init_st));
            PROP_OK(doq_p.alloc_fill(dev, st, uint64_t(T) * in.qd * 2u, 0xFF));
            PROP_OK(dok_p.alloc_fill(dev, st, uint64_t(T) * in.kd * 2u, 0xFF));
            PROP_OK(dov_p.alloc_fill(dev, st, uint64_t(T) * in.vd * 2u, 0xFF));

            SlotStateView sv_p{dst_p.view(), stride_b};
            PROP_OK(launch_gdp_conv1d_silu_split(st, din.view(), dwq.view(), dwk.view(), dwv.view(), doq_p.view(),
                                                 dok_p.view(), dov_p.view(), sv_p, dcu.view(), dsin.view(), dtot.view(),
                                                 T, in.nseq, in.qd, in.kd, in.vd, 4u));
            std::vector<uint16_t> pq, pk, pv, pst;
            PROP_OK(doq_p.download(st, &pq, size_t(T) * in.qd));
            PROP_OK(dok_p.download(st, &pk, size_t(T) * in.kd));
            PROP_OK(dov_p.download(st, &pv, size_t(T) * in.vd));
            PROP_OK(dst_p.download(st, &pst, init_st.size()));

            // Serial 1-token-at-a-time per sequence
            DevBuf dst_s, dcu1, doq1, dok1, dov1;
            PROP_OK(dst_s.upload(dev, st, init_st));
            PROP_OK(dcu1.upload(dev, st, std::vector<int32_t>{0, 1}));
            PROP_OK(doq1.alloc_fill(dev, st, uint64_t(in.qd) * 2u, 0xFF));
            PROP_OK(dok1.alloc_fill(dev, st, uint64_t(in.kd) * 2u, 0xFF));
            PROP_OK(dov1.alloc_fill(dev, st, uint64_t(in.vd) * 2u, 0xFF));
            SlotStateView         sv_s{dst_s.view(), stride_b};
            std::vector<uint16_t> sq(size_t(T) * in.qd), sk(size_t(T) * in.kd), sv_o(size_t(T) * in.vd);
            for (uint32_t s = 0; s < in.nseq; ++s) {
                DevBuf dtot1;
                PROP_OK(dtot1.upload(dev, st, std::vector<int32_t>{int32_t(s)}));
                for (int32_t t = cu[s]; t < cu[s + 1]; ++t) {
                    DevBuf dsin1;
                    PROP_OK(dsin1.upload(dev, st, std::vector<int32_t>{(t == cu[s]) ? seq_in[s] : int32_t(s)}));
                    PROP_OK(launch_gdp_conv1d_silu_split(st, din.view(uint64_t(t) * C * 2u, uint64_t(C) * 2u),
                                                         dwq.view(), dwk.view(), dwv.view(), doq1.view(), dok1.view(),
                                                         dov1.view(), sv_s, dcu1.view(), dsin1.view(), dtot1.view(), 1u,
                                                         1u, in.qd, in.kd, in.vd, 4u));
                    std::vector<uint16_t> tq, tk, tv;
                    PROP_OK(doq1.download(st, &tq, in.qd));
                    PROP_OK(dok1.download(st, &tk, in.kd));
                    PROP_OK(dov1.download(st, &tv, in.vd));
                    std::copy(tq.begin(), tq.end(), sq.begin() + size_t(t) * in.qd);
                    std::copy(tk.begin(), tk.end(), sk.begin() + size_t(t) * in.kd);
                    std::copy(tv.begin(), tv.end(), sv_o.begin() + size_t(t) * in.vd);
                }
            }
            std::vector<uint16_t> sst;
            PROP_OK(dst_s.download(st, &sst, init_st.size()));
            if (pq != sq || pk != sk || pv != sv_o || pst != sst) {
                if (why != nullptr) *why = "conv1d parallel(T>=64) != serial 1-by-1 (output or final state)";
                return false;
            }
            return true;
        },
        [](const In& in) {
            uint32_t T = 0;
            for (uint32_t l : in.lens) T += l;
            return "T=" + std::to_string(T) + " nseq=" + std::to_string(in.nseq) + " C=" +
                   std::to_string(in.qd + in.kd + in.vd);
        });
}

// =====================================================================================================================
// Property 4: MXFP4 MoE small-dedup == SIMT (0-bit identical across randomized duplicate expert histograms, T=2..16)
// =====================================================================================================================
bool prop_moe_dedup_eq_simt(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t T = 4, E = 16, topk = 4, k_in = 64, n_inter = 64, skew_mode = 0;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "mxfp4_moe_small_dedup_eq_simt", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kDims = {64u, 128u, 256u};
            In in;
            in.T         = static_cast<uint32_t>(r.range(2u, 16u));
            in.E         = static_cast<uint32_t>(r.range(4u, 32u));
            in.topk      = static_cast<uint32_t>(r.range(1u, std::min<uint32_t>(6u, in.E)));
            in.k_in      = r.pick(kDims);
            in.n_inter   = r.pick(kDims);
            in.skew_mode = static_cast<uint32_t>(r.below(3u)); // 0=hot single, 1=heavy collisions, 2=uniform + OOB
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                  dr(in.data_seed);
            std::vector<uint8_t> w1p, w1s, w2p, w2s;
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.n_inter, in.k_in, &w1p, &w1s);
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.k_in, in.n_inter, &w2p, &w2s);
            const auto           x = rand_bf16(dr, size_t(in.T) * in.k_in, -0.5f, 0.5f);
            std::vector<int32_t> ids(size_t(in.T) * in.topk);
            std::vector<float>   wts(size_t(in.T) * in.topk);
            const uint32_t       hot = static_cast<uint32_t>(dr.below(in.E));
            for (uint32_t t = 0; t < in.T; ++t) {
                for (uint32_t k = 0; k < in.topk; ++k) {
                    int32_t e = 0;
                    if (in.skew_mode == 0u) e = int32_t(hot);
                    else if (in.skew_mode == 1u) e = int32_t(dr.below(std::min<uint32_t>(in.E, 3u)));
                    else e = dr.chance(1, 10) ? -1 : int32_t(dr.below(in.E));
                    ids[size_t(t) * in.topk + k] = e;
                    wts[size_t(t) * in.topk + k] = unif(dr, 0.1f, 1.5f);
                }
            }
            DevBuf dw1p, dw1s, dw2p, dw2s, dx, dids, dwts, dws, dded, do_s, do_d;
            PROP_OK(dw1p.upload(dev, st, w1p));
            PROP_OK(dw1s.upload(dev, st, w1s));
            PROP_OK(dw2p.upload(dev, st, w2p));
            PROP_OK(dw2s.upload(dev, st, w2s));
            PROP_OK(dx.upload(dev, st, x));
            PROP_OK(dids.upload(dev, st, ids));
            PROP_OK(dwts.upload(dev, st, wts));
            PROP_OK(dws.alloc(dev, nc_mxfp4_moe_workspace_bytes(in.T, in.topk, in.n_inter, in.k_in)));
            PROP_OK(dded.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(in.T, in.topk)));
            PROP_OK(do_s.alloc_fill(dev, st, uint64_t(in.T) * in.k_in * 2u, 0xFF));
            PROP_OK(do_d.alloc_fill(dev, st, uint64_t(in.T) * in.k_in * 2u, 0xFF));

            PROP_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                         dids.view(), dwts.view(), dws.view(), do_s.view(), in.T, in.E, in.topk,
                                         in.k_in, in.n_inter, 16.0f));
            nc_set_moe_dedup_override_for_test(1);
            const Status sd = nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(),
                                                       dw2s.view(), dids.view(), dwts.view(), dws.view(), dded.view(),
                                                       do_d.view(), in.T, in.E, in.topk, in.k_in, in.n_inter, 16.0f);
            nc_set_moe_dedup_override_for_test(-1);
            PROP_OK(sd);
            std::vector<uint16_t> os, od;
            PROP_OK(do_s.download(st, &os, size_t(in.T) * in.k_in));
            PROP_OK(do_d.download(st, &od, size_t(in.T) * in.k_in));
            if (os != od) {
                if (why != nullptr) *why = "nc_mxfp4_moe_small_dedup != nc_mxfp4_moe_forward";
                return false;
            }
            return true;
        },
        [](const In& in) {
            return "T=" + std::to_string(in.T) + " E=" + std::to_string(in.E) + " topk=" + std::to_string(in.topk) +
                   " skew=" + std::to_string(in.skew_mode);
        });
}

// =====================================================================================================================
// Property 5: Router top-K tie-break & weight normalization
// =====================================================================================================================
bool prop_router_invariants(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t T = 4, E = 64, topk = 8;
        float    rscale         = 3.16f;
        bool     bias_on_logits = false;
        uint64_t data_seed      = 0;
    };
    return stator::prop::check<In>(
        "router_topk_tiebreak_and_norm", cfg,
        [](Rng& r) {
            In in;
            in.T              = static_cast<uint32_t>(r.range(1u, 8u));
            in.E              = static_cast<uint32_t>(r.range(4u, 512u));
            in.topk           = static_cast<uint32_t>(r.range(1u, std::min<uint32_t>(16u, in.E)));
            in.rscale         = unif(r, 0.5f, 4.0f);
            in.bias_on_logits = r.chance(1, 2);
            in.data_seed      = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                dr(in.data_seed);
            std::vector<float> lg(size_t(in.T) * in.E);
            std::vector<float> bias = rand_f32(dr, in.E, -0.05f, 0.05f);
            // Quantize logits/biases on half the trials so exact ties occur frequently!
            const bool force_ties = dr.chance(1, 2);
            if (force_ties) {
                std::fill(bias.begin(), bias.end(), 0.0f);
                for (float& v : lg) v = static_cast<float>(int32_t(dr.below(7u)) - 3);
            } else {
                lg = rand_f32(dr, size_t(in.T) * in.E, -3.0f, 3.0f);
            }
            DevBuf dlg, db, dids, dwts;
            PROP_OK(dlg.upload(dev, st, lg));
            PROP_OK(db.upload(dev, st, bias));
            PROP_OK(dids.alloc_fill(dev, st, uint64_t(in.T) * in.topk * 4u, 0xFF));
            PROP_OK(dwts.alloc_fill(dev, st, uint64_t(in.T) * in.topk * 4u, 0xFF));
            PROP_OK(nc_moe_router_topk(st, dlg.view(), db.view(), dids.view(), dwts.view(), in.T, in.E, in.topk,
                                       in.rscale, in.bias_on_logits));
            std::vector<int32_t> gids;
            std::vector<float>   gwts;
            PROP_OK(dids.download(st, &gids, size_t(in.T) * in.topk));
            PROP_OK(dwts.download(st, &gwts, size_t(in.T) * in.topk));

            for (uint32_t t = 0; t < in.T; ++t) {
                auto key_of = [&](uint32_t e) -> float {
                    const float x = lg[size_t(t) * in.E + e];
                    const float s = 1.0f / (1.0f + std::exp(-x));
                    return (in.bias_on_logits ? x : s) + bias[e];
                };
                std::vector<uint8_t> seen(in.E, 0u);
                double               wsum = 0.0;
                for (uint32_t k = 0; k < in.topk; ++k) {
                    const int32_t id = gids[size_t(t) * in.topk + k];
                    if (id < 0 || id >= int32_t(in.E) || seen[size_t(id)] != 0u) {
                        if (why != nullptr) *why = "invalid or duplicate expert id";
                        return false;
                    }
                    seen[size_t(id)] = 1u;
                    wsum += double(gwts[size_t(t) * in.topk + k]);
                    if (k > 0u) {
                        const int32_t prev = gids[size_t(t) * in.topk + k - 1u];
                        const float   kp   = key_of(static_cast<uint32_t>(prev));
                        const float   kc   = key_of(static_cast<uint32_t>(id));
                        if (kp < kc - 1e-6f || (force_ties && kp == kc && prev > id)) {
                            if (why != nullptr) *why = "router order / lower-id tie-break violated";
                            return false;
                        }
                    }
                }
                if (std::abs(wsum - double(in.rscale)) > 1e-4 * double(in.rscale)) {
                    if (why != nullptr) *why = "weight sum != routed_scale";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "T=" + std::to_string(in.T) + " E=" + std::to_string(in.E) + " topk=" + std::to_string(in.topk) +
                   " bias_logits=" + std::to_string(in.bias_on_logits);
        });
}

// =====================================================================================================================
// Property 6: Argmax NaN / -inf / exact tie-break
// =====================================================================================================================
bool prop_argmax_invariants(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t rows = 4, cols = 128, ld = 128;
        uint64_t data_seed = 0;
    };
    return stator::prop::check<In>(
        "argmax_nan_ninf_tiebreak", cfg,
        [](Rng& r) {
            In in;
            in.rows      = static_cast<uint32_t>(r.range(1u, 8u));
            in.cols      = static_cast<uint32_t>(r.range(1u, 1100u));
            in.ld        = in.cols + static_cast<uint32_t>(r.below(17u));
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                dr(in.data_seed);
            const float        ninf = -std::numeric_limits<float>::infinity();
            const float        qnan = std::numeric_limits<float>::quiet_NaN();
            const float        snan = u2f(0x7FA00001u);
            std::vector<float> lg(size_t(in.rows) * in.ld, 0.0f);
            for (uint32_t r = 0; r < in.rows; ++r) {
                const uint32_t mode = static_cast<uint32_t>(dr.below(4u));
                for (uint32_t c = 0; c < in.cols; ++c) {
                    if (mode == 0u) {
                        lg[size_t(r) * in.ld + c] = dr.chance(1, 2) ? qnan : ninf; // all NaN/-inf
                    } else if (mode == 1u) {
                        lg[size_t(r) * in.ld + c] = static_cast<float>(int32_t(dr.below(5u)) - 2); // heavy ties
                    } else {
                        const uint32_t k = static_cast<uint32_t>(dr.below(10u));
                        if (k == 0u) lg[size_t(r) * in.ld + c] = qnan;
                        else if (k == 1u) lg[size_t(r) * in.ld + c] = snan;
                        else if (k == 2u) lg[size_t(r) * in.ld + c] = ninf;
                        else lg[size_t(r) * in.ld + c] = unif(dr, -10.0f, 10.0f);
                    }
                }
                for (uint32_t c = in.cols; c < in.ld; ++c) lg[size_t(r) * in.ld + c] = 1e20f; // padding trap
            }

            DevBuf dlg, dids, dvals;
            PROP_OK(dlg.upload(dev, st, lg));
            PROP_OK(dids.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(dvals.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(launch_nc_argmax_f32(st, dlg.view(), in.rows, in.cols, in.ld, dids.view(), dvals.view()));
            std::vector<int32_t> gids;
            std::vector<float>   gvals;
            PROP_OK(dids.download(st, &gids, in.rows));
            PROP_OK(dvals.download(st, &gvals, in.rows));

            for (uint32_t r = 0; r < in.rows; ++r) {
                int32_t best_id  = 0;
                float   best_val = ninf;
                for (uint32_t c = 0; c < in.cols; ++c) {
                    const float raw = lg[size_t(r) * in.ld + c];
                    const float v   = std::isnan(raw) ? ninf : raw;
                    if (v > best_val) {
                        best_val = v;
                        best_id  = int32_t(c);
                    }
                }
                if (gids[r] != best_id || f2u(gvals[r]) != f2u(best_val)) {
                    if (why != nullptr) {
                        *why = "row " + std::to_string(r) + " got (" + std::to_string(gids[r]) + ", " +
                               std::to_string(gvals[r]) + ") want (" + std::to_string(best_id) + ", " +
                               std::to_string(best_val) + ")";
                    }
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "rows=" + std::to_string(in.rows) + " cols=" + std::to_string(in.cols) +
                   " ld=" + std::to_string(in.ld);
        });
}

bool prop_fp8_quantize_nonfinite_and_zero(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t              rows = 0, cols = 0;
        std::vector<uint16_t> w;
        std::vector<uint8_t>  expect_zero;
    };
    return stator::prop::check<In>(
        "fp8_quantize_rows_nonfinite_and_zero", cfg,
        [](Rng& r) {
            In in;
            in.rows = 2u + static_cast<uint32_t>(r.below(8u));
            in.cols = 16u * (1u + static_cast<uint32_t>(r.below(16u)));
            in.w.resize(size_t(in.rows) * in.cols);
            in.expect_zero.assign(in.rows, 0u);
            for (uint32_t row = 0; row < in.rows; ++row) {
                const uint32_t mode = static_cast<uint32_t>(r.below(5u));
                if (mode == 0u) {
                    // all-zero row (+0 / -0)
                    for (uint32_t c = 0; c < in.cols; ++c) in.w[size_t(row) * in.cols + c] = (r.below(2u) ? 0x8000u : 0u);
                    in.expect_zero[row] = 1u;
                } else {
                    for (uint32_t c = 0; c < in.cols; ++c) {
                        in.w[size_t(row) * in.cols + c] = f2bf(unif(r, -4.0f, 4.0f));
                    }
                    if (mode == 1u || mode == 2u) {
                        // inject NaN or +-Inf at a random column
                        const uint32_t col = static_cast<uint32_t>(r.below(in.cols));
                        in.w[size_t(row) * in.cols + col] = (mode == 1u) ? uint16_t(0x7FC0u) : uint16_t(0x7F80u);
                        in.expect_zero[row] = 1u;
                    }
                }
            }
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            DevBuf dw, dq, dsc;
            PROP_OK(dw.upload(dev, st, in.w));
            PROP_OK(dq.alloc_fill(dev, st, uint64_t(in.rows) * in.cols, 0xFF));
            PROP_OK(dsc.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(launch_nc_fp8_quantize_rows(st, dw.view(), dq.view(), dsc.view(), in.rows, in.cols));
            std::vector<uint8_t> gq;
            std::vector<float>   gsc;
            PROP_OK(dq.download(st, &gq, size_t(in.rows) * in.cols));
            PROP_OK(dsc.download(st, &gsc, in.rows));
            for (uint32_t row = 0; row < in.rows; ++row) {
                if (in.expect_zero[row]) {
                    if (gsc[row] != 0.0f) {
                        if (why) *why = "non-finite/zero row had non-zero scale";
                        return false;
                    }
                    for (uint32_t c = 0; c < in.cols; ++c) {
                        if (gq[size_t(row) * in.cols + c] != 0u) {
                            if (why) *why = "non-finite/zero row had non-zero q byte";
                            return false;
                        }
                    }
                } else {
                    if (!(gsc[row] > 0.0f) || !std::isfinite(gsc[row])) {
                        if (why) *why = "finite non-zero row had invalid scale";
                        return false;
                    }
                }
            }
            return true;
        },
        [](const In& in) { return "rows=" + std::to_string(in.rows) + " cols=" + std::to_string(in.cols); });
}

// =====================================================================================================================
// Property 8: INT4-g32 quantize/dequant invariants (0-bit ref match, NaN/Inf/zero -> 0, MSE <= naive s=1.00)
// =====================================================================================================================
bool prop_int4_quantize_dequant_invariants(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t              rows = 0, cols = 0;
        std::vector<uint16_t> w;
        std::vector<uint8_t>  expect_zero_grp;
    };
    return stator::prop::check<In>(
        "int4_g32_quantize_dequant_invariants", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kCols = {32u, 64u, 128u, 256u, 768u};
            In in;
            in.rows = 2u + static_cast<uint32_t>(r.below(6u));
            in.cols = r.pick(kCols);
            const size_t groups = size_t(in.rows) * (in.cols / 32u);
            in.w.resize(size_t(in.rows) * in.cols);
            in.expect_zero_grp.assign(groups, 0u);
            for (size_t g = 0; g < groups; ++g) {
                const uint32_t mode = static_cast<uint32_t>(r.below(6u));
                if (mode == 0u) {
                    // all-zero (+0 / -0)
                    for (uint32_t j = 0; j < 32u; ++j) in.w[g * 32u + j] = r.below(2u) ? uint16_t(0x8000u) : uint16_t(0u);
                    in.expect_zero_grp[g] = 1u;
                } else {
                    for (uint32_t j = 0; j < 32u; ++j) in.w[g * 32u + j] = f2bf(unif(r, -2.5f, 2.5f));
                    if (mode == 1u) {
                        // inject NaN or +-Inf
                        const uint32_t pos = static_cast<uint32_t>(r.below(32u));
                        const uint32_t kind = static_cast<uint32_t>(r.below(3u));
                        in.w[g * 32u + pos] = kind == 0u ? uint16_t(0x7FC0u)
                                                         : (kind == 1u ? uint16_t(0x7F80u) : uint16_t(0xFF80u));
                        in.expect_zero_grp[g] = 1u;
                    } else if (mode == 2u) {
                        // outlier-heavy group
                        for (uint32_t j = 0; j < 32u; ++j) in.w[g * 32u + j] = f2bf(unif(r, -0.2f, 0.2f));
                        in.w[g * 32u + r.below(32u)] = f2bf(r.chance(1, 2) ? 3.0f : -3.0f);
                    }
                }
            }
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            const size_t groups = size_t(in.rows) * (in.cols / 32u);
            DevBuf       dw, dq, dm, ddeq;
            PROP_OK(dw.upload(dev, st, in.w));
            PROP_OK(dq.alloc_fill(dev, st, uint64_t(in.rows) * (in.cols / 2u), 0xFF));
            PROP_OK(dm.alloc_fill(dev, st, uint64_t(groups) * 4u, 0xFF));
            PROP_OK(ddeq.alloc_fill(dev, st, uint64_t(in.rows) * in.cols * 2u, 0xFF));
            PROP_OK(launch_nc_int4_quantize_g32(st, dw.view(), dq.view(), dm.view(), in.rows, in.cols));
            PROP_OK(launch_nc_int4_dequant_bf16(st, dq.view(), dm.view(), ddeq.view(), in.rows, in.cols));

            std::vector<uint8_t>  gq;
            std::vector<uint32_t> gm;
            std::vector<uint16_t> gdeq;
            PROP_OK(dq.download(st, &gq, size_t(in.rows) * (in.cols / 2u)));
            PROP_OK(dm.download(st, &gm, groups));
            PROP_OK(ddeq.download(st, &gdeq, size_t(in.rows) * in.cols));

            static constexpr float kClips[7] = {1.00f, 0.96f, 0.92f, 0.88f, 0.84f, 0.80f, 0.76f};
            for (size_t g = 0; g < groups; ++g) {
                if (in.expect_zero_grp[g] != 0u) {
                    if (gm[g] != 0u) {
                        if (why) *why = "zero/non-finite group had non-zero meta";
                        return false;
                    }
                    for (uint32_t b = 0; b < 16u; ++b) {
                        if (gq[g * 16u + b] != 0u) {
                            if (why) *why = "zero/non-finite group had non-zero q byte";
                            return false;
                        }
                    }
                    for (uint32_t j = 0; j < 32u; ++j) {
                        if (gdeq[g * 32u + j] != 0u) {
                            if (why) *why = "zero/non-finite group dequant not 0";
                            return false;
                        }
                    }
                    continue;
                }
                // Compute exact CPU reference for this group
                float wf[32];
                float lo = 0.0f, hi = 0.0f;
                bool  all_z = true;
                for (uint32_t j = 0; j < 32u; ++j) {
                    wf[j] = bf2f(in.w[g * 32u + j]);
                    if (wf[j] != 0.0f) all_z = false;
                    lo = std::fmin(lo, wf[j]);
                    hi = std::fmax(hi, wf[j]);
                }
                if (all_z) continue;
                float    best_err   = std::numeric_limits<float>::infinity();
                uint32_t best_sbf16 = 0u, best_zp = 0u;
                uint32_t best_q[32]{};
                for (uint32_t ci = 0u; ci < 7u; ++ci) {
                    const float    s          = kClips[ci];
                    const float    lo_s       = lo * s;
                    const float    hi_s       = hi * s;
                    const float    raw_scale  = std::fmax((hi_s - lo_s) / 15.0f, 1e-8f);
                    const uint32_t scale_bf16 = f2bf(raw_scale);
                    const float    scale      = bf2f(static_cast<uint16_t>(scale_bf16));
                    const int      zp_i = static_cast<int>(std::fmin(std::fmax(std::rintf(-lo_s / scale), 0.0f), 15.0f));
                    uint32_t       qc[32];
                    float          e[32];
                    for (uint32_t j = 0; j < 32u; ++j) {
                        const float q_f = std::fmin(std::fmax(std::rintf(wf[j] / scale), -16.0f), 16.0f);
                        int         q_i = static_cast<int>(q_f) + zp_i;
                        if (q_i < 0) q_i = 0;
                        if (q_i > 15) q_i = 15;
                        qc[j]            = static_cast<uint32_t>(q_i);
                        const float diff = static_cast<float>(q_i - zp_i) * scale - wf[j];
                        e[j]             = diff * diff;
                    }
                    for (uint32_t m = 16u; m >= 1u; m >>= 1u) {
                        float nxt[32];
                        for (uint32_t j = 0; j < 32u; ++j) nxt[j] = e[j] + e[j ^ m];
                        for (uint32_t j = 0; j < 32u; ++j) e[j] = nxt[j];
                    }
                    if (ci == 0u || e[0] < best_err) {
                        best_err   = e[0];
                        best_sbf16 = scale_bf16;
                        best_zp    = static_cast<uint32_t>(zp_i);
                        for (uint32_t j = 0; j < 32u; ++j) best_q[j] = qc[j];
                    }
                }
                const uint32_t want_m = best_sbf16 | (best_zp << 16);
                if (gm[g] != want_m) {
                    if (why) *why = "meta_u32 mismatch vs exact CPU reference";
                    return false;
                }
                const float sc_f = bf2f(static_cast<uint16_t>(want_m & 0xFFFFu));
                const float zp_f = static_cast<float>((want_m >> 16) & 0xFu);
                for (uint32_t b = 0; b < 16u; ++b) {
                    const uint8_t want_b = static_cast<uint8_t>(best_q[2u * b] | (best_q[2u * b + 1u] << 4));
                    if (gq[g * 16u + b] != want_b) {
                        if (why) *why = "packed q_int4 byte mismatch vs CPU reference";
                        return false;
                    }
                    const uint16_t d0 = f2bf((static_cast<float>(best_q[2u * b]) - zp_f) * sc_f);
                    const uint16_t d1 = f2bf((static_cast<float>(best_q[2u * b + 1u]) - zp_f) * sc_f);
                    if (gdeq[g * 32u + 2u * b] != d0 || gdeq[g * 32u + 2u * b + 1u] != d1) {
                        if (why) *why = "dequant_bf16 mismatch vs CPU reference";
                        return false;
                    }
                }
            }
            return true;
        },
        [](const In& in) { return "rows=" + std::to_string(in.rows) + " cols=" + std::to_string(in.cols); });
}

// =====================================================================================================================
// Property 9: INT4-g32 GEMV rows-exact (G0, R=2..16), W4 == legacy, and mixed-quant (INT4+FP8+BF16) == separate
// =====================================================================================================================
bool prop_int4_gemv_rows_exact_and_mixed(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct SegSpec {
        uint32_t fmt     = 0;  // 0=BF16, 1=FP8, 2=INT4-g32
        uint32_t n       = 16;
        uint32_t ldc     = 16;
        uint32_t k       = 64;
        bool     out_f32 = false;
        bool     alt_x   = false;
    };
    struct In {
        uint32_t             R = 2, K = 256, nseg = 3;
        std::vector<SegSpec> segs;
        uint64_t             data_seed = 0;
    };
    return stator::prop::check<In>(
        "int4_g32_gemv_g0_w4_and_mixed_segments", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kKs = {32u, 64u, 256u, 512u, 768u, 1536u, 2048u, 3072u};
            static const std::vector<uint32_t> kRs = {2u, 3u, 4u, 6u, 8u, 12u, 16u};
            In in;
            in.R    = r.pick(kRs);
            in.K    = r.pick(kKs);
            in.nseg = static_cast<uint32_t>(r.range(3u, 6u));
            in.segs.resize(in.nseg);
            for (uint32_t i = 0; i < in.nseg; ++i) {
                SegSpec& s = in.segs[i];
                // Ensure first 3 segments cover INT4, FP8, BF16 in shuffled order
                s.fmt     = (i < 3u) ? (2u - i) : static_cast<uint32_t>(r.below(3u));
                s.n       = static_cast<uint32_t>(r.range(8u, 48u));
                s.ldc     = s.n + static_cast<uint32_t>(r.below(13u));
                s.alt_x   = r.chance(1, 3);
                s.k       = s.alt_x ? r.pick(kKs) : in.K;
                s.out_f32 = r.chance(1, 2);
            }
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng dr(in.data_seed);
            const auto x_main = rand_bf16(dr, size_t(in.R) * in.K, -0.4f, 0.4f);
            DevBuf     dx_main;
            PROP_OK(dx_main.upload(dev, st, x_main));

            std::vector<std::vector<uint16_t>> x_alts(in.nseg);
            std::vector<DevBuf>                dx_alt(in.nseg), dw(in.nseg), dsc(in.nseg);
            std::vector<DevBuf>                do_w4(in.nseg), do_lg(in.nseg), do_sep(in.nseg), do_1(in.nseg);
            std::vector<NcGemvSeg>             segs_w4(in.nseg), segs_lg(in.nseg), segs_sep(in.nseg);

            for (uint32_t i = 0; i < in.nseg; ++i) {
                const SegSpec& s = in.segs[i];
                if (s.alt_x) {
                    x_alts[i] = rand_bf16(dr, size_t(in.R) * s.k, -0.4f, 0.4f);
                    PROP_OK(dx_alt[i].upload(dev, st, x_alts[i]));
                }
                const auto w_bf = rand_bf16(dr, size_t(s.n) * s.k, -0.3f, 0.3f);
                DevBuf     dw_tmp;
                PROP_OK(dw_tmp.upload(dev, st, w_bf));
                if (s.fmt == 2u) {
                    PROP_OK(dw[i].alloc(dev, uint64_t(s.n) * (s.k / 2u)));
                    PROP_OK(dsc[i].alloc(dev, uint64_t(s.n) * (s.k / 32u) * 4u));
                    PROP_OK(launch_nc_int4_quantize_g32(st, dw_tmp.view(), dw[i].view(), dsc[i].view(), s.n, s.k));
                } else if (s.fmt == 1u) {
                    PROP_OK(dw[i].alloc(dev, uint64_t(s.n) * s.k));
                    PROP_OK(dsc[i].alloc(dev, uint64_t(s.n) * 4u));
                    PROP_OK(launch_nc_fp8_quantize_rows(st, dw_tmp.view(), dw[i].view(), dsc[i].view(), s.n, s.k));
                } else {
                    PROP_OK(dw[i].upload(dev, st, w_bf));
                }
                const uint64_t eb = s.out_f32 ? 4u : 2u;
                PROP_OK(do_w4[i].alloc_fill(dev, st, uint64_t(in.R) * s.ldc * eb, 0xA5));
                PROP_OK(do_lg[i].alloc_fill(dev, st, uint64_t(in.R) * s.ldc * eb, 0xA5));
                PROP_OK(do_sep[i].alloc_fill(dev, st, uint64_t(in.R) * s.ldc * eb, 0xA5));
                PROP_OK(do_1[i].alloc_fill(dev, st, uint64_t(s.ldc) * eb, 0xA5));

                NcGemvSeg g{};
                g.w        = dw[i].view();
                g.scale    = (s.fmt != 0u) ? dsc[i].view() : BufferView{};
                g.n        = s.n;
                g.ldc      = s.ldc;
                g.fp8      = (s.fmt == 1u);
                g.int4_g32 = (s.fmt == 2u);
                g.out_f32  = s.out_f32;
                g.x        = s.alt_x ? dx_alt[i].view() : BufferView{};
                g.k        = s.alt_x ? s.k : 0u;

                segs_w4[i]      = g;
                segs_w4[i].out  = do_w4[i].view();
                segs_lg[i]      = g;
                segs_lg[i].out  = do_lg[i].view();
                segs_sep[i]     = g;
                segs_sep[i].out = do_sep[i].view();
            }

            nc_set_gemv_w4_override_for_test(1);
            const Status sw4 = launch_nc_gemv(st, dx_main.view(), in.R, in.K, segs_w4.data(), in.nseg);
            nc_set_gemv_w4_override_for_test(0);
            const Status slg = launch_nc_gemv(st, dx_main.view(), in.R, in.K, segs_lg.data(), in.nseg);
            nc_set_gemv_w4_override_for_test(-1);
            PROP_OK(sw4);
            PROP_OK(slg);
            for (uint32_t i = 0; i < in.nseg; ++i) {
                PROP_OK(launch_nc_gemv(st, dx_main.view(), in.R, in.K, &segs_sep[i], 1u));
            }

            // Compare W4 == legacy == separate, and check padding sentinels intact
            std::vector<std::vector<uint8_t>> w4_bytes(in.nseg);
            for (uint32_t i = 0; i < in.nseg; ++i) {
                const SegSpec&       s  = in.segs[i];
                const uint64_t       eb = s.out_f32 ? 4u : 2u;
                const size_t         nb = size_t(uint64_t(in.R) * s.ldc * eb);
                std::vector<uint8_t> lg_b, sep_b;
                PROP_OK(do_w4[i].download(st, &w4_bytes[i], nb));
                PROP_OK(do_lg[i].download(st, &lg_b, nb));
                PROP_OK(do_sep[i].download(st, &sep_b, nb));
                if (w4_bytes[i] != lg_b) {
                    if (why) *why = "seg " + std::to_string(i) + " W4 != legacy";
                    return false;
                }
                if (w4_bytes[i] != sep_b) {
                    if (why) *why = "seg " + std::to_string(i) + " mixed batch != separate launch";
                    return false;
                }
                for (uint32_t t = 0; t < in.R; ++t) {
                    for (uint64_t c = uint64_t(s.n) * eb; c < uint64_t(s.ldc) * eb; ++c) {
                        if (w4_bytes[i][size_t(uint64_t(t) * s.ldc * eb + c)] != 0xA5u) {
                            if (why) *why = "seg " + std::to_string(i) + " clobbered ldc padding";
                            return false;
                        }
                    }
                }
            }

            // Check G0 rows-exact on row 0 and last row (R - 1) vs R = 1 launch
            for (uint32_t t : {0u, in.R - 1u}) {
                std::vector<NcGemvSeg> segs_1(in.nseg);
                for (uint32_t i = 0; i < in.nseg; ++i) {
                    const SegSpec& s = in.segs[i];
                    segs_1[i]        = segs_w4[i];
                    segs_1[i].out    = do_1[i].view();
                    if (s.alt_x) segs_1[i].x = dx_alt[i].view(uint64_t(t) * s.k * 2u, uint64_t(s.k) * 2u);
                }
                PROP_OK(launch_nc_gemv(st, dx_main.view(uint64_t(t) * in.K * 2u, uint64_t(in.K) * 2u), 1u, in.K,
                                       segs_1.data(), in.nseg));
                for (uint32_t i = 0; i < in.nseg; ++i) {
                    const SegSpec&       s  = in.segs[i];
                    const uint64_t       eb = s.out_f32 ? 4u : 2u;
                    std::vector<uint8_t> o1;
                    PROP_OK(do_1[i].download(st, &o1, size_t(uint64_t(s.ldc) * eb)));
                    if (std::memcmp(&w4_bytes[i][size_t(uint64_t(t) * s.ldc * eb)], o1.data(), size_t(s.n * eb)) != 0) {
                        if (why) *why = "seg " + std::to_string(i) + " row " + std::to_string(t) + " G0 mismatch";
                        return false;
                    }
                }
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " K=" + std::to_string(in.K) + " nseg=" + std::to_string(in.nseg);
        });
}

// =====================================================================================================================
// Property 10: 2-bit symmetric quantize invariants (0-bit ref match, NaN/Inf/zero -> 0, exact level thresholds)
// =====================================================================================================================
bool prop_int2_quantize_invariants(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t              rows = 0, K = 64;
        std::vector<uint16_t> w;
        std::vector<uint8_t>  expect_zero;
    };
    return stator::prop::check<In>(
        "int2_quantize_rows_invariants", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kKs = {64u, 128u, 256u, 768u, 1536u, 3072u};
            In in;
            in.rows = 2u + static_cast<uint32_t>(r.below(10u));
            in.K    = r.pick(kKs);
            in.w.resize(size_t(in.rows) * in.K);
            in.expect_zero.assign(in.rows, 0u);
            for (uint32_t row = 0u; row < in.rows; ++row) {
                const uint32_t mode = static_cast<uint32_t>(r.below(6u));
                if (mode == 0u) {
                    for (uint32_t c = 0u; c < in.K; ++c) {
                        in.w[size_t(row) * in.K + c] = r.below(2u) ? uint16_t(0x8000u) : uint16_t(0u);
                    }
                    in.expect_zero[row] = 1u;
                } else {
                    for (uint32_t c = 0u; c < in.K; ++c) {
                        in.w[size_t(row) * in.K + c] = f2bf(unif(r, -3.0f, 3.0f));
                    }
                    if (mode == 1u) {
                        const uint32_t col  = static_cast<uint32_t>(r.below(in.K));
                        const uint32_t kind = static_cast<uint32_t>(r.below(3u));
                        in.w[size_t(row) * in.K + col] =
                            kind == 0u ? uint16_t(0x7FC0u) : (kind == 1u ? uint16_t(0x7F80u) : uint16_t(0xFF80u));
                        in.expect_zero[row] = 1u;
                    }
                }
            }
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            DevBuf dw, dq, ds;
            PROP_OK(dw.upload(dev, st, in.w));
            PROP_OK(dq.alloc_fill(dev, st, uint64_t(in.rows) * (in.K / 4u), 0xFF));
            PROP_OK(ds.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(launch_nc_int2_quantize_rows(st, dw.view(), dq.view(), ds.view(), in.rows, in.K));

            std::vector<uint8_t> gq;
            std::vector<float>   gs;
            PROP_OK(dq.download(st, &gq, size_t(in.rows) * (in.K / 4u)));
            PROP_OK(ds.download(st, &gs, in.rows));

            for (uint32_t row = 0u; row < in.rows; ++row) {
                if (in.expect_zero[row] != 0u) {
                    if (gs[row] != 0.0f) {
                        if (why) *why = "zero/non-finite row had non-zero int2 scale";
                        return false;
                    }
                    for (uint32_t b = 0u; b < in.K / 4u; ++b) {
                        if (gq[size_t(row) * (in.K / 4u) + b] != 0u) {
                            if (why) *why = "zero/non-finite row had non-zero int2 byte";
                            return false;
                        }
                    }
                    continue;
                }
                float amax = 0.0f;
                for (uint32_t c = 0u; c < in.K; ++c) amax = std::fmax(amax, std::fabs(bf2f(in.w[size_t(row) * in.K + c])));
                const float want_sc = (amax > 0.0f) ? (amax / 3.0f) : 0.0f;
                if (f2u(gs[row]) != f2u(want_sc)) {
                    if (why) *why = "int2 scale bit mismatch vs CPU reference";
                    return false;
                }
                if (want_sc == 0.0f) continue;
                for (uint32_t b = 0u; b < in.K / 4u; ++b) {
                    uint8_t want_b = 0u;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const float    v = bf2f(in.w[size_t(row) * in.K + 4u * b + j]) / want_sc;
                        const uint32_t c = (v < -2.0f) ? 0u : ((v < 0.0f) ? 1u : ((v < 2.0f) ? 2u : 3u));
                        want_b |= static_cast<uint8_t>(c << (2u * j));
                    }
                    if (gq[size_t(row) * (in.K / 4u) + b] != want_b) {
                        if (why) *why = "packed q_int2 byte mismatch vs CPU reference";
                        return false;
                    }
                }
            }
            return true;
        },
        [](const In& in) { return "rows=" + std::to_string(in.rows) + " K=" + std::to_string(in.K); });
}

// =====================================================================================================================
// Property 11: 2-bit lm_head screener + exact INT4-g32 rescorer (bounds, exact rescore value, G0 rows=1..4 parity,
//              exact tie-breaking / NaN handling, and >= 99% top-1 recall on random V=4096..16384 matrices)
// =====================================================================================================================
bool prop_lmhead_screen_int4_draft_invariants(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t rows = 1, V = 4096, K = 768, mode = 0;  // 0=random, 1=exact-tie, 2=all-zero, 3=nan-x
        uint64_t data_seed = 0;
    };
    uint64_t total_normal_queries = 0u;
    uint64_t exact_top1_hits      = 0u;
    const bool ok = stator::prop::check<In>(
        "lmhead_screen_int4_draft_invariants", cfg,
        [](Rng& r) {
            static const std::vector<uint32_t> kVsSmall = {1u, 3u, 17u, 257u};
            static const std::vector<uint32_t> kVsLarge = {4096u, 8192u};
            static const std::vector<uint32_t> kKs      = {64u, 256u, 768u, 1536u, 3072u};
            In in;
            in.rows      = static_cast<uint32_t>(r.range(1u, 4u));
            const uint32_t kind = static_cast<uint32_t>(r.below(10u));
            if (kind == 0u) {
                in.mode = 1u;  // crafted exact tie
                in.V    = static_cast<uint32_t>(r.range(16u, 512u));
                in.K    = r.pick(kKs);
            } else if (kind == 1u) {
                in.mode = 2u;  // all-zero weights
                in.V    = r.pick(kVsSmall);
                in.K    = r.pick(kKs);
            } else if (kind == 2u) {
                in.mode = 3u;  // NaN in x
                in.V    = r.pick(kVsSmall);
                in.K    = r.pick(kKs);
            } else {
                in.mode = 0u;  // random matrix (both small edge V and realistic V=4096..8192)
                in.V    = r.chance(1, 4) ? r.pick(kVsSmall) : r.pick(kVsLarge);
                in.K    = (in.V >= 4096u) ? (r.chance(1, 2) ? 768u : 1536u) : r.pick(kKs);
            }
            in.data_seed = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                   dr(in.data_seed);
            std::vector<uint16_t> w(size_t(in.V) * in.K, 0u);
            std::vector<uint16_t> x = rand_bf16(dr, size_t(in.rows) * in.K, -0.4f, 0.4f);
            uint32_t              tie_a = 0u, tie_b = 0u;
            if (in.mode == 0u || in.mode == 3u) {
                w = rand_bf16(dr, size_t(in.V) * in.K, -0.3f, 0.3f);
                if (in.mode == 3u) {
                    for (uint32_t m = 0u; m < in.rows; ++m) x[size_t(m) * in.K + dr.below(in.K)] = 0x7FC0u;
                }
            } else if (in.mode == 1u) {
                w     = rand_bf16(dr, size_t(in.V) * in.K, -0.05f, 0.05f);
                tie_a = static_cast<uint32_t>(dr.below(in.V / 2u));
                tie_b = tie_a + 1u + static_cast<uint32_t>(dr.below(in.V - tie_a - 1u));
                // Force rows tie_a and tie_b to be strongly aligned with x[0] and identical to each other.
                for (uint32_t m = 0u; m < in.rows; ++m) {
                    for (uint32_t c = 0u; c < in.K; ++c) x[size_t(m) * in.K + c] = f2bf(0.5f);
                }
                for (uint32_t c = 0u; c < in.K; ++c) {
                    w[size_t(tie_a) * in.K + c] = f2bf(1.5f);
                    w[size_t(tie_b) * in.K + c] = f2bf(1.5f);
                }
            }
            // mode == 2u leaves w all zeros.

            DevBuf dw, dq2, ds2, dq4, dm4, dx, dws, dlogits, dref_ids, dref_vals, dscr_ids, dscr_vals;
            PROP_OK(dw.upload(dev, st, w));
            PROP_OK(dq2.alloc(dev, uint64_t(in.V) * (in.K / 4u)));
            PROP_OK(ds2.alloc(dev, uint64_t(in.V) * 4u));
            PROP_OK(dq4.alloc(dev, uint64_t(in.V) * (in.K / 2u)));
            PROP_OK(dm4.alloc(dev, uint64_t(in.V) * (in.K / 32u) * 4u));
            PROP_OK(launch_nc_int2_quantize_rows(st, dw.view(), dq2.view(), ds2.view(), in.V, in.K));
            PROP_OK(launch_nc_int4_quantize_g32(st, dw.view(), dq4.view(), dm4.view(), in.V, in.K));
            PROP_OK(dx.upload(dev, st, x));

            const uint64_t ws_bytes = nc_lmhead_screen_workspace_bytes(in.rows, kNcLmHeadScreenMaxCtas);
            PROP_OK(dws.alloc_fill(dev, st, ws_bytes, 0xA5));
            PROP_OK(dlogits.alloc(dev, uint64_t(in.rows) * in.V * 4u));
            PROP_OK(dref_ids.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(dref_vals.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(dscr_ids.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));
            PROP_OK(dscr_vals.alloc_fill(dev, st, uint64_t(in.rows) * 4u, 0xFF));

            NcGemvSeg seg{};
            seg.w        = dq4.view();
            seg.scale    = dm4.view();
            seg.out      = dlogits.view();
            seg.n        = in.V;
            seg.int4_g32 = true;
            seg.out_f32  = true;
            PROP_OK(launch_nc_gemv(st, dx.view(), in.rows, in.K, &seg, 1u));
            PROP_OK(launch_nc_argmax_f32(st, dlogits.view(), in.rows, in.V, in.V, dref_ids.view(), dref_vals.view()));
            PROP_OK(launch_nc_lmhead_screen_int4_draft(st, dx.view(), dq2.view(), ds2.view(), dq4.view(), dm4.view(),
                                                       dws.view(), dscr_ids.view(), dscr_vals.view(), in.rows, in.V,
                                                       in.K));

            std::vector<int32_t> ref_ids, scr_ids;
            std::vector<float>   ref_vals, scr_vals, logits;
            PROP_OK(dref_ids.download(st, &ref_ids, in.rows));
            PROP_OK(dref_vals.download(st, &ref_vals, in.rows));
            PROP_OK(dscr_ids.download(st, &scr_ids, in.rows));
            PROP_OK(dscr_vals.download(st, &scr_vals, in.rows));
            PROP_OK(dlogits.download(st, &logits, size_t(in.rows) * in.V));

            const float ninf = -std::numeric_limits<float>::infinity();
            for (uint32_t m = 0u; m < in.rows; ++m) {
                if (scr_ids[m] < 0 || static_cast<uint32_t>(scr_ids[m]) >= in.V) {
                    if (why) *why = "screener returned out-of-bounds id";
                    return false;
                }
                if (in.mode == 3u) {
                    if (scr_ids[m] != 0 || f2u(scr_vals[m]) != f2u(ninf)) {
                        if (why) *why = "NaN x did not return (0, -inf)";
                        return false;
                    }
                    continue;
                }
                const float exact_logit = logits[size_t(m) * in.V + static_cast<size_t>(scr_ids[m])];
                if (f2u(scr_vals[m]) != f2u(exact_logit)) {
                    if (why) *why = "Pass 2 rescored logit is not 0-bit identical to exact INT4 GEMV";
                    return false;
                }
                if (in.mode == 1u) {
                    if (scr_ids[m] != int32_t(tie_a)) {
                        if (why) *why = "exact tie did not pick lowest winning row id";
                        return false;
                    }
                } else if (in.mode == 2u) {
                    if (scr_ids[m] != 0 || scr_vals[m] != 0.0f) {
                        if (why) *why = "all-zero weights did not return (0, 0.0f)";
                        return false;
                    }
                } else {
                    if (in.V <= 4u) {
                        // When V <= 4, all rows are candidates -> MUST be 100% exact top-1!
                        if (scr_ids[m] != ref_ids[m] || f2u(scr_vals[m]) != f2u(ref_vals[m])) {
                            if (why) *why = "V <= 4 screener missed exact argmax";
                            return false;
                        }
                    } else if (in.V >= 4096u) {
                        ++total_normal_queries;
                        if (scr_ids[m] == ref_ids[m] && f2u(scr_vals[m]) == f2u(ref_vals[m])) ++exact_top1_hits;
                    }
                }
            }

            // G0 rows-exact check: multi-row (rows > 1) row `rows - 1` matches 1-row launch 0-bit identically!
            if (in.rows > 1u) {
                const uint32_t last_m = in.rows - 1u;
                DevBuf         d1_id, d1_val;
                PROP_OK(d1_id.alloc_fill(dev, st, 4u, 0xFF));
                PROP_OK(d1_val.alloc_fill(dev, st, 4u, 0xFF));
                PROP_OK(launch_nc_lmhead_screen_int4_draft(
                    st, dx.view(uint64_t(last_m) * in.K * 2u, uint64_t(in.K) * 2u), dq2.view(), ds2.view(), dq4.view(),
                    dm4.view(), dws.view(), d1_id.view(), d1_val.view(), 1u, in.V, in.K));
                std::vector<int32_t> id1;
                std::vector<float>   val1;
                PROP_OK(d1_id.download(st, &id1, 1u));
                PROP_OK(d1_val.download(st, &val1, 1u));
                if (id1[0] != scr_ids[last_m] || f2u(val1[0]) != f2u(scr_vals[last_m])) {
                    if (why) *why = "screener rows-exact mismatch between rows=1 and rows>1";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "rows=" + std::to_string(in.rows) + " V=" + std::to_string(in.V) + " K=" + std::to_string(in.K) +
                   " mode=" + std::to_string(in.mode);
        });
    if (!ok) return false;
    if (total_normal_queries > 0u) {
        const double recall = double(exact_top1_hits) / double(total_normal_queries);
        std::printf("  [INFO] lmhead_screen_int4_draft aggregate recall: %.2f%% (%llu/%llu)\n", 100.0 * recall,
                    static_cast<unsigned long long>(exact_top1_hits),
                    static_cast<unsigned long long>(total_normal_queries));
        if (recall < 0.99) {
            std::fprintf(stderr, "FAIL: lmhead_screen_int4_draft aggregate recall %.4f < 0.99\n", recall);
            return false;
        }
    }
    return true;
}

// =====================================================================================================================
// Property 11: Exact ReLU^2 Activation-Sparse Stage-2 W2 == Dense Stage-2 (100% 0-bit-diff across T=1..32,
//              0% / ~85% / 100% zero blocks, -0.0f accumulator cancellation, UE8M0 = 0 and UE8M0 = 255 NaN)
// =====================================================================================================================
bool prop_sparse_w2_zero_bit_diff(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t T       = 4u;
        uint32_t E       = 16u;
        uint32_t topk    = 4u;
        uint32_t k_in    = 64u;
        uint32_t n_inter = 128u;
        uint32_t regime  = 0u;  // 0=~85% sparse, 1=100% zero, 2=0% zero, 3=UE8M0=255 NaN + -0.0f cancellation
        uint64_t seed    = 1u;
    };
    Config sub = cfg;
    sub.trials = std::max<uint32_t>(cfg.trials, 48u);
    return stator::prop::check<In>(
        "sparse_w2_zero_bit_diff_simt_and_dedup", sub,
        [](Rng& r) {
            static const std::vector<uint32_t> kKs = {64u, 128u, 256u};
            static const std::vector<uint32_t> kIs = {64u, 128u, 256u};
            static const std::vector<uint32_t> kEs = {4u, 16u, 32u};
            In                                 in;
            in.T       = static_cast<uint32_t>(r.range(1u, 32u));
            in.E       = r.pick(kEs);
            in.topk    = static_cast<uint32_t>(r.range(1u, std::min<uint32_t>(in.E, 8u)));
            in.k_in    = r.pick(kKs);
            in.n_inter = r.pick(kIs);
            in.regime  = static_cast<uint32_t>(r.below(4u));
            in.seed    = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                  dr(in.seed);
            std::vector<uint8_t> w1p, w1s, w2p, w2s;
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.n_inter, in.k_in, &w1p, &w1s);
            rand_mxfp4_raw(dr, uint64_t(in.E) * in.k_in, in.n_inter, &w2p, &w2s);

            std::vector<uint16_t> x(size_t(in.T) * in.k_in);
            for (size_t i = 0; i < x.size(); ++i) x[i] = f2bf(unif(dr, 0.25f, 1.25f)); // strictly positive x

            const uint32_t w1_pcols  = in.k_in / 2u;
            const uint32_t n_iblks   = in.n_inter / 32u;
            const uint32_t w2_scols  = n_iblks;

            if (in.regime == 1u) {
                // Force every W1 nibble negative (0x8..0xF -> <= -0.0f) so 100% of clamped_relu2 outputs are +0.0f.
                for (uint8_t& b : w1p) b = static_cast<uint8_t>(b | 0x88u);
            } else if (in.regime == 2u) {
                // Force positive W1 nibbles (0x1..0x7) so 0% of blocks are zero.
                for (uint8_t& b : w1p) {
                    const uint8_t lo = std::max<uint8_t>(1u, b & 0x7u);
                    const uint8_t hi = std::max<uint8_t>(1u, (b >> 4) & 0x7u);
                    b                = static_cast<uint8_t>(lo | (hi << 4));
                }
            } else {
                // ~85% block sparsity: force ~85% of 32-row W1 blocks negative so whole 32-element inter blocks == 0.
                for (uint32_t e = 0u; e < in.E; ++e) {
                    for (uint32_t blk = 0u; blk < n_iblks; ++blk) {
                        const bool make_zero = (dr.below(100u) < 85u);
                        for (uint32_t r = 0u; r < 32u; ++r) {
                            const size_t row_off = (size_t(e) * in.n_inter + blk * 32u + r) * w1_pcols;
                            for (uint32_t col = 0u; col < w1_pcols; ++col) {
                                if (make_zero) {
                                    w1p[row_off + col] |= 0x88u;
                                }
                            }
                        }
                    }
                }
                if (in.regime == 3u) {
                    // Sprinkle UE8M0 = 0 and UE8M0 = 255 (+inf -> 0 * inf = NaN) into W2 scales, and negative-zero
                    // nibbles (0x88 = {-0.0, -0.0}) to stress IEEE-754 (-0.0f) + (+0.0f) = +0.0f & NaN propagation!
                    for (size_t i = 0; i < w2s.size(); ++i) {
                        if (i % 29u == 0u) w2s[i] = 255u;
                        else if (i % 17u == 0u) w2s[i] = 0u;
                    }
                    for (uint32_t e = 0u; e < in.E; ++e) {
                        for (uint32_t row = 0u; row < in.k_in; ++row) {
                            const size_t p_off = (size_t(e) * in.k_in + row) * (in.n_inter / 2u);
                            const size_t s_off = (size_t(e) * in.k_in + row) * w2_scols;
                            if ((row & 3u) == 0u) {
                                // Active block 0 produces -0.0f (-0.0 * pos = -0.0); skipped block > 0 must turn it +0.0f!
                                for (uint32_t j = 0u; j < 16u; ++j) w2p[p_off + j] = 0x88u;
                                w2s[s_off] = 127u;
                            }
                        }
                    }
                }
            }

            std::vector<int32_t> ids(size_t(in.T) * in.topk);
            std::vector<float>   wts(size_t(in.T) * in.topk);
            for (uint32_t t = 0u; t < in.T; ++t) {
                for (uint32_t k = 0u; k < in.topk; ++k) {
                    ids[size_t(t) * in.topk + k] = static_cast<int32_t>(dr.below(std::min<uint32_t>(in.E, 6u)));
                    wts[size_t(t) * in.topk + k] = unif(dr, 0.1f, 1.5f);
                }
            }

            DevBuf dx, dw1p, dw1s, dw2p, dw2s, dids, dwts, dws, dded, do_dense, do_sparse;
            PROP_OK(dx.upload(dev, st, x));
            PROP_OK(dw1p.upload(dev, st, w1p));
            PROP_OK(dw1s.upload(dev, st, w1s));
            PROP_OK(dw2p.upload(dev, st, w2p));
            PROP_OK(dw2s.upload(dev, st, w2s));
            PROP_OK(dids.upload(dev, st, ids));
            PROP_OK(dwts.upload(dev, st, wts));
            PROP_OK(dws.alloc(dev, nc_mxfp4_moe_workspace_bytes(in.T, in.topk, in.n_inter, in.k_in)));
            const uint64_t obytes = uint64_t(in.T) * in.k_in * 2u;
            PROP_OK(do_dense.alloc_fill(dev, st, obytes, 0xCC));
            PROP_OK(do_sparse.alloc_fill(dev, st, obytes, 0x33));

            PROP_OK(nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                         dids.view(), dwts.view(), dws.view(), do_dense.view(), in.T, in.E, in.topk,
                                         in.k_in, in.n_inter, 16.0f, /*allow_sparse_w2=*/false));
            const int use_4w = static_cast<int>(dr.below(2u));
            nc_set_moe_sparse_w2_override_for_test(1);
            nc_set_moe_sparse_w2_4w_override_for_test(use_4w);
            const Status s_fw = nc_mxfp4_moe_forward(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(), dw2s.view(),
                                                     dids.view(), dwts.view(), dws.view(), do_sparse.view(), in.T, in.E,
                                                     in.topk, in.k_in, in.n_inter, 16.0f, /*allow_sparse_w2=*/true);
            nc_set_moe_sparse_w2_4w_override_for_test(-1);
            nc_set_moe_sparse_w2_override_for_test(-1);
            PROP_OK(s_fw);

            std::vector<uint16_t> h_dense, h_sparse;
            PROP_OK(do_dense.download(st, &h_dense, size_t(in.T) * in.k_in));
            PROP_OK(do_sparse.download(st, &h_sparse, size_t(in.T) * in.k_in));
            if (std::memcmp(h_dense.data(), h_sparse.data(), obytes) != 0) {
                if (why != nullptr) *why = "nc_mxfp4_moe_forward sparse_w2 != dense (bit mismatch)";
                return false;
            }

            if (nc_mxfp4_moe_small_dedup_supported(in.T, in.E, in.topk)) {
                PROP_OK(dded.alloc(dev, nc_mxfp4_moe_small_dedup_scratch_bytes(in.T, in.topk)));
                DevBuf do_dd_dense, do_dd_sparse;
                PROP_OK(do_dd_dense.alloc_fill(dev, st, obytes, 0x55));
                PROP_OK(do_dd_sparse.alloc_fill(dev, st, obytes, 0xAA));
                nc_set_moe_dedup_override_for_test(1);
                const Status sd0 = nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(),
                                                            dw2s.view(), dids.view(), dwts.view(), dws.view(),
                                                            dded.view(), do_dd_dense.view(), in.T, in.E, in.topk,
                                                            in.k_in, in.n_inter, 16.0f, /*allow_sparse_w2=*/false);
                nc_set_moe_sparse_w2_override_for_test(1);
                nc_set_moe_sparse_w2_4w_override_for_test(use_4w);
                const Status sd1 = nc_mxfp4_moe_small_dedup(st, dx.view(), dw1p.view(), dw1s.view(), dw2p.view(),
                                                            dw2s.view(), dids.view(), dwts.view(), dws.view(),
                                                            dded.view(), do_dd_sparse.view(), in.T, in.E, in.topk,
                                                            in.k_in, in.n_inter, 16.0f, /*allow_sparse_w2=*/true);
                nc_set_moe_sparse_w2_4w_override_for_test(-1);
                nc_set_moe_sparse_w2_override_for_test(-1);
                nc_set_moe_dedup_override_for_test(-1);
                PROP_OK(sd0);
                PROP_OK(sd1);
                std::vector<uint16_t> hd0, hd1;
                PROP_OK(do_dd_dense.download(st, &hd0, size_t(in.T) * in.k_in));
                PROP_OK(do_dd_sparse.download(st, &hd1, size_t(in.T) * in.k_in));
                if (std::memcmp(h_dense.data(), hd0.data(), obytes) != 0 ||
                    std::memcmp(h_dense.data(), hd1.data(), obytes) != 0) {
                    if (why != nullptr) *why = "nc_mxfp4_moe_small_dedup sparse_w2 != dense SIMT (bit mismatch)";
                    return false;
                }
            }
            return true;
        },
        [](const In& in) {
            return "T=" + std::to_string(in.T) + " E=" + std::to_string(in.E) + " topk=" + std::to_string(in.topk) +
                   " K=" + std::to_string(in.k_in) + " I=" + std::to_string(in.n_inter) +
                   " reg=" + std::to_string(in.regime);
        });
}

// =====================================================================================================================
// Property 12: CUDA-Graph-Safe Speculative Prefix Early-Rejection `lm_head` == Full R-Row Greedy Verify (0-bit diff)
// =====================================================================================================================
bool prop_early_reject_lmhead_zero_bit_greedy(CudaDevice& dev, CudaStream& st, const Config& cfg) {
    struct In {
        uint32_t R         = 4u;   // 2..4
        uint32_t V         = 256u;
        uint32_t K         = 128u;
        uint32_t fmt       = 2u;   // 0=BF16, 1=FP8, 2=INT4-g32
        uint32_t num_seeds = 32u;
        uint32_t scenario  = 0u;   // 0=random drafts, 1=all accept, 2=reject@m*, 3=exact tie, 4=NaN/OOB
        uint64_t seed      = 1u;
    };
    Config sub = cfg;
    sub.trials = std::max<uint32_t>(cfg.trials, 96u);
    return stator::prop::check<In>(
        "early_reject_lmhead_zero_bit_greedy", sub,
        [](Rng& r) {
            static const std::vector<uint32_t> kKs = {64u, 128u, 512u, 1536u};
            static const std::vector<uint32_t> kVs = {64u, 192u, 1024u};
            static const std::vector<uint32_t> kNs = {0u, 1u, 16u, 64u};
            In                                 in;
            in.R         = static_cast<uint32_t>(r.range(2u, 4u));
            in.V         = r.pick(kVs);
            in.K         = r.pick(kKs);
            in.fmt       = static_cast<uint32_t>(r.below(3u));
            in.num_seeds = r.pick(kNs);
            in.scenario  = static_cast<uint32_t>(r.below(5u));
            in.seed      = r.next_u64();
            return in;
        },
        [&](const In& in, std::string* why) -> bool {
            Rng                   dr(in.seed);
            std::vector<uint16_t> w_bf = rand_bf16(dr, size_t(in.V) * in.K, -0.35f, 0.35f);
            std::vector<uint16_t> x_bf = rand_bf16(dr, size_t(in.R) * in.K, -0.45f, 0.45f);

            uint32_t tie_lo = 0u, tie_hi = 1u;
            if (in.scenario == 3u) {
                tie_lo = static_cast<uint32_t>(1u + dr.below(in.V / 3u));
                tie_hi = tie_lo + 1u + static_cast<uint32_t>(dr.below(in.V - tie_lo - 1u));
                for (uint32_t c = 0u; c < in.K; ++c) {
                    x_bf[c]                        = f2bf(0.5f);
                    w_bf[size_t(tie_lo) * in.K + c] = f2bf(2.0f);
                    w_bf[size_t(tie_hi) * in.K + c] = f2bf(2.0f);
                }
            } else if (in.scenario == 4u && dr.chance(1, 2)) {
                x_bf[dr.below(in.K)] = 0x7FC0u; // NaN in row 0
            }

            DevBuf dw_bf, dw_fp8, dsc_fp8, dw_q4, dm_q4, dx;
            PROP_OK(dw_bf.upload(dev, st, w_bf));
            PROP_OK(dx.upload(dev, st, x_bf));
            if (in.fmt == 1u) {
                PROP_OK(dw_fp8.alloc(dev, uint64_t(in.V) * in.K));
                PROP_OK(dsc_fp8.alloc(dev, uint64_t(in.V) * 4u));
                PROP_OK(launch_nc_fp8_quantize_rows(st, dw_bf.view(), dw_fp8.view(), dsc_fp8.view(), in.V, in.K));
            } else if (in.fmt == 2u) {
                PROP_OK(dw_q4.alloc(dev, uint64_t(in.V) * (in.K / 2u)));
                PROP_OK(dm_q4.alloc(dev, uint64_t(in.V) * (in.K / 32u) * 4u));
                PROP_OK(launch_nc_int4_quantize_g32(st, dw_bf.view(), dw_q4.view(), dm_q4.view(), in.V, in.K));
            }

            // 1. Run full R-row reference GEMV + argmax
            DevBuf dlog_ref, dids_ref, dvals_ref;
            PROP_OK(dlog_ref.alloc_fill(dev, st, uint64_t(in.R) * in.V * 4u, 0xCC));
            PROP_OK(dids_ref.alloc_fill(dev, st, uint64_t(in.R) * 4u, 0xFF));
            PROP_OK(dvals_ref.alloc_fill(dev, st, uint64_t(in.R) * 4u, 0xFF));

            NcGemvSeg seg_ref{};
            seg_ref.n       = in.V;
            seg_ref.ldc     = in.V;
            seg_ref.out_f32 = true;
            seg_ref.out     = dlog_ref.view();
            if (in.fmt == 2u) {
                seg_ref.w        = dw_q4.view();
                seg_ref.scale    = dm_q4.view();
                seg_ref.int4_g32 = true;
            } else if (in.fmt == 1u) {
                seg_ref.w     = dw_fp8.view();
                seg_ref.scale = dsc_fp8.view();
                seg_ref.fp8   = true;
            } else {
                seg_ref.w = dw_bf.view();
            }
            PROP_OK(launch_nc_gemv(st, dx.view(), in.R, in.K, &seg_ref, 1u));
            PROP_OK(launch_nc_argmax_f32(st, dlog_ref.view(), in.R, in.V, in.V, dids_ref.view(), dvals_ref.view()));

            std::vector<int32_t> ref_ids;
            std::vector<float>   ref_vals;
            PROP_OK(dids_ref.download(st, &ref_ids, in.R));
            PROP_OK(dvals_ref.download(st, &ref_vals, in.R));

            // 2. Construct draft_ids[0..R-2] and seed_ids[0..num_seeds-1] according to scenario
            const uint32_t       Kd = in.R - 1u;
            std::vector<int32_t> drafts(Kd);
            std::vector<int32_t> seeds(std::max<uint32_t>(in.num_seeds, 1u), -1);
            for (uint32_t i = 0u; i < in.num_seeds; ++i) {
                seeds[i] = (i % 9u == 0u) ? -1 : static_cast<int32_t>(dr.below(in.V + 4u));
            }
            if (in.scenario == 1u) {
                for (uint32_t m = 0u; m < Kd; ++m) drafts[m] = ref_ids[m];
            } else if (in.scenario == 2u) {
                const uint32_t m_rej = static_cast<uint32_t>(dr.below(Kd));
                for (uint32_t m = 0u; m < m_rej; ++m) drafts[m] = ref_ids[m];
                drafts[m_rej] = static_cast<int32_t>((uint32_t(ref_ids[m_rej]) + 1u) % in.V);
                if (in.num_seeds > 0u) seeds[dr.below(in.num_seeds)] = ref_ids[m_rej];
                for (uint32_t m = m_rej + 1u; m < Kd; ++m) drafts[m] = static_cast<int32_t>(dr.below(in.V));
            } else if (in.scenario == 3u) {
                // Exact tie on row 0: test either tie_hi (must reject when tie_lo is in seeds) or tie_lo (must accept!)
                const bool test_reject = dr.chance(1, 2);
                drafts[0]              = static_cast<int32_t>(test_reject ? tie_hi : tie_lo);
                if (in.num_seeds > 0u) seeds[0] = static_cast<int32_t>(test_reject ? tie_lo : tie_hi);
                for (uint32_t m = 1u; m < Kd; ++m) drafts[m] = ref_ids[m];
            } else if (in.scenario == 4u) {
                drafts[0] = dr.chance(1, 2) ? -5 : static_cast<int32_t>(in.V + 7u);
                for (uint32_t m = 1u; m < Kd; ++m) drafts[m] = static_cast<int32_t>(dr.below(in.V));
            } else {
                for (uint32_t m = 0u; m < Kd; ++m) {
                    drafts[m] = dr.chance(1, 2) ? ref_ids[m] : static_cast<int32_t>(dr.below(in.V));
                }
            }

            DevBuf ddrafts, dseeds, dact, dlog_er, dids_er, dvals_er;
            PROP_OK(ddrafts.upload(dev, st, drafts));
            PROP_OK(dseeds.upload(dev, st, seeds));
            PROP_OK(dact.alloc_fill(dev, st, 16u, 0xFF));
            PROP_OK(dlog_er.alloc_fill(dev, st, uint64_t(in.R) * in.V * 4u, 0x77));
            PROP_OK(dids_er.alloc_fill(dev, st, uint64_t(in.R) * 4u, 0x55));
            PROP_OK(dvals_er.alloc_fill(dev, st, uint64_t(in.R) * 4u, 0x55));

            NcGemvSeg seg_er = seg_ref;
            seg_er.out       = dlog_er.view();
            const BufferView act_v = dact.view(0u, 4u);
            PROP_OK(launch_nc_lmhead_early_reject_seed(st, dx.view(), seg_er, ddrafts.view(),
                                                       in.num_seeds > 0u ? dseeds.view() : BufferView{}, in.num_seeds,
                                                       act_v, in.R, in.K));
            PROP_OK(launch_nc_gemv(st, dx.view(), in.R, in.K, &seg_er, 1u, act_v));
            PROP_OK(launch_nc_argmax_f32(st, dlog_er.view(), in.R, in.V, in.V, dids_er.view(), dvals_er.view(), act_v));

            std::vector<uint32_t> h_act;
            std::vector<int32_t>  er_ids;
            std::vector<float>    er_vals;
            PROP_OK(dact.download(st, &h_act, 1u));
            PROP_OK(dids_er.download(st, &er_ids, in.R));
            PROP_OK(dvals_er.download(st, &er_vals, in.R));

            const uint32_t act = h_act[0];
            if (act < 1u || act > in.R) {
                if (why != nullptr) *why = "invalid active_rows=" + std::to_string(act);
                return false;
            }
            for (uint32_t r = act; r < in.R; ++r) {
                if (er_ids[r] != -1) {
                    if (why != nullptr) *why = "clamped argmax row did not write -1 sentinel";
                    return false;
                }
            }

            uint32_t m_ref = 0u;
            while (m_ref < Kd && ref_ids[m_ref] == drafts[m_ref]) ++m_ref;
            uint32_t m_er = 0u;
            while (m_er < Kd && er_ids[m_er] == drafts[m_er]) ++m_er;

            if (m_ref != m_er || (m_ref + 1u) > act) {
                if (why != nullptr) {
                    *why = "matched mismatch: ref=" + std::to_string(m_ref) + " er=" + std::to_string(m_er) +
                           " act=" + std::to_string(act);
                }
                return false;
            }
            for (uint32_t j = 0u; j <= m_ref; ++j) {
                if (er_ids[j] != ref_ids[j] || f2u(er_vals[j]) != f2u(ref_vals[j])) {
                    if (why != nullptr) *why = "emitted greedy token/logit bit mismatch at row " + std::to_string(j);
                    return false;
                }
            }
            if (in.scenario == 1u && act != in.R) {
                if (why != nullptr) *why = "false early rejection when all drafts were true greedy winners";
                return false;
            }
            return true;
        },
        [](const In& in) {
            return "R=" + std::to_string(in.R) + " V=" + std::to_string(in.V) + " K=" + std::to_string(in.K) +
                   " fmt=" + std::to_string(in.fmt) + " seeds=" + std::to_string(in.num_seeds) +
                   " scen=" + std::to_string(in.scenario);
        });
}

} // namespace

int main(int argc, char** argv) {
    const Config cfg = stator::prop::config_from_args(argc, argv, /*default_trials=*/24u);

    int               dev_count = 0;
    const cudaError_t derr      = cudaGetDeviceCount(&dev_count);
    if (derr != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }

    std::unique_ptr<CudaDevice> dev;
    if (!CudaDevice::create(&dev).ok() || !dev || dev->caps().sm_major == 0) {
        std::printf("SKIP: no CUDA device\n");
        return 77;
    }
    std::unique_ptr<CudaStream> st;
    if (!CudaStream::create(*dev, &st).ok() || !st) {
        std::fprintf(stderr, "FAIL: CudaStream::create failed\n");
        return 1;
    }

    stator::prop::print_banner("prop_nc_kernels", cfg);
    bool ok = true;
    ok      = prop_gemv_rows_exact(*dev, *st, cfg) && ok;
    ok      = prop_wide_rows_exact(*dev, *st, cfg) && ok;
    ok      = prop_moe_rows_exact(*dev, *st, cfg) && ok;
    ok      = prop_mqa_splitk_rows_exact(*dev, *st, cfg) && ok;
    ok      = prop_gdp_hh_rows_exact(*dev, *st, cfg) && ok;
    ok      = prop_wide_fused_eq_unfused(*dev, *st, cfg) && ok;
    ok      = prop_conv1d_parallel_eq_serial(*dev, *st, cfg) && ok;
    ok      = prop_moe_dedup_eq_simt(*dev, *st, cfg) && ok;
    ok      = prop_router_invariants(*dev, *st, cfg) && ok;
    ok      = prop_argmax_invariants(*dev, *st, cfg) && ok;
    ok      = prop_fp8_quantize_nonfinite_and_zero(*dev, *st, cfg) && ok;
    ok      = prop_int4_quantize_dequant_invariants(*dev, *st, cfg) && ok;
    ok      = prop_int4_gemv_rows_exact_and_mixed(*dev, *st, cfg) && ok;
    ok      = prop_int2_quantize_invariants(*dev, *st, cfg) && ok;
    ok      = prop_lmhead_screen_int4_draft_invariants(*dev, *st, cfg) && ok;
    ok      = prop_sparse_w2_zero_bit_diff(*dev, *st, cfg) && ok;
    ok      = prop_early_reject_lmhead_zero_bit_greedy(*dev, *st, cfg) && ok;
    return ok ? 0 : 1;
}
