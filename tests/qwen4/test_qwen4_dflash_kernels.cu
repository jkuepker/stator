// tests/qwen4/test_qwen4_dflash_kernels.cu — Qwen4 DFlash2 drafter kernels (qw4_dflash_exact.cu / qw4_dflash_mma.cu)
// against CPU reference math (magneto core/kernels/dflash_ops.hip semantics).
//
// Pure-CPU section (always runs): header helpers (ring slot, attention window / visibility, split heuristic, E2M1
// nearest-even encoder, candidate order, packed-output layout, rope base position).
// GPU section (every buffer carries 256-byte 0xA5 canaries before / after the payload):
//   * capture_tap column placement (untouched columns preserved)
//   * NVFP4 weight quantiser BITWISE == CPU float replica of the same algorithm, + dequant error bound
//   * BF16 linear vs FP64, R-row == 1-row bitwise; NVFP4 / BF16 MMA linear vs FP64 on the dequantised weights
//     (rows 1, 7, 16, 17, 33; N % 32 != 0; ws == {}); fused gate|up SwiGLU == separate (bitwise) and vs FP64
//   * SwiGLU elementwise, RMSNorm (plain / fused residual, out aliasing x), dynamic conv (side 0 / 1, block_len
//     restart, d_params == nullptr == d_params{block_len = 0} bitwise)
//   * q/k-norm + NeoX RoPE + ring write: ring wraparound pos % 2112, V raw copy, untouched slots preserved, write_q
//     off, k|v-only layout (q_heads = 0 and the size fallback), pos0 == d_params anchor_pos == kv_len_before bitwise
//   * GQA-8 (16 q / 2 kv) block attention: causal / non-causal, anchor near 0 / window / ring wrap, splits 1..16 and
//     the heuristic vs FP64, d_params != nullptr == nullptr bitwise (same splits), partial == {} == 1 split bitwise
//   * lm_head top-16 (BF16 / NVFP4, vocab_offset, exact ties -> smaller id, multi-tile chunks) and merge top-16
//   * candidate selector vs FP64 chain (output_mul, invalid ids, anchor from d_params == host arg bitwise)
//   * CUDA graph capture / replay invariance (rope + attention + selector reading d_params; replays after changing
//     only the d_params contents == eager launches bitwise)
//   * argument guards: rejected calls return non-Ok and write nothing
//   * v25 lm_head: FP8_PerRow (E4M3 + row_scale) and NVFP4_G16 with row_scale / row_scale x s_tensor / s_tensor:
//     (id, value bits) == a host FP32 replica of the lane order + butterfly, fast path == STATOR_NO_V25_DFLASH_FAST_LMHEAD
//     baseline bitwise (incl. V = 80000 re-chunked to 288 chunks, rows 9 = two row tiles), R-row == 1-row launches,
//     exact cross-chunk ties -> lowest id, +-0.0 / NaN -> -inf at V = 16, row_scale guards / unsupported kinds
//   * v25 dyn_conv_rmsnorm_exact == dyn_conv_exact + rmsnorm_exact bitwise (side 0 / 1, residual on / off, d_params
//     nullptr / block_len 0 / 8, out aliasing res_inout, STATOR_NO_V25_DFLASH_FUSE rollback with / without scratch),
//     aliasing guards, CUDA graph replay with d_params block_len changes == eager
//   * v25 coalesced NVFP4 MMA path (rows <= 8): rows 1..8 x K {16, 64, 512, 528, 2048, 2064, 6144, 10240} x N {1, 33,
//     256, 2048, 6144}: exact-representable inputs => coalesced == STATOR_NO_V25_DFLASH_COALESCED_MMA=1 baseline
//     bitwise (linear + SwiGLU); gaussian inputs => linear == host FP32 replica of the lane order bitwise, both paths vs
//     FP64 within the FP32-reorder bound, fused == separate SwiGLU, 4-byte aligned x, R-row == 1-row; live toggle values,
//     rows 9 / 16 and BF16 weights stay on the MMA kernel, misaligned codes fall back, absent s_tensor == 1.0f
//   * kernel resource audit: 27 kernels, max localSizeBytes == 0
//
// Exit code: 0 = pass, 1 = failure, 77 = no CUDA device (the CPU section still runs and can fail with 1).

#include "models/qwen4/kernels/qw4_dflash_kernels.hpp"

#include "stator/cuda_ctx.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace stator;
using namespace stator::qwen4;
using namespace stator::qwen4::dflash;

namespace {

// =================================================================================================================
// Reporting
// =================================================================================================================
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

void print_summary() { std::printf("\n=== test_qwen4_dflash_kernels: %d checks, %d failures ===\n", g_checks, g_failures); }

// =================================================================================================================
// RNG + numerics
// =================================================================================================================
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
Rng g_rng{0x0DF1A5A2026ULL};

uint16_t f2bf(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
float bf2f(uint16_t b) {
    const uint32_t u = uint32_t(b) << 16;
    float          f;
    std::memcpy(&f, &u, 4);
    return f;
}
uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}
float e4m3_f(uint32_t v) {
    const uint32_t s = (v >> 7) & 1u, e = (v >> 3) & 15u, m = v & 7u;
    if (e == 15u && m == 7u) return std::nanf("");
    const float mag = (e == 0u) ? float(m) * 0.001953125f : std::ldexp(float(8u + m), int(e) - 10);
    return s != 0u ? -mag : mag;
}
constexpr float kE2m1Mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
float           e2m1_f(uint32_t c) {
    const float m = kE2m1Mag[c & 7u];
    return ((c & 8u) != 0u && (c & 7u) != 0u) ? -m : m;
}
bool near(double got, double ref, double atol, double rtol) { return std::fabs(got - ref) <= atol + rtol * std::fabs(ref); }

// =================================================================================================================
// GPU harness (managed memory + canaries)
// =================================================================================================================
struct Gpu {
    std::unique_ptr<CudaDevice> dev;
    std::unique_ptr<CudaStream> stream;
};
Gpu* g_gpu = nullptr;

constexpr uint64_t kGuard  = 256;
constexpr uint8_t  kCanary = 0xA5u;

struct Buf {
    CudaBuffer cb;
    uint64_t   bytes = 0;
    uint8_t*   raw() const { return static_cast<uint8_t*>(cb.host_ptr); }
    template <typename T> T* as() const { return reinterpret_cast<T*>(raw() + kGuard); }
    BufferView view() const { return cb.view(kGuard, bytes); }
    BufferView at(uint64_t off, uint64_t len) const { return cb.view(kGuard + off, len); }
};

Buf make_buf(uint64_t bytes) {
    Buf            b;
    const uint64_t payload = std::max<uint64_t>(bytes, 16u);
    const uint64_t total   = ((payload + 255u) / 256u) * 256u + 2u * kGuard;
    const Status   st      = g_gpu->dev->alloc_managed(total, 256, &b.cb);
    if (!st.ok() || b.cb.host_ptr == nullptr) {
        std::printf("alloc_managed(%" PRIu64 ") failed: %s\n", total, st.message.c_str());
        std::exit(1);
    }
    b.bytes = payload;
    std::memset(b.raw(), kCanary, size_t(b.cb.size));
    std::memset(b.raw() + kGuard, 0, size_t(payload));
    return b;
}

bool guards_ok(const Buf& b) {
    const uint8_t* p = b.raw();
    for (uint64_t i = 0; i < kGuard; ++i) {
        if (p[i] != kCanary) return false;
    }
    for (uint64_t i = kGuard + b.bytes; i < b.cb.size; ++i) {
        if (p[i] != kCanary) return false;
    }
    return true;
}

bool sync_ok(const char* what) {
    const Status st = g_gpu->stream->synchronize();
    if (!st.ok()) {
        report(false, "%s: synchronize failed: %s", what, st.message.c_str());
        return false;
    }
    return true;
}

void fill_bf16(const Buf& b, uint64_t n, double scale) {
    uint16_t* p = b.as<uint16_t>();
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(float(g_rng.normal() * scale));
}

std::vector<float> to_f(const Buf& b, uint64_t n) {
    std::vector<float> v(n);
    const uint16_t*    p = b.as<uint16_t>();
    for (uint64_t i = 0; i < n; ++i) v[i] = bf2f(p[i]);
    return v;
}

bool bytes_eq(const Buf& a, const Buf& b, uint64_t n) { return std::memcmp(a.as<uint8_t>(), b.as<uint8_t>(), size_t(n)) == 0; }

// Device address of a managed DFlashStepParamsDev buffer (host writes it between launches after a synchronize).
const DFlashStepParamsDev* dev_params(const Buf& b) { return b.view().dev_ptr<const DFlashStepParamsDev>(); }

DenseWeight bf16_weight(const Buf& w, uint32_t n, uint32_t k) {
    DenseWeight d{};
    d.w      = w.at(0, uint64_t(n) * k * 2u);
    d.n_rows = n;
    d.k_cols = k;
    d.quant  = QuantKind::None;
    return d;
}

struct Fp4 {
    Buf      q, sb, st;
    uint32_t n = 0, k = 0;
    DenseWeight dw(uint32_t row0, uint32_t rows) const {
        DenseWeight d{};
        d.w        = q.at(uint64_t(row0) * k / 2u, uint64_t(rows) * k / 2u);
        d.s_block  = sb.at(uint64_t(row0) * k / 16u, uint64_t(rows) * k / 16u);
        d.s_tensor = st.at(0, 4);
        d.n_rows   = rows;
        d.k_cols   = k;
        d.quant    = QuantKind::NVFP4_G16;
        return d;
    }
    double deq(uint32_t row, uint32_t col) const {
        const uint8_t  byte = q.as<uint8_t>()[(uint64_t(row) * k + col) / 2u];
        const uint32_t nib  = (col & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 0xFu);
        return double(st.as<float>()[0]) * double(e4m3_f(sb.as<uint8_t>()[(uint64_t(row) * k + col) / 16u])) *
               double(e2m1_f(nib));
    }
};

Fp4 quantize_gpu(const Buf& w, uint32_t n, uint32_t k) {
    Fp4 f;
    f.n  = n;
    f.k  = k;
    f.q  = make_buf(uint64_t(n) * k / 2u);
    f.sb = make_buf(uint64_t(n) * k / 16u);
    f.st = make_buf(4);
    const Status st = qw4_df_quantize_nvfp4_weight_exact(*g_gpu->stream, w.at(0, uint64_t(n) * k * 2u),
                                                         f.q.at(0, uint64_t(n) * k / 2u), f.sb.at(0, uint64_t(n) * k / 16u),
                                                         f.st.at(0, 4), n, k);
    if (!st.ok()) report(false, "quantize_nvfp4(%u, %u): %s", n, k, st.message.c_str());
    sync_ok("quantize_nvfp4");
    return f;
}

DFlashStepParamsDev make_params(int32_t anchor_pos, int32_t kv_len_before, int32_t anchor_tok, uint32_t split_kv,
                                int32_t block_len) {
    DFlashStepParamsDev p{};
    p.anchor_pos    = anchor_pos;
    p.causal_start  = anchor_pos;
    p.block_len     = block_len;
    p.anchor_tok    = anchor_tok;
    p.kv_len_before = kv_len_before;
    p.split_kv      = split_kv;
    return p;
}

// =================================================================================================================
// CPU section
// =================================================================================================================
void test_helpers_cpu() {
    section("CPU: header helpers");
    report(qw4_df_ring_slot(2111u, kDfRingCap) == 2111u && qw4_df_ring_slot(2112u, kDfRingCap) == 0u &&
               qw4_df_ring_slot(2112u * 3u + 7u, kDfRingCap) == 7u,
           "ring slot = pos %% 2112");
    report(qw4_df_attn_ctx_lo(0u, 2048u) == 0u && qw4_df_attn_ctx_lo(2047u, 2048u) == 0u &&
               qw4_df_attn_ctx_lo(2048u, 2048u) == 1u && qw4_df_attn_ctx_lo(5000u, 2048u) == 2953u,
           "ctx_lo = max(0, pos0 - (window - 1))");
    report(qw4_df_attn_tot_keys(5000u, 8u, 2048u) == 2055u && qw4_df_attn_tot_keys(3u, 8u, 2048u) == 11u,
           "tot_keys = pos0 + T - ctx_lo (<= window - 1 + T <= ring_cap)");
    // Causal: a block row sees itself and earlier rows, never later rows; non-causal: every block row.
    bool vis_ok = true;
    for (uint32_t r = 0; r < 8u; ++r) {
        for (uint32_t j = 0; j < 8u; ++j) {
            vis_ok = vis_ok && qw4_df_attn_visible(100u + j, 100u, r, 2048u, true) == (j <= r);
            vis_ok = vis_ok && qw4_df_attn_visible(100u + j, 100u, r, 2048u, false);
        }
    }
    vis_ok = vis_ok && qw4_df_attn_visible(2953u, 5000u, 0u, 2048u, true) && !qw4_df_attn_visible(2952u, 5000u, 0u, 2048u, true);
    vis_ok = vis_ok && !qw4_df_attn_visible(2953u, 5000u, 1u, 2048u, true) && qw4_df_attn_visible(2953u, 5000u, 1u, 2048u, false) == false;
    report(vis_ok, "visibility: causal j <= r, non-causal whole block, sliding window per query row");
    report(qw4_df_choose_attn_splits(100u, 8u, 2u) == 8u && qw4_df_choose_attn_splits(1000u, 8u, 2u) == 12u &&
               qw4_df_choose_attn_splits(2055u, 8u, 2u) == 16u && qw4_df_choose_attn_splits(10u, 0u, 2u) == 1u,
           "split heuristic buckets 8 / 12 / 16 (magneto dflash_choose_attn_splits)");
    report(qw4_df_effective_splits(0u, 3u, 1u, 2u, 16u) == 3u && qw4_df_effective_splits(20u, 100u, 1u, 2u, 16u) == 16u &&
               qw4_df_effective_splits(5u, 100u, 1u, 2u, 1u) == 1u,
           "effective splits clamp to [1, max] and <= keys");
    // E2M1 encoder: nearest magnitude, ties -> even index, sign, saturation.
    bool enc_ok = true;
    for (int i = -8000; i <= 8000; ++i) {
        const float    x    = float(i) * 0.001f;
        const uint32_t c    = qw4_df_e2m1_code(x);
        const double   a    = std::min(std::fabs(double(x)), 6.0);
        double         best = 1e30;
        for (uint32_t j = 0; j < 8u; ++j) best = std::min(best, std::fabs(a - double(kE2m1Mag[j])));
        enc_ok = enc_ok && std::fabs(std::fabs(double(e2m1_f(c))) - a) == best;
        enc_ok = enc_ok && (x >= 0.0f || (c & 7u) == 0u || (c & 8u) != 0u);
    }
    enc_ok = enc_ok && qw4_df_e2m1_code(0.25f) == 0u && qw4_df_e2m1_code(0.75f) == 2u && qw4_df_e2m1_code(1.25f) == 2u &&
             qw4_df_e2m1_code(1.75f) == 4u && qw4_df_e2m1_code(2.5f) == 4u && qw4_df_e2m1_code(3.5f) == 6u &&
             qw4_df_e2m1_code(5.0f) == 6u && qw4_df_e2m1_code(-100.0f) == 15u && qw4_df_e2m1_code(std::nanf("")) == 0u;
    report(enc_ok, "E2M1 encoder: nearest, ties to even magnitude index, saturating, NaN -> 0");
    report(qw4_df_better(2.0f, 9, 1.0f, 1) && qw4_df_better(1.0f, 3, 1.0f, 4) && !qw4_df_better(1.0f, 4, 1.0f, 3) &&
               !qw4_df_better(1.0f, 4, 1.0f, 4),
           "candidate order: logit desc, exact tie -> smaller id, irreflexive");
    report(kDfPackInts == 33u && kDfPackIdsOff == 1u && kDfPackProbsOff == 17u, "packed selector layout [nk | ids[16] | probs[16]]");
    const DFlashStepParamsDev p = make_params(77, 55, 1, 0u, 0);
    report(qw4_df_rope_base_pos(9, nullptr, true) == 9 && qw4_df_rope_base_pos(9, &p, true) == 77 &&
               qw4_df_rope_base_pos(9, &p, false) == 55,
           "rope base: pos0 (no params) / anchor_pos (use_anchor_offset) / kv_len_before");
    report(qw4_df_attn_partial_bytes(16u, 128u, 8u, 16u) == 16ull * 16u * 8u * 130u * 4u, "partial_f32 bytes");
    // Register-only IEEE sincos (Cody-Waite + 192-bit Payne-Hanek): <= 1 ULP across small, medium, and huge angles.
    auto ord_key = [](uint32_t u) -> uint32_t { return (u & 0x80000000u) != 0u ? ~u : (u | 0x80000000u); };
    auto ulp_d   = [&](float a, float b) -> uint32_t {
        if (a == 0.0f && b == 0.0f) return 0u;
        const uint32_t ka = ord_key(fbits(a)), kb = ord_key(fbits(b));
        return ka >= kb ? (ka - kb) : (kb - ka);
    };
    bool     sc_ok  = true;
    uint32_t max_us = 0u, max_uc = 0u;
    const float probes[] = {0.0f, -0.0f, 1e-42f, -1e-7f, 0.5f, 1.57079637f, 32767.998f, 32768.0f, 52516.4336f,
                            65535.996f, 65536.0f, 105616.0f, 1.0e7f, -1.0e7f, 1.0e20f, -1.0e30f, 3.4e38f};
    auto check_ang = [&](float ang) {
        float sn = 0.0f, cs = 0.0f;
        qw4_df_sincosf_bits_exact(ang, fbits(ang), &sn, &cs);
        if (ang == 0.0f) sc_ok = sc_ok && fbits(sn) == fbits(ang) && cs == 1.0f;
        max_us = std::max(max_us, ulp_d(sn, float(std::sin(double(ang)))));
        max_uc = std::max(max_uc, ulp_d(cs, float(std::cos(double(ang)))));
    };
    for (float ang : probes) check_ang(ang);
    // Exhaustive near-multiple scan over q * (pi / 2) across the Cody-Waite domain (q = 1..41722, +/-1 ULP neighbors)
    // plus Payne-Hanek near-multiples (catches catastrophic cancellation near zeros of sin/cos, e.g. 0x474d246f).
    constexpr double kPiHalf = 1.570796326794896619231321691639751442;
    for (uint32_t q = 1u; q <= 41722u; ++q) {
        const uint32_t ub = fbits(static_cast<float>(double(q) * kPiHalf));
        for (int d = -1; d <= 1; ++d) {
            const uint32_t u = uint32_t(int32_t(ub) + d);
            float          a = 0.0f;
            std::memcpy(&a, &u, 4);
            check_ang(a);
            check_ang(-a);
        }
    }
    for (uint32_t e = 16u; e <= 60u; ++e) {
        const uint64_t q = uint64_t((1ULL << e) / kPiHalf) | 1ULL;
        const float    a = static_cast<float>(double(q) * kPiHalf);
        check_ang(a);
        check_ang(-a);
    }
    float nan_s = 0.0f, nan_c = 0.0f;
    const float inf_f = std::numeric_limits<float>::infinity();
    qw4_df_sincosf_bits_exact(inf_f, fbits(inf_f), &nan_s, &nan_c);
    sc_ok = sc_ok && std::isnan(nan_s) && std::isnan(nan_c) && max_us <= 1u && max_uc <= 1u;
    report(sc_ok, "qw4_df_sincosf_bits_exact: +-0, subnormals, Cody-Waite & Payne-Hanek up to 3.4e38 <= 1 ULP (max %u / %u)",
           max_us, max_uc);
}

// =================================================================================================================
// GPU tests
// =================================================================================================================
void test_capture_tap() {
    section("capture_tap");
    const uint32_t rows = 3, H = 2048, taps = 5, tap = 2;
    Buf            x = make_buf(uint64_t(rows) * H * 2u), t = make_buf(uint64_t(rows) * taps * H * 2u);
    fill_bf16(x, uint64_t(rows) * H, 1.0);
    std::memset(t.as<uint8_t>(), 0x3C, size_t(t.bytes));
    const Status st = qw4_df_capture_tap_exact(*g_gpu->stream, x.view(), t.view(), rows, H, tap, taps);
    report(st.ok() && sync_ok("capture_tap"), "launch: %s", st.message.c_str());
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < taps * H; ++c) {
            const uint16_t got = t.as<uint16_t>()[uint64_t(r) * taps * H + c];
            const uint16_t exp = (c / H == tap) ? x.as<uint16_t>()[uint64_t(r) * H + c % H] : uint16_t(0x3C3C);
            ok                 = ok && got == exp;
        }
    }
    report(ok && guards_ok(t), "taps[r, tap * H + c] = x[r, c]; other taps untouched; canaries intact");
}

void test_quantize() {
    section("NVFP4 weight quantiser");
    const uint32_t n = 48, k = 256;
    Buf            w = make_buf(uint64_t(n) * k * 2u);
    fill_bf16(w, uint64_t(n) * k, 0.05);
    for (uint32_t c = 0; c < k; ++c) w.as<uint16_t>()[3u * k + c] = 0u;          // all-zero row
    for (uint32_t c = 0; c < 16u; ++c) w.as<uint16_t>()[5u * k + c] = f2bf(1e-6f);  // tiny block
    const Fp4 f = quantize_gpu(w, n, k);
    // CPU float replica of the exact device algorithm.
    const std::vector<float> wf = to_f(w, uint64_t(n) * k);
    float                    amax = 0.0f;
    for (float v : wf) amax = std::max(amax, std::fabs(v));
    float st = amax > 0.0f ? amax / 2688.0f : 1.0f;
    if (!(st > 0.0f)) st = 1.0f;
    const float denom = st * 6.0f;
    bool        bit_ok = fbits(f.st.as<float>()[0]) == fbits(st);
    double      max_excess = 0.0;
    for (uint64_t b = 0; b < uint64_t(n) * k / 16u; ++b) {
        float bmax = 0.0f;
        for (uint32_t j = 0; j < 16u; ++j) bmax = std::max(bmax, std::fabs(wf[b * 16u + j]));
        const float v    = bmax / denom;
        uint32_t    code = 0u;
        if (v > 0.0f) {
            code = 126u;
            if (v < 448.0f) {
                for (uint32_t c = 1u; c <= 126u; ++c) {
                    if (e4m3_f(c) >= v) {
                        code = c;
                        break;
                    }
                }
            }
        }
        bit_ok          = bit_ok && f.sb.as<uint8_t>()[b] == code;
        const float sbv = e4m3_f(code), scale = st * sbv;
        for (uint32_t j = 0; j < 16u; j += 2u) {
            const uint32_t lo = sbv > 0.0f ? qw4_df_e2m1_code(wf[b * 16u + j] / scale) : 0u;
            const uint32_t hi = sbv > 0.0f ? qw4_df_e2m1_code(wf[b * 16u + j + 1u] / scale) : 0u;
            bit_ok            = bit_ok && f.q.as<uint8_t>()[b * 8u + j / 2u] == uint8_t(lo | (hi << 4));
        }
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint64_t e   = b * 16u + j;
            const double   err = std::fabs(double(wf[e]) - f.deq(uint32_t(e / k), uint32_t(e % k)));
            const double   lim = 1.125 * double(bmax) / 6.0 + double(st) / 512.0;
            max_excess         = std::max(max_excess, err - lim);
        }
    }
    report(bit_ok, "codes / block scales / tensor scale BITWISE == CPU float replica (st = amax / 2688)");
    report(max_excess <= 1e-9, "dequant error <= 1.125 * bmax / 6 + st / 512 (excess %.3g)", max_excess);
    report(guards_ok(f.q) && guards_ok(f.sb) && guards_ok(f.st), "canaries intact");
}

void test_linear_bf16() {
    section("linear_bf16_exact");
    const uint32_t N = 72, K = 196, R = 13;  // K % 8 != 0 -> scalar path
    Buf            x = make_buf(uint64_t(R) * K * 2u), w = make_buf(uint64_t(N) * K * 2u);
    Buf            y = make_buf(uint64_t(R) * N * 2u), y1 = make_buf(uint64_t(N) * 2u);
    fill_bf16(x, uint64_t(R) * K, 1.0);
    fill_bf16(w, uint64_t(N) * K, 0.1);
    Status st = qw4_df_linear_bf16_exact(*g_gpu->stream, x.view(), w.view(), y.view(), R, N, K);
    report(st.ok() && sync_ok("linear_bf16"), "launch R = %u, K = %u (scalar path): %s", R, K, st.message.c_str());
    const std::vector<float> xf = to_f(x, uint64_t(R) * K), wf = to_f(w, uint64_t(N) * K);
    double                   worst = 0.0;
    bool                     ok    = true;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (uint32_t c = 0; c < K; ++c) ref += double(xf[r * K + c]) * double(wf[n * K + c]);
            const double got = bf2f(y.as<uint16_t>()[r * N + n]);
            ok               = ok && near(got, ref, 2e-3, 8e-3);
            worst            = std::max(worst, std::fabs(got - ref));
        }
    }
    report(ok, "vs FP64 (max |err| %.3g)", worst);
    bool rows_exact = true;
    for (uint32_t r = 0; r < R; ++r) {
        st = qw4_df_linear_bf16_exact(*g_gpu->stream, x.at(uint64_t(r) * K * 2u, uint64_t(K) * 2u), w.view(), y1.view(),
                                      1u, N, K);
        rows_exact = rows_exact && st.ok() && sync_ok("linear_bf16 1-row") &&
                     std::memcmp(y1.as<uint16_t>(), y.as<uint16_t>() + uint64_t(r) * N, N * 2u) == 0;
    }
    report(rows_exact, "R-row == 1-row bitwise");
    // Vector path (K % 8 == 0, 16-byte aligned).
    const uint32_t K2 = 256;
    Buf            x2 = make_buf(uint64_t(R) * K2 * 2u), w2 = make_buf(uint64_t(N) * K2 * 2u), y2 = make_buf(uint64_t(R) * N * 2u);
    fill_bf16(x2, uint64_t(R) * K2, 1.0);
    fill_bf16(w2, uint64_t(N) * K2, 0.1);
    st = qw4_df_linear_bf16_exact(*g_gpu->stream, x2.view(), w2.view(), y2.view(), R, N, K2);
    ok = st.ok() && sync_ok("linear_bf16 vec");
    const std::vector<float> x2f = to_f(x2, uint64_t(R) * K2), w2f = to_f(w2, uint64_t(N) * K2);
    for (uint32_t r = 0; r < R && ok; ++r) {
        for (uint32_t n = 0; n < N; ++n) {
            double ref = 0.0;
            for (uint32_t c = 0; c < K2; ++c) ref += double(x2f[r * K2 + c]) * double(w2f[n * K2 + c]);
            ok = ok && near(bf2f(y2.as<uint16_t>()[r * N + n]), ref, 2e-3, 8e-3);
        }
    }
    report(ok && guards_ok(y) && guards_ok(y2), "vector path vs FP64; canaries intact");
}

void test_linear_mma() {
    section("linear_nvfp4_mma (NVFP4 + BF16 weights)");
    const uint32_t N = 72, K = 256;
    Buf            w = make_buf(uint64_t(N) * K * 2u);
    fill_bf16(w, uint64_t(N) * K, 0.08);
    const Fp4                f  = quantize_gpu(w, N, K);
    const std::vector<float> wf = to_f(w, uint64_t(N) * K);
    for (uint32_t R : {1u, 7u, 16u, 17u, 33u}) {
        Buf x = make_buf(uint64_t(R) * K * 2u), y = make_buf(uint64_t(R) * N * 2u), yb = make_buf(uint64_t(R) * N * 2u);
        fill_bf16(x, uint64_t(R) * K, 1.0);
        Status st = qw4_df_linear_nvfp4_mma(*g_gpu->stream, x.view(), f.dw(0, N), y.view(), BufferView{}, R);
        Status sb = qw4_df_linear_nvfp4_mma(*g_gpu->stream, x.view(), bf16_weight(w, N, K), yb.view(), BufferView{}, R);
        const bool launched = st.ok() && sb.ok() && sync_ok("linear_mma");
        const std::vector<float> xf = to_f(x, uint64_t(R) * K);
        bool                     ok4 = launched, okb = launched;
        double                   w4 = 0.0, wb = 0.0;
        for (uint32_t r = 0; r < R; ++r) {
            for (uint32_t n = 0; n < N; ++n) {
                double ref4 = 0.0, refb = 0.0;
                for (uint32_t c = 0; c < K; ++c) {
                    ref4 += double(xf[r * K + c]) * f.deq(n, c);
                    refb += double(xf[r * K + c]) * double(wf[n * K + c]);
                }
                const double g4 = bf2f(y.as<uint16_t>()[r * N + n]), gb = bf2f(yb.as<uint16_t>()[r * N + n]);
                ok4 = ok4 && near(g4, ref4, 2e-3, 8e-3);
                okb = okb && near(gb, refb, 2e-3, 8e-3);
                w4  = std::max(w4, std::fabs(g4 - ref4));
                wb  = std::max(wb, std::fabs(gb - refb));
            }
        }
        report(ok4 && guards_ok(y), "NVFP4 R = %u vs FP64 on dequantised W, ws == {} (max |err| %.3g)", R, w4);
        report(okb && guards_ok(yb), "BF16 DenseWeight R = %u vs FP64 (max |err| %.3g)", R, wb);
    }
}

void test_swiglu() {
    section("swiglu_nvfp4_mma (separate / fused gate|up) + swiglu_bf16_exact");
    const uint32_t I = 40, K = 128, R = 9;
    Buf            wgu = make_buf(uint64_t(2u * I) * K * 2u);
    fill_bf16(wgu, uint64_t(2u * I) * K, 0.1);
    const Fp4 f = quantize_gpu(wgu, 2u * I, K);
    Buf       x = make_buf(uint64_t(R) * K * 2u), hs = make_buf(uint64_t(R) * I * 2u), hf = make_buf(uint64_t(R) * I * 2u);
    fill_bf16(x, uint64_t(R) * K, 1.0);
    Status s1 = qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, x.view(), f.dw(0, I), f.dw(I, I), hs.view(), R);
    Status s2 = qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, x.view(), f.dw(0, 2u * I), DenseWeight{}, hf.view(), R);
    report(s1.ok() && s2.ok() && sync_ok("swiglu mma"), "launch separate / fused: %s %s", s1.message.c_str(), s2.message.c_str());
    report(bytes_eq(hs, hf, uint64_t(R) * I * 2u), "fused [2I, H] gate|up == separate (gate, up) bitwise");
    const std::vector<float> xf = to_f(x, uint64_t(R) * K);
    bool                     ok = true;
    for (uint32_t r = 0; r < R; ++r) {
        for (uint32_t i = 0; i < I; ++i) {
            double g = 0.0, u = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                g += double(xf[r * K + c]) * f.deq(i, c);
                u += double(xf[r * K + c]) * f.deq(I + i, c);
            }
            const double ref = g / (1.0 + std::exp(-g)) * u;
            ok               = ok && near(bf2f(hs.as<uint16_t>()[r * I + i]), ref, 3e-3, 1.5e-2);
        }
    }
    report(ok && guards_ok(hs) && guards_ok(hf), "silu(x Wg) * (x Wu) vs FP64 (FP32 g / u, never rounded)");
    // Elementwise SwiGLU on BF16 gate / up.
    Buf g = make_buf(uint64_t(R) * I * 2u), u = make_buf(uint64_t(R) * I * 2u), h = make_buf(uint64_t(R) * I * 2u);
    fill_bf16(g, uint64_t(R) * I, 3.0);
    fill_bf16(u, uint64_t(R) * I, 1.0);
    const Status se = qw4_df_swiglu_bf16_exact(*g_gpu->stream, g.view(), u.view(), h.view(), R, I);
    ok              = se.ok() && sync_ok("swiglu_bf16");
    for (uint64_t i = 0; i < uint64_t(R) * I && ok; ++i) {
        const double gv = bf2f(g.as<uint16_t>()[i]), uv = bf2f(u.as<uint16_t>()[i]);
        ok              = near(bf2f(h.as<uint16_t>()[i]), gv / (1.0 + std::exp(-gv)) * uv, 1e-6, 8e-3);
    }
    report(ok && guards_ok(h), "swiglu_bf16_exact vs FP64 (<= 1 BF16 ulp)");
}

void rms_ref(const std::vector<float>& x, const std::vector<float>* res, const std::vector<float>& w, uint32_t rows,
             uint32_t dim, float eps, std::vector<double>* out, std::vector<uint16_t>* res_out) {
    out->assign(size_t(rows) * dim, 0.0);
    if (res_out != nullptr) res_out->assign(size_t(rows) * dim, 0u);
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<double> h(dim);
        double              ss = 0.0;
        for (uint32_t c = 0; c < dim; ++c) {
            const float hf = res != nullptr ? x[r * dim + c] + (*res)[r * dim + c] : x[r * dim + c];
            if (res_out != nullptr) (*res_out)[r * dim + c] = f2bf(hf);
            h[c] = hf;
            ss += h[c] * h[c];
        }
        const double inv = 1.0 / std::sqrt(ss / dim + double(eps));
        for (uint32_t c = 0; c < dim; ++c) (*out)[r * dim + c] = h[c] * inv * double(w[c]);
    }
}

void test_rmsnorm() {
    section("rmsnorm_exact (plain / fused residual / in place)");
    const uint32_t R = 5, D = 2048;
    const float    eps = 1e-6f;
    Buf x = make_buf(uint64_t(R) * D * 2u), w = make_buf(uint64_t(D) * 2u), y = make_buf(uint64_t(R) * D * 2u);
    Buf res = make_buf(uint64_t(R) * D * 2u), y2 = make_buf(uint64_t(R) * D * 2u);
    fill_bf16(x, uint64_t(R) * D, 2.0);
    fill_bf16(w, D, 1.0);
    fill_bf16(res, uint64_t(R) * D, 2.0);
    const std::vector<float> xf = to_f(x, uint64_t(R) * D), wf = to_f(w, D), rf = to_f(res, uint64_t(R) * D);
    Status st = qw4_df_rmsnorm_exact(*g_gpu->stream, x.view(), w.view(), y.view(), R, D, eps);
    bool   ok = st.ok() && sync_ok("rmsnorm");
    std::vector<double>   ref;
    std::vector<uint16_t> rres;
    rms_ref(xf, nullptr, wf, R, D, eps, &ref, nullptr);
    for (uint64_t i = 0; i < uint64_t(R) * D && ok; ++i) ok = near(bf2f(y.as<uint16_t>()[i]), ref[i], 1e-5, 8e-3);
    report(ok, "plain-weight RMSNorm vs FP64 (<= 1 BF16 ulp)");
    st = qw4_df_rmsnorm_exact(*g_gpu->stream, x.view(), w.view(), y2.view(), R, D, eps, true, res.view());
    ok = st.ok() && sync_ok("rmsnorm res");
    rms_ref(xf, &rf, wf, R, D, eps, &ref, &rres);
    ok = ok && std::memcmp(res.as<uint16_t>(), rres.data(), size_t(R) * D * 2u) == 0;
    report(ok, "fused residual: res_inout == bf16(x + res) bitwise");
    ok = true;
    for (uint64_t i = 0; i < uint64_t(R) * D && ok; ++i) ok = near(bf2f(y2.as<uint16_t>()[i]), ref[i], 1e-5, 8e-3);
    report(ok, "fused residual: norm of the FP32 sum vs FP64");
    // In place: out aliases x.
    Buf xi = make_buf(uint64_t(R) * D * 2u);
    std::memcpy(xi.as<uint8_t>(), x.as<uint8_t>(), size_t(R) * D * 2u);
    st = qw4_df_rmsnorm_exact(*g_gpu->stream, xi.view(), w.view(), xi.view(), R, D, eps);
    report(st.ok() && sync_ok("rmsnorm in place") && bytes_eq(xi, y, uint64_t(R) * D * 2u) && guards_ok(xi) && guards_ok(y2),
           "out aliasing x == separate output bitwise");
}

void test_dyn_conv() {
    section("dyn_conv_exact (grouped dynamic causal conv, kernel 2, group 16)");
    const uint32_t R = 16, H = 2048, Kc = 2, Cg = 16, G = H / Cg;
    Buf x = make_buf(uint64_t(R) * H * 2u), kp = make_buf(uint64_t(R) * 2u * Kc * G * 2u), base = make_buf(2u * Kc * H * 2u);
    Buf y = make_buf(uint64_t(R) * H * 2u), y2 = make_buf(uint64_t(R) * H * 2u), dp = make_buf(sizeof(DFlashStepParamsDev));
    fill_bf16(x, uint64_t(R) * H, 1.0);
    fill_bf16(kp, uint64_t(R) * 2u * Kc * G, 0.5);
    fill_bf16(base, 2u * Kc * H, 0.5);
    const std::vector<float> xf = to_f(x, uint64_t(R) * H), kf = to_f(kp, uint64_t(R) * 2u * Kc * G), bf = to_f(base, 2u * Kc * H);
    for (uint32_t side = 0; side < 2u; ++side) {
        for (uint32_t seq : {0u, 8u}) {
            const DFlashStepParamsDev p = make_params(0, 0, 0, 0u, int32_t(seq));
            std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
            const DFlashStepParamsDev* d = seq == 0u ? nullptr : dev_params(dp);
            const Status st = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), y.view(), R, H, Kc, Cg, side, d);
            bool ok = st.ok() && sync_ok("dyn_conv");
            for (uint32_t t = 0; t < R && ok; ++t) {
                const uint32_t tl = seq > 0u ? t % seq : t;
                for (uint32_t c = 0; c < H; ++c) {
                    const uint32_t g   = c / Cg;
                    const uint64_t dyn = uint64_t(t) * 2u * Kc * G + uint64_t(side) * Kc * G;
                    double acc = double(bf[side * Kc * H + c]) * xf[t * H + c] + double(kf[dyn + g]) * xf[t * H + c];
                    if (tl > 0u) {
                        acc += double(bf[side * Kc * H + H + c]) * xf[(t - 1u) * H + c] +
                               double(kf[dyn + G + g]) * xf[(t - 1u) * H + c];
                    }
                    ok = ok && near(bf2f(y.as<uint16_t>()[t * H + c]), acc, 1e-6, 8e-3);
                }
            }
            report(ok && guards_ok(y), "side %u, block_len %u: vs FP64 (row 0 of each block has no previous tap)", side, seq);
        }
    }
    // d_params{block_len = 0} == nullptr bitwise.
    const DFlashStepParamsDev p0 = make_params(123, 4, 5, 3u, 0);
    std::memcpy(dp.as<uint8_t>(), &p0, sizeof(p0));
    Status a = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), y.view(), R, H, Kc, Cg, 1u, nullptr);
    Status b = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), y2.view(), R, H, Kc, Cg, 1u,
                                     dev_params(dp));
    report(a.ok() && b.ok() && sync_ok("dyn_conv params") && bytes_eq(y, y2, uint64_t(R) * H * 2u),
           "d_params{block_len = 0} == d_params == nullptr bitwise");
    const Status bad = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), x.view(), R, H, Kc, Cg, 0u, nullptr);
    report(!bad.ok(), "out aliasing x is rejected");
}

// ---- q/k norm + RoPE + ring ------------------------------------------------------------------------------------------
struct RopeRef {
    std::vector<double> q;  // [rows, q_heads, hd]
    std::vector<double> k;  // [rows, kv_heads, hd]
};

void rope_head_ref(const float* x, const float* w, uint32_t hd, float eps, float theta, uint32_t pos, double* y) {
    double ss = 0.0;
    for (uint32_t d = 0; d < hd; ++d) ss += double(x[d]) * x[d];
    const double        inv = 1.0 / std::sqrt(ss / hd + double(eps));
    std::vector<double> xn(hd);
    for (uint32_t d = 0; d < hd; ++d) xn[d] = double(x[d]) * inv * double(w[d]);
    const uint32_t half = hd / 2u;
    for (uint32_t d = 0; d < hd; ++d) {
        const uint32_t i        = d % half;
        const float    inv_freq = std::exp(-std::log(theta) * float(2u * i) / float(hd));
        const double   ang      = double(float(pos) * inv_freq);
        const double   other    = d < half ? -xn[d + half] : xn[d - half];
        y[d]                    = xn[d] * std::cos(ang) + other * std::sin(ang);
    }
}

void test_rope_ring() {
    section("qk_norm_rope_ring_write_exact (16 q / 2 kv, hd 128, ring 2112)");
    const uint32_t nq = kDfNumQHeads, nkv = kDfNumKvHeads, hd = kDfHeadDim, cap = kDfRingCap, R = 8;
    const float    eps = kDfRmsEps, theta = kDfRopeTheta;
    const uint32_t stride = (nq + 2u * nkv) * hd, kvd = nkv * hd;
    Buf qkv = make_buf(uint64_t(R) * stride * 2u), qn = make_buf(hd * 2u), kn = make_buf(hd * 2u);
    Buf qo = make_buf(uint64_t(R) * nq * hd * 2u), kr = make_buf(uint64_t(cap) * kvd * 2u), vr = make_buf(uint64_t(cap) * kvd * 2u);
    Buf dp = make_buf(sizeof(DFlashStepParamsDev));
    fill_bf16(qkv, uint64_t(R) * stride, 1.5);
    fill_bf16(qn, hd, 1.0);
    fill_bf16(kn, hd, 1.0);
    const std::vector<float> xf = to_f(qkv, uint64_t(R) * stride), qnf = to_f(qn, hd), knf = to_f(kn, hd);
    const int32_t            pos0 = 2108;  // rows at 2108..2115 -> slots 2108..2111, 0..3 (wraparound)
    std::memset(kr.as<uint8_t>(), 0x11, size_t(kr.bytes));
    std::memset(vr.as<uint8_t>(), 0x22, size_t(vr.bytes));
    Status st = qw4_df_qk_norm_rope_ring_write_exact(*g_gpu->stream, qkv.view(), qn.view(), kn.view(), qo.view(), kr.view(),
                                                     vr.view(), nq, nkv, hd, cap, eps, theta, R, pos0, nullptr, true, true);
    bool ok = st.ok() && sync_ok("rope ring");
    std::vector<double> y(hd);
    bool                q_ok = ok, k_ok = ok, v_ok = ok, untouched = ok;
    for (uint32_t r = 0; r < R; ++r) {
        const uint32_t pos = uint32_t(pos0) + r, slot = pos % cap;
        for (uint32_t h = 0; h < nq; ++h) {
            rope_head_ref(&xf[r * stride + h * hd], qnf.data(), hd, eps, theta, pos, y.data());
            for (uint32_t d = 0; d < hd; ++d) q_ok = q_ok && near(bf2f(qo.as<uint16_t>()[(r * nq + h) * hd + d]), y[d], 2e-3, 1e-2);
        }
        for (uint32_t h = 0; h < nkv; ++h) {
            rope_head_ref(&xf[r * stride + (nq + h) * hd], knf.data(), hd, eps, theta, pos, y.data());
            for (uint32_t d = 0; d < hd; ++d) {
                k_ok = k_ok && near(bf2f(kr.as<uint16_t>()[uint64_t(slot) * kvd + h * hd + d]), y[d], 2e-3, 1e-2);
                v_ok = v_ok && vr.as<uint16_t>()[uint64_t(slot) * kvd + h * hd + d] ==
                                   qkv.as<uint16_t>()[uint64_t(r) * stride + (nq + nkv + h) * hd + d];
            }
        }
    }
    for (uint32_t slot = 4; slot < 2108u && untouched; ++slot) {
        untouched = kr.as<uint16_t>()[uint64_t(slot) * kvd] == 0x1111u && vr.as<uint16_t>()[uint64_t(slot) * kvd] == 0x2222u;
    }
    report(q_ok, "Q: per-head RMSNorm + NeoX half-split RoPE (theta 1e7) vs FP64");
    report(k_ok, "K: ring slot (pos0 + r) %% 2112 wraps 2108..2111 -> 0..3, vs FP64");
    report(v_ok, "V: raw BF16 copy into the ring");
    report(untouched && guards_ok(kr) && guards_ok(vr) && guards_ok(qo), "other ring slots untouched; canaries intact");

    // d_params variants == pos0 bitwise.
    Buf kr2 = make_buf(uint64_t(cap) * kvd * 2u), vr2 = make_buf(uint64_t(cap) * kvd * 2u), qo2 = make_buf(uint64_t(R) * nq * hd * 2u);
    bool same = true;
    for (int variant = 0; variant < 2; ++variant) {
        std::memset(kr2.as<uint8_t>(), 0x11, size_t(kr2.bytes));
        std::memset(vr2.as<uint8_t>(), 0x22, size_t(vr2.bytes));
        const DFlashStepParamsDev p = variant == 0 ? make_params(pos0, 7, 0, 0u, 0) : make_params(3, pos0, 0, 0u, 0);
        std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
        st   = qw4_df_qk_norm_rope_ring_write_exact(*g_gpu->stream, qkv.view(), qn.view(), kn.view(), qo2.view(), kr2.view(),
                                                    vr2.view(), nq, nkv, hd, cap, eps, theta, R, -1,
                                                    dev_params(dp), true, variant == 0);
        same = same && st.ok() && sync_ok("rope params") && bytes_eq(kr, kr2, kr.bytes) && bytes_eq(vr, vr2, vr.bytes) &&
               bytes_eq(qo, qo2, qo.bytes);
    }
    report(same, "pos0 == d_params.anchor_pos (use_anchor_offset) == d_params.kv_len_before bitwise");

    // write_q = false (full layout): Q untouched, K / V identical.
    std::memset(kr2.as<uint8_t>(), 0x11, size_t(kr2.bytes));
    std::memset(vr2.as<uint8_t>(), 0x22, size_t(vr2.bytes));
    std::memset(qo2.as<uint8_t>(), 0x5A, size_t(qo2.bytes));
    st = qw4_df_qk_norm_rope_ring_write_exact(*g_gpu->stream, qkv.view(), BufferView{}, kn.view(), BufferView{}, kr2.view(),
                                              vr2.view(), nq, nkv, hd, cap, eps, theta, R, pos0, nullptr, false, false);
    bool q_untouched = true;
    for (uint64_t i = 0; i < qo2.bytes; ++i) q_untouched = q_untouched && qo2.as<uint8_t>()[i] == 0x5Au;
    report(st.ok() && sync_ok("rope no q") && bytes_eq(kr, kr2, kr.bytes) && bytes_eq(vr, vr2, vr.bytes) && q_untouched,
           "write_q = false: K / V identical, q_out untouched");

    // k|v-only buffer: q_heads = 0, and the magneto ingest layout (q_heads = 16 with a [rows, 2 kvd] buffer).
    Buf kv = make_buf(uint64_t(R) * 2u * kvd * 2u);
    for (uint32_t r = 0; r < R; ++r) {
        std::memcpy(kv.as<uint16_t>() + uint64_t(r) * 2u * kvd, qkv.as<uint16_t>() + uint64_t(r) * stride + uint64_t(nq) * hd,
                    size_t(2u * kvd) * 2u);
    }
    for (uint32_t qh : {0u, nq}) {
        std::memset(kr2.as<uint8_t>(), 0x11, size_t(kr2.bytes));
        std::memset(vr2.as<uint8_t>(), 0x22, size_t(vr2.bytes));
        st = qw4_df_qk_norm_rope_ring_write_exact(*g_gpu->stream, kv.view(), BufferView{}, kn.view(), BufferView{},
                                                  kr2.view(), vr2.view(), qh, nkv, hd, cap, eps, theta, R, pos0, nullptr,
                                                  false, false);
        report(st.ok() && sync_ok("rope kv only") && bytes_eq(kr, kr2, kr.bytes) && bytes_eq(vr, vr2, vr.bytes),
               "k|v-only [rows, 2 kvd] buffer (q_heads = %u) == full layout bitwise", qh);
    }
}

// ---- GQA block attention ------------------------------------------------------------------------------------------
void attn_ref(const std::vector<float>& q, const std::vector<float>& kr, const std::vector<float>& vr, uint32_t nq,
              uint32_t nkv, uint32_t hd, uint32_t cap, uint32_t window, uint32_t T, uint32_t pos0, bool causal,
              std::vector<double>* out) {
    out->assign(size_t(T) * nq * hd, 0.0);
    const uint32_t ctx_lo = qw4_df_attn_ctx_lo(pos0, window), gqa = nq / nkv, kvd = nkv * hd;
    const double   scale  = 1.0 / std::sqrt(double(hd));
    for (uint32_t r = 0; r < T; ++r) {
        for (uint32_t h = 0; h < nq; ++h) {
            const uint32_t      hk = h / gqa;
            std::vector<double> sc;
            std::vector<uint32_t> slots;
            for (uint32_t kp = ctx_lo; kp < pos0 + T; ++kp) {
                if (!qw4_df_attn_visible(kp, pos0, r, window, causal)) continue;
                const uint32_t slot = kp % cap;
                double         dot  = 0.0;
                for (uint32_t d = 0; d < hd; ++d) dot += double(q[(r * nq + h) * hd + d]) * kr[uint64_t(slot) * kvd + hk * hd + d];
                sc.push_back(dot * scale);
                slots.push_back(slot);
            }
            if (sc.empty()) continue;
            const double mx = *std::max_element(sc.begin(), sc.end());
            double       l  = 0.0;
            for (double& s : sc) {
                s = std::exp(s - mx);
                l += s;
            }
            for (uint32_t d = 0; d < hd; ++d) {
                double o = 0.0;
                for (size_t j = 0; j < sc.size(); ++j) o += sc[j] * vr[uint64_t(slots[j]) * kvd + hk * hd + d];
                (*out)[(r * nq + h) * hd + d] = o / l;
            }
        }
    }
}

void test_gqa_attn() {
    section("gqa_attn_exact (GQA-8 16q / 2kv, window 2048, ring 2112)");
    const uint32_t nq = kDfNumQHeads, nkv = kDfNumKvHeads, hd = kDfHeadDim, cap = kDfRingCap, win = kDfWindow;
    const uint32_t kvd = nkv * hd, Tmax = 8;
    Buf q = make_buf(uint64_t(Tmax) * nq * hd * 2u), kr = make_buf(uint64_t(cap) * kvd * 2u), vr = make_buf(uint64_t(cap) * kvd * 2u);
    Buf o = make_buf(uint64_t(Tmax) * nq * hd * 2u), o2 = make_buf(uint64_t(Tmax) * nq * hd * 2u);
    Buf part = make_buf(qw4_df_attn_partial_bytes(nq, hd, Tmax, kDfMaxSplits)), dp = make_buf(sizeof(DFlashStepParamsDev));
    fill_bf16(q, uint64_t(Tmax) * nq * hd, 1.0);
    fill_bf16(kr, uint64_t(cap) * kvd, 1.0);
    fill_bf16(vr, uint64_t(cap) * kvd, 1.0);
    const std::vector<float> krf = to_f(kr, uint64_t(cap) * kvd), vrf = to_f(vr, uint64_t(cap) * kvd);
    struct Case {
        uint32_t pos0, T;
    };
    const Case cases[] = {{0u, 1u}, {0u, 8u}, {5u, 3u}, {100u, 8u}, {2047u, 8u}, {2048u, 8u}, {3000u, 8u}, {5000u, 1u}};
    for (const Case& c : cases) {
        const std::vector<float> qf = to_f(q, uint64_t(c.T) * nq * hd);
        for (int causal = 0; causal < 2; ++causal) {
            std::vector<double> ref;
            attn_ref(qf, krf, vrf, nq, nkv, hd, cap, win, c.T, c.pos0, causal != 0, &ref);
            const uint64_t ob = uint64_t(c.T) * nq * hd * 2u;
            // (a) heuristic splits with partial, (b) partial == {} single split.
            Status sa = qw4_df_gqa_attn_exact(*g_gpu->stream, q.at(0, ob), kr.view(), vr.view(), o.at(0, ob), part.view(), nq,
                                              nkv, hd, cap, win, c.T, int32_t(c.pos0), nullptr, causal != 0);
            bool   ok = sa.ok() && sync_ok("attn");
            double worst = 0.0;
            for (uint64_t i = 0; i < uint64_t(c.T) * nq * hd && ok; ++i) {
                const double g = bf2f(o.as<uint16_t>()[i]);
                ok             = near(g, ref[i], 4e-3, 1e-2);
                worst          = std::max(worst, std::fabs(g - ref[i]));
            }
            report(ok, "pos0 %u T %u %s: heuristic splits vs FP64 (max |err| %.3g)", c.pos0, c.T,
                   causal != 0 ? "causal" : "non-causal", worst);
            // d_params with split_kv = 0 == nullptr (same heuristic) bitwise.
            const DFlashStepParamsDev p = make_params(int32_t(c.pos0), 0, 0, 0u, int32_t(c.T));
            std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
            Status sb = qw4_df_gqa_attn_exact(*g_gpu->stream, q.at(0, ob), kr.view(), vr.view(), o2.at(0, ob), part.view(),
                                              nq, nkv, hd, cap, win, c.T, -1, dev_params(dp), causal != 0);
            report(sb.ok() && sync_ok("attn params") && std::memcmp(o.as<uint8_t>(), o2.as<uint8_t>(), size_t(ob)) == 0,
                   "d_params(anchor_pos, split_kv = 0) == nullptr bitwise");
            // partial == {} (1 split, direct epilogue) == d_params split_kv = 1 with partial (combine) bitwise.
            Status sc = qw4_df_gqa_attn_exact(*g_gpu->stream, q.at(0, ob), kr.view(), vr.view(), o.at(0, ob), BufferView{},
                                              nq, nkv, hd, cap, win, c.T, int32_t(c.pos0), nullptr, causal != 0);
            const DFlashStepParamsDev p1 = make_params(int32_t(c.pos0), 0, 0, 1u, int32_t(c.T));
            std::memcpy(dp.as<uint8_t>(), &p1, sizeof(p1));
            Status sd = qw4_df_gqa_attn_exact(*g_gpu->stream, q.at(0, ob), kr.view(), vr.view(), o2.at(0, ob), part.view(),
                                              nq, nkv, hd, cap, win, c.T, -1, dev_params(dp), causal != 0);
            report(sc.ok() && sd.ok() && sync_ok("attn 1 split") &&
                       std::memcmp(o.as<uint8_t>(), o2.as<uint8_t>(), size_t(ob)) == 0,
                   "partial == {} (direct) == split_kv 1 + combine bitwise");
            // Forced splits 3 and 16 vs FP64.
            for (uint32_t sk : {3u, 16u}) {
                const DFlashStepParamsDev ps = make_params(int32_t(c.pos0), 0, 0, sk, int32_t(c.T));
                std::memcpy(dp.as<uint8_t>(), &ps, sizeof(ps));
                Status se = qw4_df_gqa_attn_exact(*g_gpu->stream, q.at(0, ob), kr.view(), vr.view(), o2.at(0, ob), part.view(),
                                                  nq, nkv, hd, cap, win, c.T, -1, dev_params(dp), causal != 0);
                bool ok2 = se.ok() && sync_ok("attn forced splits");
                for (uint64_t i = 0; i < uint64_t(c.T) * nq * hd && ok2; ++i) ok2 = near(bf2f(o2.as<uint16_t>()[i]), ref[i], 4e-3, 1e-2);
                if (!ok2) report(false, "pos0 %u T %u causal %d split_kv %u vs FP64", c.pos0, c.T, causal, sk);
            }
        }
    }
    report(guards_ok(o) && guards_ok(o2) && guards_ok(part), "canaries intact");
    // Guards: window + T - 1 > ring_cap, block_rows > 16, q_heads % kv_heads != 0.
    const Status g1 = qw4_df_gqa_attn_exact(*g_gpu->stream, q.view(), kr.view(), vr.view(), o.view(), part.view(), nq, nkv, hd,
                                            cap, cap, 8u, 0, nullptr, true);
    const Status g2 = qw4_df_gqa_attn_exact(*g_gpu->stream, q.view(), kr.view(), vr.view(), o.view(), part.view(), nq, nkv, hd,
                                            cap, win, 17u, 0, nullptr, true);
    const Status g3 = qw4_df_gqa_attn_exact(*g_gpu->stream, q.view(), kr.view(), vr.view(), o.view(), part.view(), 15u, nkv,
                                            hd, cap, win, 8u, 0, nullptr, true);
    report(!g1.ok() && !g2.ok() && !g3.ok(), "invalid geometry rejected before launch");
}

// ---- lm_head top-16 / merge -----------------------------------------------------------------------------------------
bool check_top16(const char* what, const int32_t* ids, const float* vals, const std::vector<double>& logits, uint32_t V,
                 uint32_t offset, double tol) {
    bool                  ok = true;
    std::vector<uint8_t>  seen(V, 0u);
    for (uint32_t j = 0; j < kDfTopK; ++j) {
        const int64_t local = int64_t(ids[j]) - int64_t(offset);
        if (local < 0 || local >= int64_t(V) || seen[size_t(local)] != 0u) return report(false, "%s: bad / duplicate id %d", what, ids[j]);
        seen[size_t(local)] = 1u;
        ok = ok && near(vals[j], logits[size_t(local)], tol, tol);
        if (j > 0u) ok = ok && (vals[j - 1] > vals[j] || (vals[j - 1] == vals[j] && ids[j - 1] < ids[j]));
    }
    for (uint32_t v = 0; v < V; ++v) {
        if (seen[v] == 0u) ok = ok && logits[v] <= double(vals[kDfTopK - 1]) + 2.0 * tol;
    }
    return ok;
}

void test_lm_head() {
    section("lm_head_top16_exact (BF16 / NVFP4) + merge_top16_exact");
    const uint32_t V = 5000, H = 256, R = 6, off = 124160;
    Buf w = make_buf(uint64_t(V) * H * 2u), h = make_buf(uint64_t(R) * H * 2u);
    Buf ids = make_buf(uint64_t(R) * kDfTopK * 4u), vals = make_buf(uint64_t(R) * kDfTopK * 4u);
    fill_bf16(w, uint64_t(V) * H, 0.1);
    fill_bf16(h, uint64_t(R) * H, 1.0);
    // Exact tie: vocab rows 900 and 40 identical and aligned with h row 0 (largest logits of row 0).
    for (uint32_t c = 0; c < H; ++c) {
        const uint16_t v                 = f2bf(bf2f(h.as<uint16_t>()[c]) * 0.5f);
        w.as<uint16_t>()[900u * H + c]   = v;
        w.as<uint16_t>()[40u * H + c]    = v;
    }
    const Fp4                f  = quantize_gpu(w, V, H);
    const std::vector<float> wf = to_f(w, uint64_t(V) * H), hf = to_f(h, uint64_t(R) * H);
    for (int fp4 = 0; fp4 < 2; ++fp4) {
        const DenseWeight dw = fp4 != 0 ? f.dw(0, V) : bf16_weight(w, V, H);
        const Status      st = qw4_df_lm_head_top16_exact(*g_gpu->stream, h.view(), dw, off, R, ids.view(), vals.view());
        bool              ok = st.ok() && sync_ok("lm_head");
        for (uint32_t r = 0; r < R && ok; ++r) {
            std::vector<double> lg(V);
            for (uint32_t v = 0; v < V; ++v) {
                double a = 0.0;
                for (uint32_t c = 0; c < H; ++c) a += double(hf[r * H + c]) * (fp4 != 0 ? f.deq(v, c) : double(wf[v * H + c]));
                lg[v] = a;
            }
            ok = check_top16(fp4 != 0 ? "nvfp4" : "bf16", ids.as<int32_t>() + r * kDfTopK, vals.as<float>() + r * kDfTopK, lg, V,
                             off, 2e-3);
        }
        report(ok, "%s head: top-16 ids (+ vocab_offset) / logits / order vs FP64", fp4 != 0 ? "NVFP4" : "BF16");
        const int32_t* i0 = ids.as<int32_t>();
        report(i0[0] == int32_t(off + 40u) && i0[1] == int32_t(off + 900u) &&
                   fbits(vals.as<float>()[0]) == fbits(vals.as<float>()[1]),
               "%s head: exact tie -> smaller token id first", fp4 != 0 ? "NVFP4" : "BF16");
    }
    // Multi-tile chunks: V = 300000 > 1024 x 256 (stage-1 blocks scan 2 tiles), H = 16.
    {
        const uint32_t V2 = 300000, H2 = 16, R2 = 3;
        Buf            w2 = make_buf(uint64_t(V2) * H2 * 2u), h2 = make_buf(uint64_t(R2) * H2 * 2u);
        fill_bf16(w2, uint64_t(V2) * H2, 1.0);
        fill_bf16(h2, uint64_t(R2) * H2, 1.0);
        const Status st = qw4_df_lm_head_top16_exact(*g_gpu->stream, h2.view(), bf16_weight(w2, V2, H2), 0u, R2, ids.view(),
                                                     vals.view());
        bool ok = st.ok() && sync_ok("lm_head big");
        const std::vector<float> w2f = to_f(w2, uint64_t(V2) * H2), h2f = to_f(h2, uint64_t(R2) * H2);
        for (uint32_t r = 0; r < R2 && ok; ++r) {
            std::vector<double> lg(V2);
            for (uint32_t v = 0; v < V2; ++v) {
                double a = 0.0;
                for (uint32_t c = 0; c < H2; ++c) a += double(h2f[r * H2 + c]) * double(w2f[uint64_t(v) * H2 + c]);
                lg[v] = a;
            }
            ok = check_top16("big", ids.as<int32_t>() + r * kDfTopK, vals.as<float>() + r * kDfTopK, lg, V2, 0u, 1e-4);
        }
        report(ok, "V = 300000 (fast: 288 chunks x 5 tiles; baseline: 1024 chunks x 2 tiles) top-16 vs FP64");
    }
    report(!qw4_df_lm_head_top16_exact(*g_gpu->stream, h.view(), bf16_weight(w, V, H), 0u, 17u, ids.view(), vals.view()).ok(),
           "rows > 16 rejected");

    // merge_top16 vs the magneto host merge (std::sort desc logit, asc id; non-finite -> -3e38).
    const uint32_t MR = 5;
    Buf a_i = make_buf(MR * 64u), a_v = make_buf(MR * 64u), b_i = make_buf(MR * 64u), b_v = make_buf(MR * 64u);
    Buf m_i = make_buf(MR * 64u), m_v = make_buf(MR * 64u);
    for (uint32_t i = 0; i < MR * kDfTopK; ++i) {
        a_i.as<int32_t>()[i] = int32_t(g_rng.below(1000));
        b_i.as<int32_t>()[i] = int32_t(1000 + g_rng.below(1000));
        a_v.as<float>()[i]   = float(g_rng.below(8)) * 0.5f;  // many exact ties
        b_v.as<float>()[i]   = float(g_rng.below(8)) * 0.5f;
    }
    a_v.as<float>()[3]  = std::nanf("");
    b_v.as<float>()[5]  = std::numeric_limits<float>::infinity();
    b_v.as<float>()[17] = -std::numeric_limits<float>::infinity();
    const Status sm = qw4_df_merge_top16_exact(*g_gpu->stream, a_i.view(), a_v.view(), b_i.view(), b_v.view(), MR, m_i.view(),
                                               m_v.view());
    bool ok = sm.ok() && sync_ok("merge");
    for (uint32_t r = 0; r < MR && ok; ++r) {
        std::vector<std::pair<float, int32_t>> all;
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            for (int l = 0; l < 2; ++l) {
                float v = (l == 0 ? a_v : b_v).as<float>()[r * kDfTopK + j];
                if (!std::isfinite(v)) v = kDfMergeFloor;
                all.emplace_back(v, (l == 0 ? a_i : b_i).as<int32_t>()[r * kDfTopK + j]);
            }
        }
        std::stable_sort(all.begin(), all.end(), [](const std::pair<float, int32_t>& x, const std::pair<float, int32_t>& y) {
            return x.first != y.first ? x.first > y.first : x.second < y.second;
        });
        for (uint32_t j = 0; j < kDfTopK; ++j) {
            ok = ok && m_i.as<int32_t>()[r * kDfTopK + j] == all[j].second &&
                 fbits(m_v.as<float>()[r * kDfTopK + j]) == fbits(all[j].first);
        }
    }
    report(ok && guards_ok(m_i) && guards_ok(m_v), "merge == host merge (ties -> smaller id, NaN / Inf -> -3e38) bitwise");
}

// ---- candidate selector -----------------------------------------------------------------------------------------------
struct SelCase {
    uint32_t V = 512, H = 128, rank = 64, k = 7, top_k = 16;
    float    mul = 1.0f;
};

void selector_ref(const SelCase& c, const std::vector<float>& fh, const std::vector<float>& sp, const std::vector<float>& pc,
                  const std::vector<float>& sc, const int32_t* ids, const float* vals, int32_t anchor,
                  std::vector<int32_t>* out_ids, std::vector<double>* out_p, std::vector<double>* gap) {
    out_ids->clear();
    out_p->clear();
    gap->clear();
    int32_t prev = anchor;
    for (uint32_t s = 0; s < c.k; ++s) {
        std::vector<double> ph(c.rank);
        const bool          pok = prev >= 0 && uint32_t(prev) < c.V;
        for (uint32_t r = 0; r < c.rank; ++r) {
            double hp = 0.0;
            for (uint32_t h = 0; h < c.H; ++h) hp += double(fh[s * c.H + h]) * sp[r * c.H + h];
            ph[r] = pok ? double(pc[uint64_t(prev) * c.rank + r]) * hp : 0.0;
        }
        double  best = -1e300, second = -1e300, mx = -1e300;
        int32_t bid  = 0;
        std::vector<double> ls;
        for (uint32_t j = 0; j < c.top_k; ++j) {
            const int32_t vid = ids[s * kDfTopK + j];
            if (vid < 0 || uint32_t(vid) >= c.V) continue;
            double base = double(vals[s * kDfTopK + j] * c.mul);
            if (!std::isfinite(base)) base = kDfMergeFloor;
            double dt = 0.0;
            for (uint32_t r = 0; r < c.rank; ++r) dt += double(sc[uint64_t(vid) * c.rank + r]) * ph[r];
            const double l = base + dt;
            ls.push_back(l);
            mx = std::max(mx, l);
            if (l > best || (l == best && vid < bid)) {
                second = best;
                best   = l;
                bid    = vid;
            } else if (l > second) {
                second = l;
            }
        }
        double se = 0.0;
        for (double l : ls) se += std::exp(l - mx);
        out_ids->push_back(bid);
        out_p->push_back(ls.empty() ? 0.0 : std::exp(best - mx) / se);
        gap->push_back(best - second);
        prev = bid;
    }
}

void test_selector() {
    section("candidate_selector_exact (rank 64, chain of 7, packed [nk | ids | probs])");
    SelCase c;
    Buf fh = make_buf(uint64_t(c.k) * c.H * 2u), sp = make_buf(uint64_t(c.rank) * c.H * 2u);
    Buf pc = make_buf(uint64_t(c.V) * c.rank * 2u), sc = make_buf(uint64_t(c.V) * c.rank * 2u);
    Buf ci = make_buf(uint64_t(c.k) * kDfTopK * 4u), cv = make_buf(uint64_t(c.k) * kDfTopK * 4u);
    Buf out = make_buf(kDfPackInts * 4u), out2 = make_buf(kDfPackInts * 4u), dp = make_buf(sizeof(DFlashStepParamsDev));
    fill_bf16(fh, uint64_t(c.k) * c.H, 1.0);
    fill_bf16(sp, uint64_t(c.rank) * c.H, 0.1);
    fill_bf16(pc, uint64_t(c.V) * c.rank, 1.0);
    fill_bf16(sc, uint64_t(c.V) * c.rank, 1.0);
    for (uint32_t i = 0; i < c.k * kDfTopK; ++i) {  // distinct ids per row (slot j draws from [32 j, 32 j + 32))
        ci.as<int32_t>()[i] = int32_t((i % kDfTopK) * (c.V / kDfTopK) + g_rng.below(c.V / kDfTopK));
        cv.as<float>()[i]   = float(g_rng.normal() * 4.0);
    }
    ci.as<int32_t>()[2] = -1;                  // invalid ids are skipped
    ci.as<int32_t>()[20] = int32_t(c.V + 3u);
    const std::vector<float> fhf = to_f(fh, uint64_t(c.k) * c.H), spf = to_f(sp, uint64_t(c.rank) * c.H);
    const std::vector<float> pcf = to_f(pc, uint64_t(c.V) * c.rank), scf = to_f(sc, uint64_t(c.V) * c.rank);
    const int32_t anchor = 77;
    for (float mul : {1.0f, 2.0f}) {
        c.mul = mul;
        std::memset(out.as<uint8_t>(), 0xEE, size_t(out.bytes));
        const Status st = qw4_df_candidate_selector_exact(*g_gpu->stream, fh.view(), sp.view(), pc.view(), sc.view(), ci.view(),
                                                          cv.view(), uint32_t(anchor), nullptr, c.k, c.V, c.H, c.rank,
                                                          c.top_k, mul, out.view());
        bool ok = st.ok() && sync_ok("selector");
        std::vector<int32_t> rid;
        std::vector<double>  rp, gap;
        selector_ref(c, fhf, spf, pcf, scf, ci.as<int32_t>(), cv.as<float>(), anchor, &rid, &rp, &gap);
        const int32_t* o = out.as<int32_t>();
        ok               = ok && o[kDfPackNkOff] == int32_t(c.k);
        uint32_t checked = 0;
        for (uint32_t s = 0; s < c.k && ok; ++s) {
            if (gap[s] < 1e-3) break;  // a near tie may legitimately resolve differently in FP32; stop the chain check
            float p;
            std::memcpy(&p, &o[kDfPackProbsOff + s], 4);
            ok = o[kDfPackIdsOff + s] == rid[s] && near(p, rp[s], 1e-4, 1e-3);
            ++checked;
        }
        for (uint32_t s = c.k; s < kDfMaxDraft; ++s) ok = ok && o[kDfPackIdsOff + s] == 0 && o[kDfPackProbsOff + s] == 0;
        report(ok && (checked > 0u || gap[0] < 1e-3), "output_mul %.1f: nk == k_draft, ids / softmax probs vs FP64 chain (%u steps), slots >= k zero",
               double(mul), checked);
        // d_params->anchor_tok == anchor_tok argument bitwise.
        const DFlashStepParamsDev p = make_params(9999, 0, anchor, 0u, 0);
        std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
        const Status s2 = qw4_df_candidate_selector_exact(*g_gpu->stream, fh.view(), sp.view(), pc.view(), sc.view(), ci.view(),
                                                          cv.view(), 12345u, dev_params(dp), c.k, c.V, c.H,
                                                          c.rank, c.top_k, mul, out2.view());
        report(s2.ok() && sync_ok("selector params") && bytes_eq(out, out2, kDfPackInts * 4u),
               "d_params->anchor_tok == host anchor_tok bitwise");
    }
    report(guards_ok(out) && guards_ok(out2), "canaries intact");
    report(!qw4_df_candidate_selector_exact(*g_gpu->stream, fh.view(), sp.view(), pc.view(), sc.view(), ci.view(), cv.view(),
                                            1u, nullptr, 17u, c.V, c.H, c.rank, c.top_k, 1.0f, out.view()).ok() &&
               !qw4_df_candidate_selector_exact(*g_gpu->stream, fh.view(), sp.view(), pc.view(), sc.view(), ci.view(), cv.view(),
                                                1u, nullptr, c.k, c.V, c.H, 66u, c.top_k, 1.0f, out.view()).ok(),
           "k_draft > 16 / rank %% 4 != 0 rejected");
}

// ---- argument guards: undersized / misaligned s_tensor, misaligned capture_tap ----------------------------------------
bool all_bytes(const Buf& b, uint8_t v) {
    for (uint64_t i = 0; i < b.bytes; ++i) {
        if (b.as<uint8_t>()[i] != v) return false;
    }
    return true;
}

void test_guards() {
    section("argument guards (s_tensor size / alignment, capture_tap alignment)");
    const uint32_t N = 32, K = 64, R = 2, I = N / 2u;
    Buf            w = make_buf(uint64_t(N) * K * 2u), x = make_buf(uint64_t(R) * K * 2u);
    fill_bf16(w, uint64_t(N) * K, 0.1);
    fill_bf16(x, uint64_t(R) * K, 1.0);
    const Fp4 f = quantize_gpu(w, N, K);  // f.st payload is 16 bytes: at(2, 4) stays in bounds but is misaligned
    const BufferView bad_st[2] = {f.st.at(0, 2), f.st.at(2, 4)};
    const char*      bad_nm[2] = {"undersized (size 2)", "misaligned (dev_addr + 2)"};
    Buf y = make_buf(uint64_t(R) * N * 2u), ids = make_buf(uint64_t(R) * kDfTopK * 4u), vals = make_buf(uint64_t(R) * kDfTopK * 4u);
    for (int b = 0; b < 2; ++b) {
        std::memset(y.as<uint8_t>(), 0x6B, size_t(y.bytes));
        std::memset(ids.as<uint8_t>(), 0x6B, size_t(ids.bytes));
        std::memset(vals.as<uint8_t>(), 0x6B, size_t(vals.bytes));
        DenseWeight full = f.dw(0, N), gate = f.dw(0, I), up = f.dw(I, I);
        full.s_tensor        = bad_st[b];
        DenseWeight bad_gate = gate, bad_up = up;
        bad_gate.s_tensor    = bad_st[b];
        bad_up.s_tensor      = bad_st[b];
        const Status s_lin   = qw4_df_linear_nvfp4_mma(*g_gpu->stream, x.view(), full, y.view(), BufferView{}, R);
        const Status s_fused = qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, x.view(), full, DenseWeight{}, y.view(), R);
        const Status s_gate  = qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, x.view(), bad_gate, up, y.view(), R);
        const Status s_up    = qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, x.view(), gate, bad_up, y.view(), R);
        const Status s_head  = qw4_df_lm_head_top16_exact(*g_gpu->stream, x.view(), full, 0u, R, ids.view(), vals.view());
        const bool   synced  = sync_ok("guards s_tensor");
        auto         inv     = [](const Status& s) { return s.code == ErrorCode::InvalidArgument; };
        report(inv(s_lin), "linear_nvfp4_mma: %s s_tensor -> InvalidArgument", bad_nm[b]);
        report(inv(s_fused) && inv(s_gate) && inv(s_up), "swiglu_nvfp4_mma (fused / bad gate / bad up): %s s_tensor -> InvalidArgument",
               bad_nm[b]);
        report(inv(s_head), "lm_head_top16_exact: %s s_tensor -> InvalidArgument", bad_nm[b]);
        report(synced && all_bytes(y, 0x6Bu) && all_bytes(ids, 0x6Bu) && all_bytes(vals, 0x6Bu) && guards_ok(y) &&
                   guards_ok(ids) && guards_ok(vals),
               "%s: rejected calls wrote nothing", bad_nm[b]);
    }
    // An absent s_tensor still means scale 1 (accepted).
    DenseWeight no_st = f.dw(0, N);
    no_st.s_tensor    = BufferView{};
    const Status s_ok = qw4_df_linear_nvfp4_mma(*g_gpu->stream, x.view(), no_st, y.view(), BufferView{}, R);
    report(s_ok.ok() && sync_ok("guards no s_tensor"), "absent s_tensor (scale 1) accepted: %s", s_ok.message.c_str());

    // capture_tap: odd byte offsets are rejected before launch.
    const uint32_t H = 64, taps = 3;
    Buf            tx = make_buf(uint64_t(R) * H * 2u + 2u), tt = make_buf(uint64_t(R) * taps * H * 2u + 2u);
    fill_bf16(tx, uint64_t(R) * H, 1.0);
    std::memset(tt.as<uint8_t>(), 0x6B, size_t(tt.bytes));
    const Status c_x = qw4_df_capture_tap_exact(*g_gpu->stream, tx.at(1, uint64_t(R) * H * 2u), tt.at(0, uint64_t(R) * taps * H * 2u),
                                                R, H, 1u, taps);
    const Status c_t = qw4_df_capture_tap_exact(*g_gpu->stream, tx.at(0, uint64_t(R) * H * 2u), tt.at(1, uint64_t(R) * taps * H * 2u),
                                                R, H, 1u, taps);
    report(c_x.code == ErrorCode::InvalidArgument && c_t.code == ErrorCode::InvalidArgument && sync_ok("guards capture_tap") &&
               all_bytes(tt, 0x6Bu) && guards_ok(tt),
           "capture_tap: misaligned x / taps -> InvalidArgument, taps untouched");
}

// ---- v25: lm_head FP8_PerRow / NVFP4_G16 scales, fast == baseline, fused dyn_conv + RMSNorm ---------------------------
constexpr const char* kFastLmEnv = "STATOR_NO_V25_DFLASH_FAST_LMHEAD";
constexpr const char* kFuseEnv   = "STATOR_NO_V25_DFLASH_FUSE";

// Sets (value != nullptr) or unsets an environment variable for one scope and restores the previous state.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const char* value) : name_(name) {
        const char* old = std::getenv(name);
        had_            = old != nullptr;
        if (had_) old_ = old;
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
    ScopedEnv(const ScopedEnv&)            = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    std::string name_;
    std::string old_;
    bool        had_ = false;
};

// Host FP32 replica of the kernels' per-(row, vocab) dot: lane l accumulates chunks c = l, l + 32, ... (chunk = 8 / 16
// elements in the vectorised order, 1 element otherwise) with fmaf, then the xor butterfly of qw4_warp_sum.
float replica_dot(const float* x, const float* w, uint32_t H, uint32_t chunk) {
    float          acc[32] = {};
    const uint32_t n       = H / chunk;
    for (uint32_t l = 0; l < 32u; ++l) {
        for (uint32_t c = l; c < n; c += 32u) {
            for (uint32_t j = 0; j < chunk; ++j) acc[l] = std::fma(x[c * chunk + j], w[c * chunk + j], acc[l]);
        }
    }
    for (uint32_t o = 16u; o > 0u; o >>= 1) {
        float nx[32];
        for (uint32_t l = 0; l < 32u; ++l) nx[l] = acc[l] + acc[l ^ o];
        std::memcpy(acc, nx, sizeof(acc));
    }
    return acc[0];
}

enum class HeadFmt { Bf16, Fp8, Fp4 };

// Host view of an lm_head shard (managed buffers, 16-byte aligned => the kernels take the vectorised order).
struct HostHead {
    HeadFmt        fmt = HeadFmt::Bf16;
    uint32_t       V = 0, H = 0;
    const uint8_t* w  = nullptr;  // BF16 bits / E4M3 bytes / packed E2M1
    const uint8_t* sb = nullptr;  // NVFP4 block scales
    const float*   rs = nullptr;  // row scale (FP8 required, NVFP4 optional)
    const float*   st = nullptr;  // NVFP4 s_tensor (optional)

    uint32_t chunk() const {
        if (fmt == HeadFmt::Bf16) return (H % 8u) == 0u ? 8u : 1u;
        return (H % 16u) == 0u ? 16u : 1u;
    }
    void row(uint32_t v, float* out) const {
        for (uint32_t k = 0; k < H; ++k) {
            const uint64_t i = uint64_t(v) * H + k;
            if (fmt == HeadFmt::Bf16) {
                uint16_t b;
                std::memcpy(&b, w + 2u * i, 2);
                out[k] = bf2f(b);
            } else if (fmt == HeadFmt::Fp8) {
                out[k] = e4m3_f(w[i]);
            } else {
                const uint8_t  byte = w[i / 2u];
                const uint32_t nib  = (k & 1u) != 0u ? uint32_t(byte >> 4) : uint32_t(byte & 0xFu);
                out[k]              = e2m1_f(nib) * e4m3_f(sb[i / 16u]);  // exact
            }
        }
    }
    float logit(uint32_t v, float acc) const {
        float l = acc;
        if (fmt == HeadFmt::Fp8) {
            l = rs[v] * acc;
        } else if (fmt == HeadFmt::Fp4) {
            const float stv = st != nullptr ? st[0] : 1.0f;
            const float sc  = rs != nullptr ? rs[v] * stv : stv;
            l               = sc * acc;
        }
        return std::isnan(l) ? -std::numeric_limits<float>::infinity() : l;
    }
};

// Exact host top-16 of row x (H floats) under (logit desc, id asc).
void replica_top16(const HostHead& hh, const float* x, uint32_t off, int32_t* ids, float* vals) {
    std::vector<std::pair<float, int32_t>> all(hh.V);
    std::vector<float>                     wr(hh.H);
    for (uint32_t v = 0; v < hh.V; ++v) {
        hh.row(v, wr.data());
        all[v] = {hh.logit(v, replica_dot(x, wr.data(), hh.H, hh.chunk())), int32_t(v)};
    }
    std::partial_sort(all.begin(), all.begin() + kDfTopK, all.end(),
                      [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                          return a.first > b.first || (a.first == b.first && a.second < b.second);
                      });
    for (uint32_t j = 0; j < kDfTopK; ++j) {
        ids[j]  = int32_t(uint32_t(all[j].second) + off);
        vals[j] = all[j].first;
    }
}

struct TopOut {
    std::vector<int32_t> ids;
    std::vector<float>   vals;
};

bool same_top(const TopOut& a, const TopOut& b) {
    return a.ids == b.ids && a.vals.size() == b.vals.size() &&
           std::memcmp(a.vals.data(), b.vals.data(), a.vals.size() * sizeof(float)) == 0;
}

// lm_head_top16 on the fast path (toggle unset) or the baseline (STATOR_NO_V25_DFLASH_FAST_LMHEAD=1).
bool run_head(BufferView hv, const DenseWeight& dw, uint32_t off, uint32_t R, bool fast, TopOut* o) {
    Buf    ids = make_buf(uint64_t(R) * kDfTopK * 4u), vals = make_buf(uint64_t(R) * kDfTopK * 4u);
    Status st;
    {
        ScopedEnv env(kFastLmEnv, fast ? nullptr : "1");
        st = qw4_df_lm_head_top16_exact(*g_gpu->stream, hv, dw, off, R, ids.view(), vals.view());
    }
    if (!st.ok()) return report(false, "lm_head (%s): %s", fast ? "fast" : "baseline", st.message.c_str());
    if (!sync_ok(fast ? "lm_head fast" : "lm_head baseline")) return false;
    o->ids.assign(ids.as<int32_t>(), ids.as<int32_t>() + uint64_t(R) * kDfTopK);
    o->vals.assign(vals.as<float>(), vals.as<float>() + uint64_t(R) * kDfTopK);
    return guards_ok(ids) && guards_ok(vals);
}

// Fast == baseline bitwise, every row == the host FP32 replica bitwise, and every row == its own 1-row launch.
bool check_head(const char* what, const Buf& h, const DenseWeight& dw, const HostHead& hh, uint32_t off, uint32_t R) {
    const uint32_t H = dw.k_cols;
    TopOut         fast, base;
    bool           ok = run_head(h.at(0, uint64_t(R) * H * 2u), dw, off, R, true, &fast) &&
              run_head(h.at(0, uint64_t(R) * H * 2u), dw, off, R, false, &base);
    report(ok && same_top(fast, base), "%s: fast == STATOR_NO_V25_DFLASH_FAST_LMHEAD=1 baseline bitwise (rows %u)", what, R);
    if (!ok) return false;
    const std::vector<float> hf = to_f(h, uint64_t(R) * H);
    bool                     rep = true;
    for (uint32_t r = 0; r < R && rep; ++r) {
        int32_t ids[kDfTopK];
        float   vals[kDfTopK];
        replica_top16(hh, hf.data() + uint64_t(r) * H, off, ids, vals);
        rep = std::memcmp(ids, fast.ids.data() + uint64_t(r) * kDfTopK, sizeof(ids)) == 0 &&
              std::memcmp(vals, fast.vals.data() + uint64_t(r) * kDfTopK, sizeof(vals)) == 0;
        if (!rep) report(false, "%s: row %u differs from the host FP32 replica", what, r);
    }
    report(rep, "%s: (id, value bits) == host FP32 replica (lane order + butterfly) for every row", what);
    bool rows_exact = true;
    for (uint32_t r = 0; r < R && rows_exact; ++r) {
        TopOut one;
        rows_exact = run_head(h.at(uint64_t(r) * H * 2u, uint64_t(H) * 2u), dw, off, 1u, true, &one) &&
                     std::memcmp(one.ids.data(), fast.ids.data() + uint64_t(r) * kDfTopK, kDfTopK * 4u) == 0 &&
                     std::memcmp(one.vals.data(), fast.vals.data() + uint64_t(r) * kDfTopK, kDfTopK * 4u) == 0;
    }
    report(rows_exact, "%s: %u-row launch == %u one-row launches bitwise", what, R, R);
    return rep && rows_exact && same_top(fast, base);
}

uint8_t rand_e4m3(uint32_t e_lo, uint32_t e_hi) {  // finite E4M3 with exponent field in [e_lo, e_hi] (<= 14)
    return uint8_t((g_rng.below(2) << 7) | ((e_lo + g_rng.below(e_hi - e_lo + 1u)) << 3) | g_rng.below(8));
}

void test_lm_head_fp8() {
    section("v25 lm_head_top16_exact FP8_PerRow (E4M3 [V, H] + row_scale [V])");
    // V > 288 x 256: the fast path re-chunks (288 chunks vs 313 baseline); rows 9 => two fast row tiles.
    const uint32_t V = 80000, H = 64, R = 9, off = 124160, ta = 5, tb = 79000;
    Buf            w = make_buf(uint64_t(V) * H), rs = make_buf(uint64_t(V) * 4u), h = make_buf(uint64_t(R) * H * 2u);
    fill_bf16(h, uint64_t(R) * H, 1.0);
    uint8_t* wp  = w.as<uint8_t>();
    float*   rsp = rs.as<float>();
    for (uint64_t i = 0; i < uint64_t(V) * H; ++i) wp[i] = rand_e4m3(4u, 10u);
    for (uint32_t v = 0; v < V; ++v) rsp[v] = 0.01f + 0.04f * float(g_rng.below(1000)) / 1000.0f;
    // Exact cross-chunk tie at the top of row 0: rows ta and tb identical, sign-aligned with h row 0, max magnitude.
    for (uint32_t c = 0; c < H; ++c) {
        const uint8_t b = uint8_t((bf2f(h.as<uint16_t>()[c]) < 0.0f ? 0x80u : 0u) | (10u << 3) | 7u);
        wp[uint64_t(ta) * H + c] = b;
        wp[uint64_t(tb) * H + c] = b;
    }
    rsp[ta] = rsp[tb] = 0.0625f;
    rsp[77]                 = std::nanf("");  // NaN row scale -> -inf
    wp[uint64_t(78) * H + 3] = 0x7Fu;         // NaN weight -> -inf
    std::memset(wp + uint64_t(79) * H, 0, H); // zero row, negative scale -> -0.0 logit
    rsp[79] = -0.03f;

    DenseWeight dw{};
    dw.w         = w.at(0, uint64_t(V) * H);
    dw.row_scale = rs.at(0, uint64_t(V) * 4u);
    dw.n_rows    = V;
    dw.k_cols    = H;
    dw.quant     = QuantKind::FP8_PerRow;
    HostHead hh;
    hh.fmt = HeadFmt::Fp8;
    hh.V   = V;
    hh.H   = H;
    hh.w   = wp;
    hh.rs  = rsp;
    check_head("FP8_PerRow V 80000 H 64", h, dw, hh, off, R);

    TopOut fast;
    bool   ok = run_head(h.view(), dw, off, R, true, &fast);
    report(ok && fast.ids[0] == int32_t(off + ta) && fast.ids[1] == int32_t(off + tb) && fbits(fast.vals[0]) == fbits(fast.vals[1]),
           "FP8_PerRow: exact cross-chunk tie -> lowest global id first, identical value bits");
    // FP64 semantics check (row scale applied once, NaN -> -inf never selected).
    const std::vector<float> hf = to_f(h, uint64_t(R) * H);
    for (uint32_t r = 0; r < R && ok; ++r) {
        std::vector<double> lg(V);
        for (uint32_t v = 0; v < V; ++v) {
            double a = 0.0;
            for (uint32_t c = 0; c < H; ++c) a += double(hf[uint64_t(r) * H + c]) * double(e4m3_f(wp[uint64_t(v) * H + c]));
            a     = double(rsp[v]) * a;
            lg[v] = std::isnan(a) ? -std::numeric_limits<double>::infinity() : a;
        }
        ok = check_top16("fp8", fast.ids.data() + uint64_t(r) * kDfTopK, fast.vals.data() + uint64_t(r) * kDfTopK, lg, V, off, 2e-3);
    }
    report(ok, "FP8_PerRow: top-16 ids / logits / order vs FP64 (row_scale[v] * dot)");
}

void test_lm_head_nvfp4_scales() {
    section("v25 lm_head_top16_exact NVFP4_G16 row_scale (HeadScreenState layout) / row_scale + s_tensor / s_tensor");
    const uint32_t V = 6000, H = 128, R = 7, off = 1000, ta = 17, tb = 5900;
    Buf q = make_buf(uint64_t(V) * H / 2u), sb = make_buf(uint64_t(V) * H / 16u), rs = make_buf(uint64_t(V) * 4u);
    Buf stb = make_buf(4), h = make_buf(uint64_t(R) * H * 2u);
    fill_bf16(h, uint64_t(R) * H, 1.0);
    uint8_t* qp  = q.as<uint8_t>();
    uint8_t* sbp = sb.as<uint8_t>();
    float*   rsp = rs.as<float>();
    for (uint64_t i = 0; i < uint64_t(V) * H / 2u; ++i) qp[i] = uint8_t(g_rng.below(256));  // includes "-0" nibbles
    for (uint64_t i = 0; i < uint64_t(V) * H / 16u; ++i) sbp[i] = rand_e4m3(5u, 9u);           // includes negative scales
    for (uint32_t v = 0; v < V; ++v) rsp[v] = 0.5f + 1.5f * float(g_rng.below(1000)) / 1000.0f;
    stb.as<float>()[0] = 0.75f;
    // Element k sits at nibble k (byte k / 2, low nibble = even k) == qw4_head_screen_draft_quant / the quantiser.
    for (uint32_t c = 0; c < H; c += 2u) {
        const uint32_t lo = bf2f(h.as<uint16_t>()[c]) < 0.0f ? 0xFu : 0x7u;       // +-6 aligned with h row 0
        const uint32_t hi = bf2f(h.as<uint16_t>()[c + 1u]) < 0.0f ? 0xFu : 0x7u;
        qp[(uint64_t(ta) * H + c) / 2u] = uint8_t(lo | (hi << 4));
        qp[(uint64_t(tb) * H + c) / 2u] = uint8_t(lo | (hi << 4));
    }
    for (uint32_t b = 0; b < H / 16u; ++b) sbp[uint64_t(ta) * (H / 16u) + b] = sbp[uint64_t(tb) * (H / 16u) + b] = uint8_t((9u << 3) | 7u);
    rsp[ta] = rsp[tb] = 2.0f;
    std::memset(qp + uint64_t(10) * H / 2u, 0x88, H / 2u);  // all "-0" nibbles -> +0 weights
    std::memset(qp + uint64_t(11) * H / 2u, 0x38, H / 2u);  // "-0" (even k) mixed with 1.5 (odd k)
    rsp[12] = std::nanf("");                                 // NaN row scale -> -inf

    const char* names[3] = {"NVFP4 row_scale (s_tensor = {})", "NVFP4 row_scale x s_tensor", "NVFP4 s_tensor only"};
    for (int variant = 0; variant < 3; ++variant) {
        DenseWeight dw{};
        dw.w       = q.at(0, uint64_t(V) * H / 2u);
        dw.s_block = sb.at(0, uint64_t(V) * H / 16u);
        if (variant != 2) dw.row_scale = rs.at(0, uint64_t(V) * 4u);
        if (variant != 0) dw.s_tensor = stb.at(0, 4);
        dw.n_rows = V;
        dw.k_cols = H;
        dw.quant  = QuantKind::NVFP4_G16;
        HostHead hh;
        hh.fmt = HeadFmt::Fp4;
        hh.V   = V;
        hh.H   = H;
        hh.w   = qp;
        hh.sb  = sbp;
        hh.rs  = variant != 2 ? rsp : nullptr;
        hh.st  = variant != 0 ? stb.as<float>() : nullptr;
        check_head(names[variant], h, dw, hh, off, R);
        TopOut fast;
        const bool ok = run_head(h.view(), dw, off, R, true, &fast);
        report(ok && fast.ids[0] == int32_t(off + ta) && fast.ids[1] == int32_t(off + tb) &&
                   fbits(fast.vals[0]) == fbits(fast.vals[1]),
               "%s: exact tie -> smaller id first", names[variant]);
    }
}

// V == 16: every logit is emitted, so the value bits of +-0 rows, "-0" nibbles and NaN -> -inf are all visible.
void test_lm_head_edge_values() {
    section("v25 lm_head_top16_exact edge values (V = 16: +-0.0 ties, NaN -> -inf, '-0' E2M1 nibbles)");
    const uint32_t V = kDfTopK, H = 32, R = 2;
    Buf            h = make_buf(uint64_t(R) * H * 2u), rs = make_buf(uint64_t(V) * 4u), w8 = make_buf(uint64_t(V) * H);
    Buf            q = make_buf(uint64_t(V) * H / 2u), sb = make_buf(uint64_t(V) * H / 16u);
    for (uint32_t i = 0; i < R * H; ++i) h.as<uint16_t>()[i] = f2bf(0.25f + float(g_rng.below(100)) / 50.0f);  // > 0
    // Even rows: negative weights x scale +0.5; odd rows: positive weights x scale -0.5 => every non-zero logit < 0.
    float* rsp = rs.as<float>();
    for (uint32_t v = 0; v < V; ++v) {
        const bool even = (v % 2u) == 0u;
        rsp[v]          = even ? 0.5f : -0.5f;
        for (uint32_t c = 0; c < H; ++c) {
            w8.as<uint8_t>()[uint64_t(v) * H + c] = uint8_t((even ? 0x80u : 0u) | (6u << 3) | g_rng.below(8));
        }
        for (uint32_t c = 0; c < H / 2u; ++c) {
            q.as<uint8_t>()[uint64_t(v) * H / 2u + c] = uint8_t((even ? 0x99u : 0x11u) + g_rng.below(6) * 0x11u);
        }
        for (uint32_t b = 0; b < H / 16u; ++b) sb.as<uint8_t>()[uint64_t(v) * H / 16u + b] = uint8_t(7u << 3);  // 1.0
    }
    for (uint32_t v = 3; v < 9u; ++v) {  // zero rows: +0 (even v, scale > 0) / -0 (odd v, scale < 0) logits, tied
        std::memset(w8.as<uint8_t>() + uint64_t(v) * H, (v % 3u) == 0u ? 0x80 : 0x00, H);  // +-0 E4M3 codes
        std::memset(q.as<uint8_t>() + uint64_t(v) * H / 2u, (v % 3u) == 0u ? 0x88 : 0x80, H / 2u);
    }
    rsp[13] = std::nanf("");  // -> -inf, emitted last among real candidates
    for (int fp4 = 0; fp4 < 2; ++fp4) {
        DenseWeight dw{};
        HostHead    hh;
        hh.V = V;
        hh.H = H;
        hh.rs = rsp;
        if (fp4 != 0) {
            dw.w       = q.at(0, uint64_t(V) * H / 2u);
            dw.s_block = sb.at(0, uint64_t(V) * H / 16u);
            dw.quant   = QuantKind::NVFP4_G16;
            hh.fmt     = HeadFmt::Fp4;
            hh.w       = q.as<uint8_t>();
            hh.sb      = sb.as<uint8_t>();
        } else {
            dw.w   = w8.at(0, uint64_t(V) * H);
            dw.quant = QuantKind::FP8_PerRow;
            hh.fmt = HeadFmt::Fp8;
            hh.w   = w8.as<uint8_t>();
        }
        dw.row_scale = rs.at(0, uint64_t(V) * 4u);
        dw.n_rows    = V;
        dw.k_cols    = H;
        const char* nm = fp4 != 0 ? "NVFP4 V 16" : "FP8_PerRow V 16";
        check_head(nm, h, dw, hh, 7u, R);
        TopOut fast;
        bool   ok = run_head(h.view(), dw, 7u, R, true, &fast);
        // Expected order: the six zero rows (ids 3..8 ascending; +0 for even v, -0 for odd v), the nine negative
        // logits, then row 13 (-inf).
        for (uint32_t j = 0; j < 6u && ok; ++j) {
            const uint32_t v = 3u + j;
            ok = fast.ids[j] == int32_t(7u + v) && fbits(fast.vals[j]) == ((v % 2u) == 0u ? 0x00000000u : 0x80000000u);
        }
        ok = ok && fast.ids[kDfTopK - 1u] == int32_t(7u + 13u) && std::isinf(fast.vals[kDfTopK - 1u]) && fast.vals[kDfTopK - 1u] < 0.0f;
        report(ok, "%s: +0 / -0 logits tie in id order with their sign bits kept; NaN row scale -> -inf last", nm);
    }
}

void test_lm_head_guards_v25() {
    section("v25 lm_head_top16_exact argument guards (FP8_PerRow / NVFP4_G16 row_scale, unsupported kinds)");
    const uint32_t V = 32, H = 64, R = 2;
    Buf w8 = make_buf(uint64_t(V) * H), rs = make_buf(uint64_t(V) * 4u + 16u), q = make_buf(uint64_t(V) * H / 2u);
    Buf sb = make_buf(uint64_t(V) * H / 16u), wb = make_buf(uint64_t(V) * H * 2u), h = make_buf(uint64_t(R) * H * 2u);
    Buf ids = make_buf(uint64_t(R) * kDfTopK * 4u), vals = make_buf(uint64_t(R) * kDfTopK * 4u);
    fill_bf16(h, uint64_t(R) * H, 1.0);
    std::memset(ids.as<uint8_t>(), 0x6B, size_t(ids.bytes));
    std::memset(vals.as<uint8_t>(), 0x6B, size_t(vals.bytes));
    DenseWeight f8{};
    f8.w         = w8.at(0, uint64_t(V) * H);
    f8.row_scale = rs.at(0, uint64_t(V) * 4u);
    f8.n_rows    = V;
    f8.k_cols    = H;
    f8.quant     = QuantKind::FP8_PerRow;
    DenseWeight f4{};
    f4.w       = q.at(0, uint64_t(V) * H / 2u);
    f4.s_block = sb.at(0, uint64_t(V) * H / 16u);
    f4.n_rows  = V;
    f4.k_cols  = H;
    f4.quant   = QuantKind::NVFP4_G16;
    auto run = [&](const DenseWeight& d) {
        return qw4_df_lm_head_top16_exact(*g_gpu->stream, h.view(), d, 0u, R, ids.view(), vals.view()).code;
    };
    DenseWeight a = f8, b = f8, c = f8, d = f8, e = f4, f = f4, g = bf16_weight(wb, V, H), k = f8;
    a.row_scale   = BufferView{};
    b.row_scale   = rs.at(0, uint64_t(V) * 4u - 4u);
    c.row_scale   = rs.at(2, uint64_t(V) * 4u);
    d.w           = w8.at(0, uint64_t(V) * H - 1u);
    e.row_scale   = rs.at(0, uint64_t(V) * 4u - 4u);
    f.row_scale   = rs.at(2, uint64_t(V) * 4u);
    g.row_scale   = rs.at(0, uint64_t(V) * 4u);
    k.quant       = QuantKind::FP8_Block128;
    const bool inv = run(a) == ErrorCode::InvalidArgument && run(b) == ErrorCode::InvalidArgument &&
                     run(c) == ErrorCode::InvalidArgument && run(d) == ErrorCode::InvalidArgument;
    report(inv, "FP8_PerRow: missing / undersized / misaligned row_scale, undersized w -> InvalidArgument");
    report(run(e) == ErrorCode::InvalidArgument && run(f) == ErrorCode::InvalidArgument,
           "NVFP4_G16: undersized / misaligned row_scale -> InvalidArgument");
    report(run(g) == ErrorCode::Unsupported && run(k) == ErrorCode::Unsupported,
           "QuantKind::None + row_scale and FP8_Block128 -> Unsupported");
    report(sync_ok("lm_head guards v25") && all_bytes(ids, 0x6Bu) && all_bytes(vals, 0x6Bu) && guards_ok(ids) && guards_ok(vals),
           "rejected lm_head calls wrote nothing");
}

void test_dyn_conv_rmsnorm() {
    section("v25 dyn_conv_rmsnorm_exact (fused conv + residual + RMSNorm) == unfused pair bitwise");
    const uint32_t R = 16, H = 2048, Kc = 2, Cg = 16, G = H / Cg;
    const float    eps = kDfRmsEps;
    const uint64_t hb  = uint64_t(R) * H * 2u;
    Buf x = make_buf(hb), kp = make_buf(uint64_t(R) * 2u * Kc * G * 2u), base = make_buf(2u * Kc * H * 2u), nw = make_buf(uint64_t(H) * 2u);
    Buf res0 = make_buf(hb), y = make_buf(hb), out_ref = make_buf(hb), res_ref = make_buf(hb), out_f = make_buf(hb), res_f = make_buf(hb);
    Buf scr = make_buf(hb), dp = make_buf(sizeof(DFlashStepParamsDev));
    fill_bf16(x, uint64_t(R) * H, 1.0);
    fill_bf16(kp, uint64_t(R) * 2u * Kc * G, 0.5);
    fill_bf16(base, 2u * Kc * H, 0.5);
    fill_bf16(nw, H, 1.0);
    fill_bf16(res0, uint64_t(R) * H, 2.0);
    const char* vnm[3] = {"fused", "rollback + scratch", "rollback (out as scratch)"};
    for (uint32_t side = 0; side < 2u; ++side) {
        for (int add = 0; add < 2; ++add) {
            for (int pm = 0; pm < 3; ++pm) {
                const DFlashStepParamsDev p = pm == 2 ? make_params(0, 0, 0, 0u, 8) : make_params(5, 6, 7, 0u, 0);
                std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
                const DFlashStepParamsDev* d = pm == 0 ? nullptr : dev_params(dp);
                std::memcpy(res_ref.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
                Status st = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), y.view(), R, H, Kc, Cg, side, d);
                if (st.ok()) st = qw4_df_rmsnorm_exact(*g_gpu->stream, y.view(), nw.view(), out_ref.view(), R, H, eps, add != 0, res_ref.view());
                bool ok = st.ok() && sync_ok("dyn_conv_rmsnorm reference");
                for (int variant = 0; variant < 3 && ok; ++variant) {
                    ScopedEnv env(kFuseEnv, variant == 0 ? nullptr : "1");
                    std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
                    std::memset(out_f.as<uint8_t>(), 0x5A, size_t(hb));
                    st = qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), out_f.view(), R, H, Kc,
                                                       Cg, side, eps, add != 0, add != 0 ? res_f.view() : BufferView{}, d,
                                                       variant == 1 ? scr.view() : BufferView{});
                    ok = st.ok() && sync_ok("dyn_conv_rmsnorm") && bytes_eq(out_f, out_ref, hb) &&
                         (add == 0 || bytes_eq(res_f, res_ref, hb)) && guards_ok(out_f) && guards_ok(res_f);
                    if (!ok) report(false, "%s differs (%s)", vnm[variant], st.message.c_str());
                }
                report(ok, "side %u, add_residual %d, %s: fused / rollback == dyn_conv_exact + rmsnorm_exact bitwise", side, add,
                       pm == 0 ? "d_params nullptr" : (pm == 1 ? "d_params block_len 0" : "d_params block_len 8"));
            }
        }
    }
    // out aliasing res_inout (fused; rollback without scratch falls back to the fused kernel; rollback with scratch).
    std::memcpy(res_ref.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
    Status st = qw4_df_dyn_conv_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), y.view(), R, H, Kc, Cg, 1u, nullptr);
    if (st.ok()) st = qw4_df_rmsnorm_exact(*g_gpu->stream, y.view(), nw.view(), res_ref.view(), R, H, eps, true, res_ref.view());
    bool ok = st.ok() && sync_ok("alias reference");
    for (int variant = 0; variant < 3 && ok; ++variant) {
        ScopedEnv env(kFuseEnv, variant == 0 ? nullptr : "1");
        std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
        st = qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), res_f.view(), R, H, Kc, Cg, 1u,
                                           eps, true, res_f.view(), nullptr, variant == 2 ? scr.view() : BufferView{});
        ok = st.ok() && sync_ok("alias") && bytes_eq(res_f, res_ref, hb);
    }
    report(ok, "out aliasing res_inout == unfused (out aliasing res_inout) bitwise (fused / rollback / rollback + scratch)");
    // Rejections write nothing.
    std::memset(out_f.as<uint8_t>(), 0x6B, size_t(hb));
    std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
    const Status r1 = qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), x.view(), R, H, Kc, Cg,
                                                    1u, eps, true, res_f.view());
    const Status r2 = qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), out_f.view(), R, H, Kc,
                                                    Cg, 1u, eps, true, x.view());
    const Status r3 = qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), out_f.view(), R, H, Kc,
                                                    Cg, 1u, eps, true, res_f.view(), nullptr, out_f.view());
    report(r1.code == ErrorCode::InvalidArgument && r2.code == ErrorCode::InvalidArgument && r3.code == ErrorCode::InvalidArgument &&
               sync_ok("dyn_conv_rmsnorm guards") && all_bytes(out_f, 0x6Bu) && bytes_eq(res_f, res0, hb),
           "out / res_inout aliasing x and scratch aliasing out -> InvalidArgument, nothing written");

    // CUDA graph capture / replay: block_len read from d_params at replay time.
    const int32_t bl[3] = {8, 0, 4};
    std::vector<std::vector<uint8_t>> eager_out, eager_res;
    auto body = [&]() -> Status {
        return qw4_df_dyn_conv_rmsnorm_exact(*g_gpu->stream, x.view(), kp.view(), base.view(), nw.view(), out_f.view(), R, H, Kc, Cg, 1u,
                                             eps, true, res_f.view(), dev_params(dp));
    };
    ScopedEnv env(kFuseEnv, nullptr);
    ok = true;
    for (int i = 0; i < 3 && ok; ++i) {
        const DFlashStepParamsDev p = make_params(0, 0, 0, 0u, bl[i]);
        std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
        std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
        ok = body().ok() && sync_ok("fused eager");
        eager_out.emplace_back(out_f.as<uint8_t>(), out_f.as<uint8_t>() + hb);
        eager_res.emplace_back(res_f.as<uint8_t>(), res_f.as<uint8_t>() + hb);
    }
    GraphKey key{};
    key.step_kind = 2;
    key.rows      = uint16_t(R);
    key.flags     = 0x5Bu;
    g_gpu->stream->invalidate_graphs();
    const DFlashStepParamsDev p0 = make_params(0, 0, 0, 0u, bl[0]);
    std::memcpy(dp.as<uint8_t>(), &p0, sizeof(p0));
    std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
    st = g_gpu->stream->capture_and_launch(key, body);
    ok = ok && st.ok() && sync_ok("fused capture");
    for (int i = 0; i < 3 && ok; ++i) {
        const DFlashStepParamsDev p = make_params(0, 0, 0, 0u, bl[i]);
        std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
        std::memcpy(res_f.as<uint8_t>(), res0.as<uint8_t>(), size_t(hb));
        ok = g_gpu->stream->launch_graph(key).ok() && sync_ok("fused replay") &&
             std::memcmp(out_f.as<uint8_t>(), eager_out[size_t(i)].data(), size_t(hb)) == 0 &&
             std::memcmp(res_f.as<uint8_t>(), eager_res[size_t(i)].data(), size_t(hb)) == 0;
    }
    report(ok, "CUDA graph replay (block_len 8 / 0 / 4 via d_params) == eager bitwise: %s", st.message.c_str());
    g_gpu->stream->invalidate_graphs();
}

// ---- v25: coalesced warp-per-row NVFP4 linear / SwiGLU (rows <= 8) -----------------------------------------------------
constexpr const char* kCoEnv  = "STATOR_NO_V25_DFLASH_COALESCED_MMA";
constexpr uint32_t    kCoMaxR = 8u;

// IEEE BF16 ULP distance on the ordered-integer line (+0 and -0 are 0 ULP apart).
uint32_t bf16_ulp(uint16_t a, uint16_t b) {
    if ((a & 0x7FFFu) == 0u && (b & 0x7FFFu) == 0u) return 0u;
    auto key = [](uint16_t v) -> uint32_t {
        return (v & 0x8000u) != 0u ? (~uint32_t(v) & 0xFFFFu) : (uint32_t(v) | 0x8000u);
    };
    const uint32_t ka = key(a), kb = key(b);
    return ka >= kb ? ka - kb : kb - ka;
}

// NVFP4_G16 weight [n, k] written directly (no quantiser): random codes (every nibble, incl. the "-0" code 0x8) and
// finite block scales. Exact mode: block scales in {0.5, 1, 2, -1} and s_tensor 0.5, so with x = i / 8 (|i| <= 8)
// every product and every partial sum is an exact FP32 value => any summation order gives identical bits.
struct CoW {
    Buf      q, sb, st;
    uint32_t n = 0, k = 0;
    DenseWeight dw(uint32_t row0, uint32_t rows, bool with_st) const {
        DenseWeight d{};
        d.w       = q.at(uint64_t(row0) * k / 2u, uint64_t(rows) * k / 2u);
        d.s_block = sb.at(uint64_t(row0) * k / 16u, uint64_t(rows) * k / 16u);
        if (with_st) d.s_tensor = st.at(0, 4);
        d.n_rows = rows;
        d.k_cols = k;
        d.quant  = QuantKind::NVFP4_G16;
        return d;
    }
    float stv() const { return st.as<float>()[0]; }
    // Exact dequantised rows [row0, row0 + rows) without s_tensor.
    std::vector<float> rows_f(uint32_t row0, uint32_t rows) const {
        std::vector<float> o(uint64_t(rows) * k);
        const uint8_t*     qp = q.as<uint8_t>();
        const uint8_t*     sp = sb.as<uint8_t>();
        for (uint64_t i = 0; i < o.size(); ++i) {
            const uint64_t e    = uint64_t(row0) * k + i;
            const uint32_t nib  = (e & 1u) != 0u ? uint32_t(qp[e / 2u] >> 4) : uint32_t(qp[e / 2u] & 0xFu);
            o[i]                = e2m1_f(nib) * e4m3_f(sp[e / 16u]);  // exact
        }
        return o;
    }
};

CoW co_weight(uint32_t n, uint32_t k, bool exact) {
    static constexpr uint8_t kPow2Sb[4] = {0x30u, 0x38u, 0x40u, 0xB8u};  // 0.5, 1, 2, -1
    CoW f;
    f.n               = n;
    f.k               = k;
    f.q               = make_buf(uint64_t(n) * k / 2u);
    f.sb              = make_buf(uint64_t(n) * k / 16u);
    f.st              = make_buf(4);
    uint8_t* qp       = f.q.as<uint8_t>();
    uint8_t* sp       = f.sb.as<uint8_t>();
    for (uint64_t i = 0; i < uint64_t(n) * k / 2u; ++i) qp[i] = uint8_t(g_rng.next());
    for (uint64_t i = 0; i < uint64_t(n) * k / 16u; ++i) sp[i] = exact ? kPow2Sb[g_rng.below(4)] : rand_e4m3(4u, 8u);
    f.st.as<float>()[0] = exact ? 0.5f : float(0.5 + 0.001 * double(g_rng.below(1000)));
    return f;
}

// Rows [row0, row0 + rows) of `src` copied into separate allocations (distinct gate / up pointers).
CoW co_slice(const CoW& src, uint32_t row0, uint32_t rows) {
    CoW f;
    f.n  = rows;
    f.k  = src.k;
    f.q  = make_buf(uint64_t(rows) * src.k / 2u);
    f.sb = make_buf(uint64_t(rows) * src.k / 16u);
    f.st = make_buf(4);
    std::memcpy(f.q.as<uint8_t>(), src.q.as<uint8_t>() + uint64_t(row0) * src.k / 2u, size_t(uint64_t(rows) * src.k / 2u));
    std::memcpy(f.sb.as<uint8_t>(), src.sb.as<uint8_t>() + uint64_t(row0) * src.k / 16u, size_t(uint64_t(rows) * src.k / 16u));
    f.st.as<float>()[0] = src.stv();
    return f;
}

// One launch with the rollback toggle = env (nullptr = unset) into a fresh canaried output; *out = the BF16 bits.
// The payload tail beyond n_out elements (payloads are >= 16 bytes) must stay untouched too.
template <class F>
bool co_run(const char* what, const char* env, uint64_t n_out, std::vector<uint16_t>* out, F&& launch) {
    Buf y = make_buf(n_out * 2u);
    std::memset(y.as<uint8_t>(), 0x6B, size_t(y.bytes));
    Status st;
    {
        ScopedEnv e(kCoEnv, env);
        st = launch(y.at(0, n_out * 2u));
    }
    if (!st.ok()) return report(false, "%s: %s", what, st.message.c_str());
    if (!sync_ok(what)) return false;
    bool tail_ok = true;
    for (uint64_t i = n_out * 2u; i < y.bytes; ++i) tail_ok = tail_ok && y.as<uint8_t>()[i] == 0x6Bu;
    if (!guards_ok(y) || !tail_ok) return report(false, "%s: canary / payload tail overwritten", what);
    out->assign(y.as<uint16_t>(), y.as<uint16_t>() + n_out);
    return true;
}

// FP32 bound of a K-term dot in any of the two orders (lane-strided + butterfly, or k16 tensor-core steps).
double co_fp32_err(uint32_t K, double s_abs) { return (double(K) / 8.0 + 64.0) * 0x1p-24 * s_abs; }
// |bf16(fp32 dot) - FP64 dot| bound: FP32 error e plus the BF16 rounding (half ULP <= 2^-8 relative).
double co_lin_tol(double ref, double e) { return 0x1p-8 * (std::fabs(ref) + e) + e; }
// SwiGLU: FP32 errors eg / eu of g / u through silu (|silu'| <= 1.1, |silu(g)| <= max(|g|, 0.28)), the fast-math
// sigmoid (approximate exp / reciprocal), and the BF16 rounding.
double co_swi_tol(double g, double u, double eg, double eu, double ref) {
    const double e = 1.1 * eg * (std::fabs(u) + eu) + (std::max(std::fabs(g), 0.28) + eg) * eu +
                     (0x1p-18 + std::fabs(g) * 0x1p-21) * std::fabs(ref);
    return 0x1p-8 * (std::fabs(ref) + e) + e;
}

void fill_x_exact(uint16_t* p, uint64_t n) {
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(float(int32_t(g_rng.below(17)) - 8) / 8.0f);
}
void fill_x_gauss(uint16_t* p, uint64_t n, uint32_t K) {
    const double sc = 0.5 / std::sqrt(double(K));
    for (uint64_t i = 0; i < n; ++i) p[i] = f2bf(float(g_rng.normal() * sc));
}

// One (N, K) shape, rows 1..8: exact-representable inputs (coalesced == baseline bitwise), then gaussian inputs
// (linear == host FP32 replica of the lane order bitwise, both paths vs FP64, fused == separate, 4-byte aligned x,
// R-row == 1-row).
void co_shape(uint32_t N, uint32_t K) {
    auto lin = [](BufferView xv, const DenseWeight& w, uint32_t R) {
        return [xv, &w, R](BufferView y) { return qw4_df_linear_nvfp4_mma(*g_gpu->stream, xv, w, y, BufferView{}, R); };
    };
    auto swi = [](BufferView xv, const DenseWeight& g, const DenseWeight& u, uint32_t R) {
        return [xv, &g, &u, R](BufferView y) { return qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, xv, g, u, y, R); };
    };
    const DenseWeight none{};
    // ---- exact-representable inputs: coalesced and baseline must agree bit for bit (0 ULP <= 1 ULP) ----
    {
        const CoW         wl = co_weight(N, K, true), wgu = co_weight(2u * N, K, true);
        const DenseWeight dl = wl.dw(0, N, true), dgu = wgu.dw(0, 2u * N, true);
        Buf               x  = make_buf(uint64_t(kCoMaxR) * K * 2u);
        fill_x_exact(x.as<uint16_t>(), uint64_t(kCoMaxR) * K);
        bool     ok      = true;
        uint32_t max_ulp = 0u;
        for (uint32_t R = 1u; R <= kCoMaxR && ok; ++R) {
            const BufferView      xv = x.at(0, uint64_t(R) * K * 2u);
            const uint64_t        no = uint64_t(R) * N;
            std::vector<uint16_t> lc, lb, sc, sbs;
            ok = co_run("co exact linear", nullptr, no, &lc, lin(xv, dl, R)) && co_run("co exact linear base", "1", no, &lb, lin(xv, dl, R)) &&
                 co_run("co exact swiglu", nullptr, no, &sc, swi(xv, dgu, none, R)) &&
                 co_run("co exact swiglu base", "1", no, &sbs, swi(xv, dgu, none, R));
            for (uint64_t i = 0; i < no && ok; ++i) max_ulp = std::max({max_ulp, bf16_ulp(lc[i], lb[i]), bf16_ulp(sc[i], sbs[i])});
            ok = ok && lc == lb && sc == sbs;
        }
        report(ok && max_ulp == 0u, "N %u K %u exact-representable x / W: coalesced == baseline bitwise, linear + SwiGLU, rows 1..8 (max %u ULP)",
               N, K, max_ulp);
    }
    // ---- gaussian inputs ----
    const CoW         wl = co_weight(N, K, false), wgu = co_weight(2u * N, K, false);
    const CoW         wg = co_slice(wgu, 0, N), wu = co_slice(wgu, N, N);
    const DenseWeight dl = wl.dw(0, N, true), dgu = wgu.dw(0, 2u * N, true), dg = wg.dw(0, N, true), du = wu.dw(0, N, true);
    const uint64_t    xb = uint64_t(kCoMaxR) * K * 2u;
    Buf               x = make_buf(xb), xm = make_buf(xb + 16u);
    fill_x_gauss(x.as<uint16_t>(), uint64_t(kCoMaxR) * K, K);
    std::memcpy(xm.as<uint8_t>() + 4, x.as<uint8_t>(), size_t(xb));  // 4-byte (not 16-byte) aligned copy
    const std::vector<float> xf = to_f(x, uint64_t(kCoMaxR) * K), wlf = wl.rows_f(0, N), wgf = wgu.rows_f(0, N),
                             wuf = wgu.rows_f(N, N);
    const double stl = wl.stv(), stg = wgu.stv();
    const uint64_t no8 = uint64_t(kCoMaxR) * N;
    std::vector<uint16_t> rep(no8);
    std::vector<double>   lref(no8), ltol(no8), sref(no8), stol(no8);
    for (uint32_t r = 0; r < kCoMaxR; ++r) {
        const float* xr = xf.data() + uint64_t(r) * K;
        for (uint32_t n = 0; n < N; ++n) {
            const uint64_t i  = uint64_t(r) * N + n;
            rep[i]            = f2bf(float(stl) * replica_dot(xr, wlf.data() + uint64_t(n) * K, K, 16u));
            double d = 0.0, sd = 0.0, g = 0.0, sg = 0.0, u = 0.0, su = 0.0;
            for (uint32_t c = 0; c < K; ++c) {
                const double xv = xr[c], a = xv * wlf[uint64_t(n) * K + c], b = xv * wgf[uint64_t(n) * K + c],
                             e = xv * wuf[uint64_t(n) * K + c];
                d += a;
                sd += std::fabs(a);
                g += b;
                sg += std::fabs(b);
                u += e;
                su += std::fabs(e);
            }
            lref[i]          = stl * d;
            ltol[i]          = co_lin_tol(lref[i], co_fp32_err(K, stl * sd) + 0x1p-23 * std::fabs(lref[i]));
            g *= stg;
            u *= stg;
            sref[i]          = g / (1.0 + std::exp(-g)) * u;
            stol[i]          = co_swi_tol(g, u, co_fp32_err(K, stg * sg) + 0x1p-23 * std::fabs(g),
                                          co_fp32_err(K, stg * su) + 0x1p-23 * std::fabs(u), sref[i]);
        }
    }
    bool     launched = true, rep_ok = true, tol_co = true, tol_base = true, fused_eq = true, mis_ok = true, rows_exact = true;
    uint32_t max_ulp_l = 0u, max_ulp_s = 0u;
    uint64_t gt1 = 0u;
    for (uint32_t R = 1u; R <= kCoMaxR && launched; ++R) {
        const BufferView      xv = x.at(0, uint64_t(R) * K * 2u);
        const uint64_t        no = uint64_t(R) * N;
        std::vector<uint16_t> lc, lb, sf, ss, sbs;
        launched = co_run("co linear", nullptr, no, &lc, lin(xv, dl, R)) && co_run("co linear base", "1", no, &lb, lin(xv, dl, R)) &&
                   co_run("co swiglu fused", nullptr, no, &sf, swi(xv, dgu, none, R)) &&
                   co_run("co swiglu separate", nullptr, no, &ss, swi(xv, dg, du, R)) &&
                   co_run("co swiglu base", "1", no, &sbs, swi(xv, dgu, none, R));
        for (uint64_t i = 0; i < no && launched; ++i) {
            rep_ok   = rep_ok && lc[i] == rep[i];
            tol_co   = tol_co && std::fabs(bf2f(lc[i]) - lref[i]) <= ltol[i] && std::fabs(bf2f(sf[i]) - sref[i]) <= stol[i];
            tol_base = tol_base && std::fabs(bf2f(lb[i]) - lref[i]) <= ltol[i] && std::fabs(bf2f(sbs[i]) - sref[i]) <= stol[i];
            const uint32_t ul = bf16_ulp(lc[i], lb[i]), us = bf16_ulp(sf[i], sbs[i]);
            max_ulp_l         = std::max(max_ulp_l, ul);
            max_ulp_s         = std::max(max_ulp_s, us);
            gt1 += uint64_t(ul > 1u) + uint64_t(us > 1u);
        }
        fused_eq = fused_eq && launched && sf == ss;
        if (launched && (R == 3u || R == kCoMaxR)) {  // 4-byte aligned x: uint32 staging path, same bits
            const BufferView      xmv = xm.at(4, uint64_t(R) * K * 2u);
            std::vector<uint16_t> lm, sm;
            mis_ok = mis_ok && co_run("co linear x+4", nullptr, no, &lm, lin(xmv, dl, R)) &&
                     co_run("co swiglu x+4", nullptr, no, &sm, swi(xmv, dgu, none, R)) && lm == lc && sm == sf;
        }
        if (launched && R == kCoMaxR) {  // every row of the 8-row launch == its own 1-row launch
            for (uint32_t r = 0; r < R && rows_exact; ++r) {
                const BufferView      x1 = x.at(uint64_t(r) * K * 2u, uint64_t(K) * 2u);
                std::vector<uint16_t> l1, s1;
                rows_exact = co_run("co linear 1-row", nullptr, N, &l1, lin(x1, dl, 1u)) &&
                             co_run("co swiglu 1-row", nullptr, N, &s1, swi(x1, dgu, none, 1u)) &&
                             std::memcmp(l1.data(), lc.data() + uint64_t(r) * N, uint64_t(N) * 2u) == 0 &&
                             std::memcmp(s1.data(), sf.data() + uint64_t(r) * N, uint64_t(N) * 2u) == 0;
            }
        }
    }
    report(launched && rep_ok, "N %u K %u linear rows 1..8: coalesced == host FP32 replica (lane-strided fmaf + butterfly) bitwise", N, K);
    report(launched && tol_co && tol_base,
           "N %u K %u coalesced and baseline vs FP64 within the FP32-reorder + BF16 bound (max ULP co vs base: linear %u, SwiGLU %u; "
           "%" PRIu64 " elements > 1 ULP, all explained by cancellation)",
           N, K, max_ulp_l, max_ulp_s, gt1);
    report(launched && fused_eq, "N %u K %u fused [2N, K] gate|up == separate (gate, up) allocations bitwise", N, K);
    report(launched && mis_ok, "N %u K %u 4-byte aligned x (x + 4) == 16-byte aligned x bitwise (rows 3 / 8)", N, K);
    report(launched && rows_exact, "N %u K %u 8-row launch == 8 one-row launches bitwise (linear + SwiGLU)", N, K);
}

void test_coalesced_mma_v25() {
    section("v25 coalesced NVFP4 linear / SwiGLU (rows <= 8) vs STATOR_NO_V25_DFLASH_COALESCED_MMA baseline");
    // Every rows 1..8, K in {16, 64, 512, 2048, 6144, 10240} (+ 528: 33 blocks, 2064: 2-chunk remainder) and
    // N in {1, 33, 256, 2048, 6144} for linear and SwiGLU, without the 6144 x 10240 host-reference cost.
    const uint32_t shapes[][2] = {{33u, 16u},    {1u, 64u},      {6144u, 64u},  {2048u, 512u}, {6144u, 528u},
                                  {2048u, 2048u}, {256u, 2064u}, {256u, 6144u}, {33u, 10240u}, {1u, 10240u}};
    for (const auto& s : shapes) co_shape(s[0], s[1]);

    auto lin = [](BufferView xv, const DenseWeight& w, uint32_t R) {
        return [xv, &w, R](BufferView y) { return qw4_df_linear_nvfp4_mma(*g_gpu->stream, xv, w, y, BufferView{}, R); };
    };
    auto swi = [](BufferView xv, const DenseWeight& g, const DenseWeight& u, uint32_t R) {
        return [xv, &g, &u, R](BufferView y) { return qw4_df_swiglu_nvfp4_mma(*g_gpu->stream, xv, g, u, y, R); };
    };
    const DenseWeight none{};
    const uint32_t    N = 256u, K = 6144u, R = 8u;
    const CoW         wl = co_weight(N, K, false), wgu = co_weight(2u * N, K, false);
    const DenseWeight dl = wl.dw(0, N, true), dgu = wgu.dw(0, 2u * N, true);
    Buf               x  = make_buf(uint64_t(16u) * K * 2u);
    fill_x_gauss(x.as<uint16_t>(), uint64_t(16u) * K, K);
    const BufferView xv = x.at(0, uint64_t(R) * K * 2u);
    const uint64_t   no = uint64_t(R) * N;

    // Live rollback values: unset / "" / "0" => coalesced bits, "1" / "yes" / "00" => baseline bits.
    std::vector<uint16_t> lc, lb, sc, sbs;
    bool ok = co_run("toggle linear", nullptr, no, &lc, lin(xv, dl, R)) && co_run("toggle linear base", "1", no, &lb, lin(xv, dl, R)) &&
              co_run("toggle swiglu", nullptr, no, &sc, swi(xv, dgu, none, R)) && co_run("toggle swiglu base", "1", no, &sbs, swi(xv, dgu, none, R));
    uint64_t ndiff = 0u;
    for (uint64_t i = 0; i < no && ok; ++i) ndiff += uint64_t(lc[i] != lb[i]) + uint64_t(sc[i] != sbs[i]);
    const char* const on_vals[]  = {"", "0"};
    const char* const off_vals[] = {"yes", "00"};
    for (const char* v : on_vals) {
        std::vector<uint16_t> l, s;
        ok = ok && co_run("toggle on", v, no, &l, lin(xv, dl, R)) && co_run("toggle on swiglu", v, no, &s, swi(xv, dgu, none, R)) && l == lc &&
             s == sc;
    }
    for (const char* v : off_vals) {
        std::vector<uint16_t> l, s;
        ok = ok && co_run("toggle off", v, no, &l, lin(xv, dl, R)) && co_run("toggle off swiglu", v, no, &s, swi(xv, dgu, none, R)) &&
             l == lb && s == sbs;
    }
    report(ok, "STATOR_NO_V25_DFLASH_COALESCED_MMA read live: unset / \"\" / \"0\" == coalesced bits, \"1\" / \"yes\" / \"00\" == "
               "baseline bits (N 256, K 6144, rows 8; %" PRIu64 " of %" PRIu64 " outputs differ between the two paths)",
           ndiff, 2u * no);

    // rows 9 / 16 always take the MMA kernel: the toggle changes nothing.
    ok = true;
    for (uint32_t Rb : {9u, 16u}) {
        const BufferView      xb = x.at(0, uint64_t(Rb) * K * 2u);
        std::vector<uint16_t> a, b, c, d;
        ok = ok && co_run("rows > 8", nullptr, uint64_t(Rb) * N, &a, lin(xb, dl, Rb)) &&
             co_run("rows > 8 base", "1", uint64_t(Rb) * N, &b, lin(xb, dl, Rb)) &&
             co_run("rows > 8 swiglu", nullptr, uint64_t(Rb) * N, &c, swi(xb, dgu, none, Rb)) &&
             co_run("rows > 8 swiglu base", "1", uint64_t(Rb) * N, &d, swi(xb, dgu, none, Rb)) && a == b && c == d &&
             std::memcmp(a.data(), lb.data(), size_t(no) * 2u) == 0 && std::memcmp(c.data(), sbs.data(), size_t(no) * 2u) == 0;
    }
    report(ok, "rows 9 / 16 stay on the MMA kernel (unset == STATOR_NO_V25_DFLASH_COALESCED_MMA=1 bitwise; first 8 rows == the "
               "8-row baseline)");

    // BF16 weights never take the coalesced path.
    {
        const uint32_t Nb = 64u, Kb = 512u;
        Buf            wb = make_buf(uint64_t(Nb) * Kb * 2u), xb = make_buf(uint64_t(R) * Kb * 2u);
        fill_bf16(wb, uint64_t(Nb) * Kb, 0.1);
        fill_bf16(xb, uint64_t(R) * Kb, 1.0);
        const DenseWeight     db = bf16_weight(wb, Nb, Kb);
        std::vector<uint16_t> a, b;
        report(co_run("bf16 weight", nullptr, uint64_t(R) * Nb, &a, lin(xb.view(), db, R)) &&
                   co_run("bf16 weight base", "1", uint64_t(R) * Nb, &b, lin(xb.view(), db, R)) && a == b,
               "BF16 DenseWeight rows 8: MMA kernel regardless of the toggle (bitwise)");
    }

    // Codes not 8-byte aligned (q + 4): safe fallback to the MMA kernel (== rollback bitwise, no fault).
    {
        Buf qm = make_buf(uint64_t(N) * K / 2u + 16u);
        std::memcpy(qm.as<uint8_t>() + 4, wl.q.as<uint8_t>(), size_t(uint64_t(N) * K / 2u));
        DenseWeight dm = dl;
        dm.w           = qm.at(4, uint64_t(N) * K / 2u);
        std::vector<uint16_t> a, b;
        report(co_run("q+4", nullptr, no, &a, lin(xv, dm, R)) && co_run("q+4 base", "1", no, &b, lin(xv, dm, R)) && a == b && b == lb,
               "misaligned NVFP4 codes (q + 4) fall back to the MMA kernel (== rollback == aligned baseline, bitwise)");
    }

    // Absent s_tensor (scale 1) == an explicit s_tensor of 1.0f, == the host replica, linear + SwiGLU (rows 5).
    {
        const uint32_t R5 = 5u;
        Buf            one = make_buf(4);
        one.as<float>()[0] = 1.0f;
        DenseWeight dl_no = wl.dw(0, N, false), dl_one = wl.dw(0, N, false), dgu_no = wgu.dw(0, 2u * N, false),
                    dgu_one = wgu.dw(0, 2u * N, false);
        dl_one.s_tensor  = one.at(0, 4);
        dgu_one.s_tensor = one.at(0, 4);
        const BufferView      x5 = x.at(0, uint64_t(R5) * K * 2u);
        std::vector<uint16_t> a, b, c, d;
        ok = co_run("no st", nullptr, uint64_t(R5) * N, &a, lin(x5, dl_no, R5)) && co_run("st 1", nullptr, uint64_t(R5) * N, &b, lin(x5, dl_one, R5)) &&
             co_run("no st swiglu", nullptr, uint64_t(R5) * N, &c, swi(x5, dgu_no, none, R5)) &&
             co_run("st 1 swiglu", nullptr, uint64_t(R5) * N, &d, swi(x5, dgu_one, none, R5)) && a == b && c == d;
        const std::vector<float> xf = to_f(x, uint64_t(R5) * K), wf = wl.rows_f(0, N);
        for (uint32_t r = 0; r < R5 && ok; ++r) {
            for (uint32_t n = 0; n < N && ok; ++n) {
                ok = a[uint64_t(r) * N + n] == f2bf(replica_dot(xf.data() + uint64_t(r) * K, wf.data() + uint64_t(n) * K, K, 16u));
            }
        }
        report(ok, "absent s_tensor (scale 1) == s_tensor 1.0f bitwise (linear + SwiGLU) and == host replica (rows 5)");
    }
}

// ---- CUDA graph capture / replay -------------------------------------------------------------------------------------
void test_graph() {
    section("CUDA graph capture / replay (d_params-driven rope ring write + attention + selector)");
    const uint32_t nq = kDfNumQHeads, nkv = kDfNumKvHeads, hd = kDfHeadDim, cap = kDfRingCap, win = kDfWindow, T = 8;
    const uint32_t stride = (nq + 2u * nkv) * hd, kvd = nkv * hd;
    Buf qkv = make_buf(uint64_t(T) * stride * 2u), qn = make_buf(hd * 2u), kn = make_buf(hd * 2u), qo = make_buf(uint64_t(T) * nq * hd * 2u);
    Buf kr = make_buf(uint64_t(cap) * kvd * 2u), vr = make_buf(uint64_t(cap) * kvd * 2u);
    Buf ao = make_buf(uint64_t(T) * nq * hd * 2u), part = make_buf(qw4_df_attn_partial_bytes(nq, hd, T, kDfMaxSplits));
    Buf dp = make_buf(sizeof(DFlashStepParamsDev));
    SelCase c;
    Buf fh = make_buf(uint64_t(c.k) * c.H * 2u), sp = make_buf(uint64_t(c.rank) * c.H * 2u);
    Buf pc = make_buf(uint64_t(c.V) * c.rank * 2u), sc = make_buf(uint64_t(c.V) * c.rank * 2u);
    Buf ci = make_buf(uint64_t(c.k) * kDfTopK * 4u), cv = make_buf(uint64_t(c.k) * kDfTopK * 4u), out = make_buf(kDfPackInts * 4u);
    fill_bf16(qkv, uint64_t(T) * stride, 1.0);
    fill_bf16(qn, hd, 1.0);
    fill_bf16(kn, hd, 1.0);
    fill_bf16(kr, uint64_t(cap) * kvd, 1.0);
    fill_bf16(vr, uint64_t(cap) * kvd, 1.0);
    fill_bf16(fh, uint64_t(c.k) * c.H, 1.0);
    fill_bf16(sp, uint64_t(c.rank) * c.H, 0.1);
    fill_bf16(pc, uint64_t(c.V) * c.rank, 1.0);
    fill_bf16(sc, uint64_t(c.V) * c.rank, 1.0);
    for (uint32_t i = 0; i < c.k * kDfTopK; ++i) {
        ci.as<int32_t>()[i] = int32_t(g_rng.below(c.V));
        cv.as<float>()[i]   = float(g_rng.normal() * 4.0);
    }
    const DFlashStepParamsDev* d = dev_params(dp);
    auto body = [&]() -> Status {
        Status st = qw4_df_qk_norm_rope_ring_write_exact(*g_gpu->stream, qkv.view(), qn.view(), kn.view(), qo.view(), kr.view(),
                                                         vr.view(), nq, nkv, hd, cap, kDfRmsEps, kDfRopeTheta, T, 0, d, true, true);
        if (!st.ok()) return st;
        st = qw4_df_gqa_attn_exact(*g_gpu->stream, qo.view(), kr.view(), vr.view(), ao.view(), part.view(), nq, nkv, hd, cap,
                                   win, T, 0, d, true);
        if (!st.ok()) return st;
        return qw4_df_candidate_selector_exact(*g_gpu->stream, fh.view(), sp.view(), pc.view(), sc.view(), ci.view(), cv.view(),
                                               0u, d, c.k, c.V, c.H, c.rank, c.top_k, 1.0f, out.view());
    };
    struct Snap {
        std::vector<uint8_t> kr, vr, ao, out;
    };
    auto snap = [&]() {
        Snap s;
        s.kr.assign(kr.as<uint8_t>(), kr.as<uint8_t>() + kr.bytes);
        s.vr.assign(vr.as<uint8_t>(), vr.as<uint8_t>() + vr.bytes);
        s.ao.assign(ao.as<uint8_t>(), ao.as<uint8_t>() + ao.bytes);
        s.out.assign(out.as<uint8_t>(), out.as<uint8_t>() + out.bytes);
        return s;
    };
    const std::vector<uint8_t> kr0(kr.as<uint8_t>(), kr.as<uint8_t>() + kr.bytes), vr0(vr.as<uint8_t>(), vr.as<uint8_t>() + vr.bytes);
    auto reset_rings = [&]() {
        std::memcpy(kr.as<uint8_t>(), kr0.data(), kr0.size());
        std::memcpy(vr.as<uint8_t>(), vr0.data(), vr0.size());
    };
    const DFlashStepParamsDev steps[3] = {make_params(17, 17, 5, 0u, 8), make_params(2109, 2109, 300, 0u, 8),
                                          make_params(4321, 4321, 11, 5u, 8)};
    // Eager references.
    std::vector<Snap> eager;
    bool              ok = true;
    for (const DFlashStepParamsDev& p : steps) {
        reset_rings();
        std::memcpy(dp.as<uint8_t>(), &p, sizeof(p));
        ok = ok && body().ok() && sync_ok("graph eager");
        eager.push_back(snap());
    }
    report(ok, "eager launches");
    // Capture once (with step 0 params), replay with each step's params.
    GraphKey key{};
    key.step_kind = 2;
    key.rows      = uint16_t(T);
    key.flags     = 0x5Au;
    g_gpu->stream->invalidate_graphs();
    reset_rings();
    std::memcpy(dp.as<uint8_t>(), &steps[0], sizeof(steps[0]));
    Status st = g_gpu->stream->capture_and_launch(key, body);
    ok        = st.ok() && sync_ok("graph capture");
    report(ok, "capture_and_launch: %s", st.message.c_str());
    if (!ok) return;
    const Snap first = snap();
    report(first.kr == eager[0].kr && first.vr == eager[0].vr && first.ao == eager[0].ao && first.out == eager[0].out,
           "captured launch == eager bitwise");
    for (int rep = 0; rep < 2; ++rep) {
        for (uint32_t i = 0; i < 3u; ++i) {
            reset_rings();
            std::memcpy(dp.as<uint8_t>(), &steps[i], sizeof(steps[i]));
            st = g_gpu->stream->launch_graph(key);
            const bool lok = st.ok() && sync_ok("graph replay");
            const Snap s   = snap();
            report(lok && s.kr == eager[i].kr && s.vr == eager[i].vr && s.ao == eager[i].ao && s.out == eager[i].out,
                   "replay %d step %u (anchor_pos %d, split_kv %u) == eager bitwise", rep, i, steps[i].anchor_pos,
                   steps[i].split_kv);
        }
    }
    g_gpu->stream->invalidate_graphs();
}

} // namespace

int main() {
    std::printf("=== stator Qwen4 DFlash2 drafter kernels (tests/qwen4/test_qwen4_dflash_kernels) ===\n");
    test_helpers_cpu();

    int               n_dev = 0;
    const cudaError_t pe    = cudaGetDeviceCount(&n_dev);
    int               code  = 0;
    if (pe != cudaSuccess || n_dev == 0) {
        std::printf("\nSKIP: no CUDA device (%s) -- GPU tests not run\n", cudaGetErrorString(pe));
        (void)cudaGetLastError();
        code = g_failures != 0 ? 1 : 77;
    } else {
        Gpu gpu;
        g_gpu     = &gpu;
        Status st = CudaDevice::create(&gpu.dev, 0);
        if (!st.ok() || gpu.dev == nullptr) {
            std::printf("\nSKIP: CudaDevice::create failed (%s)\n", st.message.c_str());
            (void)cudaGetLastError();
            code = g_failures != 0 ? 1 : 77;
        } else {
            st = CudaStream::create(*gpu.dev, &gpu.stream);
            if (!st.ok()) {
                report(false, "GPU setup: %s", st.message.c_str());
                code = 1;
            } else {
                const DeviceCapabilities& caps = gpu.dev->caps();
                std::printf("Device: %s (sm_%d%d, %u SMs)\n", caps.name.c_str(), caps.sm_major, caps.sm_minor, caps.sm_count);
                test_capture_tap();
                test_quantize();
                test_linear_bf16();
                test_linear_mma();
                test_swiglu();
                test_rmsnorm();
                test_dyn_conv();
                test_rope_ring();
                test_gqa_attn();
                test_lm_head();
                test_selector();
                test_guards();
                test_lm_head_fp8();
                test_lm_head_nvfp4_scales();
                test_lm_head_edge_values();
                test_lm_head_guards_v25();
                test_dyn_conv_rmsnorm();
                test_coalesced_mma_v25();
                test_graph();
                {
                    // 21 qw4_dflash_exact.cu kernels + 4 qw4_dfm_mma_kernel + 2 qw4_dfm_coalesced_nvfp4_kernel.
                    section("kernel resource audit (LOCAL:0 / spill-free across all 27 qw4_df_* / qw4_dfm_* kernels)");
                    uint32_t max_lb = 1u, max_regs = 0u, nk = 0u;
                    const Status ka = qw4_df_kernel_attrs_for_test(&max_lb, &max_regs, &nk);
                    report(ka.ok() && nk == 27u && max_lb == 0u && max_regs > 0u && max_regs <= 255u,
                           "all %u qw4_df_* / qw4_dfm_* kernels: max localSizeBytes = %u (== 0), max numRegs = %u (%s)",
                           nk, max_lb, max_regs, ka.message.c_str());
                }
                code = g_failures != 0 ? 1 : 0;
            }
            gpu.stream.reset();
        }
        gpu.dev.reset();
        g_gpu = nullptr;
    }
    print_summary();
    std::printf("%s\n", code == 0 ? "ALL PASS" : (code == 77 ? "SKIP (no CUDA device)" : "FAILED"));
    return code;
}
