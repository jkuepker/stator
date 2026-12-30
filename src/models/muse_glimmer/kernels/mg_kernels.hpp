#pragma once

// src/models/muse_glimmer/kernels/mg_kernels.hpp — Muse-Glimmer-1.5-30B-NVFP4 kernel launch contracts (sm_121a).
//
// Authoritative math: docs/plans/2026-12-18-muse-glimmer-15-contract.md. Every __global__ kernel behind these
// launchers carries the `mg_` prefix (scripts/check_kernel_prefixes.sh). SM121 has NO tcgen05 / TMEM: warp-level
// `mma.sync` (BF16 m16n8k16) + cp.async only.
//
// Implemented by
//   * mg_exact.cu  (IEEE-strict, NO --use_fast_math, NO __expf / __tanhf / rsqrtf / --ftz): embedding, norms, QK norm +
//                  RoPE, SWA ring / paged KV writes, decode / verify attention, attention gate, SwiGLU, NVFP4 GEMV,
//                  softcap, argmax, residual add, test-only resource audit.
//   * mg_mma.cu    (fast-math TU permitted by contract §6): NVFP4 -> BF16 dequant + cuBLASLt prefill GEMM, BF16
//                  warp-MMA flash prefill attention (SWA ring + paged full), W4A16 warp-MMA decode / verify GEMV
//                  (mg_nvfp4_w4a16_r16_mma, rows-exact; explicit non-ftz RN epilogue).
//
// PURE C++20 header (ZERO <cuda_runtime.h>, ZERO CUDA vector / bf16 types) so host-only C++ tests can include it.
// `cudaStream_t` is forward-declared below exactly as CUDA's driver_types.h declares it (a legal identical redeclaration).
//
// -------------------------------------------------------------------------------------------------------------------
// Conventions (EVERY launcher)
// -------------------------------------------------------------------------------------------------------------------
//   * All tensor pointers are DEVICE (or unified) pointers, row-major, densely packed unless an `ld*` argument says
//     otherwise. BF16 = raw uint16 bit patterns; E4M3 (float8_e4m3fn) and packed E2M1 = uint8. FP32 = float.
//     BF16 outputs are IEEE round-to-nearest-even of the FP32 value (NaN stays NaN, quietened).
//   * Strict primitives on *_exact paths (no fast math): correctly-rounded IEEE mul / add / fmaf / divide and
//     1.0f / sqrtf(.) (never rsqrtf / __fdividef); libdevice expf / tanhf (<= 2 ulp, NOT correctly rounded; never
//     __expf / __tanhf); RoPE sin / cos via the register-only mg_sincosf_bits_exact (same bits on host and device).
//     Reductions use a FIXED order that depends only on the reduced length (never on `rows`, grid size, or timing)
//     => the R-row result of row t is BITWISE identical to a 1-row call on that row (G0 rows-exact, device vs
//     device). Host-reference checks of expf / tanhf paths are ULP-tolerant; everything else is bitwise.
//   * CUDA-Graph capture safe: no host heap allocation on success, no cudaMalloc, no synchronisation, no host read of
//     device memory. Arguments are validated on the host BEFORE any launch; a rejected call returns
//     InvalidArgument / Unsupported and enqueues NOTHING. `rows == 0` is a no-op returning Ok. Launch failures return
//     ErrorCode::BackendError (cudaGetLastError message).
//   * One call == ONE sequence (decode R = 1, verify R = 2..16). Row limits are stated per launcher: the GEMV and
//     the decode attentions take R = 1..kMgMaxRows (16); launchers fed by MgStepMetaDev take R <= kMgMaxRows when
//     d_meta != nullptr and up to kMgMaxPrefillRows on the host-fallback path; meta-free row-wise kernels (embed,
//     norms, elementwise, softcap, argmax) and the prefill launchers take 1..kMgMaxPrefillRows rows.
//   * Per-row positions and attention extents come from a fixed-address DEVICE MgStepMetaDev (refreshed by ONE tiny
//     async H2D before cudaGraphLaunch; never dereferenced on the host). `d_meta == nullptr` => the explicit host
//     fallback `pos0` is used (row r: pos = pos0 + r, kv_len = pos0 + r + 1, hist_len = pos0, n_commit = rows). With
//     the same values, the device and host paths are BITWISE identical.
//   * Head geometry arguments are the per-rank LOCAL counts (TP=1: q_heads 32 / kv_heads 2; TP=2: 16 / 1).
//     head_dim must be 128 (kMgHeadDim); q_heads % kv_heads == 0.
// -------------------------------------------------------------------------------------------------------------------
// SWA ring protocol (ring_cap == window == 2048 is EXACT for every R, including speculative rejection)
// -------------------------------------------------------------------------------------------------------------------
//   The per-layer SWA ring holds ONLY committed positions [max(0, hist_len - ring_cap), hist_len) at slot
//   p % ring_cap. A step's own K / V rows are NEVER written to the ring before attention: mg_swa_attn_exact and
//   mg_prefill_swa_attn read keys p < hist_len from the ring and keys p >= hist_len from the step's contiguous K / V
//   buffer (step row p - hist_len). After attention (and, for spec verify, after acceptance), mg_swa_kv_write_exact
//   commits the first n_commit step rows. Writing step rows first would let row t's slot (pos0 + t) % 2048 overwrite
//   position pos0 + t - 2048, which row 0 (window [pos0 - 2047, pos0]) still needs; committing only accepted rows also
//   keeps rejected drafts from destroying history. Since ring and step buffers are both BF16, the keys read are the
//   same bits a 1-row decode would read => rows-exact. Order per SWA layer: qk_norm_rope -> swa_attn -> swa_kv_write.
//   Full (paged) layers have no clobbering: order is qk_norm_rope -> paged_kv_write -> full_attn (rejected drafts
//   leave stale slots beyond the committed length that are simply overwritten later).

#include "stator/types.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

// Identical redeclaration of CUDA's `typedef struct CUstream_st *cudaStream_t;` (driver_types.h).
struct CUstream_st;
typedef struct CUstream_st* cudaStream_t;

namespace stator::muse_glimmer::kernels {

// ---------------------------------------------------------------------------------------------------------------------
// Muse-Glimmer-1.5 geometry & math constants (contract §1). Kernels take dimensions as arguments; these are defaults.
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgNumLayers       = 52;
inline constexpr uint32_t kMgHiddenSize      = 6656;
inline constexpr uint32_t kMgInterSize       = 19968;
inline constexpr uint32_t kMgNumQHeads       = 32;
inline constexpr uint32_t kMgNumKvHeads      = 2;
inline constexpr uint32_t kMgHeadDim         = 128;
inline constexpr uint32_t kMgVocabSize       = 202048;
inline constexpr uint32_t kMgSlidingWindow   = 2048;    // inclusive window [pos - 2047, pos]
inline constexpr uint32_t kMgSwaRingCap      = 2048;    // == window (see SWA ring protocol)
inline constexpr float    kMgRopeTheta       = 500000.0f;
inline constexpr float    kMgRmsEps          = 1.0e-5f; // embed_norm, input_ln, pre_ff_ln, QK norm, final norm
inline constexpr float    kMgPostNormEps     = 1.0e-8f; // post_attention_layernorm, post_feedforward_layernorm
inline constexpr float    kMgQScale          = 3.87f;   // Q after weightless QK RMSNorm
inline constexpr float    kMgKScale          = 1.0f;
inline constexpr float    kMgSoftmaxScale    = 0.08838834764831845f;  // 1 / sqrt(128)
inline constexpr float    kMgOutputMult      = 0.19611613513818404f;  // 1 / sqrt(6656 / 256)
inline constexpr float    kMgLogitSoftcap    = 20.0f;
inline constexpr uint32_t kMgNvfp4Group      = 16;      // NVFP4_G16: one E4M3 block scale per 16 K elements

// Layer-type helpers: [SWA, SWA, SWA, Full] x 13. SWA layers use NeoX RoPE; Full layers are NoPE.
constexpr bool mg_layer_is_full(uint32_t layer) noexcept { return (layer % 4u) == 3u; }
constexpr bool mg_layer_uses_rope(uint32_t layer) noexcept { return !mg_layer_is_full(layer); }

// ---------------------------------------------------------------------------------------------------------------------
// Kernel limits
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kMgMaxRows          = 16;     // decode / verify rows per call (R = 1..16)
inline constexpr uint32_t kMgMaxPrefillRows   = 16384;  // T limit of one prefill launcher call / host-fallback write
inline constexpr uint32_t kMgMaxNormDim       = 8192;   // norm / embedding row length limit (row staged in SMEM)
inline constexpr uint32_t kMgAttnMaxSplits    = 32;     // decode attention split-KV limit
inline constexpr uint32_t kMgAttnMinSplitKeys = 256;    // keys per split floor (also the 1-split threshold)
inline constexpr uint32_t kMgAttnSplitAlign   = 64;     // split length granularity (keys)

// ---------------------------------------------------------------------------------------------------------------------
// Device step metadata (fixed device address; one async H2D per step => graph replay == eager, zero recapture)
// ---------------------------------------------------------------------------------------------------------------------
struct MgStepMetaDev {
    int32_t hist_len;            // positions already committed to this sequence's KV caches before this step
    int32_t n_commit;            // SWA ring rows to commit (mg_swa_kv_write_exact), clamped on device to [0, rows]
    int32_t reserved[2];         // not read by any kernel (zero it)
    int32_t pos[kMgMaxRows];     // absolute position of row r: RoPE angle + paged-KV write slot; < 0 => padding row
    int32_t kv_len[kMgMaxRows];  // attention extent of row r: keys [lo, kv_len[r]) (causal: pos[r] + 1); <= 0 => the
                                 // row's attention output is written as +0.0 BF16
};
static_assert(sizeof(MgStepMetaDev) == 144u, "MgStepMetaDev is 144 bytes");
static_assert(offsetof(MgStepMetaDev, hist_len) == 0u && offsetof(MgStepMetaDev, n_commit) == 4u &&
                  offsetof(MgStepMetaDev, pos) == 16u && offsetof(MgStepMetaDev, kv_len) == 80u,
              "MgStepMetaDev layout is pinned");
static_assert(std::is_trivially_copyable_v<MgStepMetaDev> && std::is_standard_layout_v<MgStepMetaDev>,
              "MgStepMetaDev must be a POD");

// ---------------------------------------------------------------------------------------------------------------------
// Weight / KV views (POD, device pointers; never dereferenced on the host)
// ---------------------------------------------------------------------------------------------------------------------
// ModelOpt NVFP4_G16 matrix [n, k] (k % 16 == 0):
//   w       U8   [n, k / 2]  : element k at nibble k (low nibble = even k, high nibble = odd k), E2M1 sign-magnitude
//                              LUT {0, .5, 1, 1.5, 2, 3, 4, 6, -0, -.5, -1, -1.5, -2, -3, -4, -6}
//   s_block E4M3 [n, k / 16] : weight_scale (float8_e4m3fn; NaN codes 0x7F / 0xFF decode to NaN)
//   scalar_scale (F32)       : weight_scale_2 (StatorTensorDesc::scalar_scale), host value
//   W[n, k] = (e2m1(w[n, k]) * e4m3(s_block[n, k / 16])) * scalar_scale. The parenthesised product is EXACT in FP32
//   and in BF16 (<= 6 significant bits, |.| in [2^-10, 2688]); scalar_scale is applied ONCE per output (GEMV epilogue
//   / cuBLASLt alpha), so the decode GEMV and the prefill GEMM share a single scalar rounding point.
struct MgNvfp4Weight {
    const uint8_t* w            = nullptr;
    const uint8_t* s_block      = nullptr;
    float          scalar_scale = 1.0f;
    uint32_t       n            = 0;  // output rows (N)
    uint32_t       k            = 0;  // input columns (K), % 16 == 0
};
static_assert(std::is_trivially_copyable_v<MgNvfp4Weight>, "MgNvfp4Weight must be trivially copyable");

// One Full layer's paged KV pool + the sequence's block table. Pool layout (token-major inside a page):
//   KVDtype::BF16          : k_pool / v_pool BF16 [num_pages, page_tokens, kv_heads, 128]; k_scale / v_scale unused
//                            (must be nullptr).
//   KVDtype::FP4_E2M1_G16  : (HOOK — reserved ABI, launchers currently return ErrorCode::Unsupported)
//                            k_pool / v_pool U8 [num_pages, page_tokens, kv_heads, 64] (low nibble = even d),
//                            k_scale / v_scale E4M3 [num_pages, page_tokens, kv_heads, 8] (one per 16 elements).
//   Other KVDtypes => Unsupported.
// Position p lives in page block_table[p / page_tokens], token slot p % page_tokens. block_table I32 [max_blocks].
// Device guards: a page index >= max_blocks or a table entry outside [0, num_pages) => that write is skipped / that key
// is masked (attention), never an out-of-bounds access.
struct MgPagedKv {
    void*          k_pool      = nullptr;
    void*          v_pool      = nullptr;
    uint8_t*       k_scale     = nullptr;
    uint8_t*       v_scale     = nullptr;
    const int32_t* block_table = nullptr;
    uint32_t       page_tokens = 0;  // > 0
    uint32_t       num_pages   = 0;  // pool capacity (pages)
    uint32_t       max_blocks  = 0;  // block_table length
    KVDtype        kv_dtype    = KVDtype::BF16;
};
static_assert(std::is_trivially_copyable_v<MgPagedKv>, "MgPagedKv must be trivially copyable");

// ---------------------------------------------------------------------------------------------------------------------
// Pure helpers (constexpr: shared by host launchers, device kernels via --expt-relaxed-constexpr, and tests)
// ---------------------------------------------------------------------------------------------------------------------
// E2M1 nibble -> value (sign-magnitude; code 8 is -0.0f). Register-only (no indexed table => LOCAL:0 on device).
constexpr float mg_e2m1_value(uint32_t code) noexcept {
    const uint32_t c = code & 7u;
    const float    m = c < 4u ? float(c) * 0.5f : (c < 6u ? float(c - 2u) : (c == 6u ? 4.0f : 6.0f));
    return (code & 8u) ? -m : m;
}
// float8_e4m3fn byte -> exact FP32 value (bias 7, subnormals 2^-9 * m, 0x7F / 0xFF => NaN, no infinities).
constexpr float mg_e4m3_value(uint8_t b) noexcept {
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 7u;
    float          v = 0.0f;
    if (e == 0xFu && m == 7u) {
        v = std::numeric_limits<float>::quiet_NaN();
    } else if (e == 0u) {
        v = float(m) * 0.001953125f;  // m * 2^-9
    } else {
        float p = 1.0f;  // 2^(e - 7) without ldexp (constexpr-friendly)
        for (uint32_t i = e; i < 7u; ++i) p *= 0.5f;
        for (uint32_t i = 7u; i < e; ++i) p *= 2.0f;
        v = (1.0f + float(m) * 0.125f) * p;
    }
    return (b & 0x80u) ? -v : v;
}
// SWA ring slot of absolute position p.
constexpr uint32_t mg_ring_slot(uint32_t pos, uint32_t ring_cap) noexcept { return ring_cap == 0u ? 0u : pos % ring_cap; }
// Lowest key position visible to a row with attention extent kv_len under window `window` (0 => full causal).
constexpr int32_t mg_attn_key_lo(int32_t kv_len, uint32_t window) noexcept {
    if (window == 0u || kv_len <= static_cast<int32_t>(window)) return 0;
    return kv_len - static_cast<int32_t>(window);
}
// Decode / verify split-KV count for n_keys visible keys (a pure function of n_keys => rows-exact):
//   n_keys <= kMgAttnMinSplitKeys => 1; else min(kMgAttnMaxSplits, ceil(n_keys / kMgAttnMinSplitKeys)).
constexpr uint32_t mg_attn_num_splits(uint32_t n_keys) noexcept {
    if (n_keys <= kMgAttnMinSplitKeys) return 1u;
    const uint32_t s = (n_keys + kMgAttnMinSplitKeys - 1u) / kMgAttnMinSplitKeys;
    return s > kMgAttnMaxSplits ? kMgAttnMaxSplits : s;
}
// Keys per split (multiple of kMgAttnSplitAlign): split j covers [lo + j * len, min(lo + (j + 1) * len, kv_len)).
constexpr uint32_t mg_attn_split_len(uint32_t n_keys) noexcept {
    const uint32_t s   = mg_attn_num_splits(n_keys);
    const uint32_t raw = (n_keys + s - 1u) / s;
    return ((raw + kMgAttnSplitAlign - 1u) / kMgAttnSplitAlign) * kMgAttnSplitAlign;
}
// Decode attention split workspace: [rows][q_heads][kMgAttnMaxSplits] x (m, l, o[head_dim]) FP32.
constexpr uint64_t mg_attn_partial_bytes(uint32_t rows, uint32_t q_heads, uint32_t head_dim) noexcept {
    return 4ull * rows * q_heads * kMgAttnMaxSplits * (2ull + head_dim);
}
// Strict total order for argmax: larger value first, exact ties -> smaller (global) id first. NaN is never "better".
constexpr bool mg_argmax_better(float va, int32_t ia, float vb, int32_t ib) noexcept {
    return va > vb || (va == vb && ia < ib);
}
// RoPE inverse-frequency table (HOST, fills `out[0 .. head_dim / 2)`): out[i] = float(1.0 / pow(double(theta),
// double(2 i) / double(head_dim))) — computed in FP64 and rounded ONCE (deterministic across libms, <= 0.5 ulp of
// the exact value). Upload once at engine init; mg_qk_norm_rope_exact reads it from device memory.
inline void mg_rope_inv_freq_host(float theta, uint32_t head_dim, float* out) noexcept {
    for (uint32_t i = 0; 2u * i < head_dim; ++i) {
        out[i] = static_cast<float>(1.0 / std::pow(static_cast<double>(theta),
                                                   static_cast<double>(2u * i) / static_cast<double>(head_dim)));
    }
}

// Register-only IEEE-754 single-precision (sin, cos) pair (STACK:0 LOCAL:0 on sm_121a; == the stator qw4 helper,
// copied under the mg_ prefix for family isolation). libdevice sinf / cosf embed a dynamically indexed local array in
// their Payne-Hanek slow path (|x| >= 105615), which RoPE reaches at 1M positions (angle = pos * inv_freq[0] = pos).
//   |x| < 2^-12 : sin = x (keeps +-0), cos = 1;  |x| < 65536 : 3-part FP64 Cody-Waite reduction;
//   |x| >= 65536: register-selected 192-bit Payne-Hanek over 2/pi;  [-pi/4, pi/4]: FP64 Horner rounded once to FP32
//   (<= 1 ulp over all finite floats). Caller passes float_bits = bit_cast<uint32_t>(x) (__float_as_uint on device).
constexpr void mg_sincosf_bits_exact(float x, uint32_t u, float* out_sin, float* out_cos) noexcept {
    const bool     neg = (u >> 31) != 0u;
    const uint32_t ua  = u & 0x7FFFFFFFu;
    if (ua >= 0x7F800000u) {  // +-Inf or NaN -> quiet NaN
        *out_sin = x - x;
        *out_cos = x - x;
        return;
    }
    if (ua < 0x39800000u) {  // |x| < 2^-12 (incl. +-0 and subnormals)
        *out_sin = x;
        *out_cos = 1.0f;
        return;
    }
    const double ax = neg ? -double(x) : double(x);
    double       r  = 0.0;
    uint32_t     qm = 0u;
    if (ua < 0x47800000u) {  // |x| < 65536.0f: |q| <= 41722, P1 (27 bits) & P2 (25 bits) => q*P1, q*P2 exact in FP64
        const int64_t    q       = static_cast<int64_t>(ax * 0.63661977236758134308 + 0.5);
        const double     qd      = static_cast<double>(q);
        constexpr double kPio2_1 = 0x1.921fb54p+0;
        constexpr double kPio2_2 = 0x1.10b461p-30;
        constexpr double kPio2_3 = 0x1.a62633145c06ep-58;
        r  = ((ax - qd * kPio2_1) - qd * kPio2_2) - qd * kPio2_3;
        qm = static_cast<uint32_t>(q) & 3u;
    } else {
        // |x| >= 65536.0f: kp = (ua >> 23) - 118 in [25, 136]; 2/pi = sum_i kW[i + 1] * 2^(-32 (i + 1)).
        constexpr uint32_t kW0 = 0x00000000u, kW1 = 0xA2F9836Eu, kW2 = 0x4E441529u, kW3 = 0xFC2757D1u;
        constexpr uint32_t kW4 = 0xF534DDC0u, kW5 = 0xDB629599u, kW6 = 0x3C439041u, kW7 = 0xFE5163ABu;
        constexpr uint32_t kW8 = 0xDEBBC561u;
        const uint32_t     kp  = (ua >> 23) - 118u;
        const uint64_t     m   = uint64_t(ua & 0x007FFFFFu) | 0x00800000ULL;
        const uint32_t     idx = kp >> 5;   // 0..4
        const uint32_t     sh  = kp & 31u;  // 0..31
        const uint32_t wp    = (idx == 0u) ? 0u : (idx == 1u ? kW0 : (idx == 2u ? kW1 : (idx == 3u ? kW2 : kW3)));
        const uint32_t w0    = (idx == 0u) ? kW0 : (idx == 1u ? kW1 : (idx == 2u ? kW2 : (idx == 3u ? kW3 : kW4)));
        const uint32_t w1    = (idx == 0u) ? kW1 : (idx == 1u ? kW2 : (idx == 2u ? kW3 : (idx == 3u ? kW4 : kW5)));
        const uint32_t w2    = (idx == 0u) ? kW2 : (idx == 1u ? kW3 : (idx == 2u ? kW4 : (idx == 3u ? kW5 : kW6)));
        const uint32_t w3    = (idx == 0u) ? kW3 : (idx == 1u ? kW4 : (idx == 2u ? kW5 : (idx == 3u ? kW6 : kW7)));
        const uint32_t w4    = (idx == 0u) ? kW4 : (idx == 1u ? kW5 : (idx == 2u ? kW6 : (idx == 3u ? kW7 : kW8)));
        const uint64_t p4    = m * uint64_t(w4);
        const uint64_t p3    = m * uint64_t(w3) + (p4 >> 32);
        const uint64_t p2    = m * uint64_t(w2) + (p3 >> 32);
        const uint64_t p1    = m * uint64_t(w1) + (p2 >> 32);
        const uint64_t p0    = m * uint64_t(w0) + (p1 >> 32);
        const uint64_t pp    = (m * uint64_t(wp) + (p0 >> 32)) & 0xFFFFFFFFULL;
        const uint64_t top64 = (pp << 32) | (p0 & 0xFFFFFFFFULL);
        const uint64_t mid64 = ((p1 & 0xFFFFFFFFULL) << 32) | (p2 & 0xFFFFFFFFULL);
        const uint32_t b     = 32u - sh;  // [1, 32] => every 64-bit shift below is < 64
        const uint64_t mask  = (uint64_t(1) << b) - 1ULL;
        uint64_t       q_raw = top64 >> b;
        const uint64_t frac  = ((top64 & mask) << (64u - b)) | (mid64 >> b);
        if (frac >= 0x8000000000000000ULL) ++q_raw;
        const int64_t sfrac = static_cast<int64_t>(frac);  // two's-complement wrap == frac - 2^64 when rounded up
        qm = static_cast<uint32_t>(q_raw) & 3u;
        r  = static_cast<double>(sfrac) * 8.51530395021638647334e-20;  // (pi / 2) * 2^-64
    }
    const double r2 = r * r;
    const double sp = r * (1.0 + r2 * (-1.66666666666666657415e-01 +
                                       r2 * (8.33333333333333321769e-03 +
                                             r2 * (-1.98412698412698412525e-04 +
                                                   r2 * (2.75573192239858925156e-06 - r2 * 2.50521083854417202246e-08)))));
    const double cp = 1.0 + r2 * (-0.5 + r2 * (4.16666666666666643537e-02 +
                                               r2 * (-1.38888888888888894195e-03 +
                                                     r2 * (2.48015873015873015664e-05 - r2 * 2.75573192239858882763e-07))));
    double sv = 0.0, cv = 0.0;
    if (qm == 0u) {
        sv = sp;
        cv = cp;
    } else if (qm == 1u) {
        sv = cp;
        cv = -sp;
    } else if (qm == 2u) {
        sv = -sp;
        cv = -cp;
    } else {
        sv = -cp;
        cv = sp;
    }
    *out_sin = static_cast<float>(neg ? -sv : sv);
    *out_cos = static_cast<float>(cv);
}

// Prefill GEMM BF16 weight scratch for an N tile of n_tile rows: n_tile * k * 2 bytes.
constexpr uint64_t mg_nvfp4_gemm_prefill_scratch_bytes(uint32_t n_tile, uint32_t k) noexcept {
    return 2ull * n_tile * k;
}

// =====================================================================================================================
// 1. Embedding & norms (mg_exact.cu)
// =====================================================================================================================

// NVFP4_G16 embedding gather (optionally vocab-sharded) + optional weightless embed_norm:
//   local = tokens[r] - vocab_offset; local outside [0, embed.n) (or tokens[r] < 0) => out row = +0.0 BF16, no norm.
//   e_k   = bf16((e2m1 * e4m3) * embed.scalar_scale)                     (HF BF16 embedding output)
//   apply_embed_norm (target model, MuseGlimmerTextNormedEmbedding):
//         out[r, k] = bf16(float(e_k) * (1.0f / sqrtf(mean_k(float(e)^2) + eps)))   (weightless RMSNorm)
//   !apply_embed_norm (DFlash-2 drafter reuses the RAW target embedding): out[r, k] = e_k.
//   tokens_i32: DEVICE I32 [rows] (graph-friendly). out_bf16 [rows, embed.k]. embed.k <= kMgMaxNormDim,
//   rows <= kMgMaxPrefillRows.
//   A zero out-of-shard row stays zero after norm, so TP vocab-sharded rows can be summed by AllReduce.
Status mg_embed_nvfp4_exact(cudaStream_t stream, const int32_t* tokens_i32, const MgNvfp4Weight& embed,
                            uint16_t* out_bf16, uint32_t rows, int32_t vocab_offset = 0,
                            bool apply_embed_norm = true, float eps = kMgRmsEps);

// Centered (Gemma-style) RMSNorm: out[r, d] = bf16((float(x) * (1.0f / sqrtf(mean(float(x)^2) + eps))) * (1.0f + float(w))).
//   x_bf16 [rows, dim], w_bf16 [dim], out_bf16 [rows, dim] (may alias x). dim <= kMgMaxNormDim, rows <= kMgMaxPrefillRows.
//   eps = kMgRmsEps (input_layernorm / pre_feedforward_layernorm) or kMgPostNormEps (post_* layernorms).
Status mg_centered_rmsnorm_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16,
                                 uint16_t* out_bf16, uint32_t rows, uint32_t dim, float eps);

// Post-sublayer residual: n = bf16(CenteredRMSNorm(x, w, eps)), h_inout[r, d] = bf16(float(h) + float(n)).
//   BITWISE identical to mg_centered_rmsnorm_exact(x -> n) followed by mg_residual_add_exact(h, n -> h) (two RNE
//   roundings, == HF eager `residual + post_norm(out)` in BF16).
//   x: BF16 (x_dtype == DType::BF16) or FP32 (DType::F32, e.g. a TP=2 FP32 AllReduce sum) [rows, dim]; FP32 x is read
//   as-is (no BF16 pre-rounding). Other dtypes => Unsupported.
//   Optional fused next norm (next_w_bf16 != nullptr): next_out[r, d] = the next consumer's norm of the BF16 h_inout,
//   centered ((1 + w), next_centered == true: next input / pre_feedforward layernorm) or standard (x * w,
//   next_centered == false: final model.norm), with next_eps — BITWISE identical to the unfused norm launch.
//   next_out may not alias h_inout or x. dim <= kMgMaxNormDim, rows <= kMgMaxPrefillRows.
Status mg_centered_rmsnorm_res_add_exact(cudaStream_t stream, const void* x, DType x_dtype, const uint16_t* w_bf16,
                                         uint16_t* h_inout_bf16, uint32_t rows, uint32_t dim, float eps,
                                         const uint16_t* next_w_bf16 = nullptr, uint16_t* next_out_bf16 = nullptr,
                                         float next_eps = kMgRmsEps, bool next_centered = true);

// Standard RMSNorm (final model.language_model.norm — `x * w`, NOT `1 + w`):
//   out[r, d] = bf16((float(x) * (1.0f / sqrtf(mean(float(x)^2) + eps))) * float(w)). Same limits / aliasing as above.
Status mg_rmsnorm_exact(cudaStream_t stream, const uint16_t* x_bf16, const uint16_t* w_bf16, uint16_t* out_bf16,
                        uint32_t rows, uint32_t dim, float eps = kMgRmsEps);

// =====================================================================================================================
// 2. QK norm + RoPE, KV writes, attention (mg_exact.cu)
// =====================================================================================================================

// Weightless per-head QK RMSNorm + scale + optional NeoX (rotate_half) RoPE, FP32 internally, ONE BF16 rounding:
//   per head h: xn = float(x) * (1.0f / sqrtf(mean_d(float(x)^2) + eps)); xs = xn * scale (q_scale for Q, k_scale K);
//   apply_rope (SWA layers): pos = d_meta ? d_meta->pos[r] : pos0 + r (pos < 0 => treated as 0 — padding row),
//     inv_freq_f32: DEVICE F32 [64] filled once by mg_rope_inv_freq_host(kMgRopeTheta, 128, .) (theta 500000),
//     ang = float(pos) * inv_freq[i] (one FP32 RNE multiply), (s, c) = mg_sincosf_bits_exact(ang),
//     y_i = xs_i * c - xs_{i+64} * s,  y_{i+64} = xs_{i+64} * c + xs_i * s   (i < 64; plain FP32 mul then add/sub).
//   !apply_rope (Full layers, NoPE): y = xs; inv_freq_f32 is not read (may be nullptr).
//   q_in [rows, q_heads * 128] -> q_out, k_in [rows, kv_heads * 128] -> k_out (out may alias in). V is untouched.
//   rows <= kMgMaxRows when d_meta != nullptr, else <= kMgMaxPrefillRows (prefill chunk).
Status mg_qk_norm_rope_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                             uint16_t* q_out_bf16, uint16_t* k_out_bf16, const float* inv_freq_f32, uint32_t rows,
                             uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta,
                             int32_t pos0, bool apply_rope, float q_scale = kMgQScale, float k_scale = kMgKScale,
                             float eps = kMgRmsEps);

// Same contract and BITWISE the same outputs as mg_qk_norm_rope_exact, one CTA per row (sincos once per row instead of
// once per head). Used for prefill chunks; STATOR_NO_MG_W10_ROPE_FUSE=1 routes prefill back to the per-head kernel.
Status mg_qk_norm_rope_rows_exact(cudaStream_t stream, const uint16_t* q_in_bf16, const uint16_t* k_in_bf16,
                                  uint16_t* q_out_bf16, uint16_t* k_out_bf16, const float* inv_freq_f32, uint32_t rows,
                                  uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta,
                                  int32_t pos0, bool apply_rope, float q_scale = kMgQScale, float k_scale = kMgKScale,
                                  float eps = kMgRmsEps);

// SWA ring COMMIT (run AFTER mg_swa_attn_exact / mg_prefill_swa_attn of the same rows — see SWA ring protocol):
//   n    = d_meta ? clamp(d_meta->n_commit, 0, rows) : rows;  base = d_meta ? d_meta->hist_len : pos0  (base >= 0,
//          else nothing is written);
//   for r in [max(0, n - ring_cap), n): k_ring[(base + r) % ring_cap, :] = k_step[r, :], v likewise (raw BF16 copy;
//   rows that a later row of the same call would overwrite are skipped => race-free for n > ring_cap).
//   k_step / v_step BF16 [rows, kv_heads * 128]; k_ring / v_ring BF16 [ring_cap, kv_heads * 128].
//   rows <= kMgMaxRows when d_meta != nullptr, else <= kMgMaxPrefillRows (prefill chunk commit). ring_cap >= 1.
Status mg_swa_kv_write_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                             uint16_t* k_ring_bf16, uint16_t* v_ring_bf16, uint32_t rows, uint32_t kv_heads,
                             uint32_t head_dim, uint32_t ring_cap, const MgStepMetaDev* d_meta, int32_t pos0);

// Decode / verify sliding-window GQA attention (BF16 KV, head_dim 128):
//   hist = d_meta ? hist_len : pos0;  row r: kv_len = d_meta ? kv_len[r] : pos0 + r + 1, clamped on device to
//   <= hist + rows; lo = max(mg_attn_key_lo(kv_len, window), hist - ring_cap, 0). Keys p in [lo, kv_len):
//   p < hist => k_ring / v_ring slot p % ring_cap; p >= hist => k_step / v_step row p - hist (the step's rows hold
//   positions hist .. hist + rows - 1). kv_len <= lo => out row = +0.0.
//   q head h uses kv head h / (q_heads / kv_heads). s = (q . k) * softmax_scale (FP32), softmax with running max and
//   libdevice expf (never __expf), o = sum p v / sum p; out [rows, q_heads * 128] = bf16(o).
//   Split-KV: when partial_f32 != nullptr (>= mg_attn_partial_bytes(rows, q_heads, head_dim) bytes), each row is split
//   into mg_attn_num_splits(kv_len - lo) chunks of mg_attn_split_len(.) keys, combined in split order; nullptr =>
//   1 split. Both modes are rows-exact; they differ from EACH OTHER in the last bits (all R must use the same mode).
//   ring_cap >= window. window = 2048 (contract), 0 => unbounded (still limited by the ring).
Status mg_swa_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_step_bf16,
                         const uint16_t* v_step_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                         uint16_t* out_bf16, float* partial_f32, uint64_t partial_bytes, uint32_t rows,
                         uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window,
                         const MgStepMetaDev* d_meta, int32_t pos0, float softmax_scale = kMgSoftmaxScale);

// Paged KV write (Full layers; run BEFORE mg_full_attn_exact / mg_prefill_full_attn):
//   row r: pos = d_meta ? d_meta->pos[r] : pos0 + r; pos < 0 => row skipped. Writes k_step[r] / v_step[r]
//   ([kv_heads * 128] BF16) to page kv.block_table[pos / page_tokens], slot pos % page_tokens (MgPagedKv layout,
//   device-guarded). BF16 pool: raw copy. FP4_E2M1_G16: reserved hook (Unsupported).
//   rows <= kMgMaxRows when d_meta != nullptr, else <= kMgMaxPrefillRows.
Status mg_paged_kv_write_exact(cudaStream_t stream, const uint16_t* k_step_bf16, const uint16_t* v_step_bf16,
                               const MgPagedKv& kv, uint32_t rows, uint32_t kv_heads, uint32_t head_dim,
                               const MgStepMetaDev* d_meta, int32_t pos0);

// Decode / verify full causal GQA attention over the paged pool (NoPE layers):
//   row r: kv_len = d_meta ? kv_len[r] : pos0 + r + 1 (clamped on device to <= max_blocks * page_tokens); keys
//   [0, kv_len) gathered through kv.block_table (the step's own rows must already be written). Math, split-KV
//   (partial_f32 / partial_bytes, lo = 0) and rows-exactness exactly as mg_swa_attn_exact. BF16 pool only
//   (FP4_E2M1_G16 => Unsupported hook).
Status mg_full_attn_exact(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv, uint16_t* out_bf16,
                          float* partial_f32, uint64_t partial_bytes, uint32_t rows, uint32_t q_heads,
                          uint32_t kv_heads, uint32_t head_dim, const MgStepMetaDev* d_meta, int32_t pos0,
                          float softmax_scale = kMgSoftmaxScale);

// Gated attention output: out[r, i] = bf16(float(attn[r, i]) * (1.0f / (1.0f + expf(-float(gate[r, i]))))).
//   attn / gate / out BF16 [rows, dim] (dim = q_heads * 128); out may alias attn or gate. rows <= kMgMaxPrefillRows.
Status mg_attn_gate_exact(cudaStream_t stream, const uint16_t* attn_bf16, const uint16_t* gate_bf16,
                          uint16_t* out_bf16, uint32_t rows, uint32_t dim);

// =====================================================================================================================
// 3. MLP, GEMV, logits (mg_exact.cu)
// =====================================================================================================================

// SwiGLU: out[r, i] = bf16((g * (1.0f / (1.0f + expf(-g)))) * u), g = float(gate[r, i]), u = float(up[r, i])
//   (FP32, ONE rounding). gate / up / out BF16 [rows, inter_dim]; out may alias gate or up. rows <= kMgMaxPrefillRows.
Status mg_swiglu_exact(cudaStream_t stream, const uint16_t* gate_bf16, const uint16_t* up_bf16, uint16_t* out_bf16,
                       uint32_t rows, uint32_t inter_dim);

// Rows-exact NVFP4_G16 GEMV (W4A16 decode / verify, lm_head shard):
//   acc[r, n] = sum_k float(x[r, k]) * (e2m1(w[n, k]) * e4m3(s_block[n, k / 16]))  (FP32 fmaf, fixed per-(n, K)
//   lane-strided order + fixed warp tree: identical for every R), y = acc * w.scalar_scale.
//   out[r * ldo + n] = bf16(y) (out_dtype == DType::BF16) or y (DType::F32); ldo == 0 => w.n. Other dtypes =>
//   Unsupported. x_bf16 [rows, w.k] (16-byte aligned rows), rows 1..kMgMaxRows; w.k % 16 == 0; out must not alias x.
//   The optional ModelOpt `input_scale` (W4A4) is NOT applied (W4A16 contract).
Status mg_nvfp4_gemv_exact(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                           DType out_dtype, uint32_t rows, uint32_t ldo = 0);

// ---------------------------------------------------------------------------------------------------------------------
// W4A16 warp-MMA NVFP4 GEMV (mg_mma.cu): decode / verify linear with `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.
// f32` (NO tcgen05 / TMEM; sm_80+ PTX, built for sm_121a). Rollback: STATOR_NO_MG_W4A16_MMA=1 (engine + drafter) or
// strict_rows_exact (engine) select mg_nvfp4_gemv_exact.
//   B = e2m1(w[n, k]) * e4m3(s_block[n, k / 16]) decoded in registers to BF16 — EXACT (<= 6 significant bits,
//   |.| in [2^-10, 2688] or 0 / NaN); A = x rows (BF16, rows >= R are +0.0 and never read); FP32 MMA accumulation;
//   y = acc * w.scalar_scale (one IEEE RN multiply, non-ftz); out[r * ldo + n] = bf16(y) (BF16, RNE) or y (F32).
//   Rows-exact (G0 / G1): output row r depends only on x row r, the weights and (N, K) — the K split, the K order
//   inside every MMA and the fixed intra-CTA warp reduction ((p0 + p1) + p2) + ... are selected by (N, K) alone, never
//   by `rows`; the MMA computes every D row from its own A row => an R-row call (R = 1..16) is BITWISE identical to R
//   one-row calls. Rows > 16 are processed in independent 16-row chunks (same per-row bits). NOT bitwise equal to
//   mg_nvfp4_gemv_exact (different FP32 summation order / tensor-core accumulation): use ONE of the two for every R of
//   a model (G1 T = 0 spec off == on), as mg_nvfp4_gemv_or_mma does.
//   Requirements (else Unsupported => use mg_nvfp4_gemv_exact, see mg_nvfp4_w4a16_r16_mma_eligible): w.k % 32 == 0,
//   x 16-byte aligned with ldx % 8 == 0, w.w 16-byte aligned, w.s_block 2-byte aligned. ldx == 0 => w.k (>= w.k
//   otherwise); ldo == 0 => w.n (>= w.n otherwise; columns [w.n, ldo) are never written). out must not alias x.
//   Zero global scratch, no atomics, CUDA-graph capture safe, STACK:0 LOCAL:0 (mg_kernel_attrs_for_test).
Status mg_nvfp4_w4a16_r16_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                              DType out_dtype, uint32_t rows, uint32_t ldo = 0, uint32_t ldx = 0);

// Host predicate of the mg_nvfp4_w4a16_r16_mma shape / alignment requirements (independent of `rows`).
inline bool mg_nvfp4_w4a16_r16_mma_eligible(const uint16_t* x_bf16, const MgNvfp4Weight& w, uint32_t ldx = 0) noexcept {
    const uint32_t  lx = ldx == 0u ? w.k : ldx;
    const uintptr_t xa = reinterpret_cast<uintptr_t>(x_bf16);
    const uintptr_t wa = reinterpret_cast<uintptr_t>(w.w);
    const uintptr_t sa = reinterpret_cast<uintptr_t>(w.s_block);
    return w.k != 0u && w.k % 32u == 0u && lx >= w.k && lx % 8u == 0u && (xa & 15u) == 0u && (wa & 15u) == 0u &&
           (sa & 1u) == 0u;
}

// Decode / verify linear dispatch: use_mma && mg_nvfp4_w4a16_r16_mma_eligible(x, w) => mg_nvfp4_w4a16_r16_mma, else
// mg_nvfp4_gemv_exact. The choice never depends on `rows` (callers compute use_mma ONCE at init from
// strict_rows_exact / STATOR_NO_MG_W4A16_MMA; no getenv in the hot path), so every R of a call site takes the same
// kernel and the same per-row bits.
Status mg_nvfp4_gemv_or_mma(cudaStream_t stream, const uint16_t* x_bf16, const MgNvfp4Weight& w, void* out,
                            DType out_dtype, uint32_t rows, bool use_mma, uint32_t ldo = 0);

// Rollback environment flag of the W4A16 MMA linear (any value but "" / "0" disables it).
inline constexpr const char* kMgNoW4a16MmaEnv = "STATOR_NO_MG_W4A16_MMA";

// Final logit softcap (contract §3.3): out[r, v] = cap * tanhf((x * mult) / cap), x = float(logits[r, v]) (IEEE mul,
//   IEEE divide — NOT a multiply by 1/cap — and libdevice tanhf, never __tanhf). in_dtype BF16 or F32 [rows, vocab_local];
//   out_f32 [rows, vocab_local] (may alias an F32 input), rows <= kMgMaxPrefillRows. Required before T > 0 sampling / prompt_logprobs; T = 0
//   argmax may skip it (strictly monotonic).
Status mg_logit_softcap_exact(cudaStream_t stream, const void* logits_in, DType in_dtype, float* out_f32,
                              uint32_t rows, uint32_t vocab_local, float mult = kMgOutputMult,
                              float cap = kMgLogitSoftcap);

// Per-row argmax over a (possibly vocab-sharded) logit row: out_ids[r] = vocab_offset + argmax_v logits[r, v] under
//   mg_argmax_better (lowest id on exact ties; NaN ignored; -0.0 == +0.0), out_vals_f32[r] = the winning value
//   (optional, nullptr => not written; for the TP=2 cross-shard merge with the same order). An all-NaN row =>
//   id vocab_offset, value NaN. logits BF16 or F32 [rows, ld] (ld == 0 => vocab_local), rows <= kMgMaxPrefillRows.
Status mg_argmax_exact(cudaStream_t stream, const void* logits, DType dtype, int32_t* out_ids_i32,
                       float* out_vals_f32, uint32_t rows, uint32_t vocab_local, int32_t vocab_offset = 0,
                       uint32_t ld = 0);

// Residual add: out[r, d] = bf16(float(a[r, d]) + float(b[r, d])). a BF16, b BF16 or F32 (b_dtype) [rows, dim];
//   out BF16 may alias a or (a BF16) b. rows <= kMgMaxPrefillRows.
Status mg_residual_add_exact(cudaStream_t stream, const uint16_t* a_bf16, const void* b, DType b_dtype,
                             uint16_t* out_bf16, uint32_t rows, uint32_t dim);

// Test-only resource audit over EVERY instantiated mg_* kernel in mg_exact.cu and mg_mma.cu (cudaFuncGetAttributes):
//   max localSizeBytes (must be 0 => spill-free), max numRegs, number of kernels inspected.
Status mg_kernel_attrs_for_test(uint32_t* max_local_bytes, uint32_t* max_regs, uint32_t* num_kernels);

// =====================================================================================================================
// 4. Prefill (mg_mma.cu — fast-math TU, tolerance-checked against the exact paths, NOT bitwise)
// =====================================================================================================================

// NVFP4 prefill GEMM: out = w.scalar_scale * (x @ Wq^T), Wq[n, k] = e2m1 * e4m3 dequantised EXACTLY to BF16 into
//   w_scratch_bf16, tiled over N: n_tile = largest multiple of 16 with mg_nvfp4_gemm_prefill_scratch_bytes(n_tile, k)
//   <= w_scratch_bytes (capped at w.n; must be >= 16 rows => else InvalidArgument); per tile one dequant kernel + one
//   cuBLASLt BF16 x BF16 -> FP32-compute matmul (alpha = scalar_scale, beta = 0). An lm_head shard dequantised whole is
//   ~1.3 GiB: size the scratch to bound GB10 memory.
//   cublaslt_handle: cublasLtHandle_t (CudaDevice::cublaslt_handle()); lt_workspace / lt_workspace_bytes: cuBLASLt
//   workspace (may be nullptr / 0). x_bf16 [t_rows, w.k]; out [t_rows, ldo] (ldo == 0 => w.n), BF16 or F32 per
//   out_dtype. t_rows 1..kMgMaxPrefillRows. All work enqueued on `stream` (capture-safe given the external buffers).
Status mg_nvfp4_gemm_prefill(cudaStream_t stream, void* cublaslt_handle, const uint16_t* x_bf16,
                             const MgNvfp4Weight& w, void* out, DType out_dtype, uint32_t t_rows,
                             uint16_t* w_scratch_bf16, uint64_t w_scratch_bytes, void* lt_workspace,
                             uint64_t lt_workspace_bytes, uint32_t ldo = 0);

// Chunked prefill sliding-window attention (BF16 warp MMA m16n8k16, flash-style online softmax):
//   chunk row t has position hist_len + t; keys p in [max(0, hist_len + t + 1 - window, hist_len - ring_cap),
//   hist_len + t]: p < hist_len => ring slot p % ring_cap (committed history), p >= hist_len => k_chunk / v_chunk row
//   p - hist_len. Commit the chunk with mg_swa_kv_write_exact(rows = t_rows, d_meta = nullptr, pos0 = hist_len)
//   AFTER this call. q [t_rows, q_heads * 128] (post QK norm + RoPE), k_chunk / v_chunk [t_rows, kv_heads * 128],
//   out [t_rows, q_heads * 128]. t_rows 1..kMgMaxPrefillRows, hist_len >= 0 (host scalar: prefill is eager),
//   ring_cap >= window.
Status mg_prefill_swa_attn(cudaStream_t stream, const uint16_t* q_bf16, const uint16_t* k_chunk_bf16,
                           const uint16_t* v_chunk_bf16, const uint16_t* k_ring_bf16, const uint16_t* v_ring_bf16,
                           uint16_t* out_bf16, uint32_t t_rows, int32_t hist_len, uint32_t q_heads,
                           uint32_t kv_heads, uint32_t head_dim, uint32_t ring_cap, uint32_t window = kMgSlidingWindow,
                           float softmax_scale = kMgSoftmaxScale);

// Chunked prefill full causal attention over the paged pool (NoPE layers; BF16 warp MMA): chunk row t (position
//   pos0 + t) attends keys [0, pos0 + t] gathered through kv.block_table. The chunk's K / V must already be written
//   (mg_paged_kv_write_exact(rows = t_rows, d_meta = nullptr, pos0)). BF16 pool only (FP4 => Unsupported hook).
//   q / out [t_rows, q_heads * 128]; t_rows 1..kMgMaxPrefillRows; pos0 >= 0 (host scalar).
Status mg_prefill_full_attn(cudaStream_t stream, const uint16_t* q_bf16, const MgPagedKv& kv, uint16_t* out_bf16,
                            uint32_t t_rows, int32_t pos0, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
                            float softmax_scale = kMgSoftmaxScale);

} // namespace stator::muse_glimmer::kernels
