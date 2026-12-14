#pragma once

// src/models/qwen4/kernels/qwen4_kernels.hpp — Qwen4 (`qw4_*`) CUDA sm_121a kernel dispatch wrappers.
//
// INTERNAL to `src/models/qwen4/` (+ `tests/qwen4/`, `tests/property/`). Nothing outside the family may include it.
// Kernels: `src/models/qwen4/kernels/qw4_*_exact.cu` + `qwen4_kernels.cu` (all IEEE-strict:
// `--ftz=false --prec-div=true --prec-sqrt=true`, never `--use_fast_math`).
// Math contract: /opt/code/dynamo/docs/plans/2026-12-04-qwen4-math-contracts.md §0–§7.
// 1:1 port of the Dynamo Metal 4 `dynamo::qwen4` dispatch API (same struct names / fields / method names), with
// `MetalCommandStream&` -> `CudaStream&` and `MetalDevice&` -> `CudaDevice&`.
//
// Pure C++20 header (no <cuda_runtime.h>): also included by host-only `qwen4_*.cpp` translation units.
//
// Hot-path rules (AGENTS.md §3.1): `Qwen4Kernels` is `final`, no virtuals, no std::function, no per-dispatch heap
// allocation, no synchronisation, no blocking copies (every dispatcher is CUDA-Graph capturable).
//
// Encoding rules:
//   * Each method enqueues one or more kernels on the caller's stream. Stream order replaces Metal stage
//     barriers: consecutive ops on one stream are already ordered, so no explicit barrier calls exist.
//   * Optional buffers are only read / written when their enabling flag is set (invalid views are passed as
//     nullptr and never dereferenced).
//   * All BF16 tensors are raw uint16 bit patterns. Strides are in ELEMENTS; 0 means "dense".
//   * Vector-load alignment is validated (InvalidArgument, never a misaligned-address fault): bf16_gemv x / w
//     16 B, FP8 GEMV / expert x 8 B, FP8 weights 4 B.
//
// Numerics: BF16 rounding `rA` = IEEE RNE; every accumulation FP32 with explicit fmaf chains and fixed
// `__shfl_xor_sync` butterflies, so every per-row result is independent of the row count R (rows-exact, R = 1..8).

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

// ---------------------------------------------------------------------------------------------------------------
// Fixed geometry (contract §1.1). Everything else is a runtime parameter so G0 can use reduced shapes.
// ---------------------------------------------------------------------------------------------------------------
#define QW4_MAX_ROWS          8u     // kMaxTokensPerStep (rows-exact decode / verify)
#define QW4_GDN_DK            128u   // GatedDeltaNet d_k
#define QW4_GDN_DV            128u   // GatedDeltaNet d_v
#define QW4_GDN_CONV_K        4u     // causal conv taps
#define QW4_GDN_CHUNK         64u    // chunked WY/UT grid (absolute 64-token grid)
#define QW4_QSA_DIM           128u   // indexer head dim
#define QW4_QSA_RATIO         4u     // indexer compress ratio (tokens per group)
#define QW4_ROT_DIM           64u    // partial rotary dims (0.25 * 256)
#define QW4_ROT_PAIRS         32u    // NeoX half-split pairs (d, d + 32)
#define QW4_ATTN_MAX_HEAD_DIM 256u   // attention head dim (<= 256, multiple of 32)
#define QW4_PLE_CONV_LAGS     9u     // (K - 1) * dilation = 3 * 3 rows of PLE conv state
#define QW4_PLE_DILATION      3u
#define QW4_PLE_HEADS         16u    // 8 bigram + 8 trigram heads
#define QW4_PLE_HEAD_DIM      128u

// GDN chunk-scan scratch per (chunk, v_head), in floats:
//   khat[64][128] | qhat[64][128] | U[64][128] | W[64][128] | Aqk[64][64] | gamma[64]
#define QW4_GDN_WORK_KHAT   0u
#define QW4_GDN_WORK_QHAT   8192u
#define QW4_GDN_WORK_U      16384u
#define QW4_GDN_WORK_W      24576u
#define QW4_GDN_WORK_AQK    32768u
#define QW4_GDN_WORK_GAMMA  36864u
#define QW4_GDN_WORK_FLOATS 36928u

namespace stator::qwen4 {

static_assert(QW4_MAX_ROWS == kMaxTokensPerStep, "QW4_MAX_ROWS must equal kMaxTokensPerStep");

// ---------------------------------------------------------------------------------------------------------------
// Kernel parameter structs (passed BY VALUE as __global__ arguments; layout pinned for parity with Metal ABI).
// ---------------------------------------------------------------------------------------------------------------

// qw4_bf16_gemv / qw4_fp8b128_gemv: y[r, n] = rA(sum_k W[n, k] * x[r, k])  (W row-major [N, K])
struct Qw4GemvParams {
    uint32_t n;              // output features N
    uint32_t k;              // input features K (bf16: % 8 == 0; fp8b128: % 128 == 0)
    uint32_t rows;           // R = 1..8
    uint32_t x_stride;       // elements between input rows
    uint32_t y_stride;       // elements between output rows
    uint32_t out_f32;        // 1: y is F32 (e.g. logits), 0: BF16
    uint32_t hc_fuse;        // 1: fused HcWrite epilogue X_s <- rA(X_s + rA(y * inj_s)) (BF16 out only)
    uint32_t hc_count;       // streams (4)
    uint32_t hc_row_stride;  // elements between rows of X [R, hc, N]
    uint32_t inj_stride;     // elements between rows of inj [R, hc] (BF16)
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_bf16_gemv_pair: y0[r, n0] = rA(W0[n0, :] . x[r, :]), y1[r, n1] = rA(W1[n1, :] . x[r, :]) (n0, n1 <= 512, k >= 1024)
struct Qw4GemvPairParams {
    uint32_t n0;
    uint32_t n1;
    uint32_t k;
    uint32_t rows;
    uint32_t x_stride;
    uint32_t y0_stride;
    uint32_t y1_stride;
    uint32_t _pad0;
};

// qw4_moe_route: softmax_fp32(rA logits) -> top-k (value desc, id asc) -> w = rA(v / sum(v))
struct Qw4RouteParams {
    uint32_t rows;
    uint32_t n_experts;      // E <= 1024
    uint32_t top_k;          // k <= 16
    uint32_t logit_stride;   // elements between rows of the BF16 logits
};

// qw4_moe_union: sorted unique experts of an R-row step
struct Qw4MoeUnionParams {
    uint32_t rows;
    uint32_t top_k;
    uint32_t n_experts;
    uint32_t _pad0;
};

// qw4_moe_gate_up / qw4_moe_down (FP8_Block128 routed experts over the union rows)
struct Qw4MoeExpertParams {
    uint32_t rows;
    uint32_t top_k;
    uint32_t d_model;        // D (% 128 == 0)
    uint32_t d_ff;           // I (% 128 == 0)
    uint32_t x_stride;       // elements between rows of x (gate_up input)
    uint32_t n_experts;
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_swiglu: h = rA(rA(silu(g)) * u)
struct Qw4SwigluParams {
    uint32_t rows;
    uint32_t n;
    uint32_t g_stride;
    uint32_t u_stride;
    uint32_t h_stride;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_moe_combine: out = rA(sum_{experts asc id} y_e + rA(sigma_s * s))
struct Qw4MoeCombineParams {
    uint32_t rows;
    uint32_t top_k;
    uint32_t d_model;
    uint32_t hf_bitwise;     // 1: HF eager per-add BF16 rounding (index_add_ order)
    uint32_t has_shared;
    uint32_t shared_stride;  // elements between rows of the shared expert output s
    uint32_t gate_stride;    // elements between rows of the shared gate logit (BF16)
    uint32_t out_stride;
    uint32_t hc_fuse;
    uint32_t hc_count;
    uint32_t hc_row_stride;
    uint32_t inj_stride;
};

// v0.21.0 MoE combine V3 (rollback STATOR_NO_V21_MOE_COMBINE_V3=1; set && != "0" disables, re-read on every call):
// the prefill routed-expert down projection (qw4_nvfp4_moe_mma_w4a8_down_ares_acc_v21) reduces the top_k weighted expert
// rows of every token directly into a [rows, d_model] uint64 fixed-point accumulator that REUSES the y_experts scratch
// (rows * d_model * 8 <= P * d_model * 2 bytes for top_k >= 4), and qw4_moe_combine_acc_v21 decodes it (no BF16
// [P, d_model] round trip). Integer addition is associative and commutative: the accumulator is BITWISE independent of
// the CTA / atomic order.
//
// Accumulator word (one per (row, d); each valid (row, slot) pair adds exactly one encoded contribution):
//   bits [ 0, 52): sum of biased fixed-point values (fx + 2^47), fx = rne(c * 2^24), |fx| <= 2^47
//   bits [52, 56): number of contributions n (<= kQw4V21MaxTopK)
//   bits [56, 60): number of "+special" contributions (+Inf, c >= 2^23, NaN)
//   bits [60, 64): number of "-special" contributions (-Inf, c <= -2^23, NaN)
// where c = float(bf16) is EXACTLY the BF16 value the V1 down epilogue stores in y_experts (rA(rA(acc * s_tensor) * w)).
// Decode: pos && neg -> NaN, pos -> +Inf, neg -> -Inf, else float_rn(sum - n * 2^47) * 2^-24 (one rounding; the V1 FP32
// ascending-id chain rounds up to top_k - 1 times). Finite |c| >= 2^23 (8.4e6, far above any Qwen4 activation)
// saturates to +-Inf instead of the V1 finite sum: no host sync can recover a value the accumulator never stored.
// Resolution 2^-24 (5.96e-8, == FP32 ulp at 0.5..1); BF16 contributions with |c| >= 2^-17 are exact.
inline constexpr uint32_t kQw4V21FracBits  = 24u;                     // fixed-point scale 2^24
inline constexpr uint32_t kQw4V21BiasLog2  = 47u;                     // per-contribution bias 2^47
inline constexpr uint32_t kQw4V21CntShift  = 52u;                     // n
inline constexpr uint32_t kQw4V21PosShift  = 56u;                     // +special count
inline constexpr uint32_t kQw4V21NegShift  = 60u;                     // -special count
inline constexpr uint32_t kQw4V21MinTopK   = 4u;                      // rows * D * 8 <= rows * top_k * D * 2
inline constexpr uint32_t kQw4V21MaxTopK   = 8u;                      // 4-bit counters; 8 * 2^48 < 2^52
inline constexpr float    kQw4V21Limit     = 8388608.0f;              // 2^23: |c| >= limit -> special
inline constexpr float    kQw4V21Scale     = 16777216.0f;             // 2^24
inline constexpr float    kQw4V21InvScale  = 5.9604644775390625e-8f;  // 2^-24
inline constexpr uint64_t kQw4V21FieldMask = (uint64_t(1) << kQw4V21CntShift) - 1u;
static_assert(kQw4V21BiasLog2 + 1u + 3u <= kQw4V21CntShift, "8 biased contributions (each <= 2^48) fit 52 bits");
static_assert(kQw4V21FracBits + 23u == kQw4V21BiasLog2, "|c| < 2^23 => |rne(c * 2^24)| <= 2^47");
static_assert(kQw4V21MaxTopK < 16u && kQw4V21NegShift + 4u == 64u, "4-bit counters, top field ends at bit 63");
inline constexpr uint64_t qw4_v21_acc_bytes(uint32_t rows, uint32_t d_model) noexcept {
    return uint64_t(rows) * d_model * sizeof(uint64_t);
}

// qw4_rmsnorm: Qwen4MoeTextRMSNorm (add_one = 1 => (1.0f + float(w)) in FP32) over segments of seg_len
struct Qw4RmsNormParams {
    uint32_t rows;
    uint32_t n_seg;          // segments per row (groups / heads)
    uint32_t seg_len;        // statistics width (group size / head dim)
    uint32_t x_row_stride;
    uint32_t x_seg_stride;
    uint32_t y_row_stride;
    uint32_t y_seg_stride;
    uint32_t w_len;          // weight length (multiple of seg_len); segment j uses w[(j % (w_len/seg_len)) * seg_len]
    uint32_t add_one;        // 1: (1 + w) zero-centred gain, 0: plain w
    float    eps;
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_rmsnorm_gated: RMSNormGated (plain w, sigmoid gate, 3 BF16 roundings)
struct Qw4GatedNormParams {
    uint32_t rows;
    uint32_t heads;
    uint32_t dim;            // 128
    uint32_t x_row_stride;
    uint32_t z_row_stride;
    uint32_t y_row_stride;
    float    eps;
    uint32_t _pad0;
};

// qw4_hc_lowrank_act: a = rA(silu(rA(d / hc))),  inj_s = 2 * rA(sigmoid(rA(raw_s / hc)))
struct Qw4HcActParams {
    uint32_t rows;
    uint32_t rank;
    uint32_t hc_count;
    uint32_t d_stride;
    uint32_t a_stride;
    uint32_t inj_in_stride;
    uint32_t inj_out_stride;
    uint32_t has_inj;
};

// qw4_hc_mix: M = rA(sigmoid(u)), P_s = rA(M_s * N_s), x_in = rA((P_0 + .. + P_{hc-1}) / hc)
struct Qw4HcMixParams {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t n_row_stride;
    uint32_t u_row_stride;
    uint32_t out_stride;
    uint32_t _pad0;
    uint32_t _pad1;
};

// v0.11 qw4_hc_up_mix_nvfp4: u = rA(s_t * W_up . a) (NVFP4_G16 vec16 per-lane sequence) fused with qw4_hc_mix.
struct Qw4HcUpMixParams {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;       // 1..8
    uint32_t rank;           // K of W_up: 64 | 128 | 256 | 512 (exactly one 32-element chunk per lane)
    uint32_t a_row_stride;   // elements between rows of a (even)
    uint32_t n_row_stride;   // elements between rows of normed
    uint32_t out_stride;     // elements between rows of x_in
    float    tensor_scale;   // used when s_tensor == nullptr
};

// qw4_hc_write: X_s <- rA(X_s + rA(y * inj_s))
struct Qw4HcWriteParams {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t x_row_stride;
    uint32_t y_stride;
    uint32_t inj_stride;
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_embed_hc_init: X[r, s, :] = embed[ids[r], :] for every stream s (bit copies)
struct Qw4EmbedParams {
    uint32_t rows;
    uint32_t d_model;
    uint32_t hc_count;
    uint32_t vocab;
    uint32_t x_row_stride;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_rope64: partial interleaved mRoPE on dims 0..63 (NeoX pairs (d, d + 32)), passthrough rest
struct Qw4RopeParams {
    uint32_t rows;
    uint32_t heads;
    uint32_t head_dim;
    uint32_t x_row_stride;
    uint32_t x_head_stride;
    uint32_t y_row_stride;
    uint32_t y_head_stride;
    uint32_t pos_stride;     // positions buffer is I32 [3, pos_stride] (T, H, W axes)
    uint32_t sec_h;          // mrope_section[1] (11): slot i uses H iff i % 3 == 1 && i < 3 * sec_h
    uint32_t sec_w;          // mrope_section[2] (10): slot i uses W iff i % 3 == 2 && i < 3 * sec_w
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_gdn_conv: causal depthwise conv (K = 4) + SiLU over pre-conv mixed_qkv
struct Qw4GdnConvParams {
    uint32_t rows;
    uint32_t channels;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t write_tape;     // 1: copy pre-conv rows r <= R-2 into tape.mixed
    uint32_t tape_row_bytes;
    uint32_t tape_mixed_off; // byte offset of mixed_qkv inside a tape row
    uint32_t _pad0;
};

// qw4_ring_commit: new[i] = (old[0..L) ++ rows[0..accepted))[accepted + i], i = 0..L-1
struct Qw4RingCommitParams {
    uint32_t lags;           // L (3 for GDN conv, 9 for PLE conv)
    uint32_t channels;
    uint32_t accepted;       // rows of the step that are committed
    uint32_t src_row_bytes;  // byte stride between source rows
    uint32_t src_off_bytes;  // byte offset of the BF16 channel vector inside a source row
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_gdn_gates: beta = rA(sigmoid(b)), g = -exp(A_log) * softplus(a + dt_bias)
struct Qw4GdnGatesParams {
    uint32_t rows;
    uint32_t hv;
    uint32_t a_stride;
    uint32_t b_stride;
};

// qw4_gdn_recurrent / qw4_gdn_replay
struct Qw4GdnParams {
    uint32_t rows;           // recurrent: R; replay: accepted rows (j + 1)
    uint32_t hv;             // value heads (32)
    uint32_t hk;             // q/k heads (16); v head j uses q/k head j / (hv / hk)
    uint32_t qkv_stride;     // elements between rows of post-conv qkv [q | k | v]
    uint32_t write_out;
    uint32_t write_tape;     // record (k, v, g, beta) for rows r <= R - 2
    uint32_t tape_row_bytes;
    uint32_t _pad0;
};

// qw4_gdn_chunk_prep / qw4_gdn_chunk_scan (C = 64 absolute grid)
struct Qw4GdnChunkParams {
    uint32_t tokens;         // valid tokens in this call (the call starts on the 64-grid)
    uint32_t n_chunks;       // ceil(tokens / 64)
    uint32_t hv;
    uint32_t hk;
    uint32_t qkv_stride;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_qsa_compress: kbar = rA(mean(raw k of 4 tokens)); khat = rope64(k_layernorm(kbar), 4g)
struct Qw4QsaCompressParams {
    uint32_t pos0;           // absolute position of row 0
    uint32_t rows;
    uint32_t g_lo;           // first group completing in this step (= pos0 / 4)
    uint32_t k_stride;       // elements between raw-k rows
    float    eps;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_qsa_tail_commit: tail[p % 4] = raw k of the accepted rows (in order)
struct Qw4QsaTailParams {
    uint32_t pos0;
    uint32_t accepted;
    uint32_t k_stride;
    uint32_t _pad0;
};

// qw4_qsa_score: score[t, g] = sum_h ReLU(q_h . khat_g) / sqrt(128), g < cg(t) = (t + 1) / 4
struct Qw4QsaScoreParams {
    uint32_t rows;
    uint32_t pos0;
    uint32_t n_heads;        // 4
    uint32_t q_row_stride;
    uint32_t q_head_stride;
    uint32_t score_stride;
    uint32_t n_groups;       // columns written = cg(pos0 + rows - 1)
    uint32_t _pad0;
};

// qw4_qsa_topk: exact top-min(budget_groups, cg) by (score desc, g asc); output ascending group ids
struct Qw4QsaTopkParams {
    uint32_t rows;
    uint32_t pos0;
    uint32_t budget_groups;  // budget / ratio = 512
    uint32_t score_stride;
    uint32_t sel_stride;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_kv_append: paged BF16 KV write (64-bit addressing)
struct Qw4KvAppendParams {
    uint32_t rows;
    uint32_t pos0;
    uint32_t hk;
    uint32_t head_dim;
    uint32_t page_tokens;
    uint32_t k_row_stride;
    uint32_t v_row_stride;
    uint32_t _pad0;
};

// qw4_attn_decode / qw4_attn_ref
struct Qw4AttnParams {
    uint32_t rows;
    uint32_t pos0;           // query row r sits at absolute position pos0 + r
    uint32_t heads;          // H (16)
    uint32_t hk;             // KV heads (2); query head h reads KV head h / (H / Hk)
    uint32_t head_dim;       // <= 256, multiple of 32
    uint32_t page_tokens;
    uint32_t q_row_stride;
    uint32_t q_head_stride;
    uint32_t g_row_stride;   // output gate (from the interleaved q_proj)
    uint32_t g_head_stride;
    uint32_t o_row_stride;
    uint32_t o_head_stride;
    uint32_t sparse;         // 1: visible set = selected groups + tail (qw4_qsa_topk output)
    uint32_t sel_stride;
    float    scale;          // softmax scale (1 / sqrt(head_dim))
    uint32_t _pad0;
};

// qw4_ple_ngram_ids
struct Qw4PleIdsParams {
    uint32_t rows;
    int32_t  eos;
    int32_t  ctx0;           // history h[t-2] before row 0
    int32_t  ctx1;           // history h[t-1] before row 0
};

// qw4_ple_gather: E[r, 128h + d] = rA(e4m3(table[row_h, d]) * scale)
struct Qw4PleGatherParams {
    uint32_t rows;
    uint32_t n_heads;
    uint32_t head_dim;
    uint32_t out_stride;
    float    scale;
    uint32_t _pad0;
    uint32_t _pad1;
    uint32_t _pad2;
};

// qw4_ple_gate: g_s = rA(rA(sum rA(K*Q)) / sqrt(D)); G_s = rA(sigmoid(sign(g) sqrt(max(|g|,1e-6))) * v)
struct Qw4PleGateParams {
    uint32_t rows;
    uint32_t hc_count;
    uint32_t d_model;
    uint32_t k_stride;
    uint32_t q_stride;
    uint32_t v_stride;
    uint32_t g_stride;
    float    sqrt_d;
};

// qw4_ple_conv: C = rA(silu(sum_j w_j Gn[t - 3 (3 - j)])); PLE = rA(G + C); X <- rA(X + PLE)
struct Qw4PleConvParams {
    uint32_t rows;
    uint32_t channels;
    uint32_t gn_stride;
    uint32_t g_stride;
    uint32_t x_stride;
    uint32_t write_ple;
    uint32_t ple_stride;
    uint32_t _pad0;
};

// qw4_argmax
struct Qw4ArgmaxParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t stride;
    uint32_t _pad0;
};

// qw4_sample (temperature + Philox4x32-10 Gumbel-max categorical)
struct Qw4SampleParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t stride;
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t pos0;
    float    inv_temp;
    float    softcap;        // Qwen4: 0 (no final softcap)
};

// qw4_spec_verify_mode_b (zero-bias rejection sampling, one block per sequence)
struct Qw4ModeBParams {
    uint32_t rows;           // R = K + 1 target rows (K draft tokens)
    uint32_t vocab;
    uint32_t logit_stride;   // elements between target rows
    uint32_t q_stride;       // elements between draft-prob rows
    uint32_t seed_lo;
    uint32_t seed_hi;
    uint32_t pos0;
    float    inv_temp;
    float    softcap;        // Qwen4: 0
    uint32_t n_seq;
    uint32_t _pad0;
    uint32_t _pad1;
};

// qw4_philox_fill: out[i] = Philox4x32-10(ctr = (ctr_x0 + i, ctr_y, ctr_z, ctr_w), key)
struct Qw4PhiloxParams {
    uint32_t count;
    uint32_t key_lo;
    uint32_t key_hi;
    uint32_t ctr_x0;
    uint32_t ctr_y;
    uint32_t ctr_z;
    uint32_t ctr_w;
    uint32_t _pad0;
};

// PLE hash constants (device buffer, not kernel params): multipliers, per-head primes and offsets.
struct Qw4PleHashConsts {
    uint64_t mult[4];        // [0..2] used
    uint32_t prime[16];
    uint32_t off[16];
};

static_assert(sizeof(Qw4GemvParams) == 48, "Qw4GemvParams layout");
static_assert(sizeof(Qw4GemvPairParams) == 32, "Qw4GemvPairParams layout");
static_assert(sizeof(Qw4RouteParams) == 16, "Qw4RouteParams layout");
static_assert(sizeof(Qw4MoeUnionParams) == 16, "Qw4MoeUnionParams layout");
static_assert(sizeof(Qw4MoeExpertParams) == 32, "Qw4MoeExpertParams layout");
static_assert(sizeof(Qw4SwigluParams) == 32, "Qw4SwigluParams layout");
static_assert(sizeof(Qw4MoeCombineParams) == 48, "Qw4MoeCombineParams layout");
static_assert(sizeof(Qw4RmsNormParams) == 48, "Qw4RmsNormParams layout");
static_assert(sizeof(Qw4GatedNormParams) == 32, "Qw4GatedNormParams layout");
static_assert(sizeof(Qw4HcActParams) == 32, "Qw4HcActParams layout");
static_assert(sizeof(Qw4HcMixParams) == 32, "Qw4HcMixParams layout");
static_assert(sizeof(Qw4HcUpMixParams) == 32, "Qw4HcUpMixParams layout");
static_assert(sizeof(Qw4HcWriteParams) == 32, "Qw4HcWriteParams layout");
static_assert(sizeof(Qw4EmbedParams) == 32, "Qw4EmbedParams layout");
static_assert(sizeof(Qw4RopeParams) == 48, "Qw4RopeParams layout");
static_assert(sizeof(Qw4GdnConvParams) == 32, "Qw4GdnConvParams layout");
static_assert(sizeof(Qw4RingCommitParams) == 32, "Qw4RingCommitParams layout");
static_assert(sizeof(Qw4GdnGatesParams) == 16, "Qw4GdnGatesParams layout");
static_assert(sizeof(Qw4GdnParams) == 32, "Qw4GdnParams layout");
static_assert(sizeof(Qw4GdnChunkParams) == 32, "Qw4GdnChunkParams layout");
static_assert(sizeof(Qw4QsaCompressParams) == 32, "Qw4QsaCompressParams layout");
static_assert(sizeof(Qw4QsaTailParams) == 16, "Qw4QsaTailParams layout");
static_assert(sizeof(Qw4QsaScoreParams) == 32, "Qw4QsaScoreParams layout");
static_assert(sizeof(Qw4QsaTopkParams) == 32, "Qw4QsaTopkParams layout");
static_assert(sizeof(Qw4KvAppendParams) == 32, "Qw4KvAppendParams layout");
static_assert(sizeof(Qw4AttnParams) == 64, "Qw4AttnParams layout");
static_assert(sizeof(Qw4PleIdsParams) == 16, "Qw4PleIdsParams layout");
static_assert(sizeof(Qw4PleGatherParams) == 32, "Qw4PleGatherParams layout");
static_assert(sizeof(Qw4PleGateParams) == 32, "Qw4PleGateParams layout");
static_assert(sizeof(Qw4PleConvParams) == 32, "Qw4PleConvParams layout");
static_assert(sizeof(Qw4ArgmaxParams) == 16, "Qw4ArgmaxParams layout");
static_assert(sizeof(Qw4SampleParams) == 32, "Qw4SampleParams layout");
static_assert(sizeof(Qw4ModeBParams) == 48, "Qw4ModeBParams layout");
static_assert(sizeof(Qw4PhiloxParams) == 32, "Qw4PhiloxParams layout");
static_assert(sizeof(Qw4PleHashConsts) == 160, "Qw4PleHashConsts layout");

// ---------------------------------------------------------------------------------------------------------------
// Contract §1.1 / §5.1 constants used by the dispatchers' defaults.
// ---------------------------------------------------------------------------------------------------------------
inline constexpr float    kRmsEps          = 1e-6f;
inline constexpr int32_t  kPleEosId        = 248044;          // <|endoftext|> (NOT <|im_end|>)
inline constexpr float    kPleScalarScale  = 0.005126953125f; // BF16 0x3BA8 = 21 * 2^-12
inline constexpr uint32_t kPleShardRows    = 1250028;
inline constexpr uint32_t kQsaBudgetGroups = 512;             // indexer_budget 2048 / compress_ratio 4
inline constexpr float    kRopeTheta       = 1.0e7f;

// PLE n-gram hash constants (contract §5.1); asserted against the checkpoint I64 buffers at load.
inline constexpr Qw4PleHashConsts kPleHash = {
    {23703573157769ULL, 20109073645365ULL, 8052911324071ULL, 0ULL},
    {10000019u, 10000079u, 10000103u, 10000121u, 10000139u, 10000141u, 10000169u, 10000189u,
     10000223u, 10000229u, 10000247u, 10000253u, 10000261u, 10000271u, 10000303u, 10000339u},
    {0u, 10000019u, 20000098u, 30000201u, 40000322u, 50000461u, 60000602u, 70000771u,
     80000960u, 90001183u, 100001412u, 110001659u, 120001912u, 130002173u, 140002444u, 150002747u},
};

// inv_freq[i] = 1 / (theta ^ (2i / 64)) in FP32 (same expression as torch's default rope init).
void rope_inv_freq_fp32(float theta, float* out32);

// CPU n-gram row ids (contract §5.2–§5.3; same closed form as `qw4_ple_ngram_ids`). `ctx` = history before
// ids[0] (initially {EOS, EOS}); writes rows * 16 ids.
void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const Qw4PleHashConsts& hc, uint32_t* out);

// ---------------------------------------------------------------------------------------------------------------
// Kernel table (names of the `__global__` kernels; telemetry / profiling labels)
// ---------------------------------------------------------------------------------------------------------------
enum class Kernel : uint32_t {
    Bf16Gemv = 0,
    Fp8b128Gemv,
    MoeRoute,
    MoeUnion,
    MoeGateUp,
    MoeDown,
    Swiglu,
    MoeCombine,
    RmsNorm,
    RmsNormGated,
    HcLowrankAct,
    HcMix,
    HcWrite,
    EmbedHcInit,
    Rope64,
    GdnConv,
    RingCommit,
    GdnGates,
    GdnRecurrent,
    GdnReplay,
    GdnChunkPrep,
    GdnChunkScan,
    QsaCompress,
    QsaTailCommit,
    QsaScore,
    QsaTopk,
    KvAppend,
    AttnDecode,
    AttnRef,
    PleNgramIds,
    PleGather,
    PleGate,
    PleConv,
    Argmax,
    Sample,
    SpecVerifyModeB,
    PhiloxFill,
    Count
};

inline constexpr std::array<const char*, static_cast<size_t>(Kernel::Count)> kKernelNames = {
    "qw4_bf16_gemv",      "qw4_fp8b128_gemv",   "qw4_moe_route",       "qw4_moe_union",
    "qw4_moe_gate_up",    "qw4_moe_down",       "qw4_swiglu",          "qw4_moe_combine",
    "qw4_rmsnorm",        "qw4_rmsnorm_gated",  "qw4_hc_lowrank_act",  "qw4_hc_mix",
    "qw4_hc_write",       "qw4_embed_hc_init",  "qw4_rope64",          "qw4_gdn_conv",
    "qw4_ring_commit",    "qw4_gdn_gates",      "qw4_gdn_recurrent",   "qw4_gdn_replay",
    "qw4_gdn_chunk_prep", "qw4_gdn_chunk_scan", "qw4_qsa_compress",    "qw4_qsa_tail_commit",
    "qw4_qsa_score",      "qw4_qsa_topk",       "qw4_kv_append",       "qw4_attn_decode",
    "qw4_attn_ref",       "qw4_ple_ngram_ids",  "qw4_ple_gather",      "qw4_ple_gate",
    "qw4_ple_conv",       "qw4_argmax",         "qw4_sample",          "qw4_spec_verify_mode_b",
    "qw4_philox_fill",
};

// GDN replay-tape row size (bytes): k [Hk*128] + v [Hv*128] BF16, g + beta [Hv] F32, mixed_qkv BF16.
constexpr uint32_t gdn_tape_row_bytes(uint32_t hk, uint32_t hv) {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u + (2u * hk * 128u + hv * 128u) * 2u;
}
constexpr uint32_t gdn_tape_mixed_off(uint32_t hk, uint32_t hv) {
    return hk * 128u * 2u + hv * 128u * 2u + hv * 4u * 2u;
}
static_assert(gdn_tape_row_bytes(16, 32) == 28928, "contract §4.4.1: 28,928 B/row/layer");

// ---------------------------------------------------------------------------------------------------------------
// Dispatch argument structs (POD views)
// ---------------------------------------------------------------------------------------------------------------

// y[r, n] = rA(W[n, :] . x[r, :]) (or FP32 when out_f32). Any row count; split into <= 8-row launches.
struct Bf16GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w;              // BF16 [n, k]
    BufferView y;              // BF16 | F32 [rows, y_stride]
    BufferView hc_x;           // BF16 [rows, hc_row_stride] (hc_fuse only)
    BufferView hc_inj;         // BF16 [rows, inj_stride]    (hc_fuse only)
    uint32_t   rows          = 1;
    uint32_t   n             = 0;
    uint32_t   k             = 0;
    uint32_t   x_stride      = 0;
    uint32_t   y_stride      = 0;
    bool       out_f32       = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0; // 0 => hc_count * n
    uint32_t   inj_stride    = 0; // 0 => hc_count
};

// Fused small-N BF16 GEMV pair sharing input x: y0 = W0 . x, y1 = W1 . x (n0, n1 in [1, 512], k >= 1024, rows <= 8).
struct Bf16GemvPairArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w0;             // BF16 [n0, k]
    BufferView w1;             // BF16 [n1, k]
    BufferView y0;             // BF16 [rows, y0_stride]
    BufferView y1;             // BF16 [rows, y1_stride]
    uint32_t   rows      = 1;
    uint32_t   n0        = 0;
    uint32_t   n1        = 0;
    uint32_t   k         = 0;
    uint32_t   x_stride  = 0;
    uint32_t   y0_stride = 0;
    uint32_t   y1_stride = 0;
};

// Adaptive draft shortlist self-protection guard: tracks mid-vocab misses ([shortlist_n, vocab - tail_rows)) over
// a 16-rejection sliding window so sparse English/code/math outliers keep the shortlist active, while dense
// out-of-shortlist languages (e.g. >= 6 misses in 16, 37.5%) disable shortlist until reset().
struct DraftShortlistGuard {
    static constexpr uint32_t kDisableWindowMisses = 6u;

    uint32_t shortlist_n = 32768u;
    uint32_t vocab       = 248320u;
    uint32_t tail_rows   = 512u;
    uint32_t misses      = 0u;
    uint16_t window_mask = 0u;
    bool     active      = true;

    void reset(uint32_t n, uint32_t v, uint32_t tail = 512u) noexcept {
        shortlist_n = n;
        vocab       = v;
        tail_rows   = tail;
        misses      = 0u;
        window_mask = 0u;
        active      = true;
    }

    void observe_miss(int32_t bonus_tok) noexcept {
        if (!active || shortlist_n == 0u || uint64_t(shortlist_n) + tail_rows >= vocab) {
            return;
        }
        const int64_t tok = static_cast<int64_t>(bonus_tok);
        const bool is_mid =
            tok >= static_cast<int64_t>(shortlist_n) && tok < static_cast<int64_t>(vocab - tail_rows);
        window_mask = static_cast<uint16_t>((window_mask << 1) | (is_mid ? 1u : 0u));
        if (is_mid) {
            ++misses;
            uint32_t win_cnt = 0u;
            for (uint32_t m = window_mask; m != 0u; m &= (m - 1u)) {
                ++win_cnt;
            }
            if (win_cnt >= kDisableWindowMisses) {
                active = false;
            }
        }
    }

    uint32_t effective_shortlist_n() const noexcept {
        return (active && shortlist_n > 0u && uint64_t(shortlist_n) + tail_rows < vocab) ? shortlist_n : 0u;
    }
};

// Generic FP8_Block128 GEMV (W E4M3 [n, k], S F32 [n/128, k/128]). Any row count.
struct Fp8GemvArgs {
    BufferView x;              // BF16 [rows, x_stride]
    BufferView w;              // U8 [n, k]
    BufferView scale;          // F32 [n/128, k/128]
    BufferView y;              // BF16 | F32
    uint32_t   rows     = 1;
    uint32_t   n        = 0;
    uint32_t   k        = 0;
    uint32_t   x_stride = 0;
    uint32_t   y_stride = 0;
    bool       out_f32  = false;
};

struct MoeRouteArgs {
    BufferView logits;         // BF16 [rows, logit_stride] = rA(W_gate . x)
    BufferView ids;            // I32 [rows, top_k]  (selection order: value desc, id asc)
    BufferView weights;        // BF16 [rows, top_k] = rA(v / sum v)
    BufferView probs;          // F32 [rows, n_experts] (full softmax)
    uint32_t   rows         = 1;
    uint32_t   n_experts    = 256;
    uint32_t   top_k        = 8;
    uint32_t   logit_stride = 0;
};

struct MoeUnionArgs {
    BufferView ids;            // I32 [rows, top_k]
    BufferView union_ids;      // I32 [rows * top_k] ascending, -1 padded
    BufferView union_count;    // U32 [1]
    uint32_t   rows      = 1;
    uint32_t   top_k     = 8;
    uint32_t   n_experts = 256;
};

struct MoeExpertWeights {
    BufferView w_gate;         // U8 [E, I, D]
    BufferView s_gate;         // F32 [E, I/128, D/128]
    BufferView w_up;           // U8 [E, I, D]
    BufferView s_up;           // F32 [E, I/128, D/128]
    BufferView w_down;         // U8 [E, D, I]
    BufferView s_down;         // F32 [E, D/128, I/128]
    uint32_t   n_experts = 256;
    uint32_t   d_model   = 2048;
    uint32_t   d_ff      = 512;
};

struct MoeGateUpArgs {
    BufferView       x;           // BF16 [rows, x_stride]
    BufferView       ids;         // I32 [rows, top_k]
    BufferView       union_ids;   // I32 [rows * top_k]
    BufferView       union_count; // U32 [1]
    BufferView       h;           // BF16 [rows, top_k, d_ff]
    MoeExpertWeights ew;
    uint32_t         rows     = 1;
    uint32_t         top_k    = 8;
    uint32_t         x_stride = 0;
};

struct MoeDownArgs {
    BufferView       h;           // BF16 [rows, top_k, d_ff]
    BufferView       ids;
    BufferView       weights;     // BF16 [rows, top_k]
    BufferView       union_ids;
    BufferView       union_count;
    BufferView       y;           // BF16 [rows, top_k, d_model]
    MoeExpertWeights ew;
    uint32_t         rows  = 1;
    uint32_t         top_k = 8;
};

struct SwigluArgs {
    BufferView g, u, h;           // BF16
    uint32_t   rows     = 1;
    uint32_t   n        = 0;
    uint32_t   g_stride = 0;
    uint32_t   u_stride = 0;
    uint32_t   h_stride = 0;
};

struct MoeCombineArgs {
    BufferView y_experts;         // BF16 [rows, top_k, d_model]
    BufferView ids;               // I32 [rows, top_k]
    BufferView shared;            // BF16 [rows, shared_stride] (has_shared)
    BufferView shared_gate;       // BF16 [rows, gate_stride]   (has_shared) = rA(w_sgate . x)
    BufferView out;               // BF16 [rows, out_stride]
    BufferView hc_x;              // BF16 [rows, hc_row_stride] (hc_fuse)
    BufferView hc_inj;            // BF16 [rows, inj_stride]    (hc_fuse)
    uint32_t   rows          = 1;
    uint32_t   top_k         = 8;
    uint32_t   d_model       = 2048;
    uint32_t   shared_stride = 0;
    uint32_t   gate_stride   = 1;
    uint32_t   out_stride    = 0;
    bool       has_shared    = true;
    bool       hf_bitwise    = false;
    bool       hc_fuse       = false;
    uint32_t   hc_count      = 4;
    uint32_t   hc_row_stride = 0;
    uint32_t   inj_stride    = 0;
    // v0.21.0 (defaults keep every existing caller BITWISE unchanged):
    //  * y_discard: hc_fuse only — the caller never reads `out` again (Prompt sc.y after the fused HcWrite), so the
    //    combine MAY skip the `out` store (taken by qw4_moe_combine_vec8_v2 / qw4_moe_combine_acc_v21; the other
    //    kernels and STATOR_NO_V21_MOE_COMBINE_V3=1 still store it). hc_x is BITWISE identical either way. Ignored
    //    without hc_fuse (then `out` is the only result).
    //  * y_acc_v21: y_experts holds the v0.21.0 uint64 fixed-point accumulator [rows, d_model] (see kQw4V21*) written
    //    by nvfp4::detail::launch_nvfp4_moe_experts_mma_v21 (*acc_mode == true), NOT BF16 [rows, top_k, d_model].
    //    Requires !hf_bitwise, top_k <= kQw4V21MaxTopK, d_model % 8 == 0, 16-byte aligned y_experts / out / shared /
    //    hc_x and strides % 8 == 0 (InvalidArgument otherwise: the BF16 rows no longer exist, so there is no fallback).
    //    ids are not read.
    bool       y_discard     = false;
    bool       y_acc_v21     = false;
};

// Full sparse-MoE block for <= 8 rows: router GEMV -> route -> union -> experts -> shared expert -> combine.
struct MoeLayerArgs {
    BufferView       x;               // BF16 [rows, d_model]
    BufferView       w_router;        // BF16 [E, D]
    MoeExpertWeights experts;
    BufferView       w_sh_gate;       // BF16 [I_s, D]
    BufferView       w_sh_up;         // BF16 [I_s, D]
    BufferView       w_sh_down;       // BF16 [D, I_s]
    BufferView       w_sh_gate_scalar;// BF16 [1, D] (shared_expert_gate)
    uint32_t         shared_ff = 512;
    // scratch
    BufferView logits;      // BF16 [rows, E]
    BufferView ids;         // I32 [rows, k]
    BufferView weights;     // BF16 [rows, k]
    BufferView probs;       // F32 [rows, E]
    BufferView union_ids;   // I32 [rows * k]
    BufferView union_count; // U32 [1]
    BufferView h;           // BF16 [rows, k, I]
    BufferView y_experts;   // BF16 [rows, k, D]
    BufferView sh_g;        // BF16 [rows, I_s]
    BufferView sh_u;        // BF16 [rows, I_s]
    BufferView sh_h;        // BF16 [rows, I_s]
    BufferView sh_out;      // BF16 [rows, D]
    BufferView sh_gate;     // BF16 [rows]
    // output
    BufferView out;         // BF16 [rows, D]
    BufferView hc_x;        // BF16 [rows, hc * D] (hc_fuse)
    BufferView hc_inj;      // BF16 [rows, hc]     (hc_fuse)
    uint32_t   rows       = 1;
    uint32_t   top_k      = 8;
    bool       hf_bitwise = false;
    bool       hc_fuse    = false;
    uint32_t   hc_count   = 4;
};

struct RmsNormArgs {
    BufferView x, w, y;            // BF16
    uint32_t   rows         = 1;
    uint32_t   n_seg        = 1;
    uint32_t   seg_len      = 0;
    uint32_t   x_row_stride = 0;   // 0 => n_seg * x_seg_stride
    uint32_t   x_seg_stride = 0;   // 0 => seg_len
    uint32_t   y_row_stride = 0;
    uint32_t   y_seg_stride = 0;
    uint32_t   w_len        = 0;   // 0 => seg_len
    bool       add_one      = true;
    float      eps          = kRmsEps;
};

struct GatedNormArgs {
    BufferView x, z, w, y;         // BF16 x/z/y [rows, heads * dim], w [dim]
    uint32_t   rows         = 1;
    uint32_t   heads        = 32;
    uint32_t   dim          = 128;
    uint32_t   x_row_stride = 0;
    uint32_t   z_row_stride = 0;
    uint32_t   y_row_stride = 0;
    float      eps          = kRmsEps;
};

// HcRead (contract §3.2) or the final mixer (has_inj = false).
struct HcReadArgs {
    BufferView x;          // BF16 [rows, hc * D] streams
    BufferView w_norm;     // BF16 [hc * D] (1 + w, grouped per stream)
    BufferView w_down;     // BF16 [rank, hc * D]
    BufferView w_up;       // BF16 [hc * D, rank]
    BufferView w_inj;      // BF16 [hc, hc * D] (has_inj)
    BufferView normed;     // scratch BF16 [rows, hc * D]
    BufferView d;          // scratch BF16 [rows, rank]
    BufferView a;          // scratch BF16 [rows, rank]
    BufferView u;          // scratch BF16 [rows, hc * D]
    BufferView inj_raw;    // scratch BF16 [rows, hc] (has_inj)
    BufferView x_in;       // out BF16 [rows, D]
    BufferView inj;        // out BF16 [rows, hc] (has_inj)
    uint32_t   rows     = 1;
    uint32_t   d_model  = 2048;
    uint32_t   hc_count = 4;
    uint32_t   rank     = 256;
    float      eps      = kRmsEps;
    bool       has_inj  = true;
};

// v0.11 fused HcRead tail for an NVFP4_G16 `up` projection (rollback: STATOR_NO_V11_HC_FUSE=1, re-read per call):
//   x_in = qw4_hc_mix(normed, u),  u = nvfp4_gemv_exact(a, up)   WITHOUT the [rows, hc * D] `u` round trip.
// Bitwise contract: x_in is BITWISE identical to nvfp4_gemv_exact(up) on its v0.9.0 vec16 path (vec16_enabled(), w 16 B
// and s_block 2 B aligned) followed by Qwen4Kernels::hc_mix, for every row count. For rank in {64, 128, 256, 512}
// nvfp4_v16_lanes(hc * D, rank) == rank / 32, i.e. every lane owns exactly ONE 32-element chunk: u_n = rA(s_t *
// xor_tree_L(acc0 + acc1)), acc0 / acc1 = fmaf chains over chunk elements 0..15 / 16..31 (same E2M1 / E4M3 dequant),
// then M_s = rA(sigmoid(u_s)), P_s = rA(M_s * N_s), x_in = rA((P_0 + .. + P_{hc-1}) / hc) (FP32, ascending s).
// The caller (qwen4_graph.cpp hc_read) only selects it where the unfused `up` GEMV would take that vec16 exact path.
struct HcUpMixNvfp4Args {
    BufferView a;          // BF16 [rows, rank] (dense; 4-byte aligned)
    BufferView w_up;       // U8 [hc * D, rank / 2] packed E2M1 (16-byte aligned)
    BufferView s_block;    // U8 [hc * D, rank / 16] E4M3 block scales (2-byte aligned)
    BufferView s_tensor;   // F32 [1] (optional; invalid => tensor_scale)
    BufferView normed;     // BF16 [rows, hc * D]
    BufferView x_in;       // out BF16 [rows, D] (must not alias a / normed)
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   rank         = 64;
    float      tensor_scale = 1.0f;
};

inline constexpr const char* kHcUpMixDisableEnv = "STATOR_NO_V11_HC_FUSE";
inline constexpr uint32_t    kHcUpMixRowsPerBlock = 4u;   // rows per block (grid.y = ceil(rows / 4))
inline constexpr uint32_t    kHcUpMixThreads      = 64u;  // threads per block (64 / (rank / 32) columns per block)

// Shapes qw4_hc_up_mix_nvfp4 supports: rank in {64, 128, 256, 512}, hc_count 1..8, rows >= 1 (grid.y <= 65535).
inline constexpr bool hc_up_mix_nvfp4_shape_ok(uint32_t rows, uint32_t d_model, uint32_t hc_count,
                                               uint32_t rank) noexcept {
    return rows >= 1u && (rows + kHcUpMixRowsPerBlock - 1u) / kHcUpMixRowsPerBlock <= 65535u && d_model >= 1u &&
           hc_count >= 1u && hc_count <= 8u && (rank == 64u || rank == 128u || rank == 256u || rank == 512u) &&
           uint64_t(hc_count) * d_model <= 0xFFFFFFFFull;
}

// STATOR_NO_V11_HC_FUSE unset / "" / "0" => fused path allowed. Re-read on EVERY call (never cached).
inline bool hc_up_mix_nvfp4_enabled() noexcept {
    const char* v = std::getenv(kHcUpMixDisableEnv);
    return !(v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0'));
}

struct HcWriteArgs {
    BufferView x;          // BF16 [rows, x_row_stride] in/out
    BufferView y;          // BF16 [rows, y_stride]
    BufferView inj;        // BF16 [rows, inj_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   x_row_stride = 0;
    uint32_t   y_stride     = 0;
    uint32_t   inj_stride   = 0;
};

struct EmbedArgs {
    BufferView ids;        // I32 [rows]
    BufferView embed;      // BF16 [vocab, D]
    BufferView x;          // BF16 [rows, x_row_stride]
    uint32_t   rows         = 1;
    uint32_t   d_model      = 2048;
    uint32_t   hc_count     = 4;
    uint32_t   vocab        = 0;
    uint32_t   x_row_stride = 0;
};

struct RopeArgs {
    BufferView x;          // BF16
    BufferView positions;  // I32 [3, pos_stride] (T, H, W)
    BufferView inv_freq;   // F32 [32]
    BufferView y;          // BF16 (may equal x)
    uint32_t   rows          = 1;
    uint32_t   heads         = 1;
    uint32_t   head_dim      = 256;
    uint32_t   x_row_stride  = 0;
    uint32_t   x_head_stride = 0;
    uint32_t   y_row_stride  = 0;
    uint32_t   y_head_stride = 0;
    uint32_t   pos_stride    = 0;  // 0 => rows
    uint32_t   sec_h         = 11;
    uint32_t   sec_w         = 10;
};

struct GdnConvArgs {
    BufferView mixed;      // BF16 [rows, x_stride] pre-conv
    BufferView state_in;   // BF16 [3, C]
    BufferView w;          // BF16 [C, 4] (checkpoint [C, 1, 4])
    BufferView y;          // BF16 [rows, y_stride]
    BufferView state_out;  // BF16 [3, C] (!= state_in)
    BufferView tape;       // U8 [rows - 1, tape_row_bytes] (write_tape)
    uint32_t   rows           = 1;
    uint32_t   channels       = 8192;
    uint32_t   x_stride       = 0;
    uint32_t   y_stride       = 0;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
    uint32_t   tape_mixed_off = 0;
};

struct RingCommitArgs {
    BufferView old_state;  // BF16 [lags, C]
    BufferView rows;       // U8 source rows
    BufferView new_state;  // BF16 [lags, C] (!= old_state)
    uint32_t   lags          = 3;
    uint32_t   channels      = 8192;
    uint32_t   accepted      = 1;
    uint32_t   src_row_bytes = 0;
    uint32_t   src_off_bytes = 0;
};

struct GdnGatesArgs {
    BufferView a, b;           // BF16 [rows, *_stride]
    BufferView a_log, dt_bias; // BF16 [hv]
    BufferView beta, g;        // F32 [rows, hv]
    uint32_t   rows     = 1;
    uint32_t   hv       = 32;
    uint32_t   a_stride = 0;
    uint32_t   b_stride = 0;
};

struct GdnRecurrentArgs {
    BufferView qkv;        // BF16 [rows, qkv_stride] post-conv (q | k | v)
    BufferView beta, g;    // F32 [rows, hv]
    BufferView state_in;   // F32 [hv, 128, 128]
    BufferView state_out;  // F32 [hv, 128, 128] (may alias state_in: each thread owns its own entries)
    BufferView out;        // BF16 [rows, hv, 128] (write_out)
    BufferView tape;       // U8 [rows - 1, tape_row_bytes] (write_tape)
    uint32_t   rows           = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   qkv_stride     = 0;  // 0 => 2*hk*128 + hv*128
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;  // 0 => gdn_tape_row_bytes(hk, hv)
};

struct GdnReplayArgs {
    BufferView tape;       // U8 [accepted, tape_row_bytes]
    BufferView state_in;   // F32 committed
    BufferView state_out;  // F32
    uint32_t   accepted       = 1;
    uint32_t   hv             = 32;
    uint32_t   hk             = 16;
    uint32_t   tape_row_bytes = 0;
};

struct GdnChunkArgs {
    BufferView qkv;        // BF16 [tokens, qkv_stride] post-conv
    BufferView beta, g;    // F32 [tokens, hv]
    BufferView work;       // F32 scratch [n_chunks, hv, QW4_GDN_WORK_FLOATS]
    BufferView state_in;   // F32 [hv, 128, 128]
    BufferView state_out;  // F32 (may alias state_in)
    BufferView out;        // BF16 [tokens, hv, 128]
    uint32_t   tokens     = 0;
    uint32_t   hv         = 32;
    uint32_t   hk         = 16;
    uint32_t   qkv_stride = 0;
};
inline constexpr uint64_t gdn_chunk_work_bytes(uint32_t tokens, uint32_t hv) {
    return uint64_t((tokens + QW4_GDN_CHUNK - 1) / QW4_GDN_CHUNK) * hv * QW4_GDN_WORK_FLOATS * 4ull;
}

struct QsaCompressArgs {
    BufferView k_rows;     // BF16 [rows, k_stride] raw indexer k for positions pos0..pos0+rows-1
    BufferView tail;       // BF16 [4, 128] committed tail ring
    BufferView w_norm;     // BF16 [128] k_layernorm
    BufferView inv_freq;   // F32 [32]
    BufferView pool;       // BF16 [G, 128]
    uint32_t   pos0     = 0;
    uint32_t   rows     = 1;
    uint32_t   k_stride = 0;
    float      eps      = kRmsEps;
};

struct QsaTailCommitArgs {
    BufferView k_rows;     // BF16 [accepted, k_stride]
    BufferView tail;       // BF16 [4, 128]
    uint32_t   pos0     = 0;
    uint32_t   accepted = 1;
    uint32_t   k_stride = 0;
};

struct QsaScoreArgs {
    BufferView q;          // BF16 [rows, q_row_stride]
    BufferView pool;       // BF16 [G, 128]
    BufferView scores;     // F32 [rows, score_stride]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   n_heads       = 4;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 128;
    uint32_t   score_stride  = 0;  // 0 => cg(pos0 + rows - 1)
};

struct QsaTopkArgs {
    BufferView scores;     // F32 [rows, score_stride]
    BufferView sel;        // I32 [rows, sel_stride]
    BufferView sel_count;  // U32 [rows]
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   budget_groups = kQsaBudgetGroups;
    uint32_t   score_stride  = 0;
    uint32_t   sel_stride    = 0;  // 0 => budget_groups
};

struct KvAppendArgs {
    BufferView k, v;           // BF16 [rows, *_row_stride]
    BufferView page_table;     // I32
    BufferView k_pool, v_pool; // BF16 paged pools
    uint32_t   rows         = 1;
    uint32_t   pos0         = 0;
    uint32_t   hk           = 2;
    uint32_t   head_dim     = 256;
    uint32_t   page_tokens  = 256;
    uint32_t   k_row_stride = 0;
    uint32_t   v_row_stride = 0;
};

struct AttnArgs {
    BufferView q;              // BF16 (after q_norm + rope)
    BufferView gate;           // BF16 output gate
    BufferView k_pool, v_pool; // BF16 paged
    BufferView page_table;     // I32
    BufferView sel;            // I32 [rows, sel_stride]  (sparse)
    BufferView sel_count;      // U32 [rows]              (sparse)
    BufferView out;            // BF16
    uint32_t   rows          = 1;
    uint32_t   pos0          = 0;
    uint32_t   heads         = 16;
    uint32_t   hk            = 2;
    uint32_t   head_dim      = 256;
    uint32_t   page_tokens   = 256;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 0;
    uint32_t   g_row_stride  = 0;
    uint32_t   g_head_stride = 0;
    uint32_t   o_row_stride  = 0;
    uint32_t   o_head_stride = 0;
    bool       sparse        = false;
    uint32_t   sel_stride    = kQsaBudgetGroups;
    float      scale         = 0.0f; // 0 => 1 / sqrt(head_dim)
};

struct PleIdsArgs {
    BufferView ids;        // I32 [rows]
    BufferView consts;     // Qw4PleHashConsts
    BufferView row_ids;    // U32 [rows, 16]
    uint32_t   rows = 1;
    int32_t    eos  = kPleEosId;
    int32_t    ctx0 = kPleEosId;
    int32_t    ctx1 = kPleEosId;
};

struct PleGatherArgs {
    BufferView table;      // U8 [table_rows, head_dim]
    BufferView row_ids;    // U32 [rows, n_heads]
    BufferView e;          // BF16 [rows, out_stride]
    uint32_t   rows       = 1;
    uint32_t   n_heads    = 16;
    uint32_t   head_dim   = 128;
    uint32_t   out_stride = 0;
    float      scale      = kPleScalarScale;
};

struct PleGateArgs {
    BufferView k, q, v, g;     // BF16
    uint32_t   rows     = 1;
    uint32_t   hc_count = 4;
    uint32_t   d_model  = 2048;
    uint32_t   k_stride = 0;
    uint32_t   q_stride = 0;
    uint32_t   v_stride = 0;
    uint32_t   g_stride = 0;
};

struct PleConvArgs {
    BufferView gn;         // BF16 [rows, gn_stride]
    BufferView ring_in;    // BF16 [9, C]
    BufferView w;          // BF16 [C, 4]
    BufferView g;          // BF16 [rows, g_stride]
    BufferView x;          // BF16 [rows, x_stride] in/out
    BufferView ple_out;    // BF16 (write_ple)
    BufferView ring_out;   // BF16 [9, C] (!= ring_in)
    uint32_t   rows       = 1;
    uint32_t   channels   = 8192;
    uint32_t   gn_stride  = 0;
    uint32_t   g_stride   = 0;
    uint32_t   x_stride   = 0;
    bool       write_ple  = false;
    uint32_t   ple_stride = 0;
};

// Full PLE block (contract §5.5) for <= 8 rows: X <- rA(X + PLE(X, E)).
struct PleLayerArgs {
    BufferView e;          // BF16 [rows, D] gathered n-gram embedding
    BufferView x;          // BF16 [rows, hc * D] streams (in/out)
    BufferView w_key;      // BF16 [hc * D, D]
    BufferView w_value;    // BF16 [D, D]
    BufferView w_norm_key, w_norm_query, w_norm_conv; // BF16 [hc * D]
    BufferView w_conv;     // BF16 [hc * D, 4]
    BufferView ring_in;    // BF16 [9, hc * D]
    BufferView ring_out;   // BF16 [9, hc * D]
    // scratch
    BufferView kp, kn, qn, v, g, gn; // BF16
    BufferView ple_out;    // optional BF16 [rows, hc * D]
    uint32_t   rows     = 1;
    uint32_t   d_model  = 2048;
    uint32_t   hc_count = 4;
    float      eps      = kRmsEps;
};

struct ArgmaxArgs {
    BufferView logits;     // F32 [rows, stride]
    BufferView ids;        // I32 [rows]
    BufferView vals;       // F32 [rows]
    uint32_t   rows   = 1;
    uint32_t   vocab  = 0;
    uint32_t   stride = 0;
};

struct SampleArgs {
    BufferView logits;     // F32 [rows, stride]
    BufferView ids;        // I32 [rows]
    uint32_t   rows        = 1;
    uint32_t   vocab       = 0;
    uint32_t   stride      = 0;
    uint64_t   seed        = 0;
    uint32_t   pos0        = 0;
    float      temperature = 1.0f;
    float      softcap     = 0.0f; // Qwen4: no final softcap
};

struct ModeBArgs {
    BufferView logits;     // F32 [n_seq, rows, logit_stride] target logits (K + 1 rows)
    BufferView q_probs;    // F32 [n_seq, rows - 1, q_stride] draft distributions
    BufferView drafts;     // I32 [n_seq, rows - 1]
    BufferView tokens;     // I32 [n_seq, rows]
    BufferView count;      // U32 [n_seq]
    uint32_t   rows         = 2;
    uint32_t   vocab        = 0;
    uint32_t   logit_stride = 0;
    uint32_t   q_stride     = 0;
    uint64_t   seed         = 0;
    uint32_t   pos0         = 0;
    float      temperature  = 1.0f;
    float      softcap      = 0.0f;
    uint32_t   n_seq        = 1;
};

struct PhiloxArgs {
    BufferView out;        // U32x4 [count]
    uint32_t   count  = 0;
    uint64_t   key    = 0;
    uint32_t   ctr_x0 = 0;
    uint32_t   ctr_y  = 0;
    uint32_t   ctr_z  = 0;
    uint32_t   ctr_w  = 0;
};

// ---------------------------------------------------------------------------------------------------------------
// Dispatchers. Every method validates its arguments (cheap integer checks, no allocation), then enqueues on
// `static_cast<cudaStream_t>(s.raw_stream())`. Launch failures map to ErrorCode::CudaError.
// ---------------------------------------------------------------------------------------------------------------
class Qwen4Kernels final {
public:
    // No pipelines to resolve on CUDA (kernels are linked in); records the device so the cache is "ready".
    Status init(CudaDevice& dev);
    bool   ready() const noexcept { return ready_; }

    // Dense / FP8 GEMV
    Status bf16_gemv(CudaStream& s, const Bf16GemvArgs& a) const;
    Status bf16_gemv_pair(CudaStream& s, const Bf16GemvPairArgs& a) const;
    Status fp8b128_gemv(CudaStream& s, const Fp8GemvArgs& a) const;

    // MoE
    Status moe_route(CudaStream& s, const MoeRouteArgs& a) const;
    Status moe_union(CudaStream& s, const MoeUnionArgs& a) const;
    Status moe_gate_up(CudaStream& s, const MoeGateUpArgs& a) const;
    Status moe_down(CudaStream& s, const MoeDownArgs& a) const;
    Status swiglu(CudaStream& s, const SwigluArgs& a) const;
    Status moe_combine(CudaStream& s, const MoeCombineArgs& a) const;
    Status moe_layer(CudaStream& s, const MoeLayerArgs& a) const;

    // Norms / HC / RoPE
    Status rmsnorm(CudaStream& s, const RmsNormArgs& a) const;
    Status rmsnorm_gated(CudaStream& s, const GatedNormArgs& a) const;
    Status hc_read(CudaStream& s, const HcReadArgs& a) const;
    Status hc_lowrank_act(CudaStream& s, const HcReadArgs& a) const;
    Status hc_mix(CudaStream& s, const HcReadArgs& a) const;
    Status hc_up_mix_nvfp4(CudaStream& s, const HcUpMixNvfp4Args& a) const; // v0.11 (see HcUpMixNvfp4Args)
    Status hc_write(CudaStream& s, const HcWriteArgs& a) const;
    Status embed_hc_init(CudaStream& s, const EmbedArgs& a) const;
    Status rope64(CudaStream& s, const RopeArgs& a) const;

    // Gated DeltaNet
    Status gdn_conv(CudaStream& s, const GdnConvArgs& a) const;
    Status ring_commit(CudaStream& s, const RingCommitArgs& a) const;
    Status gdn_gates(CudaStream& s, const GdnGatesArgs& a) const;
    Status gdn_recurrent(CudaStream& s, const GdnRecurrentArgs& a) const;
    Status gdn_replay(CudaStream& s, const GdnReplayArgs& a) const;
    Status gdn_chunk(CudaStream& s, const GdnChunkArgs& a) const;

    // QSA + attention
    Status qsa_compress(CudaStream& s, const QsaCompressArgs& a) const;
    Status qsa_tail_commit(CudaStream& s, const QsaTailCommitArgs& a) const;
    Status qsa_score(CudaStream& s, const QsaScoreArgs& a) const;
    Status qsa_topk(CudaStream& s, const QsaTopkArgs& a) const;
    Status kv_append(CudaStream& s, const KvAppendArgs& a) const;
    Status attn_decode(CudaStream& s, const AttnArgs& a) const;
    Status attn_ref(CudaStream& s, const AttnArgs& a) const;

    // PLE
    Status ple_ngram_ids(CudaStream& s, const PleIdsArgs& a) const;
    Status ple_gather(CudaStream& s, const PleGatherArgs& a) const;
    Status ple_gate(CudaStream& s, const PleGateArgs& a) const;
    Status ple_conv(CudaStream& s, const PleConvArgs& a) const;
    Status ple_layer(CudaStream& s, const PleLayerArgs& a) const;

    // Sampling
    Status argmax(CudaStream& s, const ArgmaxArgs& a) const;
    Status sample(CudaStream& s, const SampleArgs& a) const;
    Status spec_verify_mode_b(CudaStream& s, const ModeBArgs& a) const;
    Status philox_fill(CudaStream& s, const PhiloxArgs& a) const;

private:
    Status attn_common(CudaStream& s, const AttnArgs& a, Kernel k) const;

    bool ready_ = false;
};

static_assert(std::is_final_v<Qwen4Kernels>, "Qwen4Kernels must be final (AGENTS.md §3.1)");

// v0.21.0 MoE combine V3 rollback flag (STATOR_NO_V21_MOE_COMBINE_V3: set && != "0" disables => V1 BF16 y_experts +
// qw4_moe_combine_vec8_v2 and `out` always stored). Re-read on EVERY call, never cached (CUDA Graph captures read it
// on the host at capture time).
inline constexpr const char* kMoeCombineV3DisableEnv = "STATOR_NO_V21_MOE_COMBINE_V3";
bool moe_combine_v3_enabled() noexcept;

// Test-only (v0.21.0): cudaFuncAttributes of qw4_moe_combine_acc_v21 (max localSizeBytes / numRegs / static SMEM).
Status moe_combine_v21_probe_for_test(uint32_t* local_bytes, uint32_t* regs, uint32_t* static_smem);

} // namespace stator::qwen4
