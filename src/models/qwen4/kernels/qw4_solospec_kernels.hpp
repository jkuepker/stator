#pragma once

// src/models/qwen4/kernels/qw4_solospec_kernels.hpp — Qwen4 SoloSpec CUDA kernel dispatch contracts.
//
// PURE C++20 header (no <cuda_runtime.h>). Every `__global__` kernel lives in:
//   * `qw4_solospec_lora_mma.cu`      (--use_fast_math; draft LoRA A/B update, one-pass row-range ready)
//   * `qw4_solospec_draft_screen.cu`  (--use_fast_math; soft carry embed, block-shared MoE Eq. 9, bidir attn, top-K)
//   * `qw4_solospec_verify_exact.cu`  (IEEE-strict; TreePlan32 attn, GDN 4-slot DFS/commit, conv, KV compact, verdict)

#include "models/qwen4/qwen4_solospec.hpp"
#include "models/qwen4/qwen4_tree_spec.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator::qwen4 {

// ---------------------------------------------------------------------------------------------------------------
// Runtime LoRA: y[row_start .. +row_count] += scale * B(A x[row_start .. +row_count])  (BF16 in/out, F32 tmp)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecLoraAddArgs {
    BufferView x;          // BF16 [total_rows, k_in]
    BufferView a;          // BF16 [rank, k_in]
    BufferView b;          // BF16 [n_out, rank]
    BufferView tmp;        // F32  [row_count, rank] scratch
    BufferView y;          // BF16 [total_rows, n_out] (updated in place on [row_start, row_start + row_count))
    uint32_t   row_start = 0;
    uint32_t   row_count = 0;
    uint32_t   k_in      = 0;
    uint32_t   rank      = 0;
    uint32_t   n_out     = 0;
    float      scale     = 1.0f;
};
Status dispatch_solospec_lora_add(CudaStream& s, const SoloSpecLoraAddArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// Draft Pass: Soft-token Prediction Carry embedding + 4-stream HC init (mirrors embed_hc_init)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecSoftEmbedArgs {
    BufferView carry;      // SoloSpecCarryBlock (device POD)
    BufferView embed;      // BF16 [vocab, d_model]
    BufferView x;          // BF16 [rows, hc_count * d_model]
    uint32_t   rows     = 0;
    uint32_t   d_model  = 0;
    uint32_t   hc_count = 4;
    uint32_t   vocab    = 0;
};
Status dispatch_solospec_soft_embed_hc_init(CudaStream& s, const SoloSpecSoftEmbedArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// Draft Pass: Block-shared MoE routing (Paper App. A.3, Eq. 9)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecBlockMoeRouteArgs {
    BufferView logits;      // BF16 [rows, n_experts] router logits
    BufferView ids;         // I32  [rows, k_e] output (every row shares the same k_e expert ids)
    BufferView weights;     // BF16 [rows, k_e] output (renormalized p^eta / sum p^eta)
    BufferView probs;       // F32  [rows, n_experts] scratch/output softmax probs
    BufferView union_ids;   // I32  [k_e] output (sorted shared expert ids)
    BufferView union_count; // I32  [1] output (= k_e)
    uint32_t   rows      = 0;
    uint32_t   n_experts = 0;
    uint32_t   k_e       = 8;
    float      eta       = kSoloSpecBlockMoeEta;
};
Status dispatch_solospec_block_moe_route(CudaStream& s, const SoloSpecBlockMoeRouteArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// Draft Pass: Bidirectional intra-block attention (causal over [0, kv_len), bidirectional over [kv_len, kv_len + rows))
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecBidirAttnArgs {
    BufferView q;             // BF16 [rows, q_row_stride]
    BufferView gate;          // BF16 [rows, g_row_stride] (offset by +hd into qg)
    BufferView k_pool;        // BF16 paged KV pool
    BufferView v_pool;        // BF16 paged KV pool
    BufferView page_table;    // I32  [num_pages]
    BufferView sel;           // I32  [rows, sel_stride] (used only when sparse == true)
    BufferView sel_count;     // U32  [rows]             (used only when sparse == true)
    BufferView out;           // BF16 [rows, o_row_stride]
    uint32_t   rows          = 0;
    uint32_t   kv_len        = 0;
    uint32_t   heads         = 0;
    uint32_t   hk            = 0;
    uint32_t   head_dim      = 0;
    uint32_t   page_tokens   = 0;
    uint32_t   q_row_stride  = 0;
    uint32_t   q_head_stride = 0;
    uint32_t   g_row_stride  = 0;
    uint32_t   g_head_stride = 0;
    uint32_t   o_row_stride  = 0;
    uint32_t   o_head_stride = 0;
    bool       sparse        = false;
    uint32_t   sel_stride    = 0;
};
Status dispatch_solospec_bidir_attn(CudaStream& s, const SoloSpecBidirAttnArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// Top-K extraction over [rows, vocab] F32 logits (draft candidates & verifier carry top-k)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecTopKArgs {
    BufferView logits;       // F32 [rows, logit_stride]
    BufferView out_ids;      // I32 [rows, k]
    BufferView out_logp;     // F32 [rows, k] (optional; valid() => write log-probs)
    BufferView out_probs;    // F32 [rows, k] (optional; valid() => write softmax probs)
    uint32_t   rows         = 0;
    uint32_t   vocab        = 0;
    uint32_t   logit_stride = 0;
    uint32_t   k            = 10; // <= kSoloSpecMaxTopK (20)
    float      temperature  = 1.0f; // <= 0 treated as 1.0 for log-softmax distribution
};
Status dispatch_solospec_logits_topk(CudaStream& s, const SoloSpecTopKArgs& a);

// ---------------------------------------------------------------------------------------------------------------
// IEEE-Strict Verify Pass (R <= 32 TreePlan32, 0-bit identical to sequential R = 1 decode along every path)
// ---------------------------------------------------------------------------------------------------------------
struct SoloSpecTree32AttnArgs {
    BufferView      plan;          // TreePlan32 (device POD)
    BufferView      q;             // BF16 [rows, q_row_stride]
    BufferView      gate;          // BF16 [rows, g_row_stride]
    BufferView      k_pool;
    BufferView      v_pool;
    BufferView      page_table;
    BufferView      sel;
    BufferView      sel_count;
    BufferView      out;
    uint32_t        rows          = 0;
    uint32_t        kv_len        = 0;
    uint32_t        heads         = 0;
    uint32_t        hk            = 0;
    uint32_t        head_dim      = 0;
    uint32_t        page_tokens   = 0;
    uint32_t        q_row_stride  = 0;
    uint32_t        q_head_stride = 0;
    uint32_t        g_row_stride  = 0;
    uint32_t        g_head_stride = 0;
    uint32_t        o_row_stride  = 0;
    uint32_t        o_head_stride = 0;
    bool            sparse        = false;
    uint32_t        sel_stride    = 0;
    TreeAttnVariant variant       = TreeAttnVariant::Auto;
};
Status dispatch_solospec_tree32_attn_exact(CudaStream& s, const SoloSpecTree32AttnArgs& a);

struct SoloSpecTree32GdnConvArgs {
    BufferView plan;          // TreePlan32 (device POD)
    BufferView mixed;         // BF16 [rows, channels]
    BufferView state_in;      // BF16 [3, channels] (read-only)
    BufferView w;             // BF16 [channels, 4]
    BufferView y;             // BF16 [rows, channels]
    BufferView tape;          // optional per-node tape (write_tape == true)
    uint32_t   rows           = 0;
    uint32_t   channels       = 0;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
    uint32_t   tape_mixed_off = 0;
};
Status dispatch_solospec_tree32_gdn_conv_exact(CudaStream& s, const SoloSpecTree32GdnConvArgs& a);

struct SoloSpecTree32GdnConvCommitArgs {
    BufferView plan;
    BufferView verdict;       // TreeVerdict32
    BufferView old_state;     // BF16 [3, channels]
    BufferView src_rows;      // tape or mixed [rows, ...]
    BufferView new_state;     // BF16 [3, channels]
    uint32_t   rows          = 0;
    uint32_t   channels      = 0;
    uint32_t   src_row_bytes = 0;
    uint32_t   src_off_bytes = 0;
};
Status dispatch_solospec_tree32_gdn_conv_commit_exact(CudaStream& s, const SoloSpecTree32GdnConvCommitArgs& a);

struct SoloSpecTree32GdnArgs {
    BufferView plan;          // TreePlan32 (device POD)
    BufferView qkv;           // BF16 [rows, (2*hk + hv) * 128]
    BufferView beta;          // F32  [rows, hv]
    BufferView g;             // F32  [rows, hv]
    BufferView state_base;    // F32  [hv, 128, 128] (ping, READ-ONLY)
    BufferView state_out;     // F32  [hv, 128, 128] (pong; optional: invalid => no state written, draft read-only!)
    BufferView scratch[kSoloSpecGdnScratchSlots]; // 4 transient slots (each [hv, 128, 128] F32)
    BufferView out;           // BF16 [rows, hv * 128]
    BufferView tape;          // optional per-node replay tape
    uint32_t   rows           = 0;
    uint32_t   hv             = 0;
    uint32_t   hk             = 0;
    bool       write_out      = true;
    bool       write_tape     = false;
    uint32_t   tape_row_bytes = 0;
};
Status dispatch_solospec_tree32_gdn_recurrent_exact(CudaStream& s, const SoloSpecTree32GdnArgs& a);

struct SoloSpecTree32GdnCommitArgs {
    BufferView plan;
    BufferView verdict;       // TreeVerdict32
    BufferView tape;
    BufferView state_base;    // ping (read-only)
    BufferView state_out;     // pong
    uint32_t   rows           = 0;
    uint32_t   hv             = 0;
    uint32_t   hk             = 0;
    uint32_t   tape_row_bytes = 0;
};
Status dispatch_solospec_tree32_gdn_commit_exact(CudaStream& s, const SoloSpecTree32GdnCommitArgs& a);

struct SoloSpecTree32KvCompactArgs {
    BufferView verdict;       // TreeVerdict32
    BufferView k_pool;
    BufferView v_pool;
    BufferView page_table;
    uint32_t   rows        = 0;
    uint32_t   kv_len      = 0;
    uint32_t   hk          = 0;
    uint32_t   head_dim    = 0;
    uint32_t   page_tokens = 0;
};
Status dispatch_solospec_tree32_kv_compact_exact(CudaStream& s, const SoloSpecTree32KvCompactArgs& a);

struct SoloSpecTree32VerdictArgs {
    BufferView plan;          // TreePlan32
    BufferView logits;        // F32 [rows, logit_stride] (required when T > 0 or target_argmax invalid)
    BufferView target_argmax; // I32 [rows] (optional when T == 0)
    BufferView verdict;       // TreeVerdict32 (output)
    uint32_t   rows         = 0;
    uint32_t   vocab        = 0;
    uint32_t   logit_stride = 0;
    float      temperature  = 0.0f; // <= 0 => T = 0 greedy; > 0 => Philox Gumbel-max sample-and-match
    float      top_p        = 1.0f;
    int32_t    top_k        = 0;
    uint64_t   seed         = 0;
    uint32_t   pos0         = 0;
};
Status dispatch_solospec_tree32_verdict_exact(CudaStream& s, const SoloSpecTree32VerdictArgs& a);

// GPU-stream-ordered BF16 copy for unwired/ATS buffers (e.g. st.qsa_keys[f] <-> ss.qsa_save).
// Avoids cudaMemcpyAsync(cudaMemcpyDefault) synchronous CPU staging on pageable host memory,
// which would race with an in-flight qw4_qsa_compress kernel on the same stream.
Status dispatch_solospec_qsa_key_copy_exact(CudaStream& s, const BufferView& dst, const BufferView& src,
                                            uint32_t count_u16);

} // namespace stator::qwen4
