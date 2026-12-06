#pragma once

// include/stator/kernels.hpp — Family-agnostic CUDA kernel dispatch contracts & numerics invariants.

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>

namespace stator {

struct QuantWeightView {
    BufferView data;
    BufferView scales;
    BufferView amax;
    QuantKind  quant_kind  = QuantKind::None;
    uint32_t   rows        = 0;
    uint32_t   cols        = 0;
    uint16_t   group_size  = 0;
    float      outer_denom = 2688.0f;
};

// Shared sampler contract (common `st_*` kernels in src/kernels/sampler_exact.cu).
struct SamplerDispatchParams {
    BufferView logits_f32;        // [R, vocab_padded] F32
    BufferView draft_probs_f32;   // [R-1, vocab_padded] F32 (optional for Mode B T>0)
    BufferView out_tokens_i32;    // [R] I32
    BufferView out_feedback;      // TokenFeedbackSlot* (optional)
    uint32_t   rows             = 1;
    uint32_t   vocab_real       = 0;
    uint32_t   vocab_stride     = 0;
    float      temperature      = 0.0f;
    float      top_p            = 1.0f;
    int32_t    top_k            = 0;
    float      min_p            = 0.0f;
    float      logit_softcap    = 0.0f; // 30.0f for Inkling2, 0.0f for Qwen4
    uint64_t   philox_seed      = 0;
    uint32_t   philox_offset    = 0;
};

Status st_dispatch_sample_greedy(CudaStream& stream, const SamplerDispatchParams& p);
Status st_dispatch_sample_mode_b(CudaStream& stream, const SamplerDispatchParams& p);

} // namespace stator
