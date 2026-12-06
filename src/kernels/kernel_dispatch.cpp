// src/kernels/kernel_dispatch.cpp — public family-agnostic sampler dispatchers (pure C++20, no CUDA headers).
//
// Validates SamplerDispatchParams (ErrorCode::InvalidArgument with a descriptive message) and forwards to the internal
// launchers defined in sampler_exact.cu. No allocation / synchronisation / blocking copies on the success path (the
// dispatch is CUDA-graph captured); strings are only built on the error path.
//
// Validation (both greedy and Mode B; the sampling fields are checked for greedy too):
//   1 <= rows <= kMaxTokensPerStep when mode_b or out_feedback.valid(), else 1 <= rows <= 65535;
//   1 <= vocab_real <= vocab_stride; vocab_real <= INT32_MAX;
//   logits_f32 valid, 4 B aligned, size >= ((rows-1) * vocab_stride + vocab_real) * 4;
//   out_tokens_i32 valid, 4 B aligned, size >= rows * 4;
//   temperature finite >= 0; 0 < top_p <= 1; top_k >= 0; 0 <= min_p <= 1; logit_softcap finite >= 0;
//   out_feedback (if valid): size >= sizeof(TokenFeedbackSlot), dev_addr % 64 == 0;
//   Mode B with temperature > 0 and rows > 1: draft_probs_f32 valid, 4 B aligned,
//     size >= ((rows-2) * vocab_stride + vocab_real) * 4.

#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"
#include "stator/types.hpp"

#include <cmath>
#include <cstdint>
#include <string>

namespace stator {

namespace detail {
Status st_launch_sample_greedy(void* raw_stream, const SamplerDispatchParams& p);
Status st_launch_sample_mode_b(void* raw_stream, const SamplerDispatchParams& p);
} // namespace detail

namespace {

Status st_invalid(const char* fn, const std::string& what) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(fn) + ": " + what);
}

std::string st_u64(uint64_t v) { return std::to_string(v); }

Status st_check_view4(const char* fn, const char* name, const BufferView& v, uint64_t need_bytes) {
    if (!v.valid()) {
        return st_invalid(fn, std::string(name) + " is not a valid buffer view");
    }
    if (v.dev_addr % 4u != 0u) {
        return st_invalid(fn, std::string(name) + " device address must be 4-byte aligned");
    }
    if (v.size < need_bytes) {
        return st_invalid(fn, std::string(name) + " too small: " + st_u64(v.size) + " B < required " +
                                  st_u64(need_bytes) + " B");
    }
    return Status::Ok();
}

Status st_validate_sampler(const char* fn, const SamplerDispatchParams& p, bool mode_b) {
    const uint32_t max_rows = (mode_b || p.out_feedback.valid()) ? kMaxTokensPerStep : 65535u;
    if (p.rows < 1u || p.rows > max_rows) {
        return st_invalid(fn, "rows must be in [1, " + st_u64(max_rows) + "], got " + st_u64(p.rows));
    }
    if (p.vocab_real < 1u) {
        return st_invalid(fn, "vocab_real must be >= 1");
    }
    if (p.vocab_real > p.vocab_stride) {
        return st_invalid(fn, "vocab_real (" + st_u64(p.vocab_real) + ") exceeds vocab_stride (" +
                                  st_u64(p.vocab_stride) + ")");
    }
    if (p.vocab_real > 0x7FFFFFFFu) {
        return st_invalid(fn, "vocab_real exceeds INT32_MAX");
    }

    const uint64_t rows   = p.rows;
    const uint64_t stride = p.vocab_stride;
    const uint64_t vocab  = p.vocab_real;

    Status st = st_check_view4(fn, "logits_f32", p.logits_f32, ((rows - 1u) * stride + vocab) * 4u);
    if (!st.ok()) {
        return st;
    }
    st = st_check_view4(fn, "out_tokens_i32", p.out_tokens_i32, rows * 4u);
    if (!st.ok()) {
        return st;
    }

    if (!(std::isfinite(p.temperature) && p.temperature >= 0.0f)) {
        return st_invalid(fn, "temperature must be finite and >= 0");
    }
    if (!(p.top_p > 0.0f && p.top_p <= 1.0f)) {
        return st_invalid(fn, "top_p must be in (0, 1]");
    }
    if (p.top_k < 0) {
        return st_invalid(fn, "top_k must be >= 0");
    }
    if (!(p.min_p >= 0.0f && p.min_p <= 1.0f)) {
        return st_invalid(fn, "min_p must be in [0, 1]");
    }
    if (!(std::isfinite(p.logit_softcap) && p.logit_softcap >= 0.0f)) {
        return st_invalid(fn, "logit_softcap must be finite and >= 0");
    }

    if (p.out_feedback.valid()) {
        if (p.out_feedback.size < sizeof(TokenFeedbackSlot)) {
            return st_invalid(fn, "out_feedback too small: " + st_u64(p.out_feedback.size) + " B < " +
                                      st_u64(sizeof(TokenFeedbackSlot)) + " B");
        }
        if (p.out_feedback.dev_addr % 64u != 0u) {
            return st_invalid(fn, "out_feedback device address must be 64-byte aligned");
        }
    }

    if (mode_b && p.temperature > 0.0f && p.rows > 1u) {
        st = st_check_view4(fn, "draft_probs_f32", p.draft_probs_f32, ((rows - 2u) * stride + vocab) * 4u);
        if (!st.ok()) {
            return st;
        }
    }
    return Status::Ok();
}

} // namespace

Status st_dispatch_sample_greedy(CudaStream& stream, const SamplerDispatchParams& p) {
    Status st = st_validate_sampler("st_dispatch_sample_greedy", p, false);
    if (!st.ok()) {
        return st;
    }
    return detail::st_launch_sample_greedy(stream.raw_stream(), p);
}

Status st_dispatch_sample_mode_b(CudaStream& stream, const SamplerDispatchParams& p) {
    Status st = st_validate_sampler("st_dispatch_sample_mode_b", p, true);
    if (!st.ok()) {
        return st;
    }
    return detail::st_launch_sample_mode_b(stream.raw_stream(), p);
}

} // namespace stator
