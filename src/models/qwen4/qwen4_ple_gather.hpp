#pragma once

// src/models/qwen4/qwen4_ple_gather.hpp — CPU gather of the unwired PLE n-gram table (contract §5.2–§5.4).
//
// Each token reads 16 hashed rows of a ~19 GiB table: uncorrelated cache + TLB misses. Wave 12 computes every row id
// first, prefetches ahead of the copy, and splits passes of >= kPleParallelMinRows rows over at most kPleMaxThreads
// threads (the caller + persistent helpers). Every output row depends only on its own token and the two before it, and
// each thread writes only its own rows, so the result is bit-identical to ple_gather_rows_scalar_cpu whatever the split.
// Pure C++ (host only).

#include "qwen4_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <algorithm>
#include <cstdint>
#include <span>
#include <string>

namespace stator::qwen4 {

struct PleWeights {
    bool             present = false;
    BufferView       key, value, norm_key, norm_query, norm_conv, conv;
    const uint8_t*   table      = nullptr; // UNWIRED host pointer (E4M3 [rows, head_dim])
    uint64_t         table_rows = 0;
    uint32_t         head_dim   = 0;
    uint32_t         num_heads  = 0;
    uint32_t         embed_dim  = 0;
    uint32_t         vocab_size = 0;       // 0 => unchecked upper bound (negative ids are still OOB)
    float            scale      = 0.0f;
    PleHashConsts35b consts{};
};

// Defense-in-depth token-ID bounds check for host PLE gathers (negative ids are always OOB; when vocab_size > 0,
// ids >= vocab_size are also OOB).
constexpr bool ple_token_in_bounds(int32_t tok, uint32_t vocab_size) noexcept {
    if (tok < 0) return false;
    return vocab_size == 0u || static_cast<uint32_t>(tok) < vocab_size;
}

// Validates prompt length (1 <= len <= max_model_len) and token IDs (0 <= tok < vocab_size) before touching host or
// device buffers in eval_prompt_logprobs / debug_forward.
inline Status qwen4_validate_token_ids(std::span<const int32_t> ids, uint32_t vocab_size, uint32_t max_model_len,
                                       const char* ctx) {
    const std::string prefix = (ctx != nullptr && ctx[0] != '\0') ? std::string(ctx) : std::string("qwen4");
    if (ids.empty()) return Status::Err(ErrorCode::InvalidArgument, prefix + ": empty prompt");
    if (ids.size() > static_cast<size_t>(max_model_len)) {
        return Status::Err(ErrorCode::ContextOverflow, prefix + ": prompt exceeds max_model_len");
    }
    if (vocab_size == 0u) return Status::Err(ErrorCode::FormatError, prefix + ": invalid vocab_size 0");
    for (int32_t tok : ids) {
        if (tok < 0 || static_cast<uint32_t>(tok) >= vocab_size) {
            return Status::Err(ErrorCode::InvalidArgument, prefix + ": token id out of range");
        }
    }
    return Status::Ok();
}

// Validates a proposed draft chain in-place by truncating at the first OOB token (`tok < 0 || uint32_t(tok) >= vocab`).
// Clamps *expected_acc (when non-null) to the truncated length.
inline uint32_t qwen4_truncate_draft_chain(const int32_t* toks, uint32_t k, uint32_t vocab_size,
                                           double* expected_acc = nullptr) noexcept {
    if (toks == nullptr || k == 0u || vocab_size == 0u) {
        if (expected_acc != nullptr) *expected_acc = 0.0;
        return 0u;
    }
    uint32_t valid = 0u;
    while (valid < k && toks[valid] >= 0 && static_cast<uint32_t>(toks[valid]) < vocab_size) ++valid;
    if (expected_acc != nullptr && valid < k) {
        *expected_acc = std::min(*expected_acc, static_cast<double>(valid));
    }
    return valid;
}

inline constexpr const char* kPleBatchDisableEnv = "STATOR_NO_Q4_W12_PLE_BATCH"; // => scalar loop (read per call)
inline constexpr uint32_t    kPleParallelMinRows = 64; // smaller passes stay on the calling thread
inline constexpr uint32_t    kPleParallelChunk   = 32; // rows claimed at a time
inline constexpr uint32_t    kPleMaxThreads      = 4;  // including the caller

uint16_t f32_to_bf16_rne(float f) noexcept;
float    e4m3_to_f32(uint8_t b) noexcept;

// n-gram row ids for `rows` consecutive tokens: `ctx` = the two ids before ids[0] (initially {EOS, EOS}). Writes
// rows * 16 ids into `out`. Same closed form as the reference tape / `qw4_ple_ngram_ids`.
void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const PleHashConsts35b& hc, uint32_t* out);

// Gather + dequantise the PLE embedding rows for `rows` tokens into `out_bf16` [rows, embed_dim] (BF16 bit patterns):
// out[r, h * head_dim + d] = bf16_rne(e4m3(table[row_id[r, h], d]) * scale). `row_scratch` needs rows * 16 u32.
// No heap allocation after the first large pass has started the helpers. On error the output is unspecified.
Status ple_gather_rows_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           uint32_t* row_scratch, uint16_t* out_bf16);

// The original row-by-row loop: rollback path and test oracle.
Status ple_gather_rows_scalar_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2],
                                  int32_t eos, uint32_t* row_scratch, uint16_t* out_bf16);

} // namespace stator::qwen4
