// src/models/nemochonk/nc_graph.cpp — `NemoChonkEngine final`: monomorphic native CUDA (`sm_121a`) engine for
// NemoChonk-Nano-95B-A7B-Preview (TP=1/2 ConnectX-7 RoCEv2, CUDA Graphs, built-in 1-layer MTP depth 1..3).
// Contract: docs/plans/2026-12-25-nemochonk-95b-stator.md.
// Pure C++20 host TU (zero <cuda_runtime.h>).

#include "nc_graph.hpp"

#include "nc_config.hpp"
#include "nc_constants.hpp"
#include "nc_policy.hpp"
#include "nc_sampled_verify.hpp"
#include "nc_state.hpp"
#include "nc_tp_wire.hpp"
#include "nc_weights.hpp"

#include "kernels/nc_dsa_gdp_prefill.hpp"
#include "kernels/nc_dsa_moe.hpp"
#include "kernels/nc_fp8_trunk_mma.hpp"
#include "kernels/nc_gemm_lt.hpp"
#include "kernels/nc_linear.hpp"
#include "kernels/nc_wide_gdp.hpp"

#include "format/hash.hpp"
#include "kernels/host_sampling.hpp"
#include "armature/morph_spec.hpp"
#include "armature/recurrent_cache.hpp"
#include "armature/spec_sampling.hpp"
#include "armature/tokenizer.hpp"
#include "stator/collective.hpp"
#include "stator/cuda_ctx.hpp"
#include "stator/kernels.hpp"
#include "stator/model_registry.hpp"
#include "stator/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#define NCE_TRY(expr)              \
    do {                           \
        Status _st = (expr);       \
        if (!_st.ok()) return _st; \
    } while (0)

namespace stator::nemochonk {

const ModelBackend& backend() noexcept;

namespace {

using Clock = std::chrono::steady_clock;

inline constexpr size_t kNcSystemPromptPinMinTokens = 1024u;

// Lightweight fallback Tekken v15 control-id tokenizer so `create_nemochonk_chat_template` ->
// `leading_system_tokens(prompt)` is always active even on synthetic bundles without `tekken.json`.
class NcTekkenControlTokenizer final : public Tokenizer {
public:
    NcTekkenControlTokenizer() {
        sids_.bos = kTokBos;
        sids_.eos = kTokEos;
        sids_.pad = 11;
        sids_.stop_ids.push_back(kTokEos);
    }
    std::string            kind() const override { return "nemochonk_tekken_control_stub"; }
    uint32_t               vocab_size_real() const noexcept override { return kVocabSize; }
    const SpecialTokenIds& special_ids() const noexcept override { return sids_; }
    int32_t                eos_token_id() const noexcept override { return kTokEos; }
    int32_t                pad_token_id() const noexcept override { return 11; }
    Status encode(std::string_view, bool, std::vector<int32_t>*) const override {
        return Status::Err(ErrorCode::Unsupported, "nemochonk control stub tokenizer does not BPE-encode text");
    }
    std::string decode(const int32_t*, size_t, bool) const override { return {}; }
    std::string token_piece(int32_t) const override { return {}; }
    std::optional<int32_t> special_token_id(std::string_view lit) const override {
        if (lit == "<unk>")               return 0;
        if (lit == "<s>")                 return 1;
        if (lit == "</s>")                return 2;
        if (lit == "[INST]")              return 3;
        if (lit == "[/INST]")             return 4;
        if (lit == "[AVAILABLE_TOOLS]")   return 5;
        if (lit == "[/AVAILABLE_TOOLS]")  return 6;
        if (lit == "[TOOL_RESULTS]")      return 7;
        if (lit == "[/TOOL_RESULTS]")     return 8;
        if (lit == "[TOOL_CALLS]")        return 9;
        if (lit == "[IMG]")               return 10;
        if (lit == "<pad>")               return 11;
        if (lit == "[SYSTEM_PROMPT]")     return 17;
        if (lit == "[/SYSTEM_PROMPT]")    return 18;
        return std::nullopt;
    }

private:
    SpecialTokenIds sids_;
};

armature::cache::SampledWindowConfig make_nc_sampled_window_cfg(uint32_t mtp_depth) {
    armature::cache::SampledWindowConfig c = armature::cache::SampledWindowConfig::nemochonk();
    if (mtp_depth > 0u) c.max_drafts = std::min<uint32_t>(c.max_drafts, mtp_depth);
    return c;
}

inline constexpr uint32_t kNcMtpDeferSoftCap = 64u;
inline constexpr uint32_t kNcMtpDeferBufRows = kNcMtpDeferSoftCap + kNcMtpMaxDepth + 1u;  // 68 rows

std::unique_ptr<armature::SuffixAutomaton> make_nc_mtp_bypass_drafter(bool token_recycler, uint32_t mtp_depth,
                                                                      const SamplingParams* sp = nullptr) {
    armature::cache::ContextCopyConfig c{};
    c.min_proposal_tokens = std::clamp<uint32_t>(mtp_depth > 0u ? mtp_depth : 3u, 1u, 3u);
    std::vector<int32_t> stops;
    if (sp == nullptr || !sp->ignore_eos) {
        stops.push_back(kTokEos);
        if (sp != nullptr) {
            for (int32_t s : sp->stop_token_ids) stops.push_back(s);
        }
    }
    return nc_make_drafter(token_recycler, c, stops);
}

bool env_flag(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
}

uint32_t env_u32(const char* name, uint32_t dflt) noexcept {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    return static_cast<uint32_t>(std::strtoul(v, nullptr, 10));
}

Status parse_trunk_quant_env(NcTrunkQuantMode* out) {
    if (env_flag("STATOR_NO_NC_TRUNK_QUANT") || env_flag("STATOR_NO_NC_TRUNK_FP8")) {
        *out = NcTrunkQuantMode::Bf16;
        return Status::Ok();
    }
    const char* v = std::getenv("STATOR_NC_TRUNK_QUANT");
    if (v == nullptr || v[0] == '\0') {
        *out = NcTrunkQuantMode::E32;
        return Status::Ok();
    }
    std::string s(v);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "bf16" || s == "none" || s == "off" || s == "0") {
        *out = NcTrunkQuantMode::Bf16;
        return Status::Ok();
    }
    if (s == "fp8") {
        *out = NcTrunkQuantMode::Fp8;
        return Status::Ok();
    }
    if (s == "e32") {
        *out = NcTrunkQuantMode::E32;
        return Status::Ok();
    }
    return Status::Err(ErrorCode::InvalidArgument,
                       "nemochonk: invalid STATOR_NC_TRUNK_QUANT='" + std::string(v) + "' (expected bf16|fp8|e32)");
}

const char* trunk_quant_weight_tier(NcTrunkQuantMode m) noexcept {
    switch (m) {
        case NcTrunkQuantMode::E32:  return "e32+mxfp4_g32";
        case NcTrunkQuantMode::Fp8:  return "fp8+mxfp4_g32";
        case NcTrunkQuantMode::Bf16: return "bf16+mxfp4_g32";
    }
    return "bf16+mxfp4_g32";
}

const char* trunk_quant_short_name(NcTrunkQuantMode m) noexcept {
    switch (m) {
        case NcTrunkQuantMode::E32:  return "e32";
        case NcTrunkQuantMode::Fp8:  return "fp8";
        case NcTrunkQuantMode::Bf16: return "bf16";
    }
    return "bf16";
}

struct NcLinearRef {
    BufferView  bf16;
    NcQuantView fp8;
    NcInt4View  int4;
};

NcLinearRef lin_ref(const NcBlockWeights& B, const BufferView& bf16, NcLin idx) noexcept {
    return NcLinearRef{bf16, B.q[idx], B.q4[idx]};
}

NcLinearRef lin_ref_bf16(const BufferView& bf16) noexcept {
    return NcLinearRef{bf16, NcQuantView{}, NcInt4View{}};
}

NcLinearRef lin_ref_output(const NcWeights& w) noexcept {
    return NcLinearRef{w.output, w.output_q, w.output_q4};
}

NcLinearRef lin_ref_mtp(const NcMtpWeights& m, uint32_t i) noexcept {
    return NcLinearRef{m.lin[i], m.lin_q[i], m.lin_q4[i]};
}

void fill_seg(NcGemvSeg* seg, const NcLinearRef& ref, const BufferView& out, uint32_t N, uint32_t ldc = 0,
              bool out_f32 = false, BufferView x_seg = {}, uint32_t k_seg = 0) noexcept {
    *seg         = NcGemvSeg{};
    seg->out     = out;
    seg->n       = N;
    seg->ldc     = ldc;
    seg->out_f32 = out_f32;
    seg->x       = x_seg;
    seg->k       = k_seg;
    if (ref.int4.valid()) {
        seg->w        = ref.int4.q;
        seg->scale    = ref.int4.meta;
        seg->int4_g32 = true;
    } else if (ref.fp8.valid()) {
        seg->w     = ref.fp8.q;
        seg->scale = ref.fp8.scale;
        seg->fp8   = true;
    } else {
        seg->w = ref.bf16;
    }
}

// Tracks what activation `(x, M, K)` currently resides quantized in `fp8_act_buf` so back-to-back sibling prefill
// projections sharing `xn` skip redundant `nc_fp8_act_quant_kernel` passes.
struct NcFp8ActCache {
    uint64_t x_addr = 0u;
    uint32_t M      = 0u;
    uint32_t K      = 0u;

    bool matches(const BufferView& x, uint32_t m, uint32_t k) const noexcept {
        return x_addr != 0u && x_addr == x.dev_addr && M == m && K == k;
    }
    void record(const BufferView& x, uint32_t m, uint32_t k) noexcept {
        x_addr = x.dev_addr;
        M      = m;
        K      = k;
    }
};

// Cooperative cancellation between prefill chunks / serial decode steps. The TP leader (or TP=1) polls `flag`; the
// verdict is broadcast, so both ranks leave at the same step boundary. `flag` is null on rank 1 and when the client gave
// none, but both ranks always take part in the broadcast.
struct NcCancelPoll {
    const std::atomic<bool>* flag      = nullptr;
    bool                     cancelled = false;
};

// Fixed-size descriptor blob for 1-sequence steps (prefill / decode / verify / MTP), uploaded via ONE async H2D.
struct StepBlobLayout {
    uint64_t tok_off        = 0;  // I32 [max_T]
    uint64_t pos_off        = 0;  // I32 [max_T]
    uint64_t slot_off       = 0;  // I32 [max_T]
    uint64_t tso_off        = 0;  // I32 [max_T]
    uint64_t cu_off         = 0;  // I32 [2]
    uint64_t sin_off        = 0;  // I32 [1]
    uint64_t mtp_src_off    = 0;  // I32 [max_T]
    uint64_t chain_tok_off  = 0;  // I32 [4]
    uint64_t chain_pos_off  = 0;  // I32 [4]
    uint64_t chain_slot_off = 0;  // I32 [4]
    uint64_t chain_cu_off   = 0;  // I32 [4]
    uint64_t seed_ids_off   = 0;  // I32 [kNcEarlyRejectMaxSeeds]
    uint64_t total_bytes    = 0;

    static StepBlobLayout make(uint32_t max_T) noexcept {
        StepBlobLayout l{};
        uint64_t cur = 0;
        auto alloc = [&](uint64_t bytes) -> uint64_t {
            const uint64_t off = cur;
            cur = nc_align256(cur + bytes);
            return off;
        };
        l.tok_off        = alloc(uint64_t(max_T) * 4u);
        l.pos_off        = alloc(uint64_t(max_T) * 4u);
        l.slot_off       = alloc(uint64_t(max_T) * 4u);
        l.tso_off        = alloc(uint64_t(max_T) * 4u);
        l.cu_off         = alloc(uint64_t(kNcMaxBatchSeqs + 1u) * 4u);
        l.sin_off        = alloc(uint64_t(kNcMaxBatchSeqs) * 4u);
        l.mtp_src_off    = alloc(uint64_t(max_T) * 4u);
        l.chain_tok_off  = alloc(16u);
        l.chain_pos_off  = alloc(16u);
        l.chain_slot_off = alloc(16u);
        l.chain_cu_off   = alloc(16u);
        l.seed_ids_off   = alloc(uint64_t(kNcEarlyRejectMaxSeeds) * 4u);
        l.total_bytes    = cur;
        return l;
    }
};

// Power-of-two stride bucket for indexer scores so CUDA graphs stay valid across context lengths.
uint32_t stride_bucket(uint32_t max_ctx, uint32_t max_stride, uint16_t* out_bucket_idx) noexcept {
    uint32_t s = 2048u;
    uint16_t idx = 1u;
    while (s < max_ctx && s < max_stride) {
        s <<= 1u;
        ++idx;
    }
    if (s > max_stride) s = max_stride;
    if (out_bucket_idx) *out_bucket_idx = idx;
    return s;
}

int32_t sample_host_row(const float* logits, uint32_t V, const SamplingParams& sp, bool keyed, uint64_t* rng_state,
                        uint64_t pos, NcDistScratch& scratch) {
    // Greedy (temperature <= 0): exact FP32 argmax (lowest id on ties), honoring optional logit_bias.
    if (!(sp.temperature > 0.0f)) {
        if (sp.logit_bias.empty()) return static_cast<int32_t>(host_sampling::greedy_argmax(logits, V));
        const std::vector<float> buf = host_sampling::biased_logits(logits, V, sp);
        return static_cast<int32_t>(host_sampling::greedy_argmax(buf.data(), V));
    }

    // T > 0: armature's canonical target distribution, so single-token decode and speculative verification share
    // the exact same stationary distribution. `pos` keys the draw under STATOR_SPEC_GUMBEL_KEYED.
    return nc_sample_target(std::span<const float>(logits, V), sp, keyed, rng_state, pos, scratch);
}

// Stop-token membership alone (min_tokens not applied).
bool is_stop_id(int32_t tok, const SamplingParams& sp) noexcept {
    if (sp.ignore_eos) return false;
    if (tok == kTokEos) return true;
    for (int32_t s : sp.stop_token_ids) {
        if (tok == s) return true;
    }
    return false;
}

// `gen_after` already counts `tok`.
bool is_stop_token(int32_t tok, const SamplingParams& sp, uint32_t gen_after) noexcept {
    return !host_sampling::min_tokens_blocks_stop(gen_after, sp.min_tokens) && is_stop_id(tok, sp);
}

// Matched drafts of the verified block `toks[0 .. matched]` that are delivered to the client (spec accounting only).
uint32_t delivered_drafts(const int32_t* toks, uint32_t matched, uint32_t generated, uint32_t max_new,
                          const SamplingParams& sp) {
    const uint32_t budget = max_new > generated ? max_new - generated : 0u;
    return host_sampling::delivered_accepts(
        matched, host_sampling::deliverable_count(toks, matched + 1u, generated, sp.min_tokens, budget,
                                                  [&](int32_t t) { return is_stop_id(t, sp); }));
}

bool cancel_requested(const GenerationRequest& req) noexcept {
    return req.cancel_flag && req.cancel_flag->load(std::memory_order_relaxed);
}

} // namespace

// =====================================================================================================================
// NemoChonkEngine::Impl
// =====================================================================================================================
struct NemoChonkEngine::Impl {
    EngineConfig                       cfg;
    BundleInfo                         info;
    NcConfig                           mc;
    Hash256                            build_fp{};

    std::unique_ptr<CudaDevice>        dev;
    std::unique_ptr<CudaStream>        stream;
    std::unique_ptr<CollectiveBackend> comm;
    std::unique_ptr<NcWeights>         w;
    std::unique_ptr<NcStatePool>       pool;
    std::unique_ptr<Tokenizer>         chat_tok;
    std::unique_ptr<ChatTemplateRenderer> chat_tmpl;
    armature::cache::RecurrentPrefixCache prefix_cache;
    std::shared_ptr<const armature::cache::MorphVocabTable> morph_vocab;
    std::shared_ptr<armature::cache::MorphSessionCorpus>    morph_corpus;
    std::vector<armature::cache::MorphSpecDrafter>          slot_morph_drafters;

    // Runtime latched flags (zero getenv on hot path)
    bool             tp            = false;
    uint32_t         tp_rank       = 0;
    uint32_t         tp_size       = 1;
    NcTrunkQuantMode trunk_quant   = NcTrunkQuantMode::E32;
    bool             graphs_on          = false;
    bool             gumbel_keyed_on    = false;  // STATOR_SPEC_GUMBEL_KEYED (default off)
    NcDistScratch    dist_scratch;                // T > 0 host sampling buffers (guarded by exec_mu)
    bool             mtp_graph_on       = false;
    bool             fuse_ar            = true;
    bool             use_moe_mma        = true;
    bool             moe_mxf8f4_on      = true;
    bool             sparse_w2_on       = true;
    bool             sparse_w2_4w_on    = false; // Wave 7 opt-in (default OFF; 32-wide Sparse-W2 stays ON)
    bool             fp8_trunk_mma_on   = false; // Wave 7 opt-in (approximate: FP8 activations)
    bool             int4_fp8_mma_on    = false; // Wave 7 opt-in (approximate: FP8 activations)
    bool             gemv_pdl_on        = true;
    bool             w9_reuse_quant_on  = true;  // Wave 9 sibling prefill `(codes, xs)` reuse
    bool             w9_sparse_ffn_on   = false; // Wave 9 opt-in 0-bit fused Clamped-ReLU^2 + sparse `w2` GEMV
    bool             w9_group_gemv_on        = true;  // Wave 9 0-bit multi-input `(x, K)` GEMV grouping
    bool             w9_morph_spec_on        = true;  // Wave 9 MorphSpecDrafter MTP bypass & suffix spec (default ON)
    bool             w10_chunk4k_on          = true;  // Wave 10 single-pass 4K mid-chunk prefix snapshots
    bool             w10_moe_e4m3_inter_on   = true;  // Wave 10 pre-quantized moe_z + direct E4M3+UE8M0 inter
    bool             w10_cublas_fp8_trunk_on = false; // Wave 10 opt-in cuBLASLt FP8 (OUTER_VEC_32F) trunk prefill
    bool             w10_gdp_opt_on          = true;  // Wave 10 BF16-MMA wy_prep + V-split wy_scan + vec8 conv
    bool             w10_idx_mma_on          = true;  // Wave 10 BF16 m16n8k16 DSA indexer scoring
    bool             dsa_dense2k_on          = true;
    bool             early_reject_lm_on = true;
    bool             context_copy_on    = true;
    bool             token_recycler_on  = false;
    bool             adaptive_mtp_on    = false;
    bool             think_guard_on     = true;
    int32_t          think_id           = -1;
    int32_t          think_end_id       = -1;
    uint32_t         min_cache_tokens   = kNcDefaultMinCacheTokens;
    bool             use_mtp_chain      = true;
    bool             dsa_prefill_mma_on = true;
    bool             gdp_prefill_wy_on  = true;
    bool             mtp_head_screen_on = true;
    bool              cont_batch_on      = true;
    std::atomic<bool> mtp_on{false};
    std::atomic<bool> suffix_only_on{false};
    bool              sampled_mtp_on     = true;
    bool             prefix_cache_on    = false;
    bool             profile_on         = false;
    uint32_t         mtp_depth     = 0;
    uint32_t         max_tokens    = 4096;
    uint32_t         idx_max_stride = 0;

    // Scratch buffers (allocated once at create())
    StepBlobLayout blob_layout{};
    CudaBuffer     blob_dev;
    CudaBuffer     blob_pinned;

    CudaBuffer     streams_buf;      // BF16 [max_T, S_res, D]
    CudaBuffer     embed_buf;        // BF16 [max_T, D]
    CudaBuffer     xn_buf;           // BF16 [max_T, D]
    CudaBuffer     sc_in_buf;        // BF16 [max_T, D]
    CudaBuffer     xf_buf;           // BF16 [max_T, D]
    CudaBuffer     h_final_buf;      // BF16 [max_T, D]
    CudaBuffer     fused_ar_buf;     // BF16 [max_T * (latent + D)] (moe_y @ 0, mixer_out @ R*latent*2)
    CudaBuffer     routed_out_buf;   // BF16 [max_T, D]
    CudaBuffer     shared_out_buf;   // BF16 [max_T, D]
    CudaBuffer     moe_z_buf;        // BF16 [max_T, latent]
    CudaBuffer     moe_yn_buf;       // BF16 [max_T, latent]
    CudaBuffer     ffn_h_buf;        // BF16 [max_T, max(hidden_loc, shared_hidden_loc)]

    // GDP scratch
    CudaBuffer     gdp_qkv_buf;      // BF16 [max_T, conv_C_loc]
    CudaBuffer     gdp_q_buf;        // BF16 [max_T, q_dim_loc]
    CudaBuffer     gdp_k_buf;        // BF16 [max_T, k_dim_loc]
    CudaBuffer     gdp_v_buf;        // BF16 [max_T, v_dim_loc]
    CudaBuffer     gdp_gate_buf;     // BF16 [max_T, o_dim_loc]
    CudaBuffer     gdp_decay_buf;    // BF16 [max_T, nh_loc]
    CudaBuffer     gdp_beta_buf;     // BF16 [max_T, nh_loc * Hr]
    CudaBuffer     gdp_out_buf;      // BF16 [max_T, o_dim_loc]
    CudaBuffer     gdp_wy_ws_buf;    // U8   chunkwise WY GDP prefill workspace

    // DSA scratch
    CudaBuffer     dsa_q_buf;        // BF16 [max_T, nq_loc * hd]
    CudaBuffer     dsa_k_buf;        // BF16 [max_T, hd]
    CudaBuffer     dsa_v_buf;        // BF16 [max_T, hd]
    CudaBuffer     dsa_out_buf;      // BF16 [max_T, nq_loc * hd]
    CudaBuffer     idx_qn_buf;       // BF16 [max_T, D]
    CudaBuffer     idx_q_buf;        // BF16 [max_T, ih * ihd]
    CudaBuffer     idx_k_buf;        // BF16 [max_T, ihd]
    CudaBuffer     idx_w_buf;        // BF16 [max_T, ih]
    CudaBuffer     idx_scores_buf;   // F32  [idx_chunk_rows, idx_max_stride]
    CudaBuffer     topk_pos_buf;     // I32  [max_T, index_topk]
    CudaBuffer     mqa_splitk_buf;   // F32  nc_dsa_mqa_splitk_scratch_bytes(16, nq_loc, hd)

    // MoE scratch
    CudaBuffer     router_logits_buf; // F32 [max_T, E]
    CudaBuffer     topk_ids_buf;      // I32 [max_T, topk]
    CudaBuffer     topk_weights_buf;  // F32 [max_T, topk]
    CudaBuffer     moe_ws_buf;              // U8  max(SIMT, grouped) workspace
    CudaBuffer     moe_dedup_buf;           // U8  small-M dedup scratch
    uint32_t       moe_ws_max_rows_grouped = 0;
    uint32_t       moe_ws_max_rows_simt    = 0;

    // MTP scratch
    CudaBuffer     mtp_en_buf;        // BF16 [max_T, D]
    CudaBuffer     mtp_hn_buf;        // BF16 [max_T, D]
    CudaBuffer     mtp_x0_buf;        // BF16 [max_T, D]
    CudaBuffer     mtp_x0b_buf;       // BF16 [max_T, D] (TP=1 second lin half)
    CudaBuffer     mtp_h1_buf;        // BF16 [max_T, D]
    CudaBuffer     mtp_hnext_buf;     // BF16 [max_T, D]
    CudaBuffer     mtp_defer_h_buf;   // BF16 [kNcMtpDeferBufRows, D] (ContextCopyDrafter MTP bypass staging)
    CudaBuffer     mtp_drafts_dev;    // I32  [16]
    CudaBuffer     mtp_drafts_pinned; // I32  [16]

    // Head / logits / argmax / cuBLASLt workspace
    CudaBuffer     logits_buf;        // F32 [logits_cap, V_loc]
    uint32_t       logits_cap = 0;
    CudaBuffer     am_ids_buf;        // I32 [max_T]
    CudaBuffer     am_vals_buf;       // F32 [max_T]
    CudaBuffer     xchg_buf;          // F32 [2 * max_T * 2]
    CudaBuffer     am_pinned;         // pinned host for argmax / xchg D2H
    CudaBuffer     lt_ws_buf;            // 32 MiB cuBLASLt workspace
    CudaBuffer     dequant_buf;          // reusable prefill BF16 dequant scratch (0 B in Bf16 mode; excludes lm_head)
    CudaBuffer     fp8_act_buf;          // Wave 7 FP8 MMA activation codes + row scales (only when opted in)
    CudaBuffer     lmhead_screen_ws_buf; // U8  2-bit MTP draft lm_head screener workspace
    CudaBuffer     early_reject_active_buf; // U32 [1] active verify rows for SpecEarlyReject lm_head

    std::array<int32_t, 32> recent_seed_ring_{};
    uint32_t                recent_seed_count_  = 0;
    uint32_t                recent_seed_cursor_ = 0;

    struct MtpDeferState {
        uint32_t                           slot  = 0;
        uint32_t                           pos0  = 0;
        uint32_t                           count = 0;
        std::array<int32_t, kNcMtpDeferBufRows> toks{};

        void reset() noexcept { count = 0u; }
    };

    void note_seed_tokens(const int32_t* t, uint32_t n) noexcept {
        if (t == nullptr) return;
        const uint32_t V_loc = mc.vocab_local();
        for (uint32_t i = 0; i < n; ++i) {
            const int32_t v = t[i];
            if (v >= 0 && static_cast<uint32_t>(v) < V_loc) {
                recent_seed_ring_[recent_seed_cursor_] = v;
                recent_seed_cursor_ = (recent_seed_cursor_ + 1u) & 31u;
                if (recent_seed_count_ < 32u) ++recent_seed_count_;
            }
        }
    }

    void fill_early_reject_seeds(int32_t* dst, const int32_t* step_toks, uint32_t R) const noexcept {
        const uint32_t V_loc = mc.vocab_local();
        uint32_t       cnt   = 0u;
        auto push_unique = [&](int32_t tid) {
            if (cnt >= kNcEarlyRejectMaxSeeds) return;
            if (tid < 0 || static_cast<uint32_t>(tid) >= V_loc) return;
            for (uint32_t j = 0; j < cnt; ++j) {
                if (dst[j] == tid) return;
            }
            dst[cnt++] = tid;
        };
        for (uint32_t i = 0; i < R; ++i) push_unique(step_toks[i]);
        for (uint32_t i = 0; i < recent_seed_count_; ++i) {
            const uint32_t idx = (recent_seed_cursor_ + 31u - i) & 31u;
            push_unique(recent_seed_ring_[idx]);
        }
        push_unique(kTokEos);
        push_unique(kTokBos);
        for (uint32_t v = 0u; v < V_loc && cnt < kNcEarlyRejectMaxSeeds; ++v) {
            push_unique(static_cast<int32_t>(v));
        }
        while (cnt < kNcEarlyRejectMaxSeeds) dst[cnt++] = -1;
    }

    uint32_t mtp_defer_soft_cap() const noexcept {
        if (max_tokens <= kNcMtpMaxDepth + 1u) return 0u;
        return std::min<uint32_t>(kNcMtpDeferSoftCap, max_tokens - (kNcMtpMaxDepth + 1u));
    }

    uint64_t       scratch_bytes = 0;
    uint64_t       graph_captures = 0;
    uint64_t       graph_launches = 0;

    // Optional lightweight phase timing (STATOR_NC_PROFILE=1)
    double         prof_prefill_ms              = 0.0;
    double         prof_decode_ms               = 0.0;
    double         prof_mtp_ms                  = 0.0;
    uint64_t       prof_prefill_toks            = 0;
    uint64_t       prof_decode_steps            = 0;
    uint64_t       prof_mtp_steps               = 0;
    uint64_t       prof_early_reject_saved_rows = 0;
    uint64_t       prof_cc_bypass_steps         = 0;
    uint64_t       prof_morph_bypass_steps      = 0;

    void reset_prof() noexcept {
        prof_prefill_ms              = 0.0;
        prof_decode_ms               = 0.0;
        prof_mtp_ms                  = 0.0;
        prof_prefill_toks            = 0;
        prof_decode_steps            = 0;
        prof_mtp_steps               = 0;
        prof_early_reject_saved_rows = 0;
        prof_cc_bypass_steps         = 0;
        prof_morph_bypass_steps      = 0;
    }

    void emit_prof(const char* tag, uint32_t gen_toks) const noexcept {
        if (!profile_on) return;
        const double pf_tps = (prof_prefill_ms > 0.0) ? (double(prof_prefill_toks) * 1000.0 / prof_prefill_ms) : 0.0;
        const double dc_ms  = prof_decode_ms + prof_mtp_ms;
        const double dc_tps = (dc_ms > 0.0 && gen_toks > 0u) ? (double(gen_toks) * 1000.0 / dc_ms) : 0.0;
        std::fprintf(stderr,
                     "[nc-prof r%u %s] quant=%s prefill=%.2fms (%llu tok, %.1f tok/s) "
                     "decode=%.2fms (%llu steps) mtp=%.2fms (%llu steps, cc_bypass=%llu, morph_bypass=%llu, er_saved=%llu) "
                     "gen=%u (%.1f tok/s) graphs=%llu/%llu\n",
                     tp_rank, tag, trunk_quant_short_name(trunk_quant), prof_prefill_ms,
                     static_cast<unsigned long long>(prof_prefill_toks), pf_tps, prof_decode_ms,
                     static_cast<unsigned long long>(prof_decode_steps), prof_mtp_ms,
                     static_cast<unsigned long long>(prof_mtp_steps),
                     static_cast<unsigned long long>(prof_cc_bypass_steps),
                     static_cast<unsigned long long>(prof_morph_bypass_steps),
                     static_cast<unsigned long long>(prof_early_reject_saved_rows),
                     gen_toks, dc_tps,
                     static_cast<unsigned long long>(graph_captures),
                     static_cast<unsigned long long>(graph_launches));
        std::fflush(stderr);
    }

    bool morph_active_for_slot(uint32_t slot) const noexcept {
        return w9_morph_spec_on && nc_w9_morph_spec_enabled() && slot < slot_morph_drafters.size();
    }

    void morph_admit_slot(uint32_t slot, std::span<const int32_t> prompt, const SamplingParams* sp) {
        if (!morph_active_for_slot(slot)) return;
        auto& m = slot_morph_drafters[slot];
        m.reset();
        m.set_stop_ids(nc_collect_stop_ids(sp, kTokEos));
        m.ingest_prompt(prompt);
    }

    void morph_observe_and_ingest_one(uint32_t slot, int32_t tok, bool is_greedy) {
        if (!morph_active_for_slot(slot)) return;
        auto& m = slot_morph_drafters[slot];
        if (is_greedy && tok >= 0) {
            m.observe_verify_greedy({}, std::span<const int32_t>(&tok, 1u), 0u, 1ULL);
        }
        m.ingest_committed(std::span<const int32_t>(&tok, 1u));
    }

    // Proposes a chain from MorphSpecDrafter; requires `k >= 2` valid tokens to justify multi-row verify / MTP bypass.
    uint32_t morph_propose(uint32_t slot, int32_t* out_buf, uint32_t k_cap) {
        if (!morph_active_for_slot(slot) || k_cap < 2u) return 0u;
        const uint32_t cap          = std::min<uint32_t>(k_cap, kNcMtpMaxDepth);
        double         expected_acc = 0.0;
        const uint32_t k = static_cast<uint32_t>(
            slot_morph_drafters[slot].propose_chain(std::span<int32_t>(out_buf, cap), &expected_acc));
        return (k >= 2u) ? k : 0u;
    }

    Status morph_propose_tp_sync(uint32_t slot, int32_t* out_buf, uint32_t k_cap, uint32_t* out_n) {
        *out_n = 0u;
        if (!w9_morph_spec_on || !nc_w9_morph_spec_enabled() || k_cap < 2u) return Status::Ok();
        if (!tp) {
            *out_n = morph_propose(slot, out_buf, k_cap);
            return Status::Ok();
        }
        TpMorphDraftWire mw{};
        if (tp_leader()) {
            mw.count = morph_propose(slot, mw.drafts, k_cap);
        }
        NCE_TRY(tp_bcast(&mw, sizeof(mw)));
        const uint32_t cap = std::min<uint32_t>(k_cap, kNcMtpMaxDepth);
        const uint32_t n   = (mw.count >= 2u && mw.count <= cap) ? mw.count : 0u;
        for (uint32_t i = 0u; i < n; ++i) out_buf[i] = mw.drafts[i];
        *out_n = n;
        return Status::Ok();
    }

    void morph_publish_completed(std::span<const int32_t> all_tokens) {
        if (!w9_morph_spec_on || !nc_w9_morph_spec_enabled() || !morph_corpus || all_tokens.size() < 16u) return;
        morph_corpus->publish_sequence(all_tokens);
    }

    // Worker & request queue
    struct PendingReq {
        GenerationRequest req;
        TokenCallback     cb;
    };

    mutable std::mutex      mu;
    std::condition_variable cv;
    std::deque<PendingReq>  queue;
    std::atomic<bool>       running{false};
    std::atomic<bool>       stop_flag{false};
    std::thread             worker;
    std::mutex              exec_mu;
    bool                    worker_done = false;  // mu: the worker drained the queue and accepts nothing more

    // TP control link. `tp_dead`: a broadcast failed or the ranks diverged (permanent). `tp_stopped`: orderly Stop.
    static constexpr auto        kTpHeartbeat = std::chrono::milliseconds(500);
    static constexpr const char* kTpDeadMsg   = "nemochonk tp: control link to the peer rank is down";
    std::atomic<bool>            tp_dead{false};
    std::atomic<bool>            tp_stopped{false};

    // Every control broadcast goes through here: after the first failure the link is never used again.
    Status tp_bcast(void* buf, size_t bytes) {
        if (tp_dead.load(std::memory_order_acquire) || tp_stopped.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::BackendError, kTpDeadMsg);
        }
        Status st = comm->broadcast_bytes(buf, bytes);
        if (!st.ok()) tp_dead.store(true, std::memory_order_release);
        return st;
    }

    // Rank 0: one command (caller holds exec_mu).
    Status tp_send(TpCmdKind kind, void* payload = nullptr, size_t bytes = 0u, uint32_t aux0 = 0u) {
        TpHeader h{};
        h.kind        = static_cast<uint32_t>(kind);
        h.payload_len = static_cast<uint32_t>(bytes);
        h.aux0        = aux0;
        NCE_TRY(tp_bcast(&h, sizeof(h)));
        return bytes > 0u ? tp_bcast(payload, bytes) : Status::Ok();
    }

    // Metrics
    uint64_t requests_running_          = 0;
    uint64_t prompt_tokens_total_       = 0;
    uint64_t gen_tokens_total_          = 0;
    uint64_t prefix_cache_hits_total_   = 0;
    uint64_t prefix_cache_queries_tot_  = 0;
    uint64_t ssd_cache_hits_total_      = 0;
    uint64_t ssd_cache_read_bytes_tot_  = 0;
    double   ssd_cache_read_secs_tot_   = 0.0;
    uint64_t spec_drafts_total_         = 0;
    uint64_t spec_proposed_total_       = 0;
    uint64_t spec_accepted_total_       = 0;
    double   gpu_step_secs_sum_         = 0.0;
    uint64_t gpu_step_count_            = 0;

    bool tp_leader() const noexcept { return tp && tp_rank == 0u; }
    bool tp_follower() const noexcept { return tp && tp_rank != 0u; }

    // Requests under a `thinking_budget` sample from host logits (leader-decided on TP=2), never device argmax.
    bool think_guarded(const SamplingParams& sp) const noexcept {
        return think_guard_on && sp.has_thinking_budget && think_id >= 0 && think_end_id >= 0;
    }
    NcThinkGuard make_think_guard(const int32_t* prompt, size_t n, const SamplingParams& sp,
                                  uint32_t max_new) const noexcept {
        return NcThinkGuard::make(think_id, think_end_id, std::span<const int32_t>(prompt, n), think_guarded(sp),
                                  sp.thinking_budget, max_new);
    }
    uint32_t mtp_draft_k(const armature::cache::MtpAcceptanceEma& ema, uint32_t base_k) const noexcept {
        return adaptive_mtp_on ? nc_adaptive_mtp_k(ema, base_k, mtp_depth) : base_k;
    }

    Status alloc_scratch(uint64_t bytes, CudaBuffer* out, bool pinned = false) {
        if (bytes == 0u) return Status::Ok();
        Status st = pinned ? dev->alloc_pinned_mapped(bytes, out) : dev->alloc_device(bytes, 256u, out);
        if (st.ok()) scratch_bytes += out->size;
        return st;
    }

    // Unified linear projection (BF16 / FP8 per-row / INT4-g32):
    //   - M <= 16 (or force_exact / strict_rows_exact / quantized lm_head): rows-exact launch_nc_gemv (chunked <= 16)
    //   - M > 16 (prefill, non-lm_head): direct FP8/INT4 MMA (when opted in) or BF16 / dequant -> cuBLASLt BF16 GEMM.
    Status linear_proj(const BufferView& x, const NcLinearRef& wt, const BufferView& out, uint32_t M, uint32_t N,
                       uint32_t K, uint32_t ldc = 0, bool out_f32 = false, bool force_exact = false,
                       bool is_lm_head = false, NcFp8ActCache* act_cache = nullptr) {
        if (M == 0u || N == 0u || K == 0u) return Status::Ok();
        const uint32_t eff_ldc = (ldc == 0u) ? N : ldc;
        const bool     use_gemv = force_exact || (M <= kNcGemvMaxRows) || cfg.strict_rows_exact ||
                                  (is_lm_head && !wt.bf16.valid());
        if (use_gemv) {
            const uint64_t elem_b = out_f32 ? 4u : 2u;
            uint32_t off = 0;
            while (off < M) {
                const uint32_t take = std::min<uint32_t>(kNcGemvMaxRows, M - off);
                NcGemvSeg seg{};
                const BufferView out_sl = out.slice(uint64_t(off) * eff_ldc * elem_b,
                                                    (uint64_t(take - 1u) * eff_ldc + N) * elem_b);
                fill_seg(&seg, wt, out_sl, N, eff_ldc, out_f32);
                NCE_TRY(launch_nc_gemv(*stream, x.slice(uint64_t(off) * K * 2u, uint64_t(take) * K * 2u), take, K,
                                       &seg, 1u));
                off += take;
            }
            return Status::Ok();
        }

        // Wave 10 opt-in: cuBLASLt FP8 (E4M3 x E4M3 OUTER_VEC_32F, ~192 TF/s on GB10) trunk prefill for FP8 & INT4-g32
        // weights, reusing per-row quantized activations across back-to-back sibling projections sharing `x`.
        if (w10_cublas_fp8_trunk_on && !wt.bf16.valid() && !is_lm_head && !out_f32 && fp8_act_buf.valid() &&
            dev->caps().sm_major >= 9 && (N % 16u == 0u) && (K % 16u == 0u) && (eff_ldc % 8u == 0u) &&
            (wt.fp8.valid() || (wt.int4.valid() && (K % kNcInt4GroupSize == 0u)))) {
            const uint64_t act_q_bytes  = nc_align256(uint64_t(M) * K);
            const uint64_t act_sc_bytes = uint64_t(M) * 4u;
            if (fp8_act_buf.size >= act_q_bytes + act_sc_bytes) {
                const BufferView x_q   = fp8_act_buf.view(0u, uint64_t(M) * K);
                const BufferView x_sc  = fp8_act_buf.view(act_q_bytes, act_sc_bytes);
                const bool       reuse = w9_reuse_quant_on && act_cache != nullptr && act_cache->matches(x, M, K);
                if (!reuse) {
                    NCE_TRY(launch_nc_fp8_quantize_rows(*stream, x, x_q, x_sc, M, K));
                    if (act_cache != nullptr) act_cache->record(x, M, K);
                }
                BufferView w_q, w_sc;
                bool       w_ok = false;
                if (wt.fp8.valid()) {
                    w_q  = wt.fp8.q;
                    w_sc = wt.fp8.scale;
                    w_ok = true;
                } else if (wt.int4.valid() && dequant_buf.valid()) {
                    const uint64_t w_q_bytes  = nc_align256(uint64_t(N) * K);
                    const uint64_t w_sc_bytes = uint64_t(N) * 4u;
                    if (dequant_buf.size >= w_q_bytes + w_sc_bytes) {
                        w_q  = dequant_buf.view(0u, uint64_t(N) * K);
                        w_sc = dequant_buf.view(w_q_bytes, w_sc_bytes);
                        NCE_TRY(launch_nc_int4_dequant_fp8(*stream, wt.int4.q, wt.int4.meta, w_q, w_sc, N, K));
                        w_ok = true;
                    }
                }
                if (w_ok) {
                    NcFp8GemmLtArgs fa{};
                    fa.a_fp8       = x_q;
                    fa.a_scale_f32 = x_sc;
                    fa.b_fp8       = w_q;
                    fa.b_scale_f32 = w_sc;
                    fa.c_out       = out;
                    fa.workspace   = lt_ws_buf.view();
                    fa.m           = M;
                    fa.n           = N;
                    fa.k           = K;
                    fa.ldc         = eff_ldc;
                    fa.out_f32     = out_f32;
                    const Status st_fp8 = nc_fp8_gemm_lt(*dev, *stream, fa);
                    if (st_fp8.ok()) return Status::Ok();
                    if (st_fp8.code != ErrorCode::Unsupported) return st_fp8;
                }
            }
        }

        // Wave 7 / Wave 9: quantized weight directly on FP8 Tensor Cores (no BF16 expansion into dequant_buf),
        // reusing `(codes, xs)` across back-to-back sibling projections sharing `x`.
        if (!w10_cublas_fp8_trunk_on && !wt.bf16.valid() && !is_lm_head && nc_fp8_trunk_mma_shape_ok(M, N, K) &&
            fp8_act_buf.valid() && dev->caps().sm_major >= 9) {
            const bool int4 = wt.int4.valid();
            if (int4 ? int4_fp8_mma_on : (fp8_trunk_mma_on && wt.fp8.valid())) {
                const bool full_fit = fp8_act_buf.size >= nc_fp8_trunk_scratch_bytes(M, K);
                const bool reuse =
                    w9_reuse_quant_on && full_fit && act_cache != nullptr && act_cache->matches(x, M, K);
                Status st_mma =
                    nc_fp8_trunk_mma(*stream, x, int4 ? wt.int4.q : wt.fp8.q, int4 ? wt.int4.meta : wt.fp8.scale,
                                     fp8_act_buf.view(), out, M, N, K, eff_ldc, out_f32, int4, reuse);
                if (st_mma.ok() && full_fit && act_cache != nullptr) act_cache->record(x, M, K);
                return st_mma;
            }
        }

        BufferView b_bf16 = wt.bf16;
        if (!b_bf16.valid()) {
            const uint64_t need = uint64_t(N) * K * 2u;
            if (!dequant_buf.valid() || dequant_buf.size < need) {
                return Status::Err(ErrorCode::BackendError, "nemochonk: dequant_buf too small for prefill GEMM");
            }
            b_bf16 = dequant_buf.view(0u, need);
            if (wt.int4.valid()) {
                NCE_TRY(launch_nc_int4_dequant_bf16(*stream, wt.int4.q, wt.int4.meta, b_bf16, N, K));
            } else if (wt.fp8.valid()) {
                NCE_TRY(launch_nc_fp8_dequant_bf16(*stream, wt.fp8.q, wt.fp8.scale, b_bf16, N, K));
            } else {
                return Status::Err(ErrorCode::BackendError, "nemochonk: invalid linear weight view");
            }
        }

        NcGemmLtArgs ga{};
        ga.a_bf16    = x;
        ga.b_bf16    = b_bf16;
        ga.c_out     = out;
        ga.workspace = lt_ws_buf.view();
        ga.m         = M;
        ga.n         = N;
        ga.k         = K;
        ga.ldc       = eff_ldc;
        ga.out_f32   = out_f32;
        return nc_bf16_gemm_lt(*dev, *stream, ga);
    }

    // Wave 9: Multi-input `(x0, K0)` + `(x1, K1)` projection pair. Fuses into ONE `launch_nc_gemv` when `M <= 16` and
    // `w9_group_gemv_on` (0-bit identical to two separate `linear_proj` calls; rollback: `STATOR_NO_NC_W9_GROUP_GEMV=1`).
    Status linear_proj_pair(const BufferView& x0, const NcLinearRef& wt0, const BufferView& out0, uint32_t N0,
                            uint32_t K0, const BufferView& x1, const NcLinearRef& wt1, const BufferView& out1,
                            uint32_t N1, uint32_t K1, uint32_t M, bool force_exact) {
        if (M == 0u) return Status::Ok();
        if (M <= kNcGemvMaxRows && w9_group_gemv_on && nc_w9_group_gemv_enabled() && N0 > 0u && K0 > 0u && N1 > 0u &&
            K1 > 0u) {
            NcGemvSeg segs[2]{};
            fill_seg(&segs[0], wt0, out0, N0, 0, false, x0.slice(0u, uint64_t(M) * K0 * 2u), K0);
            fill_seg(&segs[1], wt1, out1, N1, 0, false, x1.slice(0u, uint64_t(M) * K1 * 2u), K1);
            return launch_nc_gemv(*stream, BufferView{}, M, 0u, segs, 2u);
        }
        NCE_TRY(linear_proj(x0, wt0, out0, M, N0, K0, 0, false, force_exact));
        return linear_proj(x1, wt1, out1, M, N1, K1, 0, false, force_exact);
    }

    // Wave 9: Fused Clamped-ReLU^2 + 0-bit activation-sparse `shared_w2` / `ffn_w2` GEMV for `M <= 16` (rollback:
    // `STATOR_NO_NC_W9_SPARSE_FFN=1` falls back to unfused `nc_clamped_relu2_bf16` + `linear_proj`).
    Status relu2_linear_proj(const BufferView& ffn_h, const NcLinearRef& wt, const BufferView& out, uint32_t M,
                             uint32_t N, uint32_t K, float clamp_scale, bool force_exact) {
        if (M == 0u || N == 0u || K == 0u) return Status::Ok();
        if (M <= kNcGemvMaxRows && (K % kNcInt4GroupSize == 0u) && w9_sparse_ffn_on && nc_w9_sparse_ffn_enabled()) {
            NcGemvSeg seg{};
            fill_seg(&seg, wt, out, N, N, /*out_f32=*/false);
            return launch_nc_gemv_relu2_sparse(*stream, ffn_h.slice(0u, uint64_t(M) * K * 2u), M, K, clamp_scale, seg);
        }
        NCE_TRY(nc_clamped_relu2_bf16(*stream, ffn_h, ffn_h, uint64_t(M) * K, clamp_scale));
        return linear_proj(ffn_h, wt, out, M, N, K, 0, false, force_exact);
    }

    // Run one DSA mixer (trunk or MTP layer) on input `xn [R, D]`, writing partial `wo` output to `mixer_out [R, D]`.
    // First-2048 Dense Causal DSA Bypass (`dsa_dense2k_on`, `STATOR_NO_NC_DSA_DENSE2K=1` rollback):
    //   - When `!sparse` (`max_ctx <= index_topk` = 2048), every row attends densely to `0..pos_t` while still writing
    //     `ik` (`idx_wk + idx_k_norm`) into the paged DSA cache for future `pos >= 2048` steps — completely skipping
    //     `idx_weights_proj`, `idx_q_norm`, `idx_wq_b`, and `nc_dsa_indexer_topk`!
    //   - When `sparse && dense_prefix_rows > 0 && dense_prefix_rows < R` (prefill chunks straddling `pos = 2048`),
    //     only the sparse tail rows `[dense_prefix_rows .. R)` run `idx_weights_proj`, `idx_q_norm`, `idx_wq_b`, and
    //     `nc_dsa_indexer_topk`.
    Status run_dsa_mixer(const NcBlockWeights& B, uint32_t dsa_ord, const BufferView& xn, const BufferView& mixer_out,
                         const BufferView& tok_slot, const BufferView& tok_pos, uint32_t R, bool sparse,
                         uint32_t idx_stride, bool force_exact, uint32_t dense_prefix_rows = 0u,
                         bool want_fuse_moe_pre = false, const BufferView& sc_in = {},
                         bool* out_moe_pre_done = nullptr) {
        if (out_moe_pre_done != nullptr) *out_moe_pre_done = false;
        const uint32_t D      = mc.dim;
        const uint32_t nq_loc = mc.dsa_heads_local();
        const uint32_t hd     = mc.dsa_head_dim;
        const uint32_t ih     = mc.index_n_heads;
        const uint32_t ihd    = mc.index_head_dim;
        const uint32_t topk   = mc.index_topk;
        const uint32_t q_dim  = nq_loc * hd;

        const bool     skip_idx_q = dsa_dense2k_on && !sparse;
        const uint32_t p0         = (dsa_dense2k_on && sparse && dense_prefix_rows < R &&
                                     ((uint64_t(dense_prefix_rows) * D * 2u) % 16u == 0u))
                                        ? dense_prefix_rows
                                        : 0u;
        const uint32_t R_sp       = R - p0;
        const BufferView xn_sp    = xn.slice(uint64_t(p0) * D * 2u, uint64_t(R_sp) * D * 2u);

        const NcLinearRef r_wq  = lin_ref(B, B.dsa_wq, kNcLinDsaWq);
        const NcLinearRef r_wk  = lin_ref(B, B.dsa_wk, kNcLinDsaWk);
        const NcLinearRef r_wv  = lin_ref(B, B.dsa_wv, kNcLinDsaWv);
        const NcLinearRef r_ik  = lin_ref(B, B.idx_wk, kNcLinIdxWk);
        const NcLinearRef r_iw  = lin_ref_bf16(B.idx_weights_proj);

        if ((force_exact || R <= kNcGemvMaxRows || cfg.strict_rows_exact) && R <= kNcGemvMaxRows) {
            NcGemvSeg segs[7]{};
            fill_seg(&segs[0], r_wq, dsa_q_buf.view(), q_dim);
            fill_seg(&segs[1], r_wk, dsa_k_buf.view(), hd);
            fill_seg(&segs[2], r_wv, dsa_v_buf.view(), hd);
            fill_seg(&segs[3], r_ik, idx_k_buf.view(), ihd);
            uint32_t nseg = 4u;
            if (!skip_idx_q && p0 == 0u) {
                fill_seg(&segs[nseg++], r_iw, idx_w_buf.view(), ih);
            }
            if (want_fuse_moe_pre && w9_group_gemv_on && nc_w9_group_gemv_enabled() && sc_in.valid()) {
                const BufferView sc_sl = sc_in.slice(0u, uint64_t(R) * D * 2u);
                fill_seg(&segs[nseg++], lin_ref_bf16(B.moe_gate), router_logits_buf.view(), mc.num_experts, 0,
                         /*out_f32=*/true, sc_sl, D);
                fill_seg(&segs[nseg++], lin_ref(B, B.moe_down_proj, kNcLinMoeDown), moe_z_buf.view(),
                         mc.expert_latent_dim, 0, /*out_f32=*/false, sc_sl, D);
                if (out_moe_pre_done != nullptr) *out_moe_pre_done = true;
            }
            NCE_TRY(launch_nc_gemv(*stream, xn, R, D, segs, nseg));
            if (!skip_idx_q && p0 > 0u) {
                NCE_TRY(linear_proj(xn_sp, r_iw, idx_w_buf.view(0u, uint64_t(R_sp) * ih * 2u), R_sp, ih, D, 0, false,
                                    force_exact));
            }
        } else {
            NcFp8ActCache xn_act{};
            NCE_TRY(linear_proj(xn, r_wq, dsa_q_buf.view(), R, q_dim, D, 0, false, force_exact, false, &xn_act));
            NCE_TRY(linear_proj(xn, r_wk, dsa_k_buf.view(), R, hd, D, 0, false, force_exact, false, &xn_act));
            NCE_TRY(linear_proj(xn, r_wv, dsa_v_buf.view(), R, hd, D, 0, false, force_exact, false, &xn_act));
            NCE_TRY(linear_proj(xn, r_ik, idx_k_buf.view(), R, ihd, D, 0, false, force_exact, false, &xn_act));
            if (!skip_idx_q) {
                NCE_TRY(linear_proj(xn_sp, r_iw, idx_w_buf.view(0u, uint64_t(R_sp) * ih * 2u), R_sp, ih, D, 0, false,
                                    force_exact));
            }
        }

        if (!skip_idx_q) {
            NCE_TRY(launch_layernorm_bf16(*stream, xn_sp, B.idx_q_norm_w, B.idx_q_norm_b,
                                          idx_qn_buf.view(0u, uint64_t(R_sp) * D * 2u), R_sp, D,
                                          mc.indexer_norm_eps));
            NCE_TRY(linear_proj(idx_qn_buf.view(0u, uint64_t(R_sp) * D * 2u), lin_ref(B, B.idx_wq_b, kNcLinIdxWqB),
                                idx_q_buf.view(0u, uint64_t(R_sp) * ih * ihd * 2u), R_sp, ih * ihd, D, 0, false,
                                force_exact));
        }
        NCE_TRY(launch_layernorm_bf16(*stream, idx_k_buf.view(), B.idx_k_norm_w, B.idx_k_norm_b, idx_k_buf.view(), R,
                                      ihd, mc.indexer_norm_eps));

        const NcDsaCacheView kv = pool->dsa_cache(dsa_ord);
        NCE_TRY(nc_dsa_kv_cache_write(*stream, dsa_k_buf.view(), dsa_v_buf.view(), idx_k_buf.view(), kv.k, kv.v, kv.ik,
                                      kv.page_table, tok_slot, tok_pos, R, kv.max_pages_per_slot, kv.page_tokens, hd,
                                      ihd, kv.ks, kv.vs, kv.iks));

        if (sparse) {
            const float w_scale = 1.0f / std::sqrt(static_cast<float>(ih * ihd));
            const uint32_t max_idx_rows =
                std::max<uint32_t>(1u, static_cast<uint32_t>(idx_scores_buf.size / (uint64_t(idx_stride) * 4u)));
            const bool allow_idx_mma = !force_exact && !cfg.strict_rows_exact && w10_idx_mma_on;
            uint32_t off = 0;
            while (off < R_sp) {
                const uint32_t take = std::min<uint32_t>(max_idx_rows, R_sp - off);
                const uint32_t g_off = p0 + off;
                NCE_TRY(nc_dsa_indexer_topk(
                    *stream, idx_q_buf.view(uint64_t(off) * ih * ihd * 2u, uint64_t(take) * ih * ihd * 2u),
                    idx_w_buf.view(uint64_t(off) * ih * 2u, uint64_t(take) * ih * 2u), kv.ik, kv.page_table,
                    tok_slot.slice(uint64_t(g_off) * 4u, uint64_t(take) * 4u),
                    tok_pos.slice(uint64_t(g_off) * 4u, uint64_t(take) * 4u), idx_scores_buf.view(), idx_stride,
                    topk_pos_buf.view(uint64_t(g_off) * topk * 4u, uint64_t(take) * topk * 4u), take,
                    kv.max_pages_per_slot, kv.page_tokens, ih, ihd, topk, w_scale, kv.iks,
                    allow_idx_mma && (take >= 64u)));
                off += take;
            }
        }

        const float attn_scale = 1.0f / std::sqrt(static_cast<float>(hd));
        const bool  use_prefill_mma = !force_exact && !cfg.strict_rows_exact && dsa_prefill_mma_on &&
                                      (R > kNcMqaSplitkMaxTokens) && nc_dsa_mqa_prefill_mma_supported(nq_loc, hd);
        if (use_prefill_mma) {
            NCE_TRY(nc_dsa_mqa_prefill_mma(*stream, dsa_q_buf.view(), kv.k, kv.v, kv.ks, kv.vs, kv.page_table,
                                           tok_slot, tok_pos, sparse ? topk_pos_buf.view() : BufferView{},
                                           dsa_out_buf.view(), R, kv.max_pages_per_slot, kv.page_tokens, nq_loc, hd,
                                           topk, attn_scale, pool->num_pages(), pool->num_slots(),
                                           pool->config().kv_fp8));
        } else {
            const BufferView splitk = (R <= kNcMqaSplitkMaxTokens && nc_mqa_splitk_enabled()) ? mqa_splitk_buf.view()
                                                                                               : BufferView{};
            NCE_TRY(nc_dsa_sparse_mqa(*stream, dsa_q_buf.view(), kv.k, kv.v, kv.page_table, tok_slot, tok_pos,
                                      sparse ? topk_pos_buf.view() : BufferView{}, dsa_out_buf.view(), R,
                                      kv.max_pages_per_slot, kv.page_tokens, nq_loc, hd, topk, attn_scale, kv.ks,
                                      kv.vs, splitk));
        }

        NCE_TRY(linear_proj(dsa_out_buf.view(), lin_ref(B, B.dsa_wo, kNcLinDsaWo), mixer_out, R, D, q_dim, 0, false,
                            force_exact));
        return Status::Ok();
    }

    // Run MXFP4 Shortcut MoE routing + experts on `sc_in [R, D]`, writing partial latent output to `moe_y [R, latent]`.
    Status run_moe_experts(const NcBlockWeights& B, const BufferView& sc_in, const BufferView& moe_y, uint32_t R,
                           bool force_exact, bool moe_pre_already_projected = false) {
        const uint32_t D      = mc.dim;
        const uint32_t E      = mc.num_experts;
        const uint32_t topk   = mc.moe_topk;
        const uint32_t lat    = mc.expert_latent_dim;
        const uint32_t I_loc  = mc.expert_hidden_local();

        if (!moe_pre_already_projected) {
            const NcLinearRef r_gate = lin_ref_bf16(B.moe_gate);
            const NcLinearRef r_down = lin_ref(B, B.moe_down_proj, kNcLinMoeDown);

            if ((force_exact || R <= kNcGemvMaxRows || cfg.strict_rows_exact) && R <= kNcGemvMaxRows) {
                NcGemvSeg segs[2]{};
                fill_seg(&segs[0], r_gate, router_logits_buf.view(), E, 0, /*out_f32=*/true);
                fill_seg(&segs[1], r_down, moe_z_buf.view(), lat, 0, /*out_f32=*/false);
                NCE_TRY(launch_nc_gemv(*stream, sc_in, R, D, segs, 2u));
            } else {
                NCE_TRY(linear_proj(sc_in, r_gate, router_logits_buf.view(), R, E, D, 0, true, force_exact));
                NCE_TRY(linear_proj(sc_in, r_down, moe_z_buf.view(), R, lat, D, 0, false, force_exact));
            }
        }

        NCE_TRY(nc_moe_router_topk(*stream, router_logits_buf.view(), B.moe_router_bias, topk_ids_buf.view(),
                                   topk_weights_buf.view(), R, E, topk, mc.routed_scale, mc.router_bias_on_logits));

        const bool allow_grouped = !force_exact && !cfg.strict_rows_exact && use_moe_mma &&
                                   nc_mxfp4_moe_grouped_supported(E, lat, I_loc);

        const uint32_t step_cap = (allow_grouped && R >= 64u) ? moe_ws_max_rows_grouped : moe_ws_max_rows_simt;
        uint32_t off = 0;
        while (off < R) {
            uint32_t take = std::min<uint32_t>(step_cap, R - off);
            if (!allow_grouped || take < 64u) {
                take = std::min<uint32_t>(take, moe_ws_max_rows_simt);
            }
            const BufferView x_sl  = moe_z_buf.view(uint64_t(off) * lat * 2u, uint64_t(take) * lat * 2u);
            const BufferView id_sl = topk_ids_buf.view(uint64_t(off) * topk * 4u, uint64_t(take) * topk * 4u);
            const BufferView wt_sl = topk_weights_buf.view(uint64_t(off) * topk * 4u, uint64_t(take) * topk * 4u);
            const BufferView y_sl  = moe_y.slice(uint64_t(off) * lat * 2u, uint64_t(take) * lat * 2u);
            if (allow_grouped && take >= 64u &&
                nc_mxfp4_moe_grouped_workspace_bytes(take, topk, I_loc, lat, E) <= moe_ws_buf.size) {
                NCE_TRY(nc_mxfp4_moe_forward_grouped(*stream, x_sl, B.moe_w1_blocks, B.moe_w1_scales, B.moe_w2_blocks,
                                                     B.moe_w2_scales, id_sl, wt_sl, moe_ws_buf.view(), y_sl, take, E,
                                                     topk, lat, I_loc, mc.tanh_clamp_scale, moe_mxf8f4_on));
            } else if (take >= kNcMoeSmallDedupMinTokens && take <= kNcMoeSmallDedupMaxTokens &&
                       nc_moe_dedup_enabled() && nc_mxfp4_moe_small_dedup_supported(take, E, topk) &&
                       moe_dedup_buf.valid()) {
                NCE_TRY(nc_mxfp4_moe_small_dedup(*stream, x_sl, B.moe_w1_blocks, B.moe_w1_scales, B.moe_w2_blocks,
                                                 B.moe_w2_scales, id_sl, wt_sl, moe_ws_buf.view(),
                                                 moe_dedup_buf.view(), y_sl, take, E, topk, lat, I_loc,
                                                 mc.tanh_clamp_scale, sparse_w2_on));
            } else {
                NCE_TRY(nc_mxfp4_moe_forward(*stream, x_sl, B.moe_w1_blocks, B.moe_w1_scales, B.moe_w2_blocks,
                                             B.moe_w2_scales, id_sl, wt_sl, moe_ws_buf.view(), y_sl, take, E, topk, lat,
                                             I_loc, mc.tanh_clamp_scale, sparse_w2_on));
            }
            off += take;
        }
        return Status::Ok();
    }

    // Record the trunk forward pass + LM head into `*stream` (graph-capturable!).
    Status record_trunk_pass(uint32_t R, bool sparse, uint32_t idx_stride, bool all_logits, bool greedy_only,
                             bool force_exact, uint32_t num_seqs = 1u, const uint32_t* custom_head_rows = nullptr,
                             uint32_t custom_head_nrows = 0u, bool use_custom_head = false,
                             uint32_t dense_prefix_rows = 0u, bool early_reject_head = false) {
        const uint32_t D      = mc.dim;
        const uint32_t S_res  = mc.num_residuals;
        const uint32_t V_loc  = mc.vocab_local();
        const uint32_t lat    = mc.expert_latent_dim;
        const uint32_t H_loc  = mc.hidden_local();
        const uint32_t Is_loc = mc.shared_hidden_local();
        const uint32_t qd     = mc.gdp_q_dim_local();
        const uint32_t kd     = mc.gdp_k_dim_local();
        const uint32_t vd     = mc.gdp_v_dim_local();
        const uint32_t conv_c = mc.gdp_conv_channels_local();
        const uint32_t o_dim  = mc.gdp_o_dim_local();
        const uint32_t nh_loc = mc.gdp_heads_local();

        const BufferView tok_ids  = blob_dev.view(blob_layout.tok_off, uint64_t(R) * 4u);
        const BufferView tok_pos  = blob_dev.view(blob_layout.pos_off, uint64_t(R) * 4u);
        const BufferView tok_slot = blob_dev.view(blob_layout.slot_off, uint64_t(R) * 4u);
        const BufferView tok_tso  = blob_dev.view(blob_layout.tso_off, uint64_t(R) * 4u);
        const BufferView cu_seq   = blob_dev.view(blob_layout.cu_off, uint64_t(num_seqs + 1u) * 4u);
        const BufferView seq_sin  = blob_dev.view(blob_layout.sin_off, uint64_t(num_seqs) * 4u);

        // 0. Vocab-sharded embedding + AllReduce + wide residual init
        NCE_TRY(launch_embed_gather_tp(*stream, tok_ids, w->embed, embed_buf.view(), R, D, mc.vocab_begin(),
                                       mc.vocab_end()));
        if (tp) NCE_TRY(comm->all_reduce_bf16(embed_buf.view(0, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));
        NCE_TRY(launch_wide_residual_init(*stream, embed_buf.view(), streams_buf.view(), R, S_res, D));

        // 1. 40 blocks (32 GDP + 8 DSA; 4 Dense + 28 Shortcut MoE)
        const BufferView moe_y_view     = fused_ar_buf.view(0u, uint64_t(R) * lat * 2u);
        const BufferView mixer_out_view = fused_ar_buf.view(uint64_t(R) * lat * 2u, uint64_t(R) * D * 2u);

        for (size_t bi = 0; bi < w->blocks.size(); ++bi) {
            const NcBlockWeights& B = w->blocks[bi];

            // Pre-mixer stream read(s): Shortcut MoE reads pre-mixer streams in the SAME fused pass!
            if (B.spec.is_moe()) {
                NcWideRead reads[2]{};
                reads[0].read_logit = B.attn_wr.read_logits;
                reads[0].norm_w     = B.attention_norm;
                reads[0].out        = xn_buf.view();
                reads[1].read_logit = B.moe_reader_logits;
                reads[1].norm_w     = B.moe_pre_norm;
                reads[1].out        = sc_in_buf.view();
                NCE_TRY(launch_wide_residual_fused(*stream, streams_buf.view(), nullptr, reads, 2u, R, S_res, D,
                                                   mc.rms_norm_eps));
            } else {
                NCE_TRY(launch_wide_residual_read_rmsnorm(*stream, streams_buf.view(), B.attn_wr.read_logits,
                                                          B.attention_norm, xn_buf.view(), R, S_res, D,
                                                          mc.rms_norm_eps));
            }

            // Mixer (+ optional fused pre-mixer MoE `moe_gate + moe_down_proj` on `sc_in_buf` when R <= 16)
            bool moe_pre_done = false;
            if (B.spec.is_gdp()) {
                const NcLinearRef r_wq   = lin_ref(B, B.gdp_wq, kNcLinGdpWq);
                const NcLinearRef r_wk   = lin_ref(B, B.gdp_wk, kNcLinGdpWk);
                const NcLinearRef r_wv   = lin_ref(B, B.gdp_wv, kNcLinGdpWv);
                const NcLinearRef r_gate = lin_ref(B, B.gdp_wo_gate, kNcLinGdpWoGate);
                const NcLinearRef r_dec  = lin_ref_bf16(B.gdp_w_decay);
                const NcLinearRef r_beta = lin_ref_bf16(B.gdp_w_beta);

                if ((force_exact || R <= kNcGemvMaxRows || cfg.strict_rows_exact) && R <= kNcGemvMaxRows) {
                    NcGemvSeg segs[8]{};
                    fill_seg(&segs[0], r_wq,   gdp_qkv_buf.view(),                       qd,                       conv_c);
                    fill_seg(&segs[1], r_wk,   gdp_qkv_buf.view(uint64_t(qd) * 2u),      kd,                       conv_c);
                    fill_seg(&segs[2], r_wv,   gdp_qkv_buf.view(uint64_t(qd + kd) * 2u), vd,                       conv_c);
                    fill_seg(&segs[3], r_gate, gdp_gate_buf.view(),                      o_dim);
                    fill_seg(&segs[4], r_dec,  gdp_decay_buf.view(),                     nh_loc);
                    fill_seg(&segs[5], r_beta, gdp_beta_buf.view(),                      nh_loc * mc.gdp_householder);
                    uint32_t nseg = 6u;
                    if (B.spec.is_moe() && w9_group_gemv_on && nc_w9_group_gemv_enabled()) {
                        const BufferView sc_sl = sc_in_buf.view(0u, uint64_t(R) * D * 2u);
                        fill_seg(&segs[nseg++], lin_ref_bf16(B.moe_gate), router_logits_buf.view(), mc.num_experts, 0,
                                 /*out_f32=*/true, sc_sl, D);
                        fill_seg(&segs[nseg++], lin_ref(B, B.moe_down_proj, kNcLinMoeDown), moe_z_buf.view(), lat, 0,
                                 /*out_f32=*/false, sc_sl, D);
                        moe_pre_done = true;
                    }
                    NCE_TRY(launch_nc_gemv(*stream, xn_buf.view(), R, D, segs, nseg));
                } else {
                    NcFp8ActCache xn_act{};
                    NCE_TRY(linear_proj(xn_buf.view(), r_wq,   gdp_qkv_buf.view(),                       R, qd,                       D, conv_c, false, force_exact, false, &xn_act));
                    NCE_TRY(linear_proj(xn_buf.view(), r_wk,   gdp_qkv_buf.view(uint64_t(qd) * 2u),      R, kd,                       D, conv_c, false, force_exact, false, &xn_act));
                    NCE_TRY(linear_proj(xn_buf.view(), r_wv,   gdp_qkv_buf.view(uint64_t(qd + kd) * 2u), R, vd,                       D, conv_c, false, force_exact, false, &xn_act));
                    NCE_TRY(linear_proj(xn_buf.view(), r_gate, gdp_gate_buf.view(),                      R, o_dim,                    D, 0,      false, force_exact, false, &xn_act));
                    NCE_TRY(linear_proj(xn_buf.view(), r_dec,  gdp_decay_buf.view(),                     R, nh_loc,                   D, 0,      false, force_exact));
                    NCE_TRY(linear_proj(xn_buf.view(), r_beta, gdp_beta_buf.view(),                      R, nh_loc * mc.gdp_householder, D, 0,  false, force_exact));
                }
                const NcRecordView cview = pool->gdp_conv(B.spec.mixer_ordinal);
                const NcRecordView sview = pool->gdp_state(B.spec.mixer_ordinal);
                NCE_TRY(launch_gdp_conv1d_silu_split(*stream, gdp_qkv_buf.view(), B.gdp_q_conv, B.gdp_k_conv,
                                                     B.gdp_v_conv, gdp_q_buf.view(), gdp_k_buf.view(),
                                                     gdp_v_buf.view(), SlotStateView{cview.layer0, cview.record_stride},
                                                     cu_seq, seq_sin, tok_tso, R, num_seqs, qd, kd, vd,
                                                     mc.gdp_conv_kernel));
                const bool use_gdp_wy = !force_exact && !cfg.strict_rows_exact && gdp_prefill_wy_on && (R >= 32u) &&
                                        gdp_wy_ws_buf.valid() &&
                                        nc_gdp_prefill_wy_supported(mc.gdp_qk_head_dim, mc.gdp_v_head_dim,
                                                                    mc.gdp_householder);
                if (use_gdp_wy) {
                    NCE_TRY(nc_gdp_householder_prefill_wy(
                        *stream, gdp_q_buf.view(), gdp_k_buf.view(), gdp_v_buf.view(), gdp_decay_buf.view(),
                        gdp_beta_buf.view(), B.gdp_A_log, B.gdp_dt_bias,
                        SlotStateView{sview.layer0, sview.record_stride}, cu_seq, seq_sin, tok_tso,
                        gdp_wy_ws_buf.view(), gdp_out_buf.view(), R, num_seqs, nh_loc, mc.gdp_householder,
                        mc.gdp_qk_head_dim, mc.gdp_v_head_dim, kL2NormEps));
                } else {
                    NCE_TRY(launch_gdp_householder_step(*stream, gdp_q_buf.view(), gdp_k_buf.view(), gdp_v_buf.view(),
                                                        gdp_decay_buf.view(), gdp_beta_buf.view(), B.gdp_A_log,
                                                        B.gdp_dt_bias, SlotStateView{sview.layer0, sview.record_stride},
                                                        cu_seq, seq_sin, tok_tso, gdp_out_buf.view(), R, num_seqs,
                                                        nh_loc, mc.gdp_householder, mc.gdp_qk_head_dim,
                                                        mc.gdp_v_head_dim, kL2NormEps));
                }
                NCE_TRY(launch_gdp_gated_rmsnorm(*stream, gdp_out_buf.view(), gdp_gate_buf.view(), B.gdp_o_norm,
                                                 gdp_out_buf.view(), R, nh_loc, mc.gdp_v_head_dim, mc.rms_norm_eps));
                NCE_TRY(linear_proj(gdp_out_buf.view(), lin_ref(B, B.gdp_wo, kNcLinGdpWo), mixer_out_view, R, D, o_dim,
                                    0, false, force_exact));
            } else {
                NCE_TRY(run_dsa_mixer(B, B.spec.mixer_ordinal, xn_buf.view(), mixer_out_view, tok_slot, tok_pos, R,
                                      sparse, idx_stride, force_exact, dense_prefix_rows, B.spec.is_moe(),
                                      B.spec.is_moe() ? sc_in_buf.view() : BufferView{}, &moe_pre_done));
            }

            // FFN / Wide residual writes
            if (B.spec.is_moe()) {
                NCE_TRY(run_moe_experts(B, sc_in_buf.view(), moe_y_view, R, force_exact, moe_pre_done));
                if (tp) {
                    if (fuse_ar) {
                        const uint64_t n = uint64_t(R) * (lat + D);
                        NCE_TRY(comm->all_reduce_bf16(fused_ar_buf.view(0u, n * 2u), n, *stream));
                    } else {
                        NCE_TRY(comm->all_reduce_bf16(moe_y_view, uint64_t(R) * lat, *stream));
                        NCE_TRY(comm->all_reduce_bf16(mixer_out_view, uint64_t(R) * D, *stream));
                    }
                }
                NcWideWrite wmix{};
                wmix.update          = mixer_out_view;
                wmix.write_logit     = B.attn_wr.write_logits;
                wmix.retention_logit = B.attn_wr.retention_logits;
                wmix.max_forget      = mc.max_forget;
                NcWideRead rffn{};
                rffn.read_logit = B.ffn_wr.read_logits;
                rffn.norm_w     = B.ffn_norm;
                rffn.out        = xf_buf.view();
                NCE_TRY(launch_wide_residual_fused(*stream, streams_buf.view(), &wmix, &rffn, 1u, R, S_res, D,
                                                   mc.rms_norm_eps));

                NCE_TRY(launch_rmsnorm_bf16(*stream, moe_y_view, B.moe_expert_norm, moe_yn_buf.view(), R, lat,
                                            mc.rms_norm_eps));
                NCE_TRY(linear_proj_pair(moe_yn_buf.view(), lin_ref(B, B.moe_up_proj, kNcLinMoeUp),
                                         routed_out_buf.view(), D, lat, xf_buf.view(),
                                         lin_ref(B, B.shared_w1, kNcLinSharedW1), ffn_h_buf.view(), Is_loc, D, R,
                                         force_exact));
                NCE_TRY(relu2_linear_proj(ffn_h_buf.view(), lin_ref(B, B.shared_w2, kNcLinSharedW2),
                                          shared_out_buf.view(), R, D, Is_loc, mc.tanh_clamp_scale, force_exact));
                if (tp) NCE_TRY(comm->all_reduce_bf16(shared_out_buf.view(0, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));

                NCE_TRY(launch_wide_residual_write(*stream, streams_buf.view(), routed_out_buf.view(),
                                                   shared_out_buf.view(), B.ffn_wr.write_logits,
                                                   B.ffn_wr.retention_logits, mc.max_forget, R, S_res, D));
            } else if (B.spec.is_dense()) {
                if (tp) NCE_TRY(comm->all_reduce_bf16(mixer_out_view, uint64_t(R) * D, *stream));
                NcWideWrite wmix{};
                wmix.update          = mixer_out_view;
                wmix.write_logit     = B.attn_wr.write_logits;
                wmix.retention_logit = B.attn_wr.retention_logits;
                wmix.max_forget      = mc.max_forget;
                NcWideRead rffn{};
                rffn.read_logit = B.ffn_wr.read_logits;
                rffn.norm_w     = B.ffn_norm;
                rffn.out        = xf_buf.view();
                NCE_TRY(launch_wide_residual_fused(*stream, streams_buf.view(), &wmix, &rffn, 1u, R, S_res, D,
                                                   mc.rms_norm_eps));

                NCE_TRY(linear_proj(xf_buf.view(), lin_ref(B, B.ffn_w1, kNcLinFfnW1), ffn_h_buf.view(), R, H_loc, D, 0,
                                    false, force_exact));
                NCE_TRY(relu2_linear_proj(ffn_h_buf.view(), lin_ref(B, B.ffn_w2, kNcLinFfnW2), shared_out_buf.view(),
                                          R, D, H_loc, mc.tanh_clamp_scale, force_exact));
                if (tp) NCE_TRY(comm->all_reduce_bf16(shared_out_buf.view(0, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));
                NCE_TRY(launch_wide_residual_write(*stream, streams_buf.view(), shared_out_buf.view(), BufferView{},
                                                   B.ffn_wr.write_logits, B.ffn_wr.retention_logits, mc.max_forget, R,
                                                   S_res, D));
            } else {
                if (tp) NCE_TRY(comm->all_reduce_bf16(mixer_out_view, uint64_t(R) * D, *stream));
                NCE_TRY(launch_wide_residual_write(*stream, streams_buf.view(), mixer_out_view, BufferView{},
                                                   B.attn_wr.write_logits, B.attn_wr.retention_logits, mc.max_forget, R,
                                                   S_res, D));
            }
        }

        // 2. Final wide-residual readout + RMSNorm (saved in h_final_buf for MTP!)
        NCE_TRY(launch_wide_residual_read_rmsnorm(*stream, streams_buf.view(), w->readout_logits, w->final_norm,
                                                  h_final_buf.view(), R, S_res, D, mc.rms_norm_eps));

        // 3. LM head + optional device greedy argmax
        uint32_t   nrows = all_logits ? R : 1u;
        BufferView h_head;
        if (use_custom_head) {
            nrows = custom_head_nrows;
            if (nrows == 0u) return Status::Ok();
            for (uint32_t i = 0; i < nrows; ++i) {
                NCE_TRY(stream->copy_d2d_async(
                    xn_buf.view(uint64_t(i) * D * 2u, uint64_t(D) * 2u),
                    h_final_buf.view(uint64_t(custom_head_rows[i]) * D * 2u, uint64_t(D) * 2u), uint64_t(D) * 2u));
            }
            h_head = xn_buf.view(0u, uint64_t(nrows) * D * 2u);
        } else {
            h_head = all_logits ? h_final_buf.view(0u, uint64_t(R) * D * 2u)
                                : h_final_buf.view(uint64_t(R - 1u) * D * 2u, uint64_t(D) * 2u);
        }
        if (early_reject_head && !use_custom_head && all_logits && greedy_only && !tp &&
            (nrows >= 2u && nrows <= 4u) && (nrows <= kNcGemvMaxRows) && early_reject_active_buf.valid()) {
            NcGemvSeg lm_seg{};
            fill_seg(&lm_seg, lin_ref_output(*w), logits_buf.view(), V_loc, V_loc, /*out_f32=*/true);
            const BufferView draft_ids_view = blob_dev.view(blob_layout.tok_off + 4u, uint64_t(nrows - 1u) * 4u);
            const BufferView seed_ids_view =
                blob_dev.view(blob_layout.seed_ids_off, uint64_t(kNcEarlyRejectMaxSeeds) * 4u);
            const BufferView active_u32 = early_reject_active_buf.view(0u, 4u);
            NCE_TRY(launch_nc_lmhead_early_reject_seed(*stream, h_head, lm_seg, draft_ids_view, seed_ids_view,
                                                       kNcEarlyRejectMaxSeeds, active_u32, nrows, D));
            NCE_TRY(launch_nc_gemv(*stream, h_head, nrows, D, &lm_seg, 1u, active_u32));
            NCE_TRY(launch_nc_argmax_f32(*stream, logits_buf.view(), nrows, V_loc, V_loc, am_ids_buf.view(),
                                         am_vals_buf.view(), active_u32));
        } else {
            NCE_TRY(linear_proj(h_head, lin_ref_output(*w), logits_buf.view(), nrows, V_loc, D, V_loc, /*out_f32=*/true,
                                force_exact, /*is_lm_head=*/true));

            if (greedy_only) {
                NCE_TRY(launch_nc_argmax_f32(*stream, logits_buf.view(), nrows, V_loc, V_loc, am_ids_buf.view(),
                                             am_vals_buf.view()));
                if (tp) {
                    NCE_TRY(launch_nc_mtp_argmax_pack(*stream, am_ids_buf.view(), am_vals_buf.view(), nrows, tp_rank,
                                                      2u, mc.vocab_begin(), xchg_buf.view()));
                    NCE_TRY(comm->all_reduce_f32(xchg_buf.view(0u, uint64_t(2u * nrows * 2u) * 4u), 2u * nrows * 2u,
                                                 *stream));
                }
            }
        }
        return Status::Ok();
    }

    // Populate step blob on pinned host + async H2D upload, then run (or replay CUDA graph for R <= 4).
    // Optional `mid_snaps` pairs `(local_idx, gdp_record)` record mid-chunk GDP recurrent snapshots without splitting
    // the prefill chunk (`local_idx + 1 < R`, `!verify`).
    Status execute_trunk_step(uint32_t slot, uint32_t pos0, const int32_t* toks, uint32_t R, bool verify,
                              bool all_logits, bool greedy_only, bool force_exact,
                              std::vector<int32_t>* out_greedy = nullptr,
                              const std::pair<uint32_t, int32_t>* mid_snaps = nullptr, uint32_t n_mid_snaps = 0u) {
        if (R == 0u || R > max_tokens) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk: invalid step row count");
        }
        if (all_logits && R > logits_cap) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk: all_logits rows exceed logits_cap");
        }
        NCE_TRY(pool->ensure_capacity(slot, pos0 + R, *stream));

        auto* base = static_cast<uint8_t*>(blob_pinned.host_ptr);
        auto* p_tok  = reinterpret_cast<int32_t*>(base + blob_layout.tok_off);
        auto* p_pos  = reinterpret_cast<int32_t*>(base + blob_layout.pos_off);
        auto* p_slot = reinterpret_cast<int32_t*>(base + blob_layout.slot_off);
        auto* p_tso  = reinterpret_cast<int32_t*>(base + blob_layout.tso_off);
        auto* p_cu   = reinterpret_cast<int32_t*>(base + blob_layout.cu_off);
        auto* p_sin  = reinterpret_cast<int32_t*>(base + blob_layout.sin_off);

        const int32_t cur_rec = pool->current_record(slot);
        p_cu[0]  = 0;
        p_cu[1]  = static_cast<int32_t>(R);
        p_sin[0] = pool->state_in_record(slot);
        for (uint32_t i = 0; i < R; ++i) {
            p_tok[i]  = toks[i];
            p_pos[i]  = static_cast<int32_t>(pos0 + i);
            p_slot[i] = static_cast<int32_t>(slot);
            if (verify) {
                p_tso[i] = (i == 0u) ? cur_rec : pool->spec_record(slot, i - 1u);
            } else {
                p_tso[i] = (i + 1u == R) ? cur_rec : -1;
            }
        }
        if (!verify && mid_snaps != nullptr) {
            for (uint32_t s = 0u; s < n_mid_snaps; ++s) {
                const uint32_t idx = mid_snaps[s].first;
                const int32_t  rec = mid_snaps[s].second;
                if (idx + 1u < R && rec >= 0) p_tso[idx] = rec;
            }
        }

        const uint32_t max_ctx = pos0 + R;
        const bool     sparse  = max_ctx > mc.index_topk;
        uint16_t       sb_idx  = 0;
        const uint32_t istride = sparse ? stride_bucket(max_ctx, idx_max_stride, &sb_idx) : mc.index_topk;
        const bool     exact   = force_exact || (R <= kNcExactMaxRows) || cfg.strict_rows_exact;
        const bool     can_graph = graphs_on && (R <= kNcExactMaxRows) && (verify || !all_logits);
        const bool     use_early_reject = verify && all_logits && greedy_only && !tp && early_reject_lm_on &&
                                          early_reject_active_buf.valid() && (R >= 2u && R <= 4u) &&
                                          (R <= kNcGemvMaxRows);
        if (use_early_reject) {
            auto* p_seeds = reinterpret_cast<int32_t*>(base + blob_layout.seed_ids_off);
            fill_early_reject_seeds(p_seeds, toks, R);
        }
        note_seed_tokens(toks, verify ? 1u : R);

        const uint32_t dense_prefix_rows =
            (!can_graph && dsa_dense2k_on && sparse && pos0 < mc.index_topk) ? (mc.index_topk - pos0) : 0u;

        NCE_TRY(stream->copy_h2d_async(blob_dev.view(), blob_pinned.host_ptr, blob_layout.total_bytes));

        const auto t0 = Clock::now();
        if (can_graph) {
            GraphKey key{};
            key.step_kind    = verify ? 1u : 0u;
            key.rows         = static_cast<uint16_t>(R);
            key.batch_bucket = sparse ? sb_idx : 0u;
            key.spec_mode    = all_logits ? 1u : 0u;
            key.flags        = static_cast<uint8_t>((greedy_only ? 1u : 0u) | (exact ? 2u : 0u) |
                                                    (use_early_reject ? 4u : 0u));
            if (stream->has_graph(key)) {
                NCE_TRY(stream->launch_graph(key));
                ++graph_launches;
            } else {
                NCE_TRY(stream->capture_and_launch(key, [&]() {
                    return record_trunk_pass(R, sparse, istride, all_logits, greedy_only, exact, /*num_seqs=*/1u,
                                             nullptr, 0u, false, /*dense_prefix_rows=*/0u, use_early_reject);
                }));
                ++graph_captures;
            }
        } else {
            NCE_TRY(record_trunk_pass(R, sparse, istride, all_logits, greedy_only, exact, /*num_seqs=*/1u, nullptr, 0u,
                                      false, dense_prefix_rows, use_early_reject));
        }

        const uint32_t nrows = all_logits ? R : 1u;
        if (greedy_only && out_greedy != nullptr) {
            if (tp) {
                const uint64_t bytes = uint64_t(2u * nrows * 2u) * 4u;
                NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, xchg_buf.view(0u, bytes), bytes));
                NCE_TRY(stream->synchronize());
                out_greedy->resize(nrows);
                const auto* x = static_cast<const float*>(am_pinned.host_ptr);
                for (uint32_t r = 0; r < nrows; ++r) {
                    const float v0 = x[r * 2u + 0u];
                    const int32_t i0 = static_cast<int32_t>(x[r * 2u + 1u]);
                    const float v1 = x[(nrows + r) * 2u + 0u];
                    const int32_t i1 = static_cast<int32_t>(x[(nrows + r) * 2u + 1u]);
                    (*out_greedy)[r] = (v1 > v0) ? i1 : i0;
                }
            } else {
                const uint64_t bytes = uint64_t(nrows) * 4u;
                NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, am_ids_buf.view(0u, bytes), bytes));
                NCE_TRY(stream->synchronize());
                out_greedy->resize(nrows);
                const auto* ids = static_cast<const int32_t*>(am_pinned.host_ptr);
                for (uint32_t r = 0; r < nrows; ++r) {
                    (*out_greedy)[r] = (ids[r] < 0) ? -1 : (static_cast<int32_t>(mc.vocab_begin()) + ids[r]);
                    if (profile_on && use_early_reject && ids[r] < 0) ++prof_early_reject_saved_rows;
                }
            }
        } else {
            NCE_TRY(stream->synchronize());
        }

        const double step_secs = std::chrono::duration<double>(Clock::now() - t0).count();
        gpu_step_secs_sum_ += step_secs;
        gpu_step_count_ += 1u;
        if (profile_on) {
            if (!verify && R > 1u) {
                prof_prefill_ms += step_secs * 1000.0;
                prof_prefill_toks += R;
            } else {
                prof_decode_ms += step_secs * 1000.0;
                prof_decode_steps += 1u;
            }
        }
        return Status::Ok();
    }

    // Batched 1-token-per-sequence trunk decode for B in [1, min(kNcGemvMaxRows, logits_cap)] active sequences.
    // Captures into one CUDA Graph per (B, sparse_bucket, greedy_only) with step_kind = 3.
    Status execute_trunk_batch_step(const uint32_t* slots, const uint32_t* pos, const int32_t* toks, uint32_t B,
                                    bool greedy_only, std::vector<int32_t>* out_greedy = nullptr) {
        if (B == 0u || B > kNcGemvMaxRows || B > logits_cap || B > kNcMaxBatchSeqs) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk: invalid batch size");
        }
        uint32_t max_ctx = 0u;
        for (uint32_t i = 0; i < B; ++i) {
            NCE_TRY(pool->ensure_capacity(slots[i], pos[i] + 1u, *stream));
            max_ctx = std::max<uint32_t>(max_ctx, pos[i] + 1u);
        }

        auto* base   = static_cast<uint8_t*>(blob_pinned.host_ptr);
        auto* p_tok  = reinterpret_cast<int32_t*>(base + blob_layout.tok_off);
        auto* p_pos  = reinterpret_cast<int32_t*>(base + blob_layout.pos_off);
        auto* p_slot = reinterpret_cast<int32_t*>(base + blob_layout.slot_off);
        auto* p_tso  = reinterpret_cast<int32_t*>(base + blob_layout.tso_off);
        auto* p_cu   = reinterpret_cast<int32_t*>(base + blob_layout.cu_off);
        auto* p_sin  = reinterpret_cast<int32_t*>(base + blob_layout.sin_off);

        for (uint32_t i = 0; i < B; ++i) {
            p_cu[i]   = static_cast<int32_t>(i);
            p_sin[i]  = pool->state_in_record(slots[i]);
            p_tok[i]  = toks[i];
            p_pos[i]  = static_cast<int32_t>(pos[i]);
            p_slot[i] = static_cast<int32_t>(slots[i]);
            p_tso[i]  = pool->current_record(slots[i]);
        }
        p_cu[B] = static_cast<int32_t>(B);

        const bool     sparse  = max_ctx > mc.index_topk;
        uint16_t       sb_idx  = 0;
        const uint32_t istride = sparse ? stride_bucket(max_ctx, idx_max_stride, &sb_idx) : mc.index_topk;

        NCE_TRY(stream->copy_h2d_async(blob_dev.view(), blob_pinned.host_ptr, blob_layout.total_bytes));

        const auto t0 = Clock::now();
        const bool can_graph = graphs_on && (B <= kNcGemvMaxRows);
        if (can_graph) {
            GraphKey key{};
            key.step_kind    = 3u;
            key.rows         = static_cast<uint16_t>(B);
            key.batch_bucket = sparse ? sb_idx : 0u;
            key.spec_mode    = 0u;
            key.flags        = static_cast<uint8_t>(greedy_only ? 1u : 0u);
            if (stream->has_graph(key)) {
                NCE_TRY(stream->launch_graph(key));
                ++graph_launches;
            } else {
                NCE_TRY(stream->capture_and_launch(key, [&]() {
                    return record_trunk_pass(B, sparse, istride, /*all_logits=*/true, greedy_only,
                                             /*force_exact=*/true, /*num_seqs=*/B);
                }));
                ++graph_captures;
            }
        } else {
            NCE_TRY(record_trunk_pass(B, sparse, istride, /*all_logits=*/true, greedy_only, /*force_exact=*/true,
                                      /*num_seqs=*/B));
        }

        if (greedy_only && out_greedy != nullptr) {
            if (tp) {
                const uint64_t bytes = uint64_t(2u * B * 2u) * 4u;
                NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, xchg_buf.view(0u, bytes), bytes));
                NCE_TRY(stream->synchronize());
                out_greedy->resize(B);
                const auto* x = static_cast<const float*>(am_pinned.host_ptr);
                for (uint32_t r = 0; r < B; ++r) {
                    const float   v0 = x[r * 2u + 0u];
                    const int32_t i0 = static_cast<int32_t>(x[r * 2u + 1u]);
                    const float   v1 = x[(B + r) * 2u + 0u];
                    const int32_t i1 = static_cast<int32_t>(x[(B + r) * 2u + 1u]);
                    (*out_greedy)[r] = (v1 > v0) ? i1 : i0;
                }
            } else {
                const uint64_t bytes = uint64_t(B) * 4u;
                NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, am_ids_buf.view(0u, bytes), bytes));
                NCE_TRY(stream->synchronize());
                out_greedy->resize(B);
                const auto* ids = static_cast<const int32_t*>(am_pinned.host_ptr);
                for (uint32_t r = 0; r < B; ++r) (*out_greedy)[r] = static_cast<int32_t>(mc.vocab_begin()) + ids[r];
            }
        } else {
            NCE_TRY(stream->synchronize());
        }

        const double step_secs = std::chrono::duration<double>(Clock::now() - t0).count();
        gpu_step_secs_sum_ += step_secs;
        gpu_step_count_ += 1u;
        if (profile_on) {
            prof_decode_ms += step_secs * 1000.0;
            prof_decode_steps += 1u;
        }
        return Status::Ok();
    }

    // Gather full [nrows, V] FP32 logits onto rank 0 host buffer (TP=1: direct D2H; TP=2: rank 1 -> rank 0 via comm).
    Status gather_logits_host(uint32_t nrows, std::vector<float>* out_rank0) {
        const uint32_t V     = mc.vocab_size;
        const uint32_t V_loc = mc.vocab_local();
        std::vector<float> local(uint64_t(nrows) * V_loc);
        NCE_TRY(stream->copy_d2h_async(local.data(), logits_buf.view(0u, local.size() * 4u), local.size() * 4u));
        NCE_TRY(stream->synchronize());
        if (!tp) {
            if (out_rank0) *out_rank0 = std::move(local);
            return Status::Ok();
        }
        const size_t shard_bytes = local.size() * 4u;
        if (tp_leader()) {
            std::vector<float> peer(local.size());
            uint32_t dummy = 0;
            NCE_TRY(comm->exchange_host_bytes(&dummy, sizeof(dummy), peer.data(), shard_bytes));
            if (out_rank0) {
                out_rank0->resize(uint64_t(nrows) * V);
                for (uint32_t r = 0; r < nrows; ++r) {
                    std::memcpy(out_rank0->data() + uint64_t(r) * V, local.data() + uint64_t(r) * V_loc,
                                uint64_t(V_loc) * 4u);
                    std::memcpy(out_rank0->data() + uint64_t(r) * V + V_loc, peer.data() + uint64_t(r) * V_loc,
                                uint64_t(V_loc) * 4u);
                }
            }
        } else {
            uint32_t dummy = 0;
            NCE_TRY(comm->exchange_host_bytes(local.data(), shard_bytes, &dummy, sizeof(dummy)));
        }
        return Status::Ok();
    }

    // Run ONE MTP body pass on `R` rows (`tok_ids [R]`, `h_in [R, D]`, `tok_slot [R]`, `tok_pos [R]`),
    // writing `mtp_hnext_buf [R, D]` and optional greedy argmax of the last row.
    Status run_mtp_body(const BufferView& tok_ids, const BufferView& h_in, const BufferView& tok_slot,
                        const BufferView& tok_pos, uint32_t R, bool sparse, uint32_t idx_stride, bool want_draft) {
        const uint32_t D      = mc.dim;
        const uint32_t lat    = mc.expert_latent_dim;
        const uint32_t Is_loc = mc.shared_hidden_local();
        const uint32_t V_loc  = mc.vocab_local();
        const NcMtpWeights& M = w->mtp;
        const uint32_t mtp_dsa_ord = mc.num_dsa_blocks;
        const bool exact = (R <= kNcExactMaxRows) || cfg.strict_rows_exact;

        // 1. Embed(next_tok) + norms + mtp_linear([en | hn])
        NCE_TRY(launch_embed_gather_tp(*stream, tok_ids, w->embed, embed_buf.view(), R, D, mc.vocab_begin(),
                                       mc.vocab_end()));
        if (tp) NCE_TRY(comm->all_reduce_bf16(embed_buf.view(0u, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));
        NCE_TRY(launch_rmsnorm_bf16(*stream, embed_buf.view(), M.norm_e, mtp_en_buf.view(), R, D, mc.rms_norm_eps));
        NCE_TRY(launch_rmsnorm_bf16(*stream, h_in, M.norm_h, mtp_hn_buf.view(), R, D, mc.rms_norm_eps));

        if (!tp) {
            NCE_TRY(linear_proj_pair(mtp_en_buf.view(), lin_ref_mtp(M, 0u), mtp_x0_buf.view(), D, D, mtp_hn_buf.view(),
                                     lin_ref_mtp(M, 1u), mtp_x0b_buf.view(), D, D, R, exact));
            NCE_TRY(launch_nc_add_bf16(*stream, mtp_x0_buf.view(), mtp_x0b_buf.view(), BufferView{}, mtp_x0_buf.view(),
                                       uint64_t(R) * D));
        } else {
            // Column-split mtp_linear: rank 0 multiplies en (cols [0, D)), rank 1 multiplies hn (cols [D, 2D)).
            const BufferView& my_in = (tp_rank == 0u) ? mtp_en_buf.view() : mtp_hn_buf.view();
            NCE_TRY(linear_proj(my_in, lin_ref_mtp(M, 0u), mtp_x0_buf.view(), R, D, D, 0, false, exact));
            NCE_TRY(comm->all_reduce_bf16(mtp_x0_buf.view(0u, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));
        }

        // 2. Single-stream DSA + Shortcut MoE on x0
        const BufferView moe_y_view     = fused_ar_buf.view(0u, uint64_t(R) * lat * 2u);
        const BufferView mixer_out_view = fused_ar_buf.view(uint64_t(R) * lat * 2u, uint64_t(R) * D * 2u);

        NCE_TRY(launch_rmsnorm_bf16(*stream, mtp_x0_buf.view(), M.blk.attention_norm, xn_buf.view(), R, D,
                                    mc.rms_norm_eps));
        NCE_TRY(launch_rmsnorm_bf16(*stream, mtp_x0_buf.view(), M.blk.moe_pre_norm, sc_in_buf.view(), R, D,
                                    mc.rms_norm_eps));
        bool mtp_moe_pre_done = false;
        NCE_TRY(run_dsa_mixer(M.blk, mtp_dsa_ord, xn_buf.view(), mixer_out_view, tok_slot, tok_pos, R, sparse,
                              idx_stride, exact, 0u, /*want_fuse_moe_pre=*/true, sc_in_buf.view(), &mtp_moe_pre_done));
        NCE_TRY(run_moe_experts(M.blk, sc_in_buf.view(), moe_y_view, R, exact, mtp_moe_pre_done));

        if (tp) {
            if (fuse_ar) {
                const uint64_t n = uint64_t(R) * (lat + D);
                NCE_TRY(comm->all_reduce_bf16(fused_ar_buf.view(0u, n * 2u), n, *stream));
            } else {
                NCE_TRY(comm->all_reduce_bf16(moe_y_view, uint64_t(R) * lat, *stream));
                NCE_TRY(comm->all_reduce_bf16(mixer_out_view, uint64_t(R) * D, *stream));
            }
        }

        // h1 = x0 + mixer_out
        NCE_TRY(launch_nc_add_bf16(*stream, mtp_x0_buf.view(), mixer_out_view, BufferView{}, mtp_h1_buf.view(),
                                   uint64_t(R) * D));
        // routed + shared norms, then fused `moe_up_proj + shared_w1` + fused `clamped_relu2 + shared_w2`
        NCE_TRY(launch_rmsnorm_bf16(*stream, moe_y_view, M.blk.moe_expert_norm, moe_yn_buf.view(), R, lat,
                                    mc.rms_norm_eps));
        NCE_TRY(launch_rmsnorm_bf16(*stream, mtp_h1_buf.view(), M.blk.ffn_norm, xf_buf.view(), R, D, mc.rms_norm_eps));
        NCE_TRY(linear_proj_pair(moe_yn_buf.view(), lin_ref(M.blk, M.blk.moe_up_proj, kNcLinMoeUp),
                                 routed_out_buf.view(), D, lat, xf_buf.view(),
                                 lin_ref(M.blk, M.blk.shared_w1, kNcLinSharedW1), ffn_h_buf.view(), Is_loc, D, R,
                                 exact));
        NCE_TRY(relu2_linear_proj(ffn_h_buf.view(), lin_ref(M.blk, M.blk.shared_w2, kNcLinSharedW2),
                                  shared_out_buf.view(), R, D, Is_loc, mc.tanh_clamp_scale, exact));
        if (tp) NCE_TRY(comm->all_reduce_bf16(shared_out_buf.view(0u, uint64_t(R) * D * 2u), uint64_t(R) * D, *stream));
        // h2 = h1 + routed + shared; h_next = rmsnorm(h2, M.norm)
        NCE_TRY(launch_nc_add_bf16(*stream, mtp_h1_buf.view(), routed_out_buf.view(), shared_out_buf.view(),
                                   mtp_h1_buf.view(), uint64_t(R) * D));
        NCE_TRY(launch_rmsnorm_bf16(*stream, mtp_h1_buf.view(), M.norm, mtp_hnext_buf.view(), R, D, mc.rms_norm_eps));

        if (want_draft) {
            const BufferView last_h = mtp_hnext_buf.view(uint64_t(R - 1u) * D * 2u, uint64_t(D) * 2u);
            const bool use_screen = mtp_head_screen_on && !cfg.strict_rows_exact && w->output_q2.valid() &&
                                    w->output_q4.valid() && lmhead_screen_ws_buf.valid();
            if (use_screen) {
                NCE_TRY(launch_nc_lmhead_screen_int4_draft(*stream, last_h, w->output_q2.q, w->output_q2.scale,
                                                           w->output_q4.q, w->output_q4.meta,
                                                           lmhead_screen_ws_buf.view(), am_ids_buf.view(),
                                                           am_vals_buf.view(), 1u, V_loc, D));
            } else {
                NCE_TRY(linear_proj(last_h, lin_ref_output(*w), logits_buf.view(), 1u, V_loc, D, V_loc,
                                    /*out_f32=*/true, /*force_exact=*/true, /*is_lm_head=*/true));
                NCE_TRY(launch_nc_argmax_f32(*stream, logits_buf.view(), 1u, V_loc, V_loc, am_ids_buf.view(),
                                             am_vals_buf.view()));
            }
            if (tp) {
                NCE_TRY(launch_nc_mtp_argmax_pack(*stream, am_ids_buf.view(), am_vals_buf.view(), 1u, tp_rank, 2u,
                                                  mc.vocab_begin(), xchg_buf.view()));
                NCE_TRY(comm->all_reduce_f32(xchg_buf.view(0u, 16u), 4u, *stream));
            }
        }
        return Status::Ok();
    }

    // Record depth-0 MTP catch-up + all k_eff device-chained draft steps into `*stream` (single-CUDA-graph capturable).
    Status record_mtp_chained(uint32_t M, uint32_t k_eff, uint32_t pos0, bool unified_ctx, bool sp_all,
                              uint32_t st_all, BufferView h_in_0) {
        const uint32_t   D        = mc.dim;
        const uint32_t   last_pos = pos0 + M - 1u;
        const BufferView tok_ids  = blob_dev.view(blob_layout.tok_off, uint64_t(M) * 4u);
        const BufferView tok_pos  = blob_dev.view(blob_layout.pos_off, uint64_t(M) * 4u);
        const BufferView tok_slot = blob_dev.view(blob_layout.slot_off, uint64_t(M) * 4u);
        const BufferView cu_seq   = blob_dev.view(blob_layout.cu_off, 8u);
        const BufferView c_tok    = blob_dev.view(blob_layout.chain_tok_off, 4u);
        const BufferView c_pos    = blob_dev.view(blob_layout.chain_pos_off, 4u);
        const BufferView c_slot   = blob_dev.view(blob_layout.chain_slot_off, 4u);

        const uint32_t max_ctx0 = pos0 + M;
        const bool     sp0      = unified_ctx ? sp_all : (max_ctx0 > mc.index_topk);
        const uint32_t st0      = unified_ctx ? st_all
                                              : (sp0 ? stride_bucket(max_ctx0, idx_max_stride, nullptr) : mc.index_topk);

        NCE_TRY(run_mtp_body(tok_ids, h_in_0, tok_slot, tok_pos, M, sp0, st0, /*want_draft=*/true));

        for (uint32_t d = 0; d < k_eff; ++d) {
            NcMtpChainArgs ca{};
            if (tp) {
                ca.xchg    = xchg_buf.view(0u, 16u);
                ca.n_ranks = 2u;
            } else {
                ca.am_ids      = am_ids_buf.view(0u, 4u);
                ca.vocab_begin = mc.vocab_begin();
            }
            ca.out_drafts   = mtp_drafts_dev.view(0u, uint64_t(k_eff) * 4u);
            ca.tok_ids_next = c_tok;
            ca.tok_pos      = tok_pos;
            ca.tok_pos_next = c_pos;
            ca.cu_seqlens   = cu_seq;
            ca.hnext        = mtp_hnext_buf.view(0u, uint64_t(d == 0u ? M : 1u) * D * 2u);
            ca.hin          = h_final_buf.view(0u, uint64_t(D) * 2u);
            ca.S            = 1u;
            ca.dim          = D;
            ca.prev_rows    = (d == 0u) ? M : 1u;
            ca.depth        = d;
            ca.chain_depth  = k_eff;
            NCE_TRY(launch_nc_mtp_chain_advance(*stream, ca));

            if (d + 1u < k_eff) {
                const uint32_t max_ctx_d = last_pos + d + 2u;
                const bool     sp_d      = unified_ctx ? sp_all : (max_ctx_d > mc.index_topk);
                const uint32_t st_d      = unified_ctx
                                               ? st_all
                                               : (sp_d ? stride_bucket(max_ctx_d, idx_max_stride, nullptr)
                                                       : mc.index_topk);
                NCE_TRY(run_mtp_body(c_tok, h_final_buf.view(0u, uint64_t(D) * 2u), c_slot, c_pos, 1u, sp_d, st_d,
                                     true));
            }
        }
        return Status::Ok();
    }

    // Run MTP catch-up on `M` rows (tokens `toks[0..M-1]` paired with `h_final_buf[0..M-1]` or `custom_h_in` at
    // positions `pos0..pos0+M-1`) and optionally chain `draft_k` drafts (`out_drafts` filled with `draft_k` ids).
    Status run_mtp_step(uint32_t slot, uint32_t pos0, const int32_t* toks, uint32_t M, uint32_t draft_k,
                        std::vector<int32_t>* out_drafts, BufferView custom_h_in = {}) {
        if (!mtp_on || M == 0u) return Status::Ok();
        const uint32_t   D            = mc.dim;
        const bool       has_custom_h = custom_h_in.valid();
        const BufferView h_in_0 =
            has_custom_h ? custom_h_in : h_final_buf.view(0u, uint64_t(M) * D * 2u);
        const uint32_t last_pos = pos0 + M - 1u;
        const uint32_t k_eff    = (draft_k > 0u && last_pos + draft_k < cfg.max_model_len) ? draft_k : 0u;
        NCE_TRY(pool->ensure_capacity(slot, last_pos + std::max<uint32_t>(1u, k_eff) + 1u, *stream));

        auto* base     = static_cast<uint8_t*>(blob_pinned.host_ptr);
        auto* p_tok    = reinterpret_cast<int32_t*>(base + blob_layout.tok_off);
        auto* p_pos    = reinterpret_cast<int32_t*>(base + blob_layout.pos_off);
        auto* p_slot   = reinterpret_cast<int32_t*>(base + blob_layout.slot_off);
        auto* p_cu     = reinterpret_cast<int32_t*>(base + blob_layout.cu_off);
        auto* p_cslot  = reinterpret_cast<int32_t*>(base + blob_layout.chain_slot_off);
        p_cu[0]    = 0;
        p_cu[1]    = static_cast<int32_t>(M);
        p_cslot[0] = static_cast<int32_t>(slot);
        for (uint32_t i = 0; i < M; ++i) {
            p_tok[i]  = toks[i];
            p_pos[i]  = static_cast<int32_t>(pos0 + i);
            p_slot[i] = static_cast<int32_t>(slot);
        }
        NCE_TRY(stream->copy_h2d_async(blob_dev.view(), blob_pinned.host_ptr, blob_layout.total_bytes));

        const BufferView tok_ids  = blob_dev.view(blob_layout.tok_off, uint64_t(M) * 4u);
        const BufferView tok_pos  = blob_dev.view(blob_layout.pos_off, uint64_t(M) * 4u);
        const BufferView tok_slot = blob_dev.view(blob_layout.slot_off, uint64_t(M) * 4u);
        const BufferView c_tok    = blob_dev.view(blob_layout.chain_tok_off, 4u);
        const BufferView c_pos    = blob_dev.view(blob_layout.chain_pos_off, 4u);
        const BufferView c_slot   = blob_dev.view(blob_layout.chain_slot_off, 4u);

        const auto t0 = Clock::now();
        const uint32_t max_ctx0 = pos0 + M;

        if (k_eff == 0u) {
            const bool     sp0 = max_ctx0 > mc.index_topk;
            const uint32_t st0 = sp0 ? stride_bucket(max_ctx0, idx_max_stride, nullptr) : mc.index_topk;
            NCE_TRY(run_mtp_body(tok_ids, h_in_0, tok_slot, tok_pos, M, sp0, st0, /*want_draft=*/false));
            if (out_drafts) out_drafts->clear();
            NCE_TRY(stream->synchronize());
            if (profile_on) {
                prof_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                prof_mtp_steps += 1u;
            }
            return Status::Ok();
        }

        if (!use_mtp_chain) {
            // Rollback path (`STATOR_NO_NC_MTP_CHAIN=1`): per-depth host-synced draft loop (0-bit identical to chain).
            const bool     sp0 = max_ctx0 > mc.index_topk;
            const uint32_t st0 = sp0 ? stride_bucket(max_ctx0, idx_max_stride, nullptr) : mc.index_topk;
            NCE_TRY(run_mtp_body(tok_ids, h_in_0, tok_slot, tok_pos, M, sp0, st0, /*want_draft=*/true));

            std::vector<int32_t> drafts_host(k_eff, 0);
            auto* p_ctok = reinterpret_cast<int32_t*>(base + blob_layout.chain_tok_off);
            auto* p_cpos = reinterpret_cast<int32_t*>(base + blob_layout.chain_pos_off);

            for (uint32_t d = 0; d < k_eff; ++d) {
                int32_t gid = 0;
                if (tp) {
                    NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, xchg_buf.view(0u, 16u), 16u));
                    NCE_TRY(stream->synchronize());
                    const auto* x  = static_cast<const float*>(am_pinned.host_ptr);
                    const float v0 = x[0];
                    const int32_t i0 = static_cast<int32_t>(x[1]);
                    const float v1 = x[2];
                    const int32_t i1 = static_cast<int32_t>(x[3]);
                    gid = (v1 > v0) ? i1 : i0;
                } else {
                    NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, am_ids_buf.view(0u, 4u), 4u));
                    NCE_TRY(stream->synchronize());
                    gid = static_cast<int32_t>(mc.vocab_begin()) + *static_cast<const int32_t*>(am_pinned.host_ptr);
                }
                drafts_host[d] = gid;

                if (d + 1u < k_eff) {
                    const uint32_t src_row = (d == 0u) ? (M - 1u) : 0u;
                    NCE_TRY(stream->copy_d2d_async(h_final_buf.view(0u, uint64_t(D) * 2u),
                                                   mtp_hnext_buf.view(uint64_t(src_row) * D * 2u, uint64_t(D) * 2u),
                                                   uint64_t(D) * 2u));
                    p_ctok[0] = gid;
                    p_cpos[0] = static_cast<int32_t>(last_pos + d + 1u);
                    NCE_TRY(stream->copy_h2d_async(c_tok, p_ctok, 4u));
                    NCE_TRY(stream->copy_h2d_async(c_pos, p_cpos, 4u));
                    const uint32_t max_ctx_d = last_pos + d + 2u;
                    const bool     sp_d      = max_ctx_d > mc.index_topk;
                    const uint32_t st_d      = sp_d ? stride_bucket(max_ctx_d, idx_max_stride, nullptr) : mc.index_topk;
                    NCE_TRY(run_mtp_body(c_tok, h_final_buf.view(0u, uint64_t(D) * 2u), c_slot, c_pos, 1u, sp_d, st_d,
                                         /*want_draft=*/true));
                }
            }
            if (out_drafts) *out_drafts = std::move(drafts_host);
            if (profile_on) {
                prof_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                prof_mtp_steps += 1u;
            }
            return Status::Ok();
        }

        // Device-chained drafts 0 .. k_eff - 1, captured as ONE fused CUDA Graph whenever M <= kNcExactMaxRows
        // and the step does not straddle the dense->sparse index_topk boundary.
        const uint32_t max_ctx_all  = last_pos + k_eff + 1u;
        const bool     crosses_topk = (max_ctx0 <= mc.index_topk) && (max_ctx_all > mc.index_topk);
        const bool     can_graph    = graphs_on && mtp_graph_on && !has_custom_h && (M <= kNcExactMaxRows) &&
                                      !crosses_topk;

        if (can_graph) {
            const bool     sp_all = max_ctx_all > mc.index_topk;
            uint16_t       sb_idx = 0;
            const uint32_t st_all = sp_all ? stride_bucket(max_ctx_all, idx_max_stride, &sb_idx) : mc.index_topk;
            GraphKey key{};
            key.step_kind    = 2u;
            key.rows         = static_cast<uint16_t>(M);
            key.batch_bucket = sp_all ? sb_idx : 0u;
            key.spec_mode    = static_cast<uint8_t>(k_eff);
            key.flags        = static_cast<uint8_t>(cfg.strict_rows_exact ? 1u : 0u);
            if (stream->has_graph(key)) {
                NCE_TRY(stream->launch_graph(key));
                ++graph_launches;
            } else {
                NCE_TRY(stream->capture_and_launch(key, [&]() {
                    return record_mtp_chained(M, k_eff, pos0, /*unified_ctx=*/true, sp_all, st_all, h_in_0);
                }));
                ++graph_captures;
            }
        } else {
            NCE_TRY(record_mtp_chained(M, k_eff, pos0, /*unified_ctx=*/false, false, mc.index_topk, h_in_0));
        }

        NCE_TRY(stream->copy_d2h_async(mtp_drafts_pinned.host_ptr, mtp_drafts_dev.view(0u, uint64_t(k_eff) * 4u),
                                       uint64_t(k_eff) * 4u));
        NCE_TRY(stream->synchronize());
        if (out_drafts) {
            out_drafts->resize(k_eff);
            const auto* dp = static_cast<const int32_t*>(mtp_drafts_pinned.host_ptr);
            for (uint32_t d = 0; d < k_eff; ++d) (*out_drafts)[d] = dp[d];
        }
        if (profile_on) {
            prof_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            prof_mtp_steps += 1u;
        }
        return Status::Ok();
    }

    // Stage `M` live `h_final_buf[0..M-1]` rows + `toks[0..M-1]` into `defer` (`0` neural MTP kernels!), or flush
    // accumulated deferred rows + current `M` rows through `run_mtp_step` when `flush_now` is true or capacity fills.
    Status stage_or_flush_mtp_defer(MtpDeferState* defer, uint32_t slot, uint32_t pos0, const int32_t* toks,
                                    uint32_t M, bool flush_now, uint32_t draft_k, std::vector<int32_t>* out_drafts) {
        if (!mtp_on || M == 0u) return Status::Ok();
        const uint32_t D        = mc.dim;
        const uint32_t soft_cap = mtp_defer_soft_cap();
        if (!mtp_defer_h_buf.valid() || soft_cap == 0u || (defer->count == 0u && flush_now)) {
            return run_mtp_step(slot, pos0, toks, M, flush_now ? draft_k : 0u, flush_now ? out_drafts : nullptr);
        }
        if (defer->count > 0u && (defer->slot != slot || defer->pos0 + defer->count != pos0)) {
            defer->reset();
            return run_mtp_step(slot, pos0, toks, M, flush_now ? draft_k : 0u, flush_now ? out_drafts : nullptr);
        }
        // If `M` itself exceeds remaining buffer rows (e.g. a large initial prefill chunk), flush any existing defer
        // first and run `M` directly from `h_final_buf`.
        if (defer->count + M > kNcMtpDeferBufRows || defer->count + M > max_tokens) {
            if (defer->count > 0u) {
                NCE_TRY(run_mtp_step(defer->slot, defer->pos0, defer->toks.data(), defer->count, 0u, nullptr,
                                     mtp_defer_h_buf.view(0u, uint64_t(defer->count) * D * 2u)));
                defer->reset();
            }
            return run_mtp_step(slot, pos0, toks, M, flush_now ? draft_k : 0u, flush_now ? out_drafts : nullptr);
        }

        if (defer->count == 0u) {
            defer->slot = slot;
            defer->pos0 = pos0;
        }
        const uint64_t row_bytes = uint64_t(M) * D * 2u;
        NCE_TRY(stream->copy_d2d_async(mtp_defer_h_buf.view(uint64_t(defer->count) * D * 2u, row_bytes),
                                       h_final_buf.view(0u, row_bytes), row_bytes));
        for (uint32_t i = 0; i < M; ++i) defer->toks[defer->count + i] = toks[i];
        defer->count += M;

        if (flush_now || defer->count > soft_cap) {
            const uint32_t tot   = defer->count;
            const uint32_t p0    = defer->pos0;
            const uint32_t k_run = flush_now ? draft_k : 0u;
            defer->reset();
            return run_mtp_step(slot, p0, defer->toks.data(), tot, k_run, flush_now ? out_drafts : nullptr,
                                mtp_defer_h_buf.view(0u, uint64_t(tot) * D * 2u));
        }
        return Status::Ok();
    }

    // Run MTP catch-up on `M` rows and optionally draw up to `draft_k` T > 0 speculative proposals gated by
    // `armature::cache::SampledWindow(SampledWindowConfig::nemochonk())`, recording each proposal's draft
    // distribution `q` on rank 0 (`out_law`) for `spec_reject_step` (Gumbel-keyed drafts record none).
    Status run_mtp_sampled_step(uint32_t slot, uint32_t pos0, const int32_t* toks, uint32_t M, uint32_t draft_k,
                                const SamplingParams* sp, armature::cache::SampledWindow* win, uint64_t* rng_state,
                                std::vector<int32_t>* out_drafts, NcDraftLaw* out_law) {
        if (out_drafts) out_drafts->clear();
        if (out_law) out_law->begin(gumbel_keyed_on);
        if (!mtp_on || M == 0u) return Status::Ok();

        const uint32_t D        = mc.dim;
        const uint32_t V_loc    = mc.vocab_local();
        const uint32_t last_pos = pos0 + M - 1u;
        const uint32_t k_eff    = (draft_k > 0u && last_pos + draft_k < cfg.max_model_len) ? draft_k : 0u;
        NCE_TRY(pool->ensure_capacity(slot, last_pos + std::max<uint32_t>(1u, k_eff) + 1u, *stream));

        auto* base    = static_cast<uint8_t*>(blob_pinned.host_ptr);
        auto* p_tok   = reinterpret_cast<int32_t*>(base + blob_layout.tok_off);
        auto* p_pos   = reinterpret_cast<int32_t*>(base + blob_layout.pos_off);
        auto* p_slot  = reinterpret_cast<int32_t*>(base + blob_layout.slot_off);
        auto* p_cu    = reinterpret_cast<int32_t*>(base + blob_layout.cu_off);
        auto* p_cslot = reinterpret_cast<int32_t*>(base + blob_layout.chain_slot_off);
        auto* p_ctok  = reinterpret_cast<int32_t*>(base + blob_layout.chain_tok_off);
        auto* p_cpos  = reinterpret_cast<int32_t*>(base + blob_layout.chain_pos_off);
        p_cu[0]       = 0;
        p_cu[1]       = static_cast<int32_t>(M);
        p_cslot[0]    = static_cast<int32_t>(slot);
        for (uint32_t i = 0; i < M; ++i) {
            p_tok[i]  = toks[i];
            p_pos[i]  = static_cast<int32_t>(pos0 + i);
            p_slot[i] = static_cast<int32_t>(slot);
        }
        NCE_TRY(stream->copy_h2d_async(blob_dev.view(), blob_pinned.host_ptr, blob_layout.total_bytes));

        const BufferView tok_ids  = blob_dev.view(blob_layout.tok_off, uint64_t(M) * 4u);
        const BufferView tok_pos  = blob_dev.view(blob_layout.pos_off, uint64_t(M) * 4u);
        const BufferView tok_slot = blob_dev.view(blob_layout.slot_off, uint64_t(M) * 4u);
        const BufferView c_tok    = blob_dev.view(blob_layout.chain_tok_off, 4u);
        const BufferView c_pos    = blob_dev.view(blob_layout.chain_pos_off, 4u);
        const BufferView c_slot   = blob_dev.view(blob_layout.chain_slot_off, 4u);

        const auto     t0       = Clock::now();
        const uint32_t max_ctx0 = pos0 + M;
        const bool     sp0      = max_ctx0 > mc.index_topk;
        const uint32_t st0      = sp0 ? stride_bucket(max_ctx0, idx_max_stride, nullptr) : mc.index_topk;
        NCE_TRY(run_mtp_body(tok_ids, h_final_buf.view(0u, uint64_t(M) * D * 2u), tok_slot, tok_pos, M, sp0, st0,
                             /*want_draft=*/false));

        if (k_eff == 0u) {
            NCE_TRY(stream->synchronize());
            if (profile_on) {
                prof_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                prof_mtp_steps += 1u;
            }
            return Status::Ok();
        }

        const bool leader_side = (!tp || tp_leader()) && sp != nullptr && win != nullptr &&
                                 rng_state != nullptr && out_law != nullptr;
        SamplingParams draft_sp{};
        bool           zero_top_p = true;
        if (leader_side) {
            win->start(k_eff);
            draft_sp             = *sp;
            draft_sp.temperature = static_cast<float>(win->draft_temperature(sp->temperature));
            zero_top_p           = win->config().zero_top_p_keeps_one;
        }

        std::vector<float> draft_logits;
        for (uint32_t d = 0; d < k_eff; ++d) {
            const uint32_t   src_row = (d == 0u) ? (M - 1u) : 0u;
            const BufferView last_h  = mtp_hnext_buf.view(uint64_t(src_row) * D * 2u, uint64_t(D) * 2u);
            NCE_TRY(linear_proj(last_h, lin_ref_output(*w), logits_buf.view(0u, uint64_t(V_loc) * 4u), 1u, V_loc, D,
                                V_loc, /*out_f32=*/true, /*force_exact=*/true, /*is_lm_head=*/true));
            NCE_TRY(gather_logits_host(1u, leader_side ? &draft_logits : nullptr));

            int32_t step_wire[2] = {0, 0};  // [0] = keep_drawing, [1] = draft_tok
            if (leader_side) {
                const std::span<const float> lspan(draft_logits.data(), mc.vocab_size);
                const double                 conf = armature::cache::untempered_max_prob(lspan);
                if (win->draw(conf)) {
                    step_wire[0] = 1;
                    step_wire[1] = nc_propose_draft(lspan, draft_sp, zero_top_p, rng_state,
                                                    uint64_t(last_pos) + d + 2u, dist_scratch, *out_law);
                }
            }
            if (tp) NCE_TRY(tp_bcast(step_wire, sizeof(step_wire)));
            if (step_wire[0] == 0) break;

            if (out_drafts) out_drafts->push_back(step_wire[1]);

            if (d + 1u < k_eff) {
                NCE_TRY(stream->copy_d2d_async(h_final_buf.view(0u, uint64_t(D) * 2u), last_h, uint64_t(D) * 2u));
                p_ctok[0] = step_wire[1];
                p_cpos[0] = static_cast<int32_t>(last_pos + d + 1u);
                NCE_TRY(stream->copy_h2d_async(c_tok, p_ctok, 4u));
                NCE_TRY(stream->copy_h2d_async(c_pos, p_cpos, 4u));
                const uint32_t max_ctx_d = last_pos + d + 2u;
                const bool     sp_d      = max_ctx_d > mc.index_topk;
                const uint32_t st_d      = sp_d ? stride_bucket(max_ctx_d, idx_max_stride, nullptr) : mc.index_topk;
                NCE_TRY(run_mtp_body(c_tok, h_final_buf.view(0u, uint64_t(D) * 2u), c_slot, c_pos, 1u, sp_d, st_d,
                                     /*want_draft=*/false));
            }
        }

        if (profile_on) {
            prof_mtp_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            prof_mtp_steps += 1u;
        }
        return Status::Ok();
    }

    // Lockstep cancellation point: rank 0 polls the client flag, every rank gets the same verdict.
    Status poll_cancel(NcCancelPoll* cp) {
        if (cp == nullptr || cp->cancelled) return Status::Ok();
        // stop() cancels like a client does; on rank 1 the broadcast overwrites `c`.
        uint32_t c = (stop_flag.load(std::memory_order_relaxed) ||
                      (cp->flag != nullptr && cp->flag->load(std::memory_order_relaxed))) ? 1u : 0u;
        if (tp) NCE_TRY(tp_bcast(&c, sizeof(c)));
        cp->cancelled = c != 0u;
        return Status::Ok();
    }

    // Chunked trunk prefill of `slot` with `RecurrentPrefixCache` lookup/restore, `leading_system_tokens`
    // system-prompt pinning (`>= 1024` tokens), page-aligned snapshot capture (keeping `>= 1` tail token),
    // and intermediate MTP KV catch-up. Returns `first_tok` plus the final chunk's `(pos0, take)` so the caller
    // can chain initial MTP drafts directly from the live `h_final_buf[0..take-1]`. `cancel` is polled before every
    // chunk; once `cancel->cancelled` is set the slot is only partially prefilled and the caller must release it.
    Status prefill_trunk_slot(uint32_t slot, const int32_t* prompt_toks, uint32_t P, bool is_greedy, bool use_mtp,
                              const SamplingParams* sp, uint64_t* rng_state, int32_t* out_first_tok,
                              uint32_t* out_last_pos0, uint32_t* out_last_take, NcCancelPoll* cancel) {
        const uint32_t chunk = std::min<uint32_t>(cfg.prefill_chunk ? cfg.prefill_chunk : max_tokens, max_tokens);
        const uint32_t pt    = pool->config().page_tokens;
        const bool     mid_snap_ok = w10_chunk4k_on && prefix_cache_on && (pt > 0u) && (pool->snap_record(0u) >= 0);
        std::vector<int32_t> greedy_out;
        std::vector<float>   full_logits;
        int32_t              first_tok = 0;
        uint32_t             pos       = 0;

        uint32_t sys_snap   = 0;
        bool     sys_pinned = false;
        uint32_t full_snap  = 0;

        if (prefix_cache_on && pt > 0u) {
            {
                std::lock_guard<std::mutex> lk(mu);
                prefix_cache_queries_tot_ += P;
            }
            if (P > pt) {
                const size_t sys_raw =
                    chat_tmpl ? chat_tmpl->leading_system_tokens(std::span<const int32_t>(prompt_toks, P)) : 0u;
                sys_pinned = (sys_raw >= kNcSystemPromptPinMinTokens);
                const size_t sys_cap = std::min<size_t>(sys_raw, static_cast<size_t>(P - 1u));
                sys_snap             = static_cast<uint32_t>((sys_cap / pt) * pt);
                full_snap            = ((P - 1u) / pt) * pt;

                armature::cache::RecurrentPrefixMatch match;
                const Status lst =
                    prefix_cache.lookup_longest(std::span<const int32_t>(prompt_toks, P), full_snap, &match);
                if (lst.ok() && match.matched_tokens > 0u && match.matched_tokens <= full_snap &&
                    (match.matched_tokens % pt) == 0u) {
                    const uint32_t m_toks     = static_cast<uint32_t>(match.matched_tokens);
                    const uint64_t want_bytes = pool->prefix_snapshot_bytes(m_toks);
                    const bool     mtp_ok =
                        !use_mtp || (match.meta.user_meta[1] == 1ULL &&
                                     match.meta.extra_meta.size() == uint64_t(mc.dim) * 2u);
                    if (match.payload_bytes == want_bytes && mtp_ok) {
                        NCE_TRY(pool->import_prefix(slot, m_toks, *stream, match.bytes()));
                        if (use_mtp) {
                            NCE_TRY(stream->copy_h2d_async(h_final_buf.view(0u, uint64_t(mc.dim) * 2u),
                                                           match.meta.extra_meta.data(), uint64_t(mc.dim) * 2u));
                            const int32_t boundary_next = prompt_toks[m_toks];
                            NCE_TRY(run_mtp_step(slot, m_toks - 1u, &boundary_next, 1u, 0u, nullptr));
                        }
                        pos = m_toks;
                        std::lock_guard<std::mutex> lk(mu);
                        prefix_cache_hits_total_ += m_toks;
                        if (match.from_ssd) {
                            ssd_cache_hits_total_     += 1u;
                            ssd_cache_read_bytes_tot_ += match.ssd_bytes;
                            ssd_cache_read_secs_tot_  += match.ssd_secs;
                        }
                    }
                }
            }
        }

        uint32_t last_pos0 = 0;
        uint32_t last_take = P;
        while (pos < P) {
            NCE_TRY(poll_cancel(cancel));
            if (cancel != nullptr && cancel->cancelled) return Status::Ok();
            uint32_t take = std::min<uint32_t>(chunk, P - pos);
            if (prefix_cache_on && pt > 0u && !mid_snap_ok) {
                if (sys_snap >= pt && pos < sys_snap && pos + take > sys_snap) {
                    take = sys_snap - pos;
                } else if (full_snap >= pt && pos < full_snap && pos + take > full_snap) {
                    take = full_snap - pos;
                }
            }
            const bool     last    = (pos + take == P);
            const uint32_t end_pos = pos + take;

            // Collect prefix snapshot points falling inside (pos, end_pos] in ascending order so a 4096-token prompt
            // runs in ONE single pass (capturing mid-chunk GDP state into shared snap_records instead of splitting
            // into 3840 + 256 and doubling the 47 GB MoE weight sweep!).
            struct PlannedSnap {
                uint32_t snap_end  = 0;
                uint32_t local_idx = 0;
                int32_t  gdp_rec   = -1;
                bool     pin_here  = false;
            };
            PlannedSnap                        snaps[2]{};
            std::pair<uint32_t, int32_t>       mid_pairs[2]{};
            uint32_t                           n_snaps = 0u;
            uint32_t                           n_mid   = 0u;
            if (prefix_cache_on && pt > 0u) {
                const uint32_t cands[2] = {sys_snap, full_snap};
                for (uint32_t ci = 0u; ci < 2u; ++ci) {
                    const uint32_t sp_end = cands[ci];
                    if (sp_end < pt || sp_end <= pos || sp_end > end_pos) continue;
                    if (ci == 1u && sp_end == sys_snap) continue; // deduplicate when sys_snap == full_snap
                    if (!mid_snap_ok && sp_end < end_pos) continue;
                    const bool                     pin_here = (sp_end == sys_snap) && sys_pinned;
                    const std::span<const int32_t> pfx(prompt_toks, sp_end);
                    if (!nc_should_snapshot(sp_end, pin_here || prefix_cache.contains(pfx), min_cache_tokens)) continue;
                    const uint32_t lidx = sp_end - pos - 1u;
                    int32_t        rec  = pool->current_record(slot);
                    if (sp_end < end_pos) {
                        rec = pool->snap_record(n_mid);
                        if (rec < 0) continue;
                        mid_pairs[n_mid++] = {lidx, rec};
                    }
                    snaps[n_snaps++] = PlannedSnap{sp_end, lidx, rec, pin_here};
                }
            }

            NCE_TRY(execute_trunk_step(slot, pos, prompt_toks + pos, take, /*verify=*/false,
                                       /*all_logits=*/false, /*greedy_only=*/last && is_greedy, /*force_exact=*/false,
                                       (last && is_greedy) ? &greedy_out : nullptr,
                                       n_mid > 0u ? mid_pairs : nullptr, n_mid));
            pool->commit_tokens(slot, end_pos);

            if (last) {
                last_pos0 = pos;
                last_take = take;
                if (is_greedy) {
                    first_tok = greedy_out[0];
                } else {
                    NCE_TRY(gather_logits_host(1u, &full_logits));
                    if ((!tp || tp_leader()) && sp != nullptr && rng_state != nullptr) {
                        make_think_guard(prompt_toks, P, *sp, std::min<uint32_t>(sp->max_tokens, cfg.max_model_len - P))
                            .apply(full_logits);
                        first_tok = sample_host_row(full_logits.data(), mc.vocab_size, *sp, gumbel_keyed_on, rng_state,
                                                    P, dist_scratch);
                    }
                    if (tp) NCE_TRY(tp_bcast(&first_tok, sizeof(first_tok)));
                }
            }

            uint32_t mtp_done_local = 0u;
            for (uint32_t si = 0u; si < n_snaps; ++si) {
                const PlannedSnap&             sn = snaps[si];
                const std::span<const int32_t> pfx(prompt_toks, sn.snap_end);
                armature::cache::RecurrentEntryMeta meta{};
                meta.user_meta = {sn.snap_end, use_mtp ? 1ULL : 0ULL, pt, mc.dim};
                if (use_mtp) {
                    meta.extra_meta.resize(uint64_t(mc.dim) * 2u);
                    NCE_TRY(stream->copy_d2h_async(
                        meta.extra_meta.data(),
                        h_final_buf.view(uint64_t(sn.local_idx) * mc.dim * 2u, uint64_t(mc.dim) * 2u),
                        uint64_t(mc.dim) * 2u));
                    NCE_TRY(stream->synchronize());
                    const uint32_t n_run = sn.local_idx - mtp_done_local;
                    if (n_run > 0u) {
                        NCE_TRY(run_mtp_step(
                            slot, pos + mtp_done_local, prompt_toks + pos + mtp_done_local + 1u, n_run, 0u, nullptr,
                            h_final_buf.view(uint64_t(mtp_done_local) * mc.dim * 2u, uint64_t(n_run) * mc.dim * 2u)));
                        mtp_done_local = sn.local_idx;
                    }
                }
                if (use_mtp || !prefix_cache.contains(pfx)) {
                    std::vector<uint8_t> snap_buf(pool->prefix_snapshot_bytes(sn.snap_end));
                    if (!snap_buf.empty() &&
                        pool->export_prefix_from_record(slot, sn.snap_end, sn.gdp_rec, *stream, snap_buf).ok()) {
                        (void)prefix_cache.put(pfx, snap_buf, meta, sn.pin_here);
                    }
                } else if (sn.pin_here) {
                    (void)prefix_cache.pin(pfx);
                }
            }

            if (use_mtp) {
                if (!last) {
                    const uint32_t rem = take - mtp_done_local;
                    if (rem > 0u) {
                        std::vector<int32_t> mtp_toks(rem);
                        for (uint32_t i = 0u; i < rem; ++i) mtp_toks[i] = prompt_toks[pos + mtp_done_local + i + 1u];
                        NCE_TRY(run_mtp_step(
                            slot, pos + mtp_done_local, mtp_toks.data(), rem, 0u, nullptr,
                            h_final_buf.view(uint64_t(mtp_done_local) * mc.dim * 2u, uint64_t(rem) * mc.dim * 2u)));
                    }
                } else if (mtp_done_local > 0u) {
                    // Shift surviving trailing `h_final_buf` rows to row 0 (via non-overlapping `xn_buf`) so caller's
                    // initial MTP step sees `[last_pos0 .. P - 1]` aligned at `h_final_buf[0..]`.
                    const uint32_t rem   = take - mtp_done_local;
                    const uint64_t bytes = uint64_t(rem) * mc.dim * 2u;
                    NCE_TRY(stream->copy_d2d_async(xn_buf.view(0u, bytes),
                                                   h_final_buf.view(uint64_t(mtp_done_local) * mc.dim * 2u, bytes),
                                                   bytes));
                    NCE_TRY(stream->copy_d2d_async(h_final_buf.view(0u, bytes), xn_buf.view(0u, bytes), bytes));
                    last_pos0 = pos + mtp_done_local;
                    last_take = rem;
                }
            }
            pos = end_pos;
        }

        if (out_first_tok) *out_first_tok = first_tok;
        if (out_last_pos0) *out_last_pos0 = last_pos0;
        if (out_last_take) *out_last_take = last_take;
        return Status::Ok();
    }

    // Terminal event of a cancelled request.
    static void emit_error(const TokenCallback& cb, const std::string& msg) {
        if (!cb) return;
        TokenStreamEvent ev{};
        ev.finish_reason = FinishReason::Error;
        ev.error_message = msg;
        cb(ev);
    }

    static void emit_cancelled(const TokenCallback& cb, RequestMetrics m, uint32_t P, uint32_t generated,
                               Clock::time_point t_start, Clock::time_point t_first) {
        if (!cb) return;
        m.prompt_tokens     = P;
        m.completion_tokens = generated;
        if (generated > 0u) {
            m.decode_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_first).count();
        } else {
            m.prompt_ms = std::chrono::duration<double, std::milli>(t_first - t_start).count();
        }
        TokenStreamEvent ev{};
        ev.finish_reason = FinishReason::Cancelled;
        ev.metrics       = m;
        cb(ev);
    }

    // Core synchronous execution of one request (called by worker on rank 0 and follower on rank 1).
    Status execute_request(const GenerationRequest& req, const TokenCallback& cb, uint64_t request_seed) {
        if (profile_on) reset_prof();
        const auto t_start = Clock::now();
        {
            const Status vst = nc_validate_prompt_tokens(req.prompt_tokens, mc.vocab_size, cfg.max_model_len,
                                                         /*allow_exact_max=*/false, "nemochonk");
            if (!vst.ok()) {
                if (cb) {
                    TokenStreamEvent ev{};
                    ev.finish_reason = FinishReason::Error;
                    ev.error_message = vst.message;
                    cb(ev);
                    return Status::Ok();
                }
                return vst;
            }
        }

        uint32_t slot = 0;
        NCE_TRY(pool->acquire_any_slot(&slot));
        struct SlotGuard {
            NcStatePool* p;
            uint32_t     s;
            ~SlotGuard() { p->free_slot(s); }
        } guard{pool.get(), slot};

        const uint32_t P               = static_cast<uint32_t>(req.prompt_tokens.size());
        const uint32_t max_new         = std::min<uint32_t>(req.sampling.max_tokens, cfg.max_model_len - P);
        const bool     is_greedy       = (req.sampling.temperature <= 0.0f) && req.sampling.logit_bias.empty() &&
                                         !think_guarded(req.sampling);
        const bool     use_greedy_spec = (mtp_on || suffix_only_on) && is_greedy && (mtp_depth > 0u);
        const bool     use_greedy_mtp  = mtp_on && is_greedy && (mtp_depth > 0u);
        // T == 0 with a logit_bias or think guard is a host argmax, not a sampling law: it decodes row by row.
        const bool     use_sampled_mtp = mtp_on && !is_greedy && (req.sampling.temperature > 0.0f) && sampled_mtp_on &&
                                         (mtp_depth > 0u);
        const bool     use_mtp         = use_greedy_mtp || use_sampled_mtp;
        const bool     use_morph       = morph_active_for_slot(slot);
        uint64_t       rng_state = request_seed;

        morph_admit_slot(slot, std::span<const int32_t>(req.prompt_tokens.data(), P), &req.sampling);
        std::vector<int32_t> all_tokens;
        if (use_morph && (!tp || tp_leader())) {
            all_tokens.reserve(P + std::min<uint32_t>(max_new, 4096u));
            all_tokens.insert(all_tokens.end(), req.prompt_tokens.begin(), req.prompt_tokens.end());
        }

        // 1. Chunked prefill (+ RecurrentPrefixCache lookup / capture)
        int32_t  first_tok       = 0;
        uint32_t last_pos0       = 0;
        uint32_t last_chunk_len  = P;
        NcCancelPoll cancel{req.cancel_flag.get(), false};
        NCE_TRY(prefill_trunk_slot(slot, req.prompt_tokens.data(), P, is_greedy, use_mtp, &req.sampling, &rng_state,
                                   &first_tok, &last_pos0, &last_chunk_len, &cancel));
        if (cancel.cancelled) {
            emit_cancelled(cb, RequestMetrics{}, P, 0u, t_start, Clock::now());
            return Status::Ok();
        }

        const auto t_first = Clock::now();
        {
            std::lock_guard<std::mutex> lk(mu);
            prompt_tokens_total_ += P;
        }

        RequestMetrics rmet{};
        rmet.prompt_tokens = P;
        rmet.prompt_ms     = std::chrono::duration<double, std::milli>(t_first - t_start).count();

        uint32_t     generated   = 0;
        NcThinkGuard think_guard = make_think_guard(req.prompt_tokens.data(), P, req.sampling, max_new);
        armature::cache::MtpAcceptanceEma mtp_ema{};
        auto emit_tok = [&](int32_t tok, bool* stopped) {
            ++generated;
            if (use_morph && (!tp || tp_leader())) all_tokens.push_back(tok);
            think_guard.observe(tok);
            rmet.reasoning_tokens = think_guard.reasoning;
            const bool hit_stop = is_stop_token(tok, req.sampling, generated);
            const bool hit_len  = (!hit_stop && generated >= max_new);
            *stopped = hit_stop || hit_len;
            if (*stopped && (!tp || tp_leader())) morph_publish_completed(all_tokens);
            if (cb) {
                TokenStreamEvent ev{};
                ev.token_ids.push_back(tok);
                if (*stopped) {
                    ev.finish_reason       = hit_stop ? FinishReason::Stop : FinishReason::Length;
                    rmet.completion_tokens = generated;
                    rmet.decode_ms         = std::chrono::duration<double, std::milli>(Clock::now() - t_first).count();
                    ev.metrics             = rmet;
                }
                cb(ev);
            }
            std::lock_guard<std::mutex> lk(mu);
            gen_tokens_total_ += 1u;
        };

        if (max_new == 0u) {
            if (!tp || tp_leader()) morph_publish_completed(all_tokens);
            if (cb) {
                TokenStreamEvent ev{};
                ev.finish_reason = FinishReason::Length;
                ev.metrics       = rmet;
                cb(ev);
            }
            return Status::Ok();
        }

        bool stopped = false;
        emit_tok(first_tok, &stopped);
        morph_observe_and_ingest_one(slot, first_tok, is_greedy);
        if (stopped) {
            return Status::Ok();
        }

        // Prepare initial drafts after the last prefill chunk (MorphSpecDrafter when enabled, else ContextCopyDrafter)
        std::vector<int32_t>                     drafts;
        NcDraftLaw                               draft_law;
        armature::cache::SampledWindow           sampled_win(make_nc_sampled_window_cfg(mtp_depth));
        const bool                               use_cc = use_greedy_mtp && !use_morph && context_copy_on;
        std::unique_ptr<armature::SuffixAutomaton> cc_drafter;
        if (use_cc) {
            cc_drafter = make_nc_mtp_bypass_drafter(token_recycler_on, mtp_depth, &req.sampling);
            cc_drafter->ingest(req.prompt_tokens.data(), P);
            cc_drafter->ingest(&first_tok, 1u);
        }
        MtpDeferState mtp_defer{};
        uint32_t      cc_last_proposed    = 0u;
        uint32_t      morph_last_proposed = 0u;
        if (use_greedy_spec || use_sampled_mtp) {
            const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - generated);
            if (use_greedy_spec) {
                std::vector<int32_t> mtp_toks;
                if (use_greedy_mtp) {
                    mtp_toks.resize(last_chunk_len);
                    for (uint32_t i = 0; i + 1u < last_chunk_len; ++i) mtp_toks[i] = req.prompt_tokens[last_pos0 + i + 1u];
                    mtp_toks[last_chunk_len - 1u] = first_tok;
                }
                const uint32_t k_cap =
                    (P + k_want < cfg.max_model_len)
                        ? k_want
                        : ((P + 1u < cfg.max_model_len) ? (cfg.max_model_len - P - 1u) : 0u);
                int32_t  draft_buf[kNcMtpMaxDepth]{};
                uint32_t bypass_n   = 0u;
                bool     used_morph = false;
                if (use_morph) {
                    NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &bypass_n));
                    used_morph = (bypass_n > 0u);
                } else if (use_cc && k_cap > 0u) {
                    bypass_n = cc_drafter->propose(draft_buf, k_cap);
                }
                if (bypass_n > 0u) {
                    if (use_greedy_mtp) {
                        NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, last_pos0, mtp_toks.data(), last_chunk_len,
                                                         /*flush_now=*/false, 0u, nullptr));
                    }
                    drafts.assign(draft_buf, draft_buf + bypass_n);
                    if (used_morph) {
                        morph_last_proposed = bypass_n;
                        if (profile_on) ++prof_morph_bypass_steps;
                    } else {
                        cc_last_proposed = bypass_n;
                    }
                    if (profile_on) ++prof_cc_bypass_steps;
                } else if (use_greedy_mtp) {
                    NCE_TRY(run_mtp_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want, &drafts));
                }
            } else {
                std::vector<int32_t> mtp_toks(last_chunk_len);
                for (uint32_t i = 0; i + 1u < last_chunk_len; ++i) mtp_toks[i] = req.prompt_tokens[last_pos0 + i + 1u];
                mtp_toks[last_chunk_len - 1u] = first_tok;
                NCE_TRY(run_mtp_sampled_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want, &req.sampling,
                                             &sampled_win, &rng_state, &drafts, &draft_law));
            }
        }

        std::vector<int32_t> greedy_out;
        std::vector<float>   full_logits;
        int32_t              cur_tok = first_tok;
        uint32_t             cur_pos = P;

        // 2. Decode / speculative verify loop
        while (!stopped && cur_pos < cfg.max_model_len) {
            NCE_TRY(poll_cancel(&cancel));
            if (cancel.cancelled) {
                emit_cancelled(cb, rmet, P, generated, t_start, t_first);
                return Status::Ok();
            }
            if (use_greedy_spec && !drafts.empty()) {
                const uint32_t K = std::min<uint32_t>(static_cast<uint32_t>(drafts.size()),
                                                      std::min<uint32_t>(mtp_depth, cfg.max_model_len - cur_pos - 1u));
                if (K > 0u) {
                    int32_t vtoks[1 + kNcMtpMaxDepth];
                    vtoks[0] = cur_tok;
                    for (uint32_t j = 0; j < K; ++j) vtoks[1u + j] = drafts[j];
                    const uint32_t R = 1u + K;
                    NCE_TRY(execute_trunk_step(slot, cur_pos, vtoks, R, /*verify=*/true, /*all_logits=*/true,
                                               /*greedy_only=*/true, /*force_exact=*/true, &greedy_out));
                    uint32_t matched = 0;
                    while (matched < K && greedy_out[matched] == drafts[matched]) ++matched;
                    const uint32_t accepted_rows = 1u + matched;
                    pool->accept_spec(slot, cur_pos + accepted_rows, accepted_rows);
                    mtp_ema.observe(K, matched);

                    if (use_morph) {
                        auto&          m          = slot_morph_drafters[slot];
                        const uint64_t valid_mask = nc_valid_verify_row_mask(greedy_out, R);
                        m.observe_verify_greedy(std::span<const int32_t>(drafts.data(), K),
                                                std::span<const int32_t>(greedy_out.data(), R), matched, valid_mask);
                        if (morph_last_proposed > 0u) {
                            m.record_outcome(std::min<uint32_t>(morph_last_proposed, K), matched);
                            morph_last_proposed = 0u;
                        }
                    } else if (use_cc && cc_last_proposed > 0u) {
                        cc_drafter->record_outcome(std::min<uint32_t>(cc_last_proposed, K), matched);
                        cc_last_proposed = 0u;
                    }

                    {
                        std::lock_guard<std::mutex> lk(mu);
                        nc_record_spec_verify(&rmet, &spec_drafts_total_, &spec_proposed_total_, &spec_accepted_total_,
                                              K, delivered_drafts(greedy_out.data(), matched, generated, max_new,
                                                                  req.sampling));
                    }

                    std::vector<int32_t> emitted;
                    emitted.reserve(accepted_rows);
                    for (uint32_t j = 0; j < accepted_rows && !stopped; ++j) {
                        emitted.push_back(greedy_out[j]);
                        emit_tok(greedy_out[j], &stopped);
                    }
                    if (use_morph && !emitted.empty()) {
                        slot_morph_drafters[slot].ingest_committed(
                            std::span<const int32_t>(emitted.data(), emitted.size()));
                    } else if (use_cc && !emitted.empty()) {
                        cc_drafter->ingest(emitted.data(), emitted.size());
                    }
                    if (stopped) break;

                    const uint32_t mtp_pos0 = cur_pos;
                    cur_pos += accepted_rows;
                    cur_tok = emitted.back();
                    const uint32_t k_want = mtp_draft_k(mtp_ema, std::min<uint32_t>(mtp_depth, max_new - generated));
                    const uint32_t k_cap =
                        (cur_pos + k_want < cfg.max_model_len)
                            ? k_want
                            : ((cur_pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - cur_pos - 1u) : 0u);
                    int32_t  draft_buf[kNcMtpMaxDepth]{};
                    uint32_t bypass_n   = 0u;
                    bool     used_morph = false;
                    if (use_morph) {
                        NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &bypass_n));
                        used_morph = (bypass_n > 0u);
                    } else if (use_cc && k_cap > 0u) {
                        bypass_n = cc_drafter->propose(draft_buf, k_cap);
                    }
                    if (bypass_n > 0u) {
                        if (use_greedy_mtp) {
                            NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, mtp_pos0, emitted.data(), accepted_rows,
                                                             /*flush_now=*/false, 0u, nullptr));
                        }
                        drafts.assign(draft_buf, draft_buf + bypass_n);
                        if (used_morph) {
                            morph_last_proposed = bypass_n;
                            if (profile_on) ++prof_morph_bypass_steps;
                        } else {
                            cc_last_proposed = bypass_n;
                        }
                        if (profile_on) ++prof_cc_bypass_steps;
                    } else if (use_greedy_mtp) {
                        NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, mtp_pos0, emitted.data(), accepted_rows,
                                                         /*flush_now=*/true, k_want, &drafts));
                    } else {
                        drafts.clear();
                    }
                    continue;
                }
            }

            if (use_sampled_mtp && !drafts.empty()) {
                const uint32_t K = std::min<uint32_t>(static_cast<uint32_t>(drafts.size()),
                                                      std::min<uint32_t>(mtp_depth, cfg.max_model_len - cur_pos - 1u));
                if (K > 0u) {
                    const auto t_round0 = Clock::now();
                    int32_t    vtoks[1 + kNcMtpMaxDepth];
                    vtoks[0] = cur_tok;
                    for (uint32_t j = 0; j < K; ++j) vtoks[1u + j] = drafts[j];
                    const uint32_t R = 1u + K;
                    Status st_v = execute_trunk_step(slot, cur_pos, vtoks, R, /*verify=*/true, /*all_logits=*/true,
                                                     /*greedy_only=*/false, /*force_exact=*/true, nullptr);
                    if (st_v.ok()) st_v = gather_logits_host(R, (!tp || tp_leader()) ? &full_logits : nullptr);

                    TpSampledVerifyWire vw{};
                    vw.matched = kTpStepFailed;
                    if (st_v.ok() && (!tp || tp_leader())) {
                        const bool   zero_top_p = sampled_win.config().zero_top_p_keeps_one;
                        uint32_t     matched    = 0;
                        NcThinkGuard row_guard  = think_guard;
                        matched = nc_verify_sampled(
                            std::span<const int32_t>(drafts.data(), K), draft_law, req.sampling, zero_top_p,
                            gumbel_keyed_on, &rng_state, uint64_t(cur_pos) + 1u, dist_scratch, vw.emitted,
                            [&](uint32_t j) {
                                const std::span<float> row_j(full_logits.data() + uint64_t(j) * mc.vocab_size,
                                                             mc.vocab_size);
                                row_guard.apply(row_j);
                                return std::span<const float>(row_j);
                            },
                            [&](int32_t tok) { row_guard.observe(tok); });
                        vw.matched = matched;
                    }
                    if (tp) NCE_TRY(tp_bcast(&vw, sizeof(vw)));  // also after a failed step: the peer waits for it
                    NCE_TRY(st_v);
                    if (vw.matched > K) {
                        return Status::Err(ErrorCode::BackendError, "nemochonk tp: rank 0 failed the verify step");
                    }

                    const uint32_t accepted_rows = 1u + vw.matched;
                    pool->accept_spec(slot, cur_pos + accepted_rows, accepted_rows);
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        nc_record_spec_verify(&rmet, &spec_drafts_total_, &spec_proposed_total_, &spec_accepted_total_,
                                              K, delivered_drafts(vw.emitted, vw.matched, generated, max_new,
                                                                  req.sampling));
                    }

                    uint32_t emitted_count = 0u;
                    for (uint32_t j = 0; j < accepted_rows && !stopped; ++j) {
                        emit_tok(vw.emitted[j], &stopped);
                        ++emitted_count;
                    }
                    if (use_morph && emitted_count > 0u) {
                        slot_morph_drafters[slot].ingest_committed(
                            std::span<const int32_t>(vw.emitted, emitted_count));
                    }
                    const double verify_ms =
                        req.sampling.has_seed
                            ? 0.0
                            : std::chrono::duration<double, std::milli>(Clock::now() - t_round0).count();
                    sampled_win.observe(vw.matched, verify_ms);
                    if (stopped) break;

                    const uint32_t mtp_pos0 = cur_pos;
                    cur_pos += accepted_rows;
                    cur_tok = vw.emitted[accepted_rows - 1u];
                    const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - generated);
                    NCE_TRY(run_mtp_sampled_step(slot, mtp_pos0, vw.emitted, accepted_rows, k_want, &req.sampling,
                                                 &sampled_win, &rng_state, &drafts, &draft_law));
                    continue;
                }
            }

            // Plain 1-token decode (also handles SampledWindow 0-draft rounds & SuffixOnly non-matching steps)
            const auto t_dec0 = Clock::now();
            Status st_d = execute_trunk_step(slot, cur_pos, &cur_tok, 1u, /*verify=*/false, /*all_logits=*/false,
                                             /*greedy_only=*/is_greedy, /*force_exact=*/true,
                                             is_greedy ? &greedy_out : nullptr);
            if (st_d.ok()) pool->commit_tokens(slot, cur_pos + 1u);

            int32_t next_tok = kTpTokenFailed;
            if (is_greedy) {
                NCE_TRY(st_d);
                next_tok = greedy_out[0];
            } else {
                if (st_d.ok()) st_d = gather_logits_host(1u, &full_logits);
                if (st_d.ok() && (!tp || tp_leader())) {
                    think_guard.apply(full_logits);
                    next_tok = sample_host_row(full_logits.data(), mc.vocab_size, req.sampling, gumbel_keyed_on,
                                               &rng_state, uint64_t(cur_pos) + 1u, dist_scratch);
                }
                if (tp) NCE_TRY(tp_bcast(&next_tok, sizeof(next_tok)));  // also after a failed step
                NCE_TRY(st_d);
                if (next_tok < 0) {
                    return Status::Err(ErrorCode::BackendError, "nemochonk tp: rank 0 failed the decode step");
                }
            }
            if (use_sampled_mtp) {
                const double dec_ms =
                    req.sampling.has_seed ? 0.0
                                          : std::chrono::duration<double, std::milli>(Clock::now() - t_dec0).count();
                sampled_win.observe(0u, dec_ms);
            }
            emit_tok(next_tok, &stopped);
            morph_observe_and_ingest_one(slot, next_tok, is_greedy);
            if (stopped) break;
            cur_pos += 1u;
            cur_tok = next_tok;
            if (use_sampled_mtp && cur_pos < cfg.max_model_len) {
                const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - generated);
                NCE_TRY(run_mtp_sampled_step(slot, cur_pos - 1u, &next_tok, 1u, k_want, &req.sampling, &sampled_win,
                                             &rng_state, &drafts, &draft_law));
            } else if (use_greedy_spec && use_morph && cur_pos < cfg.max_model_len) {
                const uint32_t k_want = mtp_draft_k(mtp_ema, std::min<uint32_t>(mtp_depth, max_new - generated));
                const uint32_t k_cap =
                    (cur_pos + k_want < cfg.max_model_len)
                        ? k_want
                        : ((cur_pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - cur_pos - 1u) : 0u);
                int32_t  draft_buf[kNcMtpMaxDepth]{};
                uint32_t morph_n = 0u;
                NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &morph_n));
                if (morph_n > 0u) {
                    drafts.assign(draft_buf, draft_buf + morph_n);
                    morph_last_proposed = morph_n;
                    if (profile_on) {
                        ++prof_cc_bypass_steps;
                        ++prof_morph_bypass_steps;
                    }
                }
            }
        }
        emit_prof("req", generated);
        return Status::Ok();
    }

    Status eval_prompt_logprobs_body(const std::vector<int32_t>& ids, uint32_t top_k, PromptLogprobsResult* out) {
        NCE_TRY(nc_validate_prompt_tokens(ids, mc.vocab_size, cfg.max_model_len, /*allow_exact_max=*/true,
                                          "nemochonk logprobs"));
        const auto t0 = Clock::now();
        uint32_t slot = 0;
        NCE_TRY(pool->acquire_any_slot(&slot));
        struct SlotGuard {
            NcStatePool* p;
            uint32_t     s;
            ~SlotGuard() { p->free_slot(s); }
        } guard{pool.get(), slot};

        const uint32_t P = static_cast<uint32_t>(ids.size());
        const uint32_t V = mc.vocab_size;
        if (out) {
            out->rows.clear();
            out->rows.resize(P);
        }

        const uint32_t step_cap = std::min<uint32_t>(logits_cap, max_tokens);
        std::vector<float> full_logits;
        uint32_t pos = 0;
        while (pos < P) {
            const uint32_t take = std::min<uint32_t>(step_cap, P - pos);
            NCE_TRY(execute_trunk_step(slot, pos, ids.data() + pos, take, /*verify=*/false, /*all_logits=*/true,
                                       /*greedy_only=*/false, /*force_exact=*/false, nullptr));
            pool->commit_tokens(slot, pos + take);
            NCE_TRY(gather_logits_host(take, &full_logits));

            if (out && (!tp || tp_leader())) {
                for (uint32_t r = 0; r < take; ++r) {
                    const uint32_t target_idx = pos + r + 1u;
                    if (target_idx >= P) break;
                    const float* row = full_logits.data() + uint64_t(r) * V;
                    float max_l = -std::numeric_limits<float>::infinity();
                    for (uint32_t v = 0; v < V; ++v) {
                        if (!std::isnan(row[v]) && row[v] > max_l) max_l = row[v];
                    }
                    double sum_exp = 0.0;
                    for (uint32_t v = 0; v < V; ++v) {
                        if (!std::isnan(row[v])) sum_exp += std::exp(double(row[v] - max_l));
                    }
                    const double log_z = double(max_l) + std::log(sum_exp);
                    const uint32_t k_eff = std::min<uint32_t>(top_k, V);

                    std::vector<std::pair<float, int32_t>> top;
                    top.reserve(V);
                    for (uint32_t v = 0; v < V; ++v) {
                        const float lv = std::isnan(row[v]) ? -std::numeric_limits<float>::infinity() : row[v];
                        top.emplace_back(lv, static_cast<int32_t>(v));
                    }
                    std::partial_sort(top.begin(), top.begin() + k_eff, top.end(), [](const auto& a, const auto& b) {
                        if (a.first != b.first) return a.first > b.first;
                        return a.second < b.second;
                    });

                    auto& dst = out->rows[target_idx];
                    dst.clear();
                    bool has_target = false;
                    const int32_t tgt = ids[target_idx];
                    for (uint32_t i = 0; i < k_eff; ++i) {
                        LogprobEntry e{};
                        e.token_id = top[i].second;
                        e.logprob  = static_cast<float>(double(top[i].first) - log_z);
                        e.rank     = static_cast<int32_t>(i + 1u);
                        if (e.token_id == tgt) has_target = true;
                        dst.push_back(e);
                    }
                    if (!has_target && tgt >= 0 && static_cast<uint32_t>(tgt) < V) {
                        uint32_t rank = 1u;
                        const float tv = row[tgt];
                        for (uint32_t v = 0; v < V; ++v) {
                            if (row[v] > tv || (row[v] == tv && static_cast<int32_t>(v) < tgt)) ++rank;
                        }
                        LogprobEntry e{};
                        e.token_id = tgt;
                        e.logprob  = static_cast<float>(double(tv) - log_z);
                        e.rank     = static_cast<int32_t>(rank);
                        dst.push_back(e);
                    }
                }
            }
            pos += take;
        }
        if (out) out->eval_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        return Status::Ok();
    }

    Status debug_generate_body(const std::vector<int32_t>& prompt, const NcDebugOptions& opts, NcDebugResult* out) {
        NCE_TRY(nc_validate_prompt_tokens(prompt, mc.vocab_size, cfg.max_model_len,
                                          /*allow_exact_max=*/(opts.new_tokens <= 1u), "nemochonk debug"));
        uint32_t slot = 0;
        NCE_TRY(pool->acquire_any_slot(&slot));
        struct SlotGuard {
            NcStatePool* p;
            uint32_t     s;
            ~SlotGuard() { p->free_slot(s); }
        } guard{pool.get(), slot};

        const uint32_t P = static_cast<uint32_t>(prompt.size());
        const uint32_t V = mc.vocab_size;
        const uint32_t chunk = opts.token_by_token
                                   ? 1u
                                   : std::min<uint32_t>(opts.prefill_chunk ? opts.prefill_chunk : cfg.prefill_chunk,
                                                        opts.record_prompt_logits ? logits_cap : max_tokens);
        const bool use_spec      = (opts.use_spec != 0u) && (mtp_on || suffix_only_on) && (mtp_depth > 0u);
        const bool use_mtp_debug = use_spec && mtp_on;
        const bool use_morph     = morph_active_for_slot(slot);
        if (out) {
            *out = NcDebugResult{};
            if (opts.record_prompt_logits) out->prompt_logits.reserve(uint64_t(P) * V);
        }

        SamplingParams dbg_sp{};
        dbg_sp.ignore_eos = true;
        morph_admit_slot(slot, std::span<const int32_t>(prompt.data(), P), &dbg_sp);
        std::vector<int32_t> all_tokens;
        if (use_morph && (!tp || tp_leader())) {
            all_tokens.reserve(P + std::max<uint32_t>(1u, opts.new_tokens));
            all_tokens.insert(all_tokens.end(), prompt.begin(), prompt.end());
        }

        std::vector<int32_t> greedy_out;
        std::vector<float>   full_logits;
        int32_t              first_tok = 0;

        uint32_t pos = 0;
        while (pos < P) {
            const uint32_t take = std::min<uint32_t>(chunk, P - pos);
            const bool     last = (pos + take == P);
            const bool     need_all = (opts.record_prompt_logits != 0u);
            const bool     need_full = need_all || (last && opts.keep_logits != 0u);
            NCE_TRY(execute_trunk_step(slot, pos, prompt.data() + pos, take, /*verify=*/false,
                                       /*all_logits=*/need_all, /*greedy_only=*/!need_full && last,
                                       /*force_exact=*/opts.token_by_token != 0u,
                                       (!need_full && last) ? &greedy_out : nullptr));
            pool->commit_tokens(slot, pos + take);

            if (need_full) {
                const uint32_t nrows = need_all ? take : 1u;
                NCE_TRY(gather_logits_host(nrows, &full_logits));
                if (out && (!tp || tp_leader())) {
                    if (need_all) {
                        out->prompt_logits.insert(out->prompt_logits.end(), full_logits.begin(), full_logits.end());
                    }
                    if (last) {
                        const float* lrow = full_logits.data() + uint64_t(nrows - 1u) * V;
                        if (opts.keep_logits) out->first_logits.assign(lrow, lrow + V);
                        SamplingParams g{};
                        uint64_t       dummy_rng = 0;
                        first_tok = sample_host_row(lrow, V, g, /*keyed=*/false, &dummy_rng, 0u, dist_scratch);  // T = 0
                    }
                }
                if (last && tp) NCE_TRY(tp_bcast(&first_tok, sizeof(first_tok)));
            } else if (last) {
                first_tok = greedy_out[0];
            }

            if (use_mtp_debug && !last) {
                std::vector<int32_t> mtp_toks(take);
                for (uint32_t i = 0; i + 1u < take; ++i) mtp_toks[i] = prompt[pos + i + 1u];
                mtp_toks[take - 1u] = prompt[pos + take];
                NCE_TRY(run_mtp_step(slot, pos, mtp_toks.data(), take, 0u, nullptr));
            }
            pos += take;
        }

        if (out) out->tokens.push_back(first_tok);
        if (use_morph && (!tp || tp_leader())) all_tokens.push_back(first_tok);
        morph_observe_and_ingest_one(slot, first_tok, /*is_greedy=*/true);
        const uint32_t new_toks = std::max<uint32_t>(1u, opts.new_tokens);
        if (new_toks == 1u) {
            if (!tp || tp_leader()) morph_publish_completed(all_tokens);
            return Status::Ok();
        }

        std::vector<int32_t>                       drafts;
        const bool                                 use_cc = use_mtp_debug && !use_morph && context_copy_on;
        std::unique_ptr<armature::SuffixAutomaton> cc_drafter;
        if (use_cc) {
            cc_drafter = make_nc_mtp_bypass_drafter(token_recycler_on, mtp_depth, &dbg_sp);
            cc_drafter->ingest(prompt.data(), P);
            cc_drafter->ingest(&first_tok, 1u);
        }
        MtpDeferState mtp_defer{};
        uint32_t      cc_last_proposed    = 0u;
        uint32_t      morph_last_proposed = 0u;
        if (use_spec) {
            const uint32_t last_chunk_len = (P % chunk == 0u) ? chunk : (P % chunk);
            const uint32_t last_pos0      = P - last_chunk_len;
            std::vector<int32_t> mtp_toks;
            if (use_mtp_debug) {
                mtp_toks.resize(last_chunk_len);
                for (uint32_t i = 0; i + 1u < last_chunk_len; ++i) mtp_toks[i] = prompt[last_pos0 + i + 1u];
                mtp_toks[last_chunk_len - 1u] = first_tok;
            }
            const uint32_t k_want = std::min<uint32_t>(mtp_depth, new_toks - 1u);
            const uint32_t k_cap =
                (P + k_want < cfg.max_model_len)
                    ? k_want
                    : ((P + 1u < cfg.max_model_len) ? (cfg.max_model_len - P - 1u) : 0u);
            int32_t  draft_buf[kNcMtpMaxDepth]{};
            uint32_t bypass_n   = 0u;
            bool     used_morph = false;
            if (use_morph) {
                NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &bypass_n));
                used_morph = (bypass_n > 0u);
            } else if (use_cc && k_cap > 0u) {
                bypass_n = cc_drafter->propose(draft_buf, k_cap);
            }
            if (bypass_n > 0u) {
                if (use_mtp_debug) {
                    NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, last_pos0, mtp_toks.data(), last_chunk_len,
                                                     /*flush_now=*/false, 0u, nullptr));
                }
                drafts.assign(draft_buf, draft_buf + bypass_n);
                if (used_morph) {
                    morph_last_proposed = bypass_n;
                    if (profile_on) ++prof_morph_bypass_steps;
                } else {
                    cc_last_proposed = bypass_n;
                }
                if (profile_on) ++prof_cc_bypass_steps;
            } else if (use_mtp_debug) {
                NCE_TRY(run_mtp_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want, &drafts));
            }
        }

        uint32_t generated = 1u;
        int32_t  cur_tok   = first_tok;
        uint32_t cur_pos   = P;
        while (generated < new_toks && cur_pos < cfg.max_model_len) {
            if (use_spec && !drafts.empty()) {
                const uint32_t K = std::min<uint32_t>(static_cast<uint32_t>(drafts.size()),
                                                      std::min<uint32_t>(mtp_depth, new_toks - generated));
                if (K > 0u && cur_pos + 1u + K <= cfg.max_model_len) {
                    int32_t vtoks[1 + kNcMtpMaxDepth];
                    vtoks[0] = cur_tok;
                    for (uint32_t j = 0; j < K; ++j) vtoks[1u + j] = drafts[j];
                    const uint32_t R = 1u + K;
                    NCE_TRY(execute_trunk_step(slot, cur_pos, vtoks, R, /*verify=*/true, /*all_logits=*/true,
                                               /*greedy_only=*/true, /*force_exact=*/true, &greedy_out));
                    uint32_t matched = 0;
                    while (matched < K && greedy_out[matched] == drafts[matched]) ++matched;
                    const uint32_t acc = 1u + matched;
                    pool->accept_spec(slot, cur_pos + acc, acc);
                    if (use_morph) {
                        auto&          m          = slot_morph_drafters[slot];
                        const uint64_t valid_mask = nc_valid_verify_row_mask(greedy_out, R);
                        m.observe_verify_greedy(std::span<const int32_t>(drafts.data(), K),
                                                std::span<const int32_t>(greedy_out.data(), R), matched, valid_mask);
                        if (morph_last_proposed > 0u) {
                            m.record_outcome(std::min<uint32_t>(morph_last_proposed, K), matched);
                            morph_last_proposed = 0u;
                        }
                    } else if (use_cc && cc_last_proposed > 0u) {
                        cc_drafter->record_outcome(std::min<uint32_t>(cc_last_proposed, K), matched);
                        cc_last_proposed = 0u;
                    }
                    if (out) {
                        out->spec_drafts += 1u;
                        out->spec_draft_tokens += K;
                        out->spec_accepted += matched;
                    }
                    std::vector<int32_t> emitted;
                    for (uint32_t j = 0; j < acc && generated < new_toks; ++j) {
                        emitted.push_back(greedy_out[j]);
                        if (out) out->tokens.push_back(greedy_out[j]);
                        if (use_morph && (!tp || tp_leader())) all_tokens.push_back(greedy_out[j]);
                        ++generated;
                    }
                    if (use_morph && !emitted.empty()) {
                        slot_morph_drafters[slot].ingest_committed(
                            std::span<const int32_t>(emitted.data(), emitted.size()));
                    } else if (use_cc && !emitted.empty()) {
                        cc_drafter->ingest(emitted.data(), emitted.size());
                    }
                    if (generated >= new_toks) break;
                    const uint32_t mtp_pos0 = cur_pos;
                    cur_pos += acc;
                    cur_tok = emitted.back();
                    const uint32_t k_want = std::min<uint32_t>(mtp_depth, new_toks - generated);
                    const uint32_t k_cap =
                        (cur_pos + k_want < cfg.max_model_len)
                            ? k_want
                            : ((cur_pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - cur_pos - 1u) : 0u);
                    int32_t  draft_buf[kNcMtpMaxDepth]{};
                    uint32_t bypass_n   = 0u;
                    bool     used_morph = false;
                    if (use_morph) {
                        NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &bypass_n));
                        used_morph = (bypass_n > 0u);
                    } else if (use_cc && k_cap > 0u) {
                        bypass_n = cc_drafter->propose(draft_buf, k_cap);
                    }
                    if (bypass_n > 0u) {
                        if (use_mtp_debug) {
                            NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, mtp_pos0, emitted.data(), acc,
                                                             /*flush_now=*/false, 0u, nullptr));
                        }
                        drafts.assign(draft_buf, draft_buf + bypass_n);
                        if (used_morph) {
                            morph_last_proposed = bypass_n;
                            if (profile_on) ++prof_morph_bypass_steps;
                        } else {
                            cc_last_proposed = bypass_n;
                        }
                        if (profile_on) ++prof_cc_bypass_steps;
                    } else if (use_mtp_debug) {
                        NCE_TRY(stage_or_flush_mtp_defer(&mtp_defer, slot, mtp_pos0, emitted.data(), acc,
                                                         /*flush_now=*/true, k_want, &drafts));
                    } else {
                        drafts.clear();
                    }
                    continue;
                }
            }
            NCE_TRY(execute_trunk_step(slot, cur_pos, &cur_tok, 1u, /*verify=*/false, /*all_logits=*/false,
                                       /*greedy_only=*/true, /*force_exact=*/true, &greedy_out));
            pool->commit_tokens(slot, cur_pos + 1u);
            cur_tok = greedy_out[0];
            if (out) out->tokens.push_back(cur_tok);
            if (use_morph && (!tp || tp_leader())) all_tokens.push_back(cur_tok);
            morph_observe_and_ingest_one(slot, cur_tok, /*is_greedy=*/true);
            ++generated;
            ++cur_pos;
            if (use_spec && use_morph && generated < new_toks && cur_pos < cfg.max_model_len) {
                const uint32_t k_want = std::min<uint32_t>(mtp_depth, new_toks - generated);
                const uint32_t k_cap =
                    (cur_pos + k_want < cfg.max_model_len)
                        ? k_want
                        : ((cur_pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - cur_pos - 1u) : 0u);
                int32_t  draft_buf[kNcMtpMaxDepth]{};
                uint32_t morph_n = 0u;
                NCE_TRY(morph_propose_tp_sync(slot, draft_buf, k_cap, &morph_n));
                if (morph_n > 0u) {
                    drafts.assign(draft_buf, draft_buf + morph_n);
                    morph_last_proposed = morph_n;
                    if (profile_on) {
                        ++prof_cc_bypass_steps;
                        ++prof_morph_bypass_steps;
                    }
                }
            }
        }
        if (!tp || tp_leader()) morph_publish_completed(all_tokens);
        return Status::Ok();
    }

    // Continuous-batching primitive: chunked prefill of one slot (+ RecurrentPrefixCache + optional MTP catch-up &
    // initial drafts). On TP=2, called identically on rank 0 and rank 1 (rank 1 passes sp/win/rng_state == nullptr).
    Status cb_prefill_slot(uint32_t slot, const int32_t* prompt_toks, uint32_t P, uint32_t max_new, bool is_greedy,
                           bool use_mtp, const SamplingParams* sp, armature::cache::SampledWindow* sampled_win,
                           uint64_t* rng_state, int32_t* out_first_tok, std::vector<int32_t>* out_drafts,
                           NcDraftLaw* out_law, NcCancelPoll* cancel) {
        int32_t  first_tok      = 0;
        uint32_t last_pos0      = 0;
        uint32_t last_chunk_len = P;
        NCE_TRY(prefill_trunk_slot(slot, prompt_toks, P, is_greedy, use_mtp, sp, rng_state, &first_tok, &last_pos0,
                                   &last_chunk_len, cancel));

        if (out_first_tok) *out_first_tok = first_tok;
        if (out_drafts) out_drafts->clear();
        if (out_law) out_law->clear();
        if (cancel != nullptr && cancel->cancelled) return Status::Ok();

        if (use_mtp && max_new > 1u) {
            std::vector<int32_t> mtp_toks(last_chunk_len);
            for (uint32_t i = 0; i + 1u < last_chunk_len; ++i) mtp_toks[i] = prompt_toks[last_pos0 + i + 1u];
            mtp_toks[last_chunk_len - 1u] = first_tok;
            const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - 1u);
            if (is_greedy) {
                NCE_TRY(run_mtp_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want, out_drafts));
            } else {
                NCE_TRY(run_mtp_sampled_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want, sp, sampled_win,
                                             rng_state, out_drafts, out_law));
            }
        }
        return Status::Ok();
    }

    // Continuous-batching primitive: ragged multi-sequence batched prefill across B >= 2 incoming slots.
    // Packs multiple incoming prompts into chunks of up to `prefill_chunk` tokens so MoE & dense weights are read
    // ONCE across the whole batch (eliminating serialized C=4 TTFT!). Identical on TP=2 rank 0 and rank 1.
    // `cancel_flags` (rank 0; entries may be null) are polled before every chunk; a cancelled sequence that is still
    // prefilling drops out of the remaining chunks on both ranks and is reported through bit i of `out_cancelled`.
    Status cb_prefill_batch(const uint32_t* slots, const int32_t* const* prompts, const uint32_t* lens, uint32_t B,
                            bool all_greedy, const SamplingParams* const* sps, uint64_t* rng_states,
                            int32_t* out_first_toks, const std::atomic<bool>* const* cancel_flags,
                            uint64_t* out_cancelled) {
        static_assert(kNcMaxBatchSeqs <= 64u, "cancel mask is 64-bit");
        if (out_cancelled != nullptr) *out_cancelled = 0u;
        if (B == 0u) return Status::Ok();
        const uint32_t chunk = std::min<uint32_t>(cfg.prefill_chunk, max_tokens);
        std::vector<uint32_t> pos(B, 0u);
        std::vector<float>    full_logits;

        if (prefix_cache_on) {
            const uint32_t pt = pool->config().page_tokens;
            for (uint32_t i = 0; i < B; ++i) {
                {
                    std::lock_guard<std::mutex> lk(mu);
                    prefix_cache_queries_tot_ += lens[i];
                }
                if (pt > 0u && lens[i] > pt) {
                    const uint32_t max_match = ((lens[i] - 1u) / pt) * pt;
                    armature::cache::RecurrentPrefixMatch match;
                    if (prefix_cache.lookup_longest(std::span<const int32_t>(prompts[i], lens[i]), max_match, &match)
                            .ok() &&
                        match.matched_tokens > 0u && match.matched_tokens <= max_match &&
                        (match.matched_tokens % pt) == 0u) {
                        const uint32_t m_toks = static_cast<uint32_t>(match.matched_tokens);
                        if (match.payload_bytes == pool->prefix_snapshot_bytes(m_toks)) {
                            NCE_TRY(pool->import_prefix(slots[i], m_toks, *stream, match.bytes()));
                            pos[i] = m_toks;
                            std::lock_guard<std::mutex> lk(mu);
                            prefix_cache_hits_total_ += m_toks;
                            if (match.from_ssd) {
                                ssd_cache_hits_total_     += 1u;
                                ssd_cache_read_bytes_tot_ += match.ssd_bytes;
                                ssd_cache_read_secs_tot_  += match.ssd_secs;
                            }
                        }
                    }
                }
            }
        }

        while (true) {
            uint32_t R        = 0u;
            uint32_t num_seqs = 0u;
            uint32_t max_ctx  = 0u;
            uint32_t seq_idx[kNcMaxBatchSeqs]{};
            uint32_t seq_take[kNcMaxBatchSeqs]{};
            uint32_t fin_seq[kNcMaxBatchSeqs]{};
            uint32_t fin_row[kNcMaxBatchSeqs]{};
            uint32_t n_fin = 0u;

            uint64_t cancel_mask = 0u;
            bool     unfinished  = false;
            for (uint32_t i = 0; i < B; ++i) {
                if (pos[i] >= lens[i]) continue;
                unfinished = true;
                if (stop_flag.load(std::memory_order_relaxed) ||
                    (cancel_flags != nullptr && cancel_flags[i] != nullptr &&
                     cancel_flags[i]->load(std::memory_order_relaxed))) {
                    cancel_mask |= uint64_t{1} << i;
                }
            }
            if (!unfinished) break;
            if (tp) NCE_TRY(tp_bcast(&cancel_mask, sizeof(cancel_mask)));
            if (cancel_mask != 0u) {
                for (uint32_t i = 0; i < B; ++i) {
                    if ((cancel_mask >> i) & 1u) pos[i] = lens[i];
                }
                if (out_cancelled != nullptr) *out_cancelled |= cancel_mask;
            }

            for (uint32_t i = 0; i < B && R < chunk; ++i) {
                if (pos[i] >= lens[i]) continue;
                const uint32_t take = std::min<uint32_t>(chunk - R, lens[i] - pos[i]);
                if (take == 0u) continue;
                seq_idx[num_seqs]  = i;
                seq_take[num_seqs] = take;
                ++num_seqs;
                R += take;
                if (pos[i] + take == lens[i]) {
                    fin_seq[n_fin] = i;
                    fin_row[n_fin] = R - 1u;
                    ++n_fin;
                }
            }
            if (num_seqs == 0u) break;

            for (uint32_t s = 0; s < num_seqs; ++s) {
                const uint32_t i = seq_idx[s];
                NCE_TRY(pool->ensure_capacity(slots[i], pos[i] + seq_take[s], *stream));
                max_ctx = std::max<uint32_t>(max_ctx, pos[i] + seq_take[s]);
            }

            auto* base   = static_cast<uint8_t*>(blob_pinned.host_ptr);
            auto* p_tok  = reinterpret_cast<int32_t*>(base + blob_layout.tok_off);
            auto* p_pos  = reinterpret_cast<int32_t*>(base + blob_layout.pos_off);
            auto* p_slot = reinterpret_cast<int32_t*>(base + blob_layout.slot_off);
            auto* p_tso  = reinterpret_cast<int32_t*>(base + blob_layout.tso_off);
            auto* p_cu   = reinterpret_cast<int32_t*>(base + blob_layout.cu_off);
            auto* p_sin  = reinterpret_cast<int32_t*>(base + blob_layout.sin_off);

            uint32_t cur = 0u;
            for (uint32_t s = 0; s < num_seqs; ++s) {
                const uint32_t i       = seq_idx[s];
                const uint32_t take    = seq_take[s];
                const int32_t  cur_rec = pool->current_record(slots[i]);
                p_cu[s]                = static_cast<int32_t>(cur);
                p_sin[s]               = pool->state_in_record(slots[i]);
                for (uint32_t k = 0; k < take; ++k) {
                    p_tok[cur + k]  = prompts[i][pos[i] + k];
                    p_pos[cur + k]  = static_cast<int32_t>(pos[i] + k);
                    p_slot[cur + k] = static_cast<int32_t>(slots[i]);
                    p_tso[cur + k]  = (k + 1u == take) ? cur_rec : -1;
                }
                cur += take;
            }
            p_cu[num_seqs] = static_cast<int32_t>(cur);

            const bool     sparse  = max_ctx > mc.index_topk;
            uint16_t       sb_idx  = 0;
            const uint32_t istride = sparse ? stride_bucket(max_ctx, idx_max_stride, &sb_idx) : mc.index_topk;
            const bool     exact   = (R <= kNcExactMaxRows) || cfg.strict_rows_exact;

            NCE_TRY(stream->copy_h2d_async(blob_dev.view(), blob_pinned.host_ptr, blob_layout.total_bytes));
            const auto t0 = Clock::now();
            NCE_TRY(record_trunk_pass(R, sparse, istride, /*all_logits=*/false, /*greedy_only=*/all_greedy, exact,
                                      num_seqs, fin_row, n_fin, /*use_custom_head=*/true));

            if (n_fin > 0u) {
                if (all_greedy) {
                    std::vector<int32_t> g_out(n_fin, 0);
                    if (tp) {
                        const uint64_t bytes = uint64_t(2u * n_fin * 2u) * 4u;
                        NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, xchg_buf.view(0u, bytes), bytes));
                        NCE_TRY(stream->synchronize());
                        const auto* x = static_cast<const float*>(am_pinned.host_ptr);
                        for (uint32_t r = 0; r < n_fin; ++r) {
                            const float   v0 = x[r * 2u + 0u];
                            const int32_t i0 = static_cast<int32_t>(x[r * 2u + 1u]);
                            const float   v1 = x[(n_fin + r) * 2u + 0u];
                            const int32_t i1 = static_cast<int32_t>(x[(n_fin + r) * 2u + 1u]);
                            g_out[r]         = (v1 > v0) ? i1 : i0;
                        }
                    } else {
                        const uint64_t bytes = uint64_t(n_fin) * 4u;
                        NCE_TRY(stream->copy_d2h_async(am_pinned.host_ptr, am_ids_buf.view(0u, bytes), bytes));
                        NCE_TRY(stream->synchronize());
                        const auto* ids = static_cast<const int32_t*>(am_pinned.host_ptr);
                        for (uint32_t r = 0; r < n_fin; ++r) {
                            g_out[r] = static_cast<int32_t>(mc.vocab_begin()) + ids[r];
                        }
                    }
                    if (out_first_toks != nullptr) {
                        for (uint32_t r = 0; r < n_fin; ++r) out_first_toks[fin_seq[r]] = g_out[r];
                    }
                } else {
                    NCE_TRY(gather_logits_host(n_fin, (!tp || tp_leader()) ? &full_logits : nullptr));
                    std::vector<int32_t> toks_fin(n_fin, 0);
                    if ((!tp || tp_leader()) && sps != nullptr && rng_states != nullptr) {
                        for (uint32_t r = 0; r < n_fin; ++r) {
                            const uint32_t i = fin_seq[r];
                            make_think_guard(prompts[i], lens[i], *sps[i],
                                             std::min<uint32_t>(sps[i]->max_tokens, cfg.max_model_len - lens[i]))
                                .apply(std::span<float>(full_logits.data() + uint64_t(r) * mc.vocab_size, mc.vocab_size));
                            toks_fin[r] = sample_host_row(full_logits.data() + uint64_t(r) * mc.vocab_size,
                                                          mc.vocab_size, *sps[i], gumbel_keyed_on, &rng_states[i],
                                                          lens[i], dist_scratch);
                        }
                    }
                    if (tp) NCE_TRY(tp_bcast(toks_fin.data(), uint64_t(n_fin) * 4u));
                    if (out_first_toks != nullptr) {
                        for (uint32_t r = 0; r < n_fin; ++r) out_first_toks[fin_seq[r]] = toks_fin[r];
                    }
                }
            } else {
                NCE_TRY(stream->synchronize());
            }

            const double step_secs = std::chrono::duration<double>(Clock::now() - t0).count();
            gpu_step_secs_sum_ += step_secs;
            gpu_step_count_ += 1u;
            if (profile_on) {
                prof_prefill_ms += step_secs * 1000.0;
                prof_prefill_toks += R;
            }

            for (uint32_t s = 0; s < num_seqs; ++s) {
                const uint32_t i = seq_idx[s];
                pos[i] += seq_take[s];
                pool->commit_tokens(slots[i], pos[i]);
            }
        }
        return Status::Ok();
    }

    // Runs one rank 0 command on rank 1. An error return is fatal for the TP group: the command was malformed, or this rank
    // can no longer mirror rank 0. Failures that hit both ranks alike are logged; the slots involved stay in `failed` until
    // rank 0 releases them, and any other command that touches them proves that only this rank failed.
    Status tp_execute(const TpHeader& h, std::span<const uint8_t> payload, const TpLimits& lim, MtpDeferState* defer,
                      std::vector<uint8_t>* failed) {
        const auto bad = [](const char* what) {
            return Status::Err(ErrorCode::FormatError, std::string("nemochonk tp: malformed ") + what + " command");
        };
        const auto step_failed = [&](const char* what, const Status& st, std::span<const uint32_t> slots) {
            std::fprintf(stderr, "[nemochonk rank %u] follower %s error: %s\n", tp_rank, what, st.message.c_str());
            std::fflush(stderr);
            for (uint32_t sl : slots) (*failed)[sl] = 1u;
        };
        const auto diverged = [&](std::span<const uint32_t> slots) {
            return std::any_of(slots.begin(), slots.end(), [&](uint32_t sl) { return (*failed)[sl] != 0u; });
        };
        const auto desync = [](const char* what, const Status& own) {
            return Status::Err(ErrorCode::BackendError, std::string("nemochonk tp: only rank 1 failed ") + what +
                                                            (own.ok() ? std::string() : ": " + own.message));
        };

        switch (static_cast<TpCmdKind>(h.kind)) {
        case TpCmdKind::Stop:
        case TpCmdKind::Noop: return Status::Ok();
        case TpCmdKind::Submit: {
            TpSubmit sub;
            if (!tp_parse_submit(payload, lim, &sub)) return bad("Submit");
            GenerationRequest req{};
            req.request_id              = sub.w.request_id;
            req.prompt_tokens           = std::move(sub.prompt);
            req.sampling.max_tokens     = sub.w.max_tokens;
            req.sampling.temperature    = sub.w.temperature;
            req.sampling.top_p          = sub.w.top_p;
            req.sampling.top_k          = sub.w.top_k;
            req.sampling.min_p          = sub.w.min_p;
            req.sampling.seed           = sub.w.seed;
            req.sampling.has_seed       = sub.w.has_seed != 0u;
            req.sampling.ignore_eos     = sub.w.ignore_eos != 0u;
            req.sampling.min_tokens     = sub.w.min_tokens;
            req.sampling.stop_token_ids = std::move(sub.stops);
            req.sampling.logit_bias     = std::move(sub.bias);
            // A think-guarded request has no bias of its own but is not device-greedy either.
            if (sub.w.pad[0] != 0u && req.sampling.logit_bias.empty()) req.sampling.logit_bias.emplace_back(-1, 0.0f);
            const Status st = execute_request(req, nullptr, sub.w.seed);
            if (!st.ok()) step_failed("execute_request", st, {});
            return Status::Ok();
        }
        case TpCmdKind::CbAdmit: {
            defer->reset();
            TpCbAdmitWire        aw{};
            std::vector<int32_t> prompt;
            if (!tp_parse_admit(payload, lim, &aw, &prompt)) return bad("CbAdmit");
            const std::span<const uint32_t> sl(&aw.slot, 1u);
            if (diverged(sl)) return desync("CbAdmit", Status::Ok());
            Status st = nc_validate_prompt_tokens(prompt, mc.vocab_size, cfg.max_model_len, /*allow_exact_max=*/false,
                                                  "nemochonk tp");
            if (!st.ok()) return st;  // rank 0 validated the same tokens
            st = pool->allocate_slot(aw.slot);
            if (st.ok()) {
                NcCancelPoll cancel{};
                st = cb_prefill_slot(aw.slot, prompt.data(), aw.n_prompt, aw.max_new, aw.is_greedy != 0u,
                                     aw.use_mtp != 0u, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &cancel);
            }
            if (!st.ok()) step_failed("CbAdmit", st, sl);
            return Status::Ok();
        }
        case TpCmdKind::CbAdmitBatch: {
            defer->reset();
            TpBatchAdmit ba;
            if (!tp_parse_admit_batch(payload, lim, &ba)) return bad("CbAdmitBatch");
            if (diverged(ba.slots)) return desync("CbAdmitBatch", Status::Ok());
            const uint32_t B = ba.hdr.count;
            uint32_t       lens[kNcMaxBatchSeqs]{};
            const int32_t* pptrs[kNcMaxBatchSeqs]{};
            for (uint32_t i = 0; i < B; ++i) {
                lens[i]  = static_cast<uint32_t>(ba.prompts[i].size());
                pptrs[i] = ba.prompts[i].data();
                NCE_TRY(nc_validate_prompt_tokens(ba.prompts[i], mc.vocab_size, cfg.max_model_len,
                                                  /*allow_exact_max=*/false, "nemochonk tp"));
            }
            Status st = Status::Ok();
            for (uint32_t i = 0; i < B && st.ok(); ++i) st = pool->allocate_slot(ba.slots[i]);
            if (st.ok()) {
                st = cb_prefill_batch(ba.slots.data(), pptrs, lens, B, ba.hdr.all_greedy != 0u, nullptr, nullptr,
                                      nullptr, nullptr, nullptr);
            }
            if (!st.ok()) step_failed("CbAdmitBatch", st, ba.slots);
            return Status::Ok();
        }
        case TpCmdKind::CbSingleMtp: {
            TpCbSingleMtpWire mw{};
            std::memcpy(&mw, payload.data(), sizeof(mw));
            if (!tp_single_mtp_ok(mw, lim)) return bad("CbSingleMtp");
            const std::span<const uint32_t> sl(&mw.slot, 1u);
            if (diverged(sl)) return desync("CbSingleMtp", Status::Ok());
            int32_t vtoks[1 + kNcMtpMaxDepth];
            vtoks[0] = mw.cur_tok;
            for (uint32_t j = 0; j < mw.k_draft; ++j) vtoks[1u + j] = mw.drafts[j];
            std::vector<int32_t> greedy_out;
            Status               st = execute_trunk_step(mw.slot, mw.cur_pos, vtoks, 1u + mw.k_draft, /*verify=*/true,
                                                         /*all_logits=*/true, /*greedy_only=*/true, /*force_exact=*/true,
                                                         &greedy_out);
            uint32_t nk_wire = 0u;
            NCE_TRY(tp_bcast(&nk_wire, sizeof(nk_wire)));  // rank 0 always answers, also after a failed step
            if (nk_wire == kTpStepFailed) {
                step_failed("CbSingleMtp", st.ok() ? Status::Err(ErrorCode::BackendError, "rank 0 failed the step") : st,
                            sl);
                return Status::Ok();
            }
            if (!st.ok()) return desync("CbSingleMtp", st);
            if (!tp_next_k_ok(nk_wire)) return bad("CbSingleMtp next-k");
            uint32_t matched = 0;
            while (matched < mw.k_draft && greedy_out[matched] == mw.drafts[matched]) ++matched;
            const uint32_t accepted_rows = 1u + matched;
            pool->accept_spec(mw.slot, mw.cur_pos + accepted_rows, accepted_rows);
            if (nk_wire == 0u) {
                defer->reset();
                return Status::Ok();
            }
            const bool     flush  = nk_wire != kCbMtpDeferBit;
            const uint32_t next_k = nk_wire <= kNcMtpMaxDepth ? nk_wire : 0u;
            st = stage_or_flush_mtp_defer(defer, mw.slot, mw.cur_pos, greedy_out.data(), accepted_rows, flush, next_k,
                                          nullptr);
            if (!st.ok()) step_failed("CbSingleMtp draft", st, sl);
            return Status::Ok();
        }
        case TpCmdKind::CbSingleSampledMtp: {
            TpCbSingleMtpWire mw{};
            std::memcpy(&mw, payload.data(), sizeof(mw));
            if (!tp_single_mtp_ok(mw, lim)) return bad("CbSingleSampledMtp");
            const std::span<const uint32_t> sl(&mw.slot, 1u);
            if (diverged(sl)) return desync("CbSingleSampledMtp", Status::Ok());
            int32_t vtoks[1 + kNcMtpMaxDepth];
            vtoks[0] = mw.cur_tok;
            for (uint32_t j = 0; j < mw.k_draft; ++j) vtoks[1u + j] = mw.drafts[j];
            const bool     is_verify = (mw.k_draft > 0u);
            const uint32_t nrows     = 1u + mw.k_draft;
            Status         st        = execute_trunk_step(mw.slot, mw.cur_pos, vtoks, nrows, /*verify=*/is_verify,
                                                          /*all_logits=*/is_verify, /*greedy_only=*/false,
                                                          /*force_exact=*/true, nullptr);
            if (st.ok()) st = gather_logits_host(nrows, nullptr);
            TpSampledVerifyWire vw{};
            NCE_TRY(tp_bcast(&vw, sizeof(vw)));  // rank 0 always answers, also after a failed step
            if (vw.matched == kTpStepFailed) {
                step_failed("CbSingleSampledMtp",
                            st.ok() ? Status::Err(ErrorCode::BackendError, "rank 0 failed the step") : st, sl);
                return Status::Ok();
            }
            if (!st.ok()) return desync("CbSingleSampledMtp", st);
            if (!tp_sampled_verify_ok(vw, mw.k_draft, lim)) return bad("CbSingleSampledMtp verdict");
            const uint32_t accepted_rows = 1u + vw.matched;
            pool->accept_spec(mw.slot, mw.cur_pos + accepted_rows, accepted_rows);
            if (vw.next_k > 0u) {
                st = run_mtp_sampled_step(mw.slot, mw.cur_pos, vw.emitted, accepted_rows, vw.next_k, nullptr, nullptr,
                                          nullptr, nullptr, nullptr);
                if (!st.ok()) step_failed("CbSingleSampledMtp draft", st, sl);
            }
            return Status::Ok();
        }
        case TpCmdKind::CbBatchDecode: {
            TpCbBatchDecodeWire bw{};
            std::memcpy(&bw, payload.data(), sizeof(bw));
            if (!tp_batch_decode_ok(bw, lim)) return bad("CbBatchDecode");
            const std::span<const uint32_t> sl(bw.slots, bw.batch);
            if (diverged(sl)) return desync("CbBatchDecode", Status::Ok());
            const bool           all_g = bw.all_greedy != 0u;
            std::vector<int32_t> greedy_out;
            Status st = execute_trunk_batch_step(bw.slots, bw.pos, bw.toks, bw.batch, all_g,
                                                 all_g ? &greedy_out : nullptr);
            if (st.ok() && !all_g) st = gather_logits_host(bw.batch, nullptr);
            if (!st.ok()) {
                step_failed("CbBatchDecode", st, sl);
                return Status::Ok();
            }
            for (uint32_t i = 0; i < bw.batch; ++i) pool->commit_tokens(bw.slots[i], bw.pos[i] + 1u);
            return Status::Ok();
        }
        case TpCmdKind::CbRelease:
            if (defer->slot == h.aux0) defer->reset();
            pool->free_slot(h.aux0);
            (*failed)[h.aux0] = 0u;
            return Status::Ok();
        case TpCmdKind::Logprobs: {
            std::vector<int32_t> ids(payload.size() / 4u);
            std::memcpy(ids.data(), payload.data(), ids.size() * 4u);
            (void)eval_prompt_logprobs_body(ids, h.aux0, nullptr);  // fails alike on rank 0
            return Status::Ok();
        }
        case TpCmdKind::DebugGen: {
            NcDebugOptions opts{};
            std::memcpy(&opts, payload.data(), sizeof(opts));
            std::vector<int32_t> ids((payload.size() - sizeof(opts)) / 4u);
            std::memcpy(ids.data(), payload.data() + sizeof(opts), ids.size() * 4u);
            (void)debug_generate_body(ids, opts, nullptr);  // fails alike on rank 0
            return Status::Ok();
        }
        case TpCmdKind::SetAbFlags:
            if (cfg.spec.mode == SpecMode::SuffixOnly) {
                suffix_only_on.store(h.aux0 != 0u, std::memory_order_release);
                mtp_on.store(false, std::memory_order_release);
            } else {
                mtp_on.store((h.aux0 != 0u) && w->has_mtp(), std::memory_order_release);
                suffix_only_on.store(false, std::memory_order_release);
            }
            return Status::Ok();
        }
        return bad("unknown");
    }

    // Rank 1 thread: replays rank 0's commands until Stop, a local stop(), or a fatal error. The engine is not ready
    // afterwards.
    void tp_follower_loop() {
        const TpLimits       lim{cfg.max_model_len, pool->num_slots(), mc.vocab_size,
                           static_cast<uint32_t>(sizeof(NcDebugOptions))};
        MtpDeferState        defer{};
        std::vector<uint8_t> failed(lim.num_slots, 0u);
        Status               st = Status::Ok();
        while (!stop_flag.load(std::memory_order_acquire)) {
            TpHeader h{};
            st = tp_bcast(&h, sizeof(h));
            if (!st.ok()) break;
            if (!tp_header_ok(h, lim)) {
                st = Status::Err(ErrorCode::FormatError, "nemochonk tp: malformed command header");
                break;
            }
            if (static_cast<TpCmdKind>(h.kind) == TpCmdKind::Stop) {
                tp_stopped.store(true, std::memory_order_release);
                return;
            }
            std::vector<uint8_t> payload(h.payload_len);
            if (!payload.empty()) {
                st = tp_bcast(payload.data(), payload.size());
                if (!st.ok()) break;
            }
            std::lock_guard<std::mutex> ex(exec_mu);
            st = tp_execute(h, payload, lim, &defer, &failed);
            if (!st.ok()) break;
        }
        tp_dead.store(true, std::memory_order_release);
        std::fprintf(stderr, "[nemochonk rank %u] follower stopped: %s\n", tp_rank,
                     st.ok() ? "local stop() before rank 0" : st.message.c_str());
        std::fflush(stderr);
    }

    // Rank 0 / TP=1 worker exit: rejects further submits, tells rank 1 to leave, and ends everything still queued.
    void finish_worker() {
        {
            std::lock_guard<std::mutex> ex(exec_mu);
            if (tp_leader() && tp_send(TpCmdKind::Stop).ok()) tp_stopped.store(true, std::memory_order_release);
        }
        std::deque<PendingReq> left;
        {
            std::lock_guard<std::mutex> lk(mu);
            worker_done       = true;
            requests_running_ = 0u;
            left.swap(queue);
        }
        const bool dead = tp_dead.load(std::memory_order_acquire);
        for (PendingReq& item : left) {
            if (dead) {
                emit_error(item.cb, kTpDeadMsg);
                continue;
            }
            const auto now = Clock::now();
            emit_cancelled(item.cb, RequestMetrics{}, static_cast<uint32_t>(item.req.prompt_tokens.size()), 0u, now, now);
        }
    }

    bool worker_must_exit() const noexcept {
        return stop_flag.load(std::memory_order_acquire) || tp_dead.load(std::memory_order_acquire);
    }

    // Blocks until there is work or the worker has to exit. An idle TP leader sends heartbeats meanwhile: rank 1 treats a
    // silent control channel as a dead one.
    void wait_for_work() {
        std::unique_lock<std::mutex> lk(mu);
        const auto ready = [&] { return worker_must_exit() || !queue.empty(); };
        if (!tp_leader()) {
            cv.wait(lk, ready);
            return;
        }
        while (!cv.wait_for(lk, kTpHeartbeat, ready)) {
            lk.unlock();
            {
                std::lock_guard<std::mutex> ex(exec_mu);
                (void)tp_send(TpCmdKind::Noop);
            }
            lk.lock();
        }
    }

    // Rank 0 worker thread (or Rank 1 TP follower thread)
    void worker_loop() {
        if (tp_follower()) {
            tp_follower_loop();
            return;
        }

        // Rank 0 (or TP=1) scheduler loop: continuous batching when enabled and >1 slot configured.
        if (cont_batch_on && pool->num_slots() > 1u) {
            struct ActiveSeq {
                GenerationRequest                        req;
                TokenCallback                            cb;
                uint32_t                                 slot            = 0;
                uint32_t                                 pos             = 0;
                uint32_t                                 max_new         = 0;
                uint32_t                                 generated       = 0;
                int32_t                                  cur_tok         = 0;
                uint64_t                                 rng_state       = 0;
                bool                                     is_greedy       = false;
                bool                                     use_mtp         = false;
                bool                                     use_sampled_mtp = false;
                bool                                                mtp_kv_valid        = false;
                uint32_t                                            cc_last_proposed    = 0;
                uint32_t                                            morph_last_proposed = 0;
                std::unique_ptr<armature::SuffixAutomaton>          cc_drafter;
                std::vector<int32_t>                                all_tokens;
                NcThinkGuard                                        think_guard{};
                armature::cache::MtpAcceptanceEma                   mtp_ema{};
                std::vector<int32_t>                                drafts;
                NcDraftLaw                                          draft_law;
                armature::cache::SampledWindow                      sampled_win{armature::cache::SampledWindowConfig::nemochonk()};
                Clock::time_point                                   t_first{};
                RequestMetrics                                      rmet{};
            };

            const uint32_t max_batch = std::min<uint32_t>(pool->num_slots(),
                                                          std::min<uint32_t>(kNcGemvMaxRows, logits_cap));
            std::vector<ActiveSeq> active;
            MtpDeferState          cb_mtp_defer{};
            active.reserve(max_batch);

            auto release_slot = [&](uint32_t slot) {
                if (tp_leader()) (void)tp_send(TpCmdKind::CbRelease, nullptr, 0u, slot);
                pool->free_slot(slot);
            };

            auto emit_seq_tok = [&](ActiveSeq& s, int32_t tok, bool* stopped) {
                ++s.generated;
                if (morph_active_for_slot(s.slot)) s.all_tokens.push_back(tok);
                s.think_guard.observe(tok);
                s.rmet.reasoning_tokens = s.think_guard.reasoning;
                const bool hit_stop = is_stop_token(tok, s.req.sampling, s.generated);
                const bool hit_len  = (!hit_stop && s.generated >= s.max_new);
                *stopped = hit_stop || hit_len;
                {
                    std::lock_guard<std::mutex> lk(mu);
                    gen_tokens_total_ += 1u;
                    if (*stopped && requests_running_ > 0u) --requests_running_;
                }
                if (*stopped) morph_publish_completed(s.all_tokens);
                if (s.cb) {
                    TokenStreamEvent ev{};
                    ev.token_ids.push_back(tok);
                    if (*stopped) {
                        ev.finish_reason         = hit_stop ? FinishReason::Stop : FinishReason::Length;
                        s.rmet.completion_tokens = s.generated;
                        s.rmet.decode_ms =
                            std::chrono::duration<double, std::milli>(Clock::now() - s.t_first).count();
                        ev.metrics = s.rmet;
                    }
                    s.cb(ev);
                }
            };

            // Step boundary: finish cancelled sequences and free their slots (CbRelease keeps rank 1 in lockstep).
            auto sweep_cancelled = [&]() {
                size_t w = 0;
                for (size_t i = 0; i < active.size(); ++i) {
                    ActiveSeq& s = active[i];
                    if (cancel_requested(s.req)) {
                        if (cb_mtp_defer.slot == s.slot) cb_mtp_defer.reset();
                        release_slot(s.slot);
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            if (requests_running_ > 0u) --requests_running_;
                        }
                        emit_cancelled(s.cb, s.rmet, s.rmet.prompt_tokens, s.generated, s.t_first, s.t_first);
                        continue;
                    }
                    if (w != i) active[w] = std::move(active[i]);
                    ++w;
                }
                active.resize(w);
            };

            while (true) {
                if (worker_must_exit()) {
                    // No step is in flight here, so rank 1 sees the releases and then Stop (finish_worker) in order.
                    const bool dead = tp_dead.load(std::memory_order_acquire);
                    {
                        std::lock_guard<std::mutex> ex(exec_mu);
                        for (const ActiveSeq& s : active) release_slot(s.slot);
                    }
                    for (const ActiveSeq& s : active) {
                        if (dead) emit_error(s.cb, kTpDeadMsg);
                        else emit_cancelled(s.cb, s.rmet, s.rmet.prompt_tokens, s.generated, s.t_first, s.t_first);
                    }
                    active.clear();
                    finish_worker();
                    return;
                }
                std::vector<PendingReq> incoming;
                if (active.empty()) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        requests_running_ = 0u;
                    }
                    wait_for_work();
                    if (worker_must_exit()) continue;
                }
                {
                    std::lock_guard<std::mutex> lk(mu);
                    while (active.size() + incoming.size() < max_batch && !queue.empty()) {
                        incoming.push_back(std::move(queue.front()));
                        queue.pop_front();
                    }
                    requests_running_ = static_cast<uint32_t>(active.size() + incoming.size());
                }

                std::lock_guard<std::mutex> ex(exec_mu);

                // 0. Requests cancelled while decoding or still queued leave before any GPU work.
                sweep_cancelled();
                std::erase_if(incoming, [&](PendingReq& item) {
                    if (!cancel_requested(item.req)) return false;
                    const auto now = Clock::now();
                    emit_cancelled(item.cb, RequestMetrics{}, static_cast<uint32_t>(item.req.prompt_tokens.size()), 0u,
                                   now, now);
                    return true;
                });

                // 1. Admit newly queued requests (prefill immediately so they join the active batch)
                if (!incoming.empty()) {
                    const bool multi_after = (active.size() + incoming.size()) > 1u;
                    if (multi_after) {
                        cb_mtp_defer.reset();
                        for (auto& s : active) {
                            s.drafts.clear();
                            s.draft_law.clear();
                            s.mtp_kv_valid        = false;
                            s.cc_last_proposed    = 0u;
                            s.morph_last_proposed = 0u;
                        }
                    }
                    // When >= 2 incoming requests arrive together, prefill them in ONE ragged batch!
                    if (incoming.size() > 1u && incoming.size() <= logits_cap && incoming.size() <= kNcMaxBatchSeqs) {
                        struct BatchAdmitEntry {
                            PendingReq item;
                            uint32_t   slot      = 0;
                            uint32_t   P         = 0;
                            uint32_t   max_new   = 0;
                            bool       is_greedy = false;
                            uint64_t   rng_state = 0;
                            Clock::time_point t_start;
                        };
                        std::vector<BatchAdmitEntry> entries;
                        entries.reserve(incoming.size());
                        for (auto& item : incoming) {
                            const auto   t_start = Clock::now();
                            const Status vst     = nc_validate_prompt_tokens(item.req.prompt_tokens, mc.vocab_size,
                                                                             cfg.max_model_len,
                                                                             /*allow_exact_max=*/false, "nemochonk");
                            if (!vst.ok()) {
                                if (item.cb) {
                                    TokenStreamEvent ev{};
                                    ev.finish_reason = FinishReason::Error;
                                    ev.error_message = vst.message;
                                    item.cb(ev);
                                }
                                continue;
                            }
                            uint32_t slot = 0;
                            const Status st_slot = pool->acquire_any_slot(&slot);
                            if (!st_slot.ok()) {
                                if (item.cb) {
                                    TokenStreamEvent ev{};
                                    ev.finish_reason = FinishReason::Error;
                                    ev.error_message = st_slot.message;
                                    item.cb(ev);
                                }
                                continue;
                            }
                            BatchAdmitEntry e{};
                            e.P         = static_cast<uint32_t>(item.req.prompt_tokens.size());
                            e.max_new   = std::min<uint32_t>(item.req.sampling.max_tokens, cfg.max_model_len - e.P);
                            e.is_greedy = (item.req.sampling.temperature <= 0.0f) &&
                                          item.req.sampling.logit_bias.empty() && !think_guarded(item.req.sampling);
                            e.rng_state = armature::resolve_request_seed(item.req.sampling, item.req.request_id);
                            e.slot      = slot;
                            e.t_start   = t_start;
                            e.item      = std::move(item);
                            entries.push_back(std::move(e));
                        }
                        if (!entries.empty()) {
                            const uint32_t B = static_cast<uint32_t>(entries.size());
                            bool all_g = true;
                            uint32_t              b_slots[kNcMaxBatchSeqs]{};
                            uint32_t              b_lens[kNcMaxBatchSeqs]{};
                            const int32_t*        b_ptrs[kNcMaxBatchSeqs]{};
                            const SamplingParams* b_sps[kNcMaxBatchSeqs]{};
                            uint64_t              b_rngs[kNcMaxBatchSeqs]{};
                            int32_t               b_first[kNcMaxBatchSeqs]{};
                            const std::atomic<bool>* b_cancel[kNcMaxBatchSeqs]{};
                            uint64_t              cancelled = 0u;
                            uint64_t              tot_toks = 0u;
                            for (uint32_t i = 0; i < B; ++i) {
                                b_slots[i] = entries[i].slot;
                                b_lens[i]  = entries[i].P;
                                b_ptrs[i]  = entries[i].item.req.prompt_tokens.data();
                                b_sps[i]   = &entries[i].item.req.sampling;
                                b_rngs[i]  = entries[i].rng_state;
                                b_cancel[i] = entries[i].item.req.cancel_flag.get();
                                all_g      = all_g && entries[i].is_greedy;
                                tot_toks  += entries[i].P;
                            }
                            Status st_bp = Status::Ok();
                            if (tp_leader()) {
                                TpCbAdmitBatchHeaderWire hdr{};
                                hdr.count      = B;
                                hdr.all_greedy = all_g ? 1u : 0u;
                                const size_t payload_sz =
                                    sizeof(hdr) + size_t(B) * sizeof(TpCbAdmitBatchItemWire) + tot_toks * 4u;
                                std::vector<uint8_t> payload(payload_sz);
                                size_t off = 0u;
                                std::memcpy(payload.data() + off, &hdr, sizeof(hdr));
                                off += sizeof(hdr);
                                for (uint32_t i = 0; i < B; ++i) {
                                    TpCbAdmitBatchItemWire it{b_slots[i], b_lens[i]};
                                    std::memcpy(payload.data() + off, &it, sizeof(it));
                                    off += sizeof(it);
                                }
                                for (uint32_t i = 0; i < B; ++i) {
                                    std::memcpy(payload.data() + off, b_ptrs[i], uint64_t(b_lens[i]) * 4u);
                                    off += uint64_t(b_lens[i]) * 4u;
                                }
                                st_bp = tp_send(TpCmdKind::CbAdmitBatch, payload.data(), payload.size());
                            }
                            if (st_bp.ok()) {
                                st_bp = cb_prefill_batch(b_slots, b_ptrs, b_lens, B, all_g, b_sps, b_rngs, b_first,
                                                         b_cancel, &cancelled);
                            }
                            const auto t_first = Clock::now();
                            if (!st_bp.ok()) {
                                for (uint32_t i = 0; i < B; ++i) {
                                    release_slot(entries[i].slot);
                                    if (entries[i].item.cb) {
                                        TokenStreamEvent ev{};
                                        ev.finish_reason = FinishReason::Error;
                                        ev.error_message = st_bp.message;
                                        entries[i].item.cb(ev);
                                    }
                                }
                            } else {
                                for (uint32_t i = 0; i < B; ++i) {
                                    if ((cancelled >> i) & 1u) tot_toks -= entries[i].P;
                                }
                                {
                                    std::lock_guard<std::mutex> lk(mu);
                                    prompt_tokens_total_ += tot_toks;
                                }
                                for (uint32_t i = 0; i < B; ++i) {
                                    if ((cancelled >> i) & 1u) {
                                        release_slot(entries[i].slot);
                                        emit_cancelled(entries[i].item.cb, RequestMetrics{}, entries[i].P, 0u,
                                                       entries[i].t_start, t_first);
                                        continue;
                                    }
                                    ActiveSeq seq{};
                                    seq.req                = std::move(entries[i].item.req);
                                    seq.cb                 = std::move(entries[i].item.cb);
                                    seq.slot               = entries[i].slot;
                                    seq.pos                = entries[i].P;
                                    seq.max_new            = entries[i].max_new;
                                    seq.generated          = 0;
                                    seq.cur_tok            = b_first[i];
                                    seq.rng_state          = b_rngs[i];
                                    seq.is_greedy          = entries[i].is_greedy;
                                    seq.use_mtp            = false;
                                    seq.mtp_kv_valid       = false;
                                    seq.t_first            = t_first;
                                    seq.think_guard        = make_think_guard(seq.req.prompt_tokens.data(), entries[i].P,
                                                                              seq.req.sampling, seq.max_new);
                                    seq.rmet.prompt_tokens = entries[i].P;
                                    seq.rmet.prompt_ms =
                                        std::chrono::duration<double, std::milli>(t_first - entries[i].t_start).count();
                                    morph_admit_slot(seq.slot,
                                                     std::span<const int32_t>(seq.req.prompt_tokens.data(), entries[i].P),
                                                     &seq.req.sampling);
                                    if (morph_active_for_slot(seq.slot)) {
                                        seq.all_tokens.reserve(entries[i].P + std::min<uint32_t>(seq.max_new, 4096u));
                                        seq.all_tokens.insert(seq.all_tokens.end(), seq.req.prompt_tokens.begin(),
                                                              seq.req.prompt_tokens.end());
                                    }
                                    if (seq.max_new == 0u) {
                                        if (seq.cb) {
                                            TokenStreamEvent ev{};
                                            ev.finish_reason = FinishReason::Length;
                                            ev.metrics       = seq.rmet;
                                            seq.cb(ev);
                                        }
                                        morph_publish_completed(seq.all_tokens);
                                        release_slot(seq.slot);
                                        continue;
                                    }
                                    bool stopped = false;
                                    emit_seq_tok(seq, b_first[i], &stopped);
                                    morph_observe_and_ingest_one(seq.slot, b_first[i], seq.is_greedy);
                                    if (stopped || seq.pos >= cfg.max_model_len) {
                                        morph_publish_completed(seq.all_tokens);
                                        release_slot(seq.slot);
                                        continue;
                                    }
                                    active.push_back(std::move(seq));
                                }
                            }
                        }
                        incoming.clear();
                    }
                    for (auto& item : incoming) {
                        const auto   t_start = Clock::now();
                        const Status vst     = nc_validate_prompt_tokens(item.req.prompt_tokens, mc.vocab_size,
                                                                         cfg.max_model_len, /*allow_exact_max=*/false,
                                                                         "nemochonk");
                        if (!vst.ok()) {
                            if (item.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Error;
                                ev.error_message = vst.message;
                                item.cb(ev);
                            }
                            continue;
                        }
                        uint32_t slot = 0;
                        const Status st_slot = pool->acquire_any_slot(&slot);
                        if (!st_slot.ok()) {
                            if (item.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Error;
                                ev.error_message = st_slot.message;
                                item.cb(ev);
                            }
                            continue;
                        }
                        const uint32_t P                 = static_cast<uint32_t>(item.req.prompt_tokens.size());
                        const uint32_t max_new           = std::min<uint32_t>(item.req.sampling.max_tokens,
                                                                              cfg.max_model_len - P);
                        const bool     is_greedy         = (item.req.sampling.temperature <= 0.0f) &&
                                                           item.req.sampling.logit_bias.empty() &&
                                                           !think_guarded(item.req.sampling);
                        const bool     admit_greedy_spec = (!multi_after) && (mtp_on || suffix_only_on) && is_greedy &&
                                                           (mtp_depth > 0u) && (max_new > 1u);
                        const bool     admit_greedy_mtp  = (!multi_after) && mtp_on && is_greedy && (mtp_depth > 0u) &&
                                                           (max_new > 1u);
                        const bool     admit_sampled_mtp = (!multi_after) && mtp_on && !is_greedy &&
                                                           (item.req.sampling.temperature > 0.0f) && sampled_mtp_on &&
                                                           (mtp_depth > 0u) && (max_new > 1u);
                        const bool     admit_mtp         = admit_greedy_mtp || admit_sampled_mtp;
                        const bool     use_morph         = morph_active_for_slot(slot);
                        uint64_t rng_state = armature::resolve_request_seed(item.req.sampling, item.req.request_id);

                        morph_admit_slot(slot, std::span<const int32_t>(item.req.prompt_tokens.data(), P),
                                         &item.req.sampling);

                        Status st_pf = Status::Ok();
                        if (tp_leader()) {
                            TpCbAdmitWire aw{};
                            aw.slot      = slot;
                            aw.n_prompt  = P;
                            aw.max_new   = max_new;
                            aw.is_greedy = is_greedy ? 1u : 0u;
                            aw.use_mtp   = admit_mtp ? 1u : 0u;
                            std::vector<uint8_t> payload(sizeof(aw) + uint64_t(P) * 4u);
                            std::memcpy(payload.data(), &aw, sizeof(aw));
                            std::memcpy(payload.data() + sizeof(aw), item.req.prompt_tokens.data(), uint64_t(P) * 4u);
                            st_pf = tp_send(TpCmdKind::CbAdmit, payload.data(), payload.size());
                        }

                        int32_t                                  first_tok           = 0;
                        uint32_t                                 morph_last_proposed = 0u;
                        std::vector<int32_t>                     drafts;
                        NcDraftLaw                               draft_law;
                        armature::cache::SampledWindow           sampled_win(make_nc_sampled_window_cfg(mtp_depth));
                        bool                                     ingested_first_tok  = false;
                        NcCancelPoll                             cancel{item.req.cancel_flag.get(), false};

                        if (!tp && admit_greedy_mtp && use_morph) {
                            cb_mtp_defer.reset();
                            uint32_t last_pos0      = 0u;
                            uint32_t last_chunk_len = P;
                            st_pf = prefill_trunk_slot(slot, item.req.prompt_tokens.data(), P, /*is_greedy=*/true,
                                                       /*use_mtp=*/true, &item.req.sampling, &rng_state, &first_tok,
                                                       &last_pos0, &last_chunk_len, &cancel);
                            if (st_pf.ok() && !cancel.cancelled) {
                                morph_observe_and_ingest_one(slot, first_tok, /*is_greedy=*/true);
                                ingested_first_tok = true;
                                std::vector<int32_t> mtp_toks(last_chunk_len);
                                for (uint32_t i = 0; i + 1u < last_chunk_len; ++i) {
                                    mtp_toks[i] = item.req.prompt_tokens[last_pos0 + i + 1u];
                                }
                                mtp_toks[last_chunk_len - 1u] = first_tok;
                                const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - 1u);
                                const uint32_t k_cap =
                                    (P + k_want < cfg.max_model_len)
                                        ? k_want
                                        : ((P + 1u < cfg.max_model_len) ? (cfg.max_model_len - P - 1u) : 0u);
                                int32_t        morph_buf[kNcMtpMaxDepth]{};
                                const uint32_t morph_n = morph_propose(slot, morph_buf, k_cap);
                                if (morph_n > 0u) {
                                    st_pf = stage_or_flush_mtp_defer(&cb_mtp_defer, slot, last_pos0, mtp_toks.data(),
                                                                     last_chunk_len, /*flush_now=*/false, 0u, nullptr);
                                    drafts.assign(morph_buf, morph_buf + morph_n);
                                    morph_last_proposed = morph_n;
                                    if (profile_on) {
                                        ++prof_cc_bypass_steps;
                                        ++prof_morph_bypass_steps;
                                    }
                                } else {
                                    st_pf = run_mtp_step(slot, last_pos0, mtp_toks.data(), last_chunk_len, k_want,
                                                         &drafts);
                                }
                            }
                        } else if (st_pf.ok()) {
                            st_pf = cb_prefill_slot(slot, item.req.prompt_tokens.data(), P, max_new, is_greedy,
                                                    admit_mtp, &item.req.sampling, &sampled_win, &rng_state,
                                                    &first_tok, &drafts, &draft_law, &cancel);
                        }
                        if (!st_pf.ok()) {
                            cb_mtp_defer.reset();
                            release_slot(slot);
                            if (item.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Error;
                                ev.error_message = st_pf.message;
                                item.cb(ev);
                            }
                            continue;
                        }

                        const auto t_first = Clock::now();
                        if (cancel.cancelled) {
                            cb_mtp_defer.reset();
                            release_slot(slot);
                            emit_cancelled(item.cb, RequestMetrics{}, P, 0u, t_start, t_first);
                            continue;
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            prompt_tokens_total_ += P;
                        }

                        if (!ingested_first_tok && max_new > 0u) {
                            morph_observe_and_ingest_one(slot, first_tok, is_greedy);
                            ingested_first_tok = true;
                        }
                        if (admit_greedy_spec && use_morph && morph_last_proposed == 0u && (tp || suffix_only_on)) {
                            cb_mtp_defer.reset();
                            const uint32_t k_want = std::min<uint32_t>(mtp_depth, max_new - 1u);
                            const uint32_t k_cap =
                                (P + k_want < cfg.max_model_len)
                                    ? k_want
                                    : ((P + 1u < cfg.max_model_len) ? (cfg.max_model_len - P - 1u) : 0u);
                            int32_t        morph_buf[kNcMtpMaxDepth]{};
                            const uint32_t morph_n = morph_propose(slot, morph_buf, k_cap);
                            if (morph_n > 0u) {
                                drafts.assign(morph_buf, morph_buf + morph_n);
                                morph_last_proposed = morph_n;
                                if (profile_on) {
                                    ++prof_cc_bypass_steps;
                                    ++prof_morph_bypass_steps;
                                }
                            }
                        }

                        ActiveSeq seq{};
                        seq.req                 = std::move(item.req);
                        seq.cb                  = std::move(item.cb);
                        seq.slot                = slot;
                        seq.pos                 = P;
                        seq.max_new             = max_new;
                        seq.generated           = 0;
                        seq.cur_tok             = first_tok;
                        seq.rng_state           = rng_state;
                        seq.is_greedy           = is_greedy;
                        seq.use_mtp             = admit_mtp;
                        seq.use_sampled_mtp     = admit_sampled_mtp;
                        seq.mtp_kv_valid        = admit_mtp;
                        seq.morph_last_proposed = morph_last_proposed;
                        seq.drafts              = std::move(drafts);
                        seq.draft_law           = std::move(draft_law);
                        seq.sampled_win         = std::move(sampled_win);
                        seq.t_first             = t_first;
                        seq.think_guard = make_think_guard(seq.req.prompt_tokens.data(), P, seq.req.sampling, max_new);
                        seq.rmet.prompt_tokens = P;
                        seq.rmet.prompt_ms =
                            std::chrono::duration<double, std::milli>(t_first - t_start).count();
                        if (use_morph) {
                            seq.all_tokens.reserve(P + std::min<uint32_t>(max_new, 4096u));
                            seq.all_tokens.insert(seq.all_tokens.end(), seq.req.prompt_tokens.begin(),
                                                  seq.req.prompt_tokens.end());
                        } else if (admit_greedy_mtp && context_copy_on) {
                            cb_mtp_defer.reset();
                            seq.cc_drafter =
                                make_nc_mtp_bypass_drafter(token_recycler_on, mtp_depth, &seq.req.sampling);
                            seq.cc_drafter->ingest(seq.req.prompt_tokens.data(), P);
                            seq.cc_drafter->ingest(&first_tok, 1u);
                        }

                        if (max_new == 0u) {
                            if (seq.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Length;
                                ev.metrics       = seq.rmet;
                                seq.cb(ev);
                            }
                            morph_publish_completed(seq.all_tokens);
                            release_slot(slot);
                            continue;
                        }

                        bool stopped = false;
                        emit_seq_tok(seq, first_tok, &stopped);
                        if (stopped || seq.pos >= cfg.max_model_len) {
                            cb_mtp_defer.reset();
                            release_slot(slot);
                            if (!stopped) morph_publish_completed(seq.all_tokens);
                            continue;
                        }
                        active.push_back(std::move(seq));
                    }
                }

                sweep_cancelled();  // a prefill above may have taken seconds
                if (active.empty()) {
                    std::lock_guard<std::mutex> lk(mu);
                    requests_running_ = 0u;
                    continue;
                }

                // 2. Single-sequence fast path: greedy T=0 verify (MTP3 + MorphSpecDrafter, or SuffixOnly MorphSpec)
                //    OR SampledWindow T>0 verify when active.size() == 1.
                if (active.size() == 1u && active[0].is_greedy && !active[0].drafts.empty() &&
                    ((active[0].use_mtp && active[0].mtp_kv_valid) || suffix_only_on)) {
                    ActiveSeq& s         = active[0];
                    const bool use_morph = morph_active_for_slot(s.slot);
                    const uint32_t K = std::min<uint32_t>(
                        static_cast<uint32_t>(s.drafts.size()),
                        std::min<uint32_t>(mtp_depth, cfg.max_model_len - s.pos - 1u));
                    if (K > 0u) {
                        if (tp_leader()) {
                            TpCbSingleMtpWire mw{};
                            mw.slot        = s.slot;
                            mw.cur_pos     = s.pos;
                            mw.cur_tok     = s.cur_tok;
                            mw.k_draft     = K;
                            mw.max_new_rem = s.max_new - s.generated;
                            for (uint32_t j = 0; j < K; ++j) mw.drafts[j] = s.drafts[j];
                            if (!tp_send(TpCmdKind::CbSingleMtp, &mw, sizeof(mw)).ok()) continue;
                        }
                        int32_t vtoks[1 + kNcMtpMaxDepth];
                        vtoks[0] = s.cur_tok;
                        for (uint32_t j = 0; j < K; ++j) vtoks[1u + j] = s.drafts[j];
                        const uint32_t       R = 1u + K;
                        std::vector<int32_t> greedy_out;
                        const Status st_v = execute_trunk_step(s.slot, s.pos, vtoks, R, /*verify=*/true,
                                                               /*all_logits=*/true, /*greedy_only=*/true,
                                                               /*force_exact=*/true, &greedy_out);
                        if (!st_v.ok()) {
                            if (tp_leader()) {
                                uint32_t failed_wire = kTpStepFailed;
                                (void)tp_bcast(&failed_wire, sizeof(failed_wire));
                            }
                            if (s.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Error;
                                ev.error_message = st_v.message;
                                s.cb(ev);
                            }
                            cb_mtp_defer.reset();
                            release_slot(s.slot);
                            active.clear();
                            {
                                std::lock_guard<std::mutex> lk(mu);
                                requests_running_ = 0u;
                            }
                            continue;
                        }
                        uint32_t matched = 0;
                        while (matched < K && greedy_out[matched] == s.drafts[matched]) ++matched;
                        const uint32_t accepted_rows = 1u + matched;
                        pool->accept_spec(s.slot, s.pos + accepted_rows, accepted_rows);
                        s.mtp_ema.observe(K, matched);
                        if (use_morph) {
                            auto&          m          = slot_morph_drafters[s.slot];
                            const uint64_t valid_mask = nc_valid_verify_row_mask(greedy_out, R);
                            m.observe_verify_greedy(std::span<const int32_t>(s.drafts.data(), K),
                                                    std::span<const int32_t>(greedy_out.data(), R), matched,
                                                    valid_mask);
                            if (s.morph_last_proposed > 0u) {
                                m.record_outcome(std::min<uint32_t>(s.morph_last_proposed, K), matched);
                                s.morph_last_proposed = 0u;
                            }
                        } else if (s.cc_drafter && s.cc_last_proposed > 0u) {
                            s.cc_drafter->record_outcome(std::min<uint32_t>(s.cc_last_proposed, K), matched);
                            s.cc_last_proposed = 0u;
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            nc_record_spec_verify(&s.rmet, &spec_drafts_total_, &spec_proposed_total_,
                                                  &spec_accepted_total_, K,
                                                  delivered_drafts(greedy_out.data(), matched, s.generated, s.max_new,
                                                                   s.req.sampling));
                        }
                        bool     stopped       = false;
                        uint32_t emitted_count = 0u;
                        for (uint32_t j = 0; j < accepted_rows && !stopped; ++j) {
                            emit_seq_tok(s, greedy_out[j], &stopped);
                            ++emitted_count;
                        }
                        if (use_morph && emitted_count > 0u) {
                            slot_morph_drafters[s.slot].ingest_committed(
                                std::span<const int32_t>(greedy_out.data(), emitted_count));
                        } else if (s.cc_drafter && emitted_count > 0u) {
                            s.cc_drafter->ingest(greedy_out.data(), emitted_count);
                        }
                        const uint32_t mtp_pos0 = s.pos;
                        s.pos += accepted_rows;
                        s.cur_tok = greedy_out[accepted_rows - 1u];
                        const uint32_t next_k =
                            (!stopped && s.pos < cfg.max_model_len)
                                ? mtp_draft_k(s.mtp_ema, std::min<uint32_t>(mtp_depth, s.max_new - s.generated))
                                : 0u;
                        const uint32_t next_k_cap =
                            (s.pos + next_k < cfg.max_model_len)
                                ? next_k
                                : ((s.pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - s.pos - 1u) : 0u);
                        int32_t  draft_buf[kNcMtpMaxDepth]{};
                        uint32_t bypass_n   = 0u;
                        bool     used_morph = false;
                        if (next_k > 0u && next_k_cap > 0u) {
                            if (use_morph) {
                                bypass_n   = morph_propose(s.slot, draft_buf, next_k_cap);
                                used_morph = (bypass_n > 0u);
                            } else if (s.cc_drafter && context_copy_on) {
                                bypass_n = s.cc_drafter->propose(draft_buf, next_k_cap);
                            }
                        }
                        const bool has_neural_mtp = s.use_mtp && mtp_on;
                        const uint32_t soft_cap = mtp_defer_soft_cap();
                        const bool     can_defer_only =
                            has_neural_mtp && (bypass_n > 0u) && mtp_defer_h_buf.valid() && (soft_cap > 0u) &&
                            (cb_mtp_defer.count == 0u ||
                             (cb_mtp_defer.slot == s.slot && cb_mtp_defer.pos0 + cb_mtp_defer.count == mtp_pos0)) &&
                            (cb_mtp_defer.count + accepted_rows <= soft_cap);
                        uint32_t nk_wire = has_neural_mtp ? next_k : 0u;
                        if (has_neural_mtp && next_k > 0u && bypass_n > 0u) {
                            nk_wire = can_defer_only ? kCbMtpDeferBit : kCbMtpCatchupBit;
                        }
                        if (tp_leader() && !tp_bcast(&nk_wire, sizeof(nk_wire)).ok()) {
                            if (stopped) {  // already finished; otherwise the loop top reports the dead link
                                release_slot(s.slot);
                                active.clear();
                            }
                            continue;
                        }
                        if (next_k > 0u) {
                            Status st_m = Status::Ok();
                            if (bypass_n > 0u) {
                                if (has_neural_mtp) {
                                    st_m = stage_or_flush_mtp_defer(&cb_mtp_defer, s.slot, mtp_pos0, greedy_out.data(),
                                                                    accepted_rows, /*flush_now=*/!can_defer_only, 0u,
                                                                    nullptr);
                                }
                                s.drafts.assign(draft_buf, draft_buf + bypass_n);
                                if (used_morph) {
                                    s.morph_last_proposed = bypass_n;
                                    if (profile_on) ++prof_morph_bypass_steps;
                                } else {
                                    s.cc_last_proposed = bypass_n;
                                }
                                if (profile_on) ++prof_cc_bypass_steps;
                            } else if (has_neural_mtp) {
                                st_m = stage_or_flush_mtp_defer(&cb_mtp_defer, s.slot, mtp_pos0, greedy_out.data(),
                                                                accepted_rows, /*flush_now=*/true, next_k, &s.drafts);
                            } else {
                                s.drafts.clear();
                            }
                            if (!st_m.ok()) {
                                cb_mtp_defer.reset();
                                if (s.cb) {
                                    TokenStreamEvent ev{};
                                    ev.finish_reason = FinishReason::Error;
                                    ev.error_message = st_m.message;
                                    s.cb(ev);
                                }
                                release_slot(s.slot);
                                active.clear();
                            }
                        } else {
                            cb_mtp_defer.reset();
                            release_slot(s.slot);
                            active.clear();
                        }
                        if (active.empty()) {
                            std::lock_guard<std::mutex> lk(mu);
                            requests_running_ = 0u;
                        }
                        continue;
                    }
                }

                if (active.size() == 1u && active[0].use_sampled_mtp && active[0].mtp_kv_valid) {
                    ActiveSeq&     s   = active[0];
                    const uint32_t rem = (cfg.max_model_len > s.pos + 1u) ? (cfg.max_model_len - s.pos - 1u) : 0u;
                    const uint32_t K   = std::min<uint32_t>(static_cast<uint32_t>(s.drafts.size()),
                                                            std::min<uint32_t>(mtp_depth, rem));
                    const auto     t_round0  = Clock::now();
                    const bool     is_verify = (K > 0u);
                    const uint32_t nrows     = 1u + K;

                    if (tp_leader()) {
                        TpCbSingleMtpWire mw{};
                        mw.slot        = s.slot;
                        mw.cur_pos     = s.pos;
                        mw.cur_tok     = s.cur_tok;
                        mw.k_draft     = K;
                        mw.max_new_rem = s.max_new - s.generated;
                        for (uint32_t j = 0; j < K; ++j) mw.drafts[j] = s.drafts[j];
                        if (!tp_send(TpCmdKind::CbSingleSampledMtp, &mw, sizeof(mw)).ok()) continue;
                    }

                    int32_t vtoks[1 + kNcMtpMaxDepth];
                    vtoks[0] = s.cur_tok;
                    for (uint32_t j = 0; j < K; ++j) vtoks[1u + j] = s.drafts[j];
                    std::vector<float> full_logits;
                    Status st_v = execute_trunk_step(s.slot, s.pos, vtoks, nrows, /*verify=*/is_verify,
                                                     /*all_logits=*/is_verify, /*greedy_only=*/false,
                                                     /*force_exact=*/true, nullptr);
                    if (st_v.ok()) st_v = gather_logits_host(nrows, &full_logits);
                    if (!st_v.ok()) {
                        if (tp_leader()) {
                            TpSampledVerifyWire failed_wire{};
                            failed_wire.matched = kTpStepFailed;
                            (void)tp_bcast(&failed_wire, sizeof(failed_wire));
                        }
                        if (s.cb) {
                            TokenStreamEvent ev{};
                            ev.finish_reason = FinishReason::Error;
                            ev.error_message = st_v.message;
                            s.cb(ev);
                        }
                        release_slot(s.slot);
                        active.clear();
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            requests_running_ = 0u;
                        }
                        continue;
                    }

                    TpSampledVerifyWire vw{};
                    if (K > 0u) {
                        const bool   zero_top_p = s.sampled_win.config().zero_top_p_keeps_one;
                        uint32_t     matched    = 0;
                        NcThinkGuard row_guard  = s.think_guard;
                        matched = nc_verify_sampled(
                            std::span<const int32_t>(s.drafts.data(), K), s.draft_law, s.req.sampling, zero_top_p,
                            gumbel_keyed_on, &s.rng_state, uint64_t(s.pos) + 1u, dist_scratch, vw.emitted,
                            [&](uint32_t j) {
                                const std::span<float> row_j(full_logits.data() + uint64_t(j) * mc.vocab_size,
                                                             mc.vocab_size);
                                row_guard.apply(row_j);
                                return std::span<const float>(row_j);
                            },
                            [&](int32_t tok) { row_guard.observe(tok); });
                        vw.matched = matched;
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            nc_record_spec_verify(&s.rmet, &spec_drafts_total_, &spec_proposed_total_,
                                                  &spec_accepted_total_, K,
                                                  delivered_drafts(vw.emitted, matched, s.generated, s.max_new,
                                                                   s.req.sampling));
                        }
                    } else {
                        vw.matched = 0u;
                        s.think_guard.apply(full_logits);  // one row when K == 0
                        vw.emitted[0] = sample_host_row(full_logits.data(), mc.vocab_size, s.req.sampling,
                                                        gumbel_keyed_on, &s.rng_state, uint64_t(s.pos) + 1u,
                                                        dist_scratch);
                    }

                    const uint32_t accepted_rows = 1u + vw.matched;
                    const double   verify_ms =
                        s.req.sampling.has_seed
                            ? 0.0
                            : std::chrono::duration<double, std::milli>(Clock::now() - t_round0).count();
                    s.sampled_win.observe(vw.matched, verify_ms);

                    bool     stopped       = false;
                    uint32_t emitted_count = 0u;
                    for (uint32_t j = 0; j < accepted_rows && !stopped; ++j) {
                        emit_seq_tok(s, vw.emitted[j], &stopped);
                        ++emitted_count;
                    }
                    if (morph_active_for_slot(s.slot) && emitted_count > 0u) {
                        slot_morph_drafters[s.slot].ingest_committed(
                            std::span<const int32_t>(vw.emitted, emitted_count));
                    }
                    const uint32_t mtp_pos0 = s.pos;
                    s.pos += accepted_rows;
                    s.cur_tok = vw.emitted[accepted_rows - 1u];
                    vw.next_k = (!stopped && s.pos < cfg.max_model_len)
                                    ? std::min<uint32_t>(mtp_depth, s.max_new - s.generated)
                                    : 0u;

                    if (tp_leader() && !tp_bcast(&vw, sizeof(vw)).ok()) {
                        if (stopped) {  // already finished; otherwise the loop top reports the dead link
                            release_slot(s.slot);
                            active.clear();
                        }
                        continue;
                    }
                    pool->accept_spec(s.slot, mtp_pos0 + accepted_rows, accepted_rows);

                    if (vw.next_k > 0u) {
                        const Status st_m = run_mtp_sampled_step(s.slot, mtp_pos0, vw.emitted, accepted_rows, vw.next_k,
                                                                 &s.req.sampling, &s.sampled_win, &s.rng_state,
                                                                 &s.drafts, &s.draft_law);
                        if (!st_m.ok()) {
                            if (s.cb) {
                                TokenStreamEvent ev{};
                                ev.finish_reason = FinishReason::Error;
                                ev.error_message = st_m.message;
                                s.cb(ev);
                            }
                            release_slot(s.slot);
                            active.clear();
                        }
                    } else {
                        release_slot(s.slot);
                        active.clear();
                    }
                    if (active.empty()) {
                        std::lock_guard<std::mutex> lk(mu);
                        requests_running_ = 0u;
                    }
                    continue;
                }

                // 3. Batched CUDA-graphed trunk decode step for B in [1, max_batch] active sequences.
                const uint32_t B = static_cast<uint32_t>(active.size());
                TpCbBatchDecodeWire bw{};
                bw.batch = B;
                bool all_greedy = true;
                for (uint32_t i = 0; i < B; ++i) {
                    bw.slots[i] = active[i].slot;
                    bw.pos[i]   = active[i].pos;
                    bw.toks[i]  = active[i].cur_tok;
                    all_greedy  = all_greedy && active[i].is_greedy;
                }
                bw.all_greedy = all_greedy ? 1u : 0u;
                if (tp_leader() && !tp_send(TpCmdKind::CbBatchDecode, &bw, sizeof(bw)).ok()) continue;

                std::vector<int32_t> next_toks(B, 0);
                Status st_b = execute_trunk_batch_step(bw.slots, bw.pos, bw.toks, B, all_greedy,
                                                       all_greedy ? &next_toks : nullptr);
                if (st_b.ok() && !all_greedy) {
                    std::vector<float> full_logits;
                    st_b = gather_logits_host(B, &full_logits);
                    if (st_b.ok()) {
                        for (uint32_t i = 0; i < B; ++i) {
                            active[i].think_guard.apply(
                                std::span<float>(full_logits.data() + uint64_t(i) * mc.vocab_size, mc.vocab_size));
                            next_toks[i] = sample_host_row(full_logits.data() + uint64_t(i) * mc.vocab_size,
                                                           mc.vocab_size, active[i].req.sampling, gumbel_keyed_on,
                                                           &active[i].rng_state, uint64_t(active[i].pos) + 1u,
                                                           dist_scratch);
                        }
                    }
                }
                if (!st_b.ok()) {
                    for (auto& s : active) {
                        if (s.cb) {
                            TokenStreamEvent ev{};
                            ev.finish_reason = FinishReason::Error;
                            ev.error_message = st_b.message;
                            s.cb(ev);
                        }
                        release_slot(s.slot);
                    }
                    active.clear();
                    continue;
                }

                size_t write_idx = 0;
                for (uint32_t i = 0; i < B; ++i) {
                    ActiveSeq& s = active[i];
                    pool->commit_tokens(s.slot, s.pos + 1u);
                    bool stopped = false;
                    emit_seq_tok(s, next_toks[i], &stopped);
                    morph_observe_and_ingest_one(s.slot, next_toks[i], s.is_greedy);
                    s.pos += 1u;
                    s.cur_tok = next_toks[i];
                    if (stopped || s.pos >= cfg.max_model_len) {
                        release_slot(s.slot);
                        if (!stopped) morph_publish_completed(s.all_tokens);
                    } else {
                        if (write_idx != i) active[write_idx] = std::move(active[i]);
                        ++write_idx;
                    }
                }
                active.resize(write_idx);
                if (active.size() == 1u && suffix_only_on && active[0].is_greedy && active[0].drafts.empty() &&
                    morph_active_for_slot(active[0].slot) && active[0].pos < cfg.max_model_len &&
                    active[0].generated < active[0].max_new) {
                    ActiveSeq&     s0 = active[0];
                    const uint32_t k_want =
                        mtp_draft_k(s0.mtp_ema, std::min<uint32_t>(mtp_depth, s0.max_new - s0.generated));
                    const uint32_t k_cap =
                        (s0.pos + k_want < cfg.max_model_len)
                            ? k_want
                            : ((s0.pos + 1u < cfg.max_model_len) ? (cfg.max_model_len - s0.pos - 1u) : 0u);
                    int32_t        morph_buf[kNcMtpMaxDepth]{};
                    const uint32_t morph_n = morph_propose(s0.slot, morph_buf, k_cap);
                    if (morph_n > 0u) {
                        s0.drafts.assign(morph_buf, morph_buf + morph_n);
                        s0.morph_last_proposed = morph_n;
                        if (profile_on) {
                            ++prof_cc_bypass_steps;
                            ++prof_morph_bypass_steps;
                        }
                    }
                }
                if (active.empty()) {
                    std::lock_guard<std::mutex> lk(mu);
                    requests_running_ = 0u;
                }
            }
            return;
        }

        // Rank 0 (or TP=1) legacy serial scheduler loop (STATOR_NO_NC_CONT_BATCH=1 or max_num_seqs == 1)
        while (true) {
            wait_for_work();
            if (worker_must_exit()) {
                finish_worker();
                return;
            }
            PendingReq item;
            {
                std::lock_guard<std::mutex> lk(mu);
                item = std::move(queue.front());
                queue.pop_front();
                requests_running_ = 1u;
            }
            {
                std::lock_guard<std::mutex> ex(exec_mu);
                const Status vst = nc_validate_prompt_tokens(item.req.prompt_tokens, mc.vocab_size, cfg.max_model_len,
                                                             /*allow_exact_max=*/false, "nemochonk");
                if (!vst.ok()) {
                    if (item.cb) {
                        TokenStreamEvent ev{};
                        ev.finish_reason = FinishReason::Error;
                        ev.error_message = vst.message;
                        item.cb(ev);
                    }
                } else if (cancel_requested(item.req)) {
                    const auto now = Clock::now();
                    emit_cancelled(item.cb, RequestMetrics{}, static_cast<uint32_t>(item.req.prompt_tokens.size()), 0u,
                                   now, now);
                } else {
                const uint64_t request_seed = armature::resolve_request_seed(item.req.sampling, item.req.request_id);
                Status st = Status::Ok();
                if (tp_leader()) {
                    const SamplingParams& sp = item.req.sampling;
                    TpSubmitWire          sw{};
                    sw.request_id  = item.req.request_id;
                    sw.max_tokens  = sp.max_tokens;
                    sw.temperature = sp.temperature;
                    sw.top_p       = sp.top_p;
                    sw.top_k       = sp.top_k;
                    sw.min_p       = sp.min_p;
                    sw.seed        = request_seed;  // resolved once on rank 0
                    sw.has_seed    = sp.has_seed ? 1u : 0u;
                    sw.ignore_eos  = sp.ignore_eos ? 1u : 0u;
                    sw.min_tokens  = sp.min_tokens;
                    // pad[0] tells rank 1 the request is not device-greedy (logit_bias or think guard).
                    sw.pad[0] = (sp.logit_bias.empty() && !think_guarded(sp)) ? 0u : 1u;
                    std::vector<uint8_t> payload =
                        tp_pack_submit(sw, item.req.prompt_tokens, sp.stop_token_ids, sp.logit_bias);
                    st = tp_send(TpCmdKind::Submit, payload.data(), payload.size());
                }
                if (st.ok()) st = execute_request(item.req, item.cb, request_seed);
                if (!st.ok()) {
                    std::fprintf(stderr, "[nemochonk rank %u] execute_request error: %s\n",
                                 tp_rank, st.message.c_str());
                    std::fflush(stderr);
                    if (item.cb) {
                        TokenStreamEvent ev{};
                        ev.finish_reason = FinishReason::Error;
                        ev.error_message = st.message;
                        item.cb(ev);
                    }
                }
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                requests_running_ = 0u;
            }
        }
    }
};

// =====================================================================================================================
// NemoChonkEngine public API
// =====================================================================================================================
NemoChonkEngine::NemoChonkEngine() : impl_(std::make_unique<Impl>()) {}

NemoChonkEngine::~NemoChonkEngine() { stop(); }

Status NemoChonkEngine::create(const EngineConfig& cfg_in, const BundleInfo& info,
                               std::unique_ptr<NemoChonkEngine>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "NemoChonkEngine::create: null out");
    out->reset();
    if (info.family != ModelFamily::NemoChonk || info.format_version != kFormatVersionV2) {
        return Status::Err(ErrorCode::Unsupported, "nemochonk: requires STATOR01 v2 NemoChonk bundle");
    }

    auto e = std::unique_ptr<NemoChonkEngine>(new NemoChonkEngine());
    Impl& I = *e->impl_;
    I.cfg  = cfg_in;
    I.info = info;
    NCE_TRY(parse_nc_config(info, &I.mc));
    NCE_TRY(set_nc_tp(&I.mc, I.cfg.tp_size, I.cfg.tp_rank));

    I.tp_size = I.mc.tp_size;
    I.tp_rank = I.mc.tp_rank;
    I.tp      = (I.tp_size > 1u);

    // Latch trunk quant mode ONCE (default: E32; rollbacks force Bf16). Parsed first: it salts the fingerprint.
    NCE_TRY(parse_trunk_quant_env(&I.trunk_quant));

    // Build fingerprint
    {
        std::string fp_seed = "nemochonk:" + info.path + ":" + std::to_string(I.tp_size) + ":" +
                              trunk_quant_weight_tier(I.trunk_quant);
        I.build_fp = format::blake3_hash(fp_seed.data(), fp_seed.size());
    }

    // CUDA device & stream
    NCE_TRY(CudaDevice::create(&I.dev, 0));
    NCE_TRY(CudaStream::create(*I.dev, &I.stream));

    // Collective backend
    if (!I.tp) {
        NCE_TRY(CollectiveBackend::create_null(&I.comm));
    } else {
        RoceConfig rc{};
        rc.rank        = static_cast<int>(I.tp_rank);
        rc.world_size  = static_cast<int>(I.tp_size);
        rc.master_addr = I.cfg.tp_master_addr;
        rc.master_port = I.cfg.tp_master_port;
        rc.hca_list    = I.cfg.tp_hca_list;
        rc.loopback    = I.cfg.tp_loopback;
        rc.bind_ip     = I.cfg.roce_bind_ip;
        rc.peer_ip     = I.cfg.roce_peer_ip;
        rc.auth_token  = I.cfg.roce_auth_token;
        NCE_TRY(CollectiveBackend::create_roce(rc, &I.comm));
        if (I.comm == nullptr || I.comm->world_size() != static_cast<int>(I.tp_size) ||
            I.comm->rank() != static_cast<int>(I.tp_rank)) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk tp: collective rank/world mismatch");
        }
    }

    // Latch early options needed before weight load (e.g. 2-bit MTP draft lm_head shadow)
    const bool want_mtp_mode      = (I.cfg.spec.mode == SpecMode::Mtp);
    I.mtp_head_screen_on          = !env_flag("STATOR_NO_NC_MTP_HEAD_SCREEN");

    // Load weights via O_DIRECT slab loader (+ optional streaming load-time quantization)
    NcWeightOptions wo{};
    wo.allow_direct_io      = true;
    wo.load_mtp             = want_mtp_mode || I.mc.has_mtp;
    wo.want_mtp_head_screen = want_mtp_mode && I.mtp_head_screen_on && (I.trunk_quant == NcTrunkQuantMode::E32);
    wo.trunk_quant          = I.trunk_quant;
    NCE_TRY(NcWeights::load(*I.dev, *I.stream, I.cfg.model_path, I.mc, wo, &I.w));

    // Latch remaining runtime flags ONCE
    I.graphs_on          = I.cfg.enable_cuda_graphs && !env_flag("STATOR_NO_NC_CUDA_GRAPHS") && (I.dev->caps().sm_major > 0);
    I.mtp_graph_on       = I.graphs_on && !env_flag("STATOR_NO_NC_MTP_GRAPH");
    I.fuse_ar            = !env_flag("STATOR_NO_NC_FUSE_AR");
    I.use_moe_mma        = !env_flag("STATOR_NO_NC_MOE_MMA");
    I.moe_mxf8f4_on      = I.use_moe_mma && !env_flag("STATOR_NO_NC_MOE_MXF8F4") &&
                           nc_verify_mxf8f6f4_device_once(*I.dev, *I.stream);
    I.sparse_w2_on       = !env_flag("STATOR_NO_NC_SPARSE_W2");
    I.dsa_dense2k_on     = !env_flag("STATOR_NO_NC_DSA_DENSE2K");
    I.sparse_w2_4w_on    = I.sparse_w2_on && nc_moe_sparse_w2_enabled() && nc_moe_sparse_w2_4w_enabled();
    I.fp8_trunk_mma_on   = nc_fp8_trunk_mma_enabled();
    I.int4_fp8_mma_on    = nc_int4_fp8_mma_enabled();
    I.gemv_pdl_on        = nc_gemv_pdl_enabled();
    I.w9_reuse_quant_on  = !env_flag("STATOR_NO_NC_W9_REUSE_QUANT");
    I.w9_sparse_ffn_on   = nc_w9_sparse_ffn_enabled();
    I.w9_group_gemv_on        = nc_w9_group_gemv_enabled();
    I.w9_morph_spec_on        = nc_w9_morph_spec_enabled();
    I.w10_chunk4k_on          = !env_flag("STATOR_NO_NC_W10_CHUNK4K");
    I.w10_moe_e4m3_inter_on   = I.moe_mxf8f4_on && nc_moe_e4m3_inter_enabled();
    I.w10_cublas_fp8_trunk_on = nc_cublas_fp8_trunk_enabled();
    I.w10_gdp_opt_on          = nc_gdp_w10_opt_enabled();
    I.w10_idx_mma_on          = nc_dsa_idx_mma_enabled();
    I.early_reject_lm_on      = !env_flag("STATOR_NO_NC_EARLY_REJECT_LM");
    I.context_copy_on    = !env_flag("STATOR_NO_NC_CONTEXT_COPY");
    I.token_recycler_on  = env_flag("STATOR_NC_TOKEN_RECYCLER");
    I.adaptive_mtp_on    = env_flag("STATOR_NC_ADAPTIVE_MTP");
    I.think_guard_on     = !env_flag("STATOR_NO_NC_THINK_GUARD");
    I.min_cache_tokens   = nc_parse_min_cache_tokens(std::getenv("STATOR_NC_MIN_CACHE_TOKENS"));
    I.use_mtp_chain      = !env_flag("STATOR_NO_NC_MTP_CHAIN");
    I.dsa_prefill_mma_on = !env_flag("STATOR_NO_NC_DSA_PREFILL_MMA");
    I.gdp_prefill_wy_on  = !env_flag("STATOR_NO_NC_GDP_PREFILL_WY");
    I.cont_batch_on      = !env_flag("STATOR_NO_NC_CONT_BATCH");
    I.sampled_mtp_on     = I.cfg.spec.sampled_spec && !env_flag("STATOR_NO_NC_SAMPLED_MTP");
    I.profile_on         = env_flag("STATOR_NC_PROFILE");
    I.gumbel_keyed_on    = env_flag("STATOR_SPEC_GUMBEL_KEYED");
    if (I.cfg.spec.mode == SpecMode::Mtp) {
        if (!I.w->has_mtp()) {
            return Status::Err(ErrorCode::Unsupported, "nemochonk: --spec mtp requested but bundle has no MTP weights");
        }
        I.mtp_on         = true;
        I.suffix_only_on = false;
        I.mtp_depth      = std::clamp<uint32_t>(I.cfg.spec.max_draft_k ? I.cfg.spec.max_draft_k : kNcMtpMaxDepth, 1u,
                                                kNcMtpMaxDepth);
    } else if (I.cfg.spec.mode == SpecMode::SuffixOnly) {
        I.mtp_on         = false;
        I.suffix_only_on = true;
        I.mtp_depth      = std::clamp<uint32_t>(I.cfg.spec.max_draft_k ? I.cfg.spec.max_draft_k : kNcMtpMaxDepth, 1u,
                                                kNcMtpMaxDepth);
    } else {
        I.mtp_on         = false;
        I.suffix_only_on = false;
        I.mtp_depth      = 0u;
    }

    // Cross-check TP peers on startup (includes trunk_quant and all Wave 2/3/5/6/7/9 runtime flags)
    if (I.tp) {
        const uint32_t flag_bits =
            (I.graphs_on ? 1u : 0u) |
            (I.fuse_ar ? 2u : 0u) |
            (I.use_moe_mma ? 4u : 0u) |
            (I.mtp_on ? 8u : 0u) |
            (I.mtp_graph_on ? 16u : 0u) |
            (I.use_mtp_chain ? 32u : 0u) |
            (I.dsa_prefill_mma_on ? 64u : 0u) |
            (I.gdp_prefill_wy_on ? 128u : 0u) |
            (static_cast<uint32_t>(I.trunk_quant) << 8u) |
            (I.mtp_head_screen_on ? 1024u : 0u) |
            (I.cont_batch_on ? 2048u : 0u) |
            (I.sampled_mtp_on ? 4096u : 0u) |
            (I.moe_mxf8f4_on ? 8192u : 0u) |
            (I.sparse_w2_on ? 16384u : 0u) |
            (I.dsa_dense2k_on ? 32768u : 0u) |
            (I.early_reject_lm_on ? 65536u : 0u) |
            (I.context_copy_on ? 131072u : 0u) |
            (I.token_recycler_on ? 262144u : 0u) |
            (I.adaptive_mtp_on ? 524288u : 0u) |
            (I.sparse_w2_4w_on ? (1u << 20u) : 0u) |
            (I.fp8_trunk_mma_on ? (1u << 21u) : 0u) |
            (I.int4_fp8_mma_on ? (1u << 22u) : 0u) |
            (I.gemv_pdl_on ? (1u << 23u) : 0u) |
            (I.w9_reuse_quant_on ? (1u << 24u) : 0u) |
            (I.w9_sparse_ffn_on ? (1u << 25u) : 0u) |
            (I.w9_group_gemv_on ? (1u << 26u) : 0u) |
            (I.w9_morph_spec_on ? (1u << 27u) : 0u) |
            (I.suffix_only_on ? (1u << 28u) : 0u);
        const uint32_t flag_bits_hi =
            (I.w10_chunk4k_on ? 1u : 0u) |
            (I.w10_moe_e4m3_inter_on ? 2u : 0u) |
            (I.w10_cublas_fp8_trunk_on ? 4u : 0u) |
            (I.w10_gdp_opt_on ? 8u : 0u) |
            (I.w10_idx_mma_on ? 16u : 0u) |
            (I.gumbel_keyed_on ? 32u : 0u);
        const uint32_t my_sig[9] = {
            kNcFamilyConfigVersion, static_cast<uint32_t>(ModelFamily::NemoChonk), I.mc.dim, I.mc.vocab_size,
            I.mc.n_layers, I.mtp_depth, flag_bits, I.cfg.max_model_len, flag_bits_hi,
        };
        uint32_t peer_sig[9]{};
        NCE_TRY(I.comm->exchange_host_bytes(my_sig, sizeof(my_sig), peer_sig, sizeof(peer_sig)));
        if (std::memcmp(my_sig, peer_sig, sizeof(my_sig)) != 0) {
            return Status::Err(ErrorCode::InvalidArgument, "nemochonk tp: rank 0 / rank 1 config or flag mismatch");
        }
    }

    const bool has_cache_tier =
        (I.cfg.ram_cache_max_bytes > 0u) || (!I.cfg.ssd_cache_dir.empty() && I.cfg.ssd_cache_max_bytes > 0u);
    const bool want_prefix_cache =
        I.cfg.enable_prefix_cache && !I.tp && !env_flag("STATOR_NO_NC_PREFIX_CACHE") && has_cache_tier;

    // State pool (GDP records + paged DSA KV/IK slabs + 2 shared mid-chunk snapshot records when prefix cache is on)
    NcStateConfig sc{};
    sc.num_slots             = std::clamp<uint32_t>(I.cfg.max_num_seqs ? I.cfg.max_num_seqs : 4u, 1u, kNcMaxBatchSeqs);
    sc.max_model_len         = std::max<uint32_t>(I.cfg.max_model_len, 64u);
    sc.page_tokens           = I.cfg.kv_page_tokens ? I.cfg.kv_page_tokens : kNcKvPageTokens;
    sc.kv_budget_bytes       = I.cfg.kv_budget_bytes;
    sc.spec_records_per_slot = (I.mtp_on || I.suffix_only_on) ? I.mtp_depth : 0u;
    sc.snap_records          = (want_prefix_cache && I.w10_chunk4k_on) ? 2u : 0u;
    sc.kv_fp8                = (I.cfg.kv_dtype == KVDtype::FP8_E4M3);
    sc.num_gdp_layers        = I.mc.num_gdp_blocks;
    sc.gdp_heads_local       = I.mc.gdp_heads_local();
    sc.gdp_conv_channels     = I.mc.gdp_conv_channels_local();
    sc.gdp_conv_kernel       = I.mc.gdp_conv_kernel;
    sc.num_dsa_layers        = I.mc.num_dsa_blocks + (I.mtp_on ? 1u : 0u);
    sc.dsa_kv_heads          = I.mc.dsa_kv_heads;
    sc.dsa_head_dim          = I.mc.dsa_head_dim;
    sc.index_head_dim        = I.mc.index_head_dim;
    NCE_TRY(NcStatePool::create(sc, *I.dev, *I.stream, &I.pool));

    // Chat template (`leading_system_tokens` for >=1024-token system-prompt pinning) + RecurrentPrefixCache (TP=1).
    const bool has_real_tok =
        backend().create_tokenizer(I.cfg.tokenizer_dir, info, &I.chat_tok).ok() && (I.chat_tok != nullptr);
    if (!has_real_tok) {
        I.chat_tok = std::make_unique<NcTekkenControlTokenizer>();
    }
    (void)armature::create_nemochonk_chat_template(*I.chat_tok, &I.chat_tmpl);
    // Resolved from the bundle tokenizer; the think guard and reasoning count stay inert if either is missing.
    I.think_id     = I.chat_tok->special_token_id("[THINK]").value_or(-1);
    I.think_end_id = I.chat_tok->special_token_id("[/THINK]").value_or(-1);

    // Pre-allocate shared MorphVocabTable + shared L2 MorphSessionCorpus + per-slot MorphSpecDrafter (O(1) reset()).
    if (has_real_tok && I.chat_tok->vocab_size_real() > 0u) {
        I.morph_vocab = armature::cache::MorphVocabTable::from_tokenizer(*I.chat_tok);
    }
    I.morph_corpus = std::make_shared<armature::cache::MorphSessionCorpus>(
        armature::cache::MorphSpecConfig::default_preset(), I.morph_vocab);
    {
        const std::vector<int32_t> default_stops = nc_collect_stop_ids(nullptr, kTokEos);
        const auto slot_cfg = armature::cache::MorphSpecConfig::compact_slot_preset();
        I.slot_morph_drafters.reserve(sc.num_slots);
        for (uint32_t s = 0u; s < sc.num_slots; ++s) {
            I.slot_morph_drafters.emplace_back(slot_cfg, default_stops, I.morph_vocab, I.morph_corpus);
        }
    }

    if (want_prefix_cache) {
        format::Blake3Hasher fh;
        fh.update(I.build_fp.data(), I.build_fp.size());
        fh.update(I.w->model_fp().data(), I.w->model_fp().size());
        const uint32_t layout_words[12] = {
            sc.page_tokens,
            sc.kv_fp8 ? 1u : 0u,
            sc.num_gdp_layers,
            sc.gdp_heads_local,
            sc.gdp_conv_channels,
            sc.gdp_conv_kernel,
            sc.num_dsa_layers,
            sc.dsa_head_dim,
            sc.index_head_dim,
            I.tp_size,
            I.tp_rank,
            // Prefill numerics differ with FP8 activations: never reuse cached state across these modes.
            (I.fp8_trunk_mma_on ? 1u : 0u) | (I.int4_fp8_mma_on ? 2u : 0u) | (I.w10_cublas_fp8_trunk_on ? 4u : 0u),
        };
        fh.update(layout_words, sizeof(layout_words));

        armature::cache::RecurrentPrefixCacheConfig rcfg{};
        rcfg.ram_max_bytes       = I.cfg.ram_cache_max_bytes;
        rcfg.ssd_dir             = I.cfg.ssd_cache_dir;
        rcfg.ssd_max_bytes       = I.cfg.ssd_cache_dir.empty() ? 0u : I.cfg.ssd_cache_max_bytes;
        rcfg.max_pinned_fraction = 0.50;
        rcfg.min_unpinned_tokens = I.min_cache_tokens;
        rcfg.family              = "nemochonk";
        rcfg.build_fp            = fh.finalize();
        NCE_TRY(I.prefix_cache.open(rcfg));
        I.prefix_cache_on = I.prefix_cache.is_open();
    }

    // Scratch buffers
    I.max_tokens = std::clamp<uint32_t>(I.cfg.prefill_chunk ? I.cfg.prefill_chunk : 4096u, 16u, 4096u);
    I.idx_max_stride = std::max<uint32_t>(I.mc.index_topk, sc.max_model_len);
    I.blob_layout = StepBlobLayout::make(I.max_tokens);
    NCE_TRY(I.alloc_scratch(I.blob_layout.total_bytes, &I.blob_dev, false));
    NCE_TRY(I.alloc_scratch(I.blob_layout.total_bytes, &I.blob_pinned, true));

    const uint64_t T      = I.max_tokens;
    const uint64_t D      = I.mc.dim;
    const uint64_t lat    = I.mc.expert_latent_dim;
    const uint64_t H_max  = std::max<uint64_t>(I.mc.hidden_local(), I.mc.shared_hidden_local());
    NCE_TRY(I.alloc_scratch(T * I.mc.num_residuals * D * 2u, &I.streams_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.embed_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.xn_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.sc_in_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.xf_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.h_final_buf));
    NCE_TRY(I.alloc_scratch(T * (lat + D) * 2u, &I.fused_ar_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.routed_out_buf));
    NCE_TRY(I.alloc_scratch(T * D * 2u, &I.shared_out_buf));
    NCE_TRY(I.alloc_scratch(T * lat * 2u, &I.moe_z_buf));
    NCE_TRY(I.alloc_scratch(T * lat * 2u, &I.moe_yn_buf));
    NCE_TRY(I.alloc_scratch(T * H_max * 2u, &I.ffn_h_buf));

    if (I.mc.num_gdp_blocks > 0u) {
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_conv_channels_local() * 2u, &I.gdp_qkv_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_q_dim_local() * 2u, &I.gdp_q_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_k_dim_local() * 2u, &I.gdp_k_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_v_dim_local() * 2u, &I.gdp_v_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_o_dim_local() * 2u, &I.gdp_gate_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_heads_local() * 2u, &I.gdp_decay_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_heads_local() * I.mc.gdp_householder * 2u, &I.gdp_beta_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.gdp_o_dim_local() * 2u, &I.gdp_out_buf));
        if (I.gdp_prefill_wy_on &&
            nc_gdp_prefill_wy_supported(I.mc.gdp_qk_head_dim, I.mc.gdp_v_head_dim, I.mc.gdp_householder)) {
            const uint64_t wy_bytes = nc_gdp_prefill_wy_workspace_bytes(
                static_cast<uint32_t>(T), I.mc.gdp_heads_local(), I.mc.gdp_qk_head_dim, I.mc.gdp_v_head_dim,
                I.mc.gdp_householder);
            if (wy_bytes > 0u) NCE_TRY(I.alloc_scratch(wy_bytes, &I.gdp_wy_ws_buf));
        }
    }

    if (I.mc.num_dsa_blocks > 0u || I.mtp_on) {
        const uint64_t nq_loc = I.mc.dsa_heads_local();
        const uint64_t hd     = I.mc.dsa_head_dim;
        const uint64_t ih     = I.mc.index_n_heads;
        const uint64_t ihd    = I.mc.index_head_dim;
        NCE_TRY(I.alloc_scratch(T * nq_loc * hd * 2u, &I.dsa_q_buf));
        NCE_TRY(I.alloc_scratch(T * hd * 2u, &I.dsa_k_buf));
        NCE_TRY(I.alloc_scratch(T * hd * 2u, &I.dsa_v_buf));
        NCE_TRY(I.alloc_scratch(T * nq_loc * hd * 2u, &I.dsa_out_buf));
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.idx_qn_buf));
        NCE_TRY(I.alloc_scratch(T * ih * ihd * 2u, &I.idx_q_buf));
        NCE_TRY(I.alloc_scratch(T * ihd * 2u, &I.idx_k_buf));
        NCE_TRY(I.alloc_scratch(T * ih * 2u, &I.idx_w_buf));
        const uint64_t idx_budget = std::max<uint64_t>(uint64_t(I.idx_max_stride) * 4u, 64ull << 20);
        const uint64_t idx_need   = std::min<uint64_t>(idx_budget, T * uint64_t(I.idx_max_stride) * 4u);
        NCE_TRY(I.alloc_scratch(idx_need, &I.idx_scores_buf));
        NCE_TRY(I.alloc_scratch(T * I.mc.index_topk * 4u, &I.topk_pos_buf));
        NCE_TRY(I.alloc_scratch(nc_dsa_mqa_splitk_scratch_bytes(kNcMqaSplitkMaxTokens, static_cast<uint32_t>(nq_loc),
                                                                static_cast<uint32_t>(hd)),
                                &I.mqa_splitk_buf));
    }

    if (I.mc.num_moe_blocks > 0u || I.mtp_on) {
        const uint32_t E     = I.mc.num_experts;
        const uint32_t topk  = I.mc.moe_topk;
        const uint32_t I_loc = I.mc.expert_hidden_local();
        NCE_TRY(I.alloc_scratch(T * E * 4u, &I.router_logits_buf));
        NCE_TRY(I.alloc_scratch(T * topk * 4u, &I.topk_ids_buf));
        NCE_TRY(I.alloc_scratch(T * topk * 4u, &I.topk_weights_buf));

        const uint64_t moe_cap = std::max<uint64_t>(
            nc_mxfp4_moe_grouped_workspace_bytes(64u, topk, I_loc, static_cast<uint32_t>(lat), E),
            uint64_t(env_u32("STATOR_NC_MOE_WS_MB", 448u)) << 20);
        // Size grouped (BF16 inter/part: R=4096 fits in ~381 MiB <= 448 MiB) and SIMT (F32) row caps separately.
        uint32_t rmax_g = static_cast<uint32_t>(T);
        while (rmax_g > 64u &&
               nc_mxfp4_moe_grouped_workspace_bytes(rmax_g, topk, I_loc, static_cast<uint32_t>(lat), E) > moe_cap) {
            rmax_g /= 2u;
        }
        uint32_t rmax_s = static_cast<uint32_t>(T);
        while (rmax_s > 16u &&
               nc_mxfp4_moe_workspace_bytes(rmax_s, topk, I_loc, static_cast<uint32_t>(lat)) > moe_cap) {
            rmax_s /= 2u;
        }
        I.moe_ws_max_rows_grouped = std::max<uint32_t>(64u, rmax_g);
        I.moe_ws_max_rows_simt    = std::max<uint32_t>(16u, rmax_s);
        const uint64_t ws_need =
            std::max(nc_mxfp4_moe_workspace_bytes(I.moe_ws_max_rows_simt, topk, I_loc, static_cast<uint32_t>(lat)),
                     nc_mxfp4_moe_grouped_workspace_bytes(I.moe_ws_max_rows_grouped, topk, I_loc,
                                                          static_cast<uint32_t>(lat), E));
        NCE_TRY(I.alloc_scratch(ws_need, &I.moe_ws_buf));
        NCE_TRY(I.alloc_scratch(nc_mxfp4_moe_small_dedup_scratch_bytes(kNcMoeSmallDedupMaxTokens, topk),
                                &I.moe_dedup_buf));
    }

    if (I.mtp_on) {
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_en_buf));
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_hn_buf));
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_x0_buf));
        if (!I.tp) NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_x0b_buf));
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_h1_buf));
        NCE_TRY(I.alloc_scratch(T * D * 2u, &I.mtp_hnext_buf));
        NCE_TRY(I.alloc_scratch(uint64_t(kNcMtpDeferBufRows) * D * 2u, &I.mtp_defer_h_buf));
        NCE_TRY(I.alloc_scratch(64u, &I.mtp_drafts_dev));
        NCE_TRY(I.alloc_scratch(64u, &I.mtp_drafts_pinned, true));
    }

    // Logits buffer (cap to <= 64 rows so V_loc=131072 takes <= 32 MiB)
    I.logits_cap = std::min<uint32_t>(I.max_tokens, 64u);
    NCE_TRY(I.alloc_scratch(uint64_t(I.logits_cap) * I.mc.vocab_local() * 4u, &I.logits_buf));
    NCE_TRY(I.alloc_scratch(T * 4u, &I.am_ids_buf));
    NCE_TRY(I.alloc_scratch(T * 4u, &I.am_vals_buf));
    NCE_TRY(I.alloc_scratch(2u * T * 2u * 4u, &I.xchg_buf));
    NCE_TRY(I.alloc_scratch(2u * T * 2u * 4u, &I.am_pinned, true));
    NCE_TRY(I.alloc_scratch(32ull << 20, &I.lt_ws_buf));
    NCE_TRY(I.alloc_scratch(16u, &I.early_reject_active_buf));
    if (I.w->max_dequant_bf16_bytes() > 0u) {
        NCE_TRY(I.alloc_scratch(I.w->max_dequant_bf16_bytes(), &I.dequant_buf));
    }
    if (I.fp8_trunk_mma_on || I.int4_fp8_mma_on || I.w10_cublas_fp8_trunk_on) {
        const uint32_t max_k = std::max<uint32_t>({I.mc.dim, I.mc.hidden_local(), I.mc.shared_hidden_local(),
                                                   I.mc.gdp_o_dim_local(), I.mc.dsa_heads_local() * I.mc.dsa_head_dim});
        const uint64_t act_need =
            nc_align256(uint64_t(I.max_tokens) * max_k) + nc_align256(uint64_t(I.max_tokens) * 4u);
        NCE_TRY(I.alloc_scratch(std::max<uint64_t>(32ull << 20, act_need), &I.fp8_act_buf));
    }
    if (I.mtp_on && I.mtp_head_screen_on && I.w->output_q2.valid() && I.w->output_q4.valid()) {
        NCE_TRY(I.alloc_scratch(nc_lmhead_screen_workspace_bytes(4u, kNcLmHeadScreenMaxCtas),
                                &I.lmhead_screen_ws_buf));
    }

    *out = std::move(e);
    return Status::Ok();
}

Status NemoChonkEngine::start() {
    Impl& I = *impl_;
    if (I.tp_dead.load(std::memory_order_acquire)) return Status::Err(ErrorCode::BackendError, Impl::kTpDeadMsg);
    if (I.running.exchange(true, std::memory_order_acq_rel)) return Status::Ok();
    {
        std::lock_guard<std::mutex> lk(I.mu);
        I.stop_flag.store(false, std::memory_order_release);
        I.tp_stopped.store(false, std::memory_order_release);
        I.worker_done = false;
    }
    I.worker = std::thread([&I] { I.worker_loop(); });
    return Status::Ok();
}

// Nothing is broadcast here: rank 1 may be inside a step, waiting for rank 0's next message of that step. The worker
// reaches the next step boundary, releases its slots and sends Stop itself (finish_worker).
void NemoChonkEngine::stop() {
    Impl& I = *impl_;
    if (!I.running.exchange(false, std::memory_order_acq_rel)) return;
    {
        std::lock_guard<std::mutex> lk(I.mu);  // pairs with the worker's wait predicate and with submit()
        I.stop_flag.store(true, std::memory_order_release);
    }
    I.cv.notify_all();
    if (I.worker.joinable()) I.worker.join();
}

bool NemoChonkEngine::is_ready() const noexcept {
    return impl_->running.load(std::memory_order_acquire) && !impl_->tp_dead.load(std::memory_order_acquire) &&
           !impl_->tp_stopped.load(std::memory_order_acquire);
}

Status NemoChonkEngine::submit(GenerationRequest req, TokenCallback on_event) {
    Impl& I = *impl_;
    if (!I.running.load(std::memory_order_acquire)) {
        return Status::Err(ErrorCode::BackendError, "nemochonk: engine not started");
    }
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "nemochonk tp: submit runs on rank 0 only");
    if (!req.json_schema.empty()) {
        return Status::Err(ErrorCode::Unsupported, "nemochonk: response_format json_schema is not supported");
    }
    NCE_TRY(nc_validate_prompt_tokens(req.prompt_tokens, I.mc.vocab_size, I.cfg.max_model_len,
                                      /*allow_exact_max=*/false, "nemochonk"));
    if (I.tp && (req.sampling.stop_token_ids.size() > kTpMaxStops || req.sampling.logit_bias.size() > kTpMaxBias)) {
        return Status::Err(ErrorCode::InvalidArgument, "nemochonk tp: too many stop_token_ids or logit_bias entries");
    }
    host_sampling::sanitize_sampling_params(&req.sampling);
    {
        std::lock_guard<std::mutex> lk(I.mu);
        if (I.worker_done || I.stop_flag.load(std::memory_order_acquire) || I.tp_dead.load(std::memory_order_acquire)) {
            return Status::Err(ErrorCode::BackendError, "nemochonk: engine is stopping or its TP link is down");
        }
        I.queue.push_back(Impl::PendingReq{std::move(req), std::move(on_event)});
    }
    I.cv.notify_one();
    return Status::Ok();
}

Status NemoChonkEngine::eval_prompt_logprobs(const std::vector<int32_t>& prompt_tokens, uint32_t top_k,
                                             PromptLogprobsResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk logprobs: null out");
    Impl& I = *impl_;
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "nemochonk tp: logprobs runs on rank 0 only");
    NCE_TRY(nc_validate_prompt_tokens(prompt_tokens, I.mc.vocab_size, I.cfg.max_model_len,
                                      /*allow_exact_max=*/true, "nemochonk logprobs"));
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        NCE_TRY(I.tp_send(TpCmdKind::Logprobs, const_cast<int32_t*>(prompt_tokens.data()), prompt_tokens.size() * 4u,
                          top_k));
    }
    return I.eval_prompt_logprobs_body(prompt_tokens, top_k, out);
}

Status NemoChonkEngine::set_runtime_ab_flags(bool spec_enabled, bool, float) {
    Impl& I = *impl_;
    std::lock_guard<std::mutex> ex(I.exec_mu);
    const auto [new_mtp, new_suffix] = nc_ab_spec_flags(spec_enabled, I.cfg.spec.mode, I.w->has_mtp());
    I.mtp_on.store(new_mtp, std::memory_order_release);
    I.suffix_only_on.store(new_suffix, std::memory_order_release);
    if (I.tp_leader()) {
        NCE_TRY(I.tp_send(TpCmdKind::SetAbFlags, nullptr, 0u, (new_mtp || new_suffix) ? 1u : 0u));
    }
    return Status::Ok();
}

armature::RuntimeAbFlags NemoChonkEngine::runtime_ab_flags() const {
    armature::RuntimeAbFlags f;
    f.spec_enabled = impl_->mtp_on.load(std::memory_order_acquire) ||
                     impl_->suffix_only_on.load(std::memory_order_acquire);
    f.head_screen_enabled = impl_->mtp_head_screen_on;
    return f;
}

armature::cache::MorphSessionCorpus* NemoChonkEngine::morph_corpus() noexcept {
    return impl_ ? impl_->morph_corpus.get() : nullptr;
}

PrometheusSnapshot NemoChonkEngine::metrics_snapshot() const {
    const Impl& I = *impl_;
    PrometheusSnapshot s{};
    std::lock_guard<std::mutex> lk(I.mu);
    s.requests_running         = I.requests_running_;
    s.requests_waiting         = I.queue.size();
    s.prompt_tokens_total      = I.prompt_tokens_total_;
    s.generation_tokens_total  = I.gen_tokens_total_;
    s.prefix_cache_hits_total  = I.prefix_cache_hits_total_;
    s.prefix_cache_queries_tot = I.prefix_cache_queries_tot_;
    s.ssd_cache_hits_total     = I.ssd_cache_hits_total_;
    s.ssd_cache_read_bytes_tot = I.ssd_cache_read_bytes_tot_;
    s.ssd_cache_read_secs_tot  = I.ssd_cache_read_secs_tot_;
    s.spec_enabled             = I.mtp_on.load(std::memory_order_acquire) ||
                                 I.suffix_only_on.load(std::memory_order_acquire);
    s.spec_drafts_total        = I.spec_drafts_total_;
    s.spec_draft_tokens_total  = I.spec_proposed_total_;
    s.spec_accepted_total      = I.spec_accepted_total_;
    s.gpu_step_seconds_sum     = I.gpu_step_secs_sum_;
    s.gpu_step_count           = I.gpu_step_count_;
    const NcStateMetrics sm    = I.pool->metrics();
    s.kv_pages_total           = sm.num_pages;
    s.kv_pages_used            = sm.num_pages - sm.free_pages;
    return s;
}

std::vector<SlotStatus> NemoChonkEngine::slots_status() const {
    const Impl& I = *impl_;
    std::vector<SlotStatus> out;
    const uint32_t ns = I.pool->num_slots();
    out.reserve(ns);
    for (uint32_t s = 0; s < ns; ++s) {
        SlotStatus st{};
        st.id             = s;
        st.is_processing  = I.pool->slot_active(s);
        st.n_ctx          = I.cfg.max_model_len;
        st.decoded_tokens = I.pool->seq_len(s);
        out.push_back(st);
    }
    return out;
}

ServerInfo NemoChonkEngine::server_info() const {
    const Impl& I = *impl_;
    const bool  mtp_now    = I.mtp_on.load(std::memory_order_acquire);
    const bool  suffix_now = I.suffix_only_on.load(std::memory_order_acquire);
    ServerInfo s{};
    s.model_id              = I.cfg.served_model_name.empty() ? std::string("nemochonk-nano-95b")
                                                              : I.cfg.served_model_name;
    s.model_root            = I.cfg.model_path;
    s.system_fingerprint    = "fp_" + format::hex_encode(I.build_fp).substr(0, 12);
    s.weight_tier           = trunk_quant_weight_tier(I.trunk_quant);
    s.draft_tier            = mtp_now ? (I.w9_morph_spec_on ? "morph_spec+mtp_layers.0" : "mtp_layers.0")
                                      : (suffix_now ? "morph_spec" : "none");
    s.kv_dtype              = (I.cfg.kv_dtype == KVDtype::FP8_E4M3) ? "fp8_e4m3" : "bf16";
    s.spec_mode             = mtp_now ? "mtp" : (suffix_now ? "suffix" : "off");
    s.model_family          = "nemochonk";
    s.bundle_format_version = I.info.format_version;
    s.max_model_len         = I.cfg.max_model_len;
    s.max_num_seqs          = I.pool->num_slots();
    s.prefill_chunk         = I.max_tokens;
    s.busy_chunk            = I.cfg.busy_chunk;
    s.spec_max_k            = I.mtp_depth;
    s.ssd_cache_on          = I.prefix_cache_on && !I.cfg.ssd_cache_dir.empty();
    s.cuda_graphs_on        = I.graphs_on;
    s.tp_size               = I.tp_size;
    return s;
}

Status NemoChonkEngine::debug_generate(const std::vector<int32_t>& prompt, const NcDebugOptions& opts,
                                       NcDebugResult* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "nemochonk debug: null out");
    Impl& I = *impl_;
    if (I.tp_follower()) return Status::Err(ErrorCode::Unsupported, "nemochonk tp: debug_generate runs on rank 0 only");
    NCE_TRY(nc_validate_prompt_tokens(prompt, I.mc.vocab_size, I.cfg.max_model_len,
                                      /*allow_exact_max=*/(opts.new_tokens <= 1u), "nemochonk debug"));
    std::lock_guard<std::mutex> ex(I.exec_mu);
    if (I.tp_leader()) {
        std::vector<uint8_t> payload(sizeof(opts) + prompt.size() * 4u);
        std::memcpy(payload.data(), &opts, sizeof(opts));
        if (!prompt.empty()) std::memcpy(payload.data() + sizeof(opts), prompt.data(), prompt.size() * 4u);
        NCE_TRY(I.tp_send(TpCmdKind::DebugGen, payload.data(), payload.size()));
    }
    return I.debug_generate_body(prompt, opts, out);
}

const NcConfig& NemoChonkEngine::config() const noexcept { return impl_->mc; }

NcEngineReport NemoChonkEngine::report() const noexcept {
    const Impl& I = *impl_;
    NcEngineReport r{};
    r.slots            = I.pool ? I.pool->num_slots() : 0u;
    r.weight_bytes     = I.w ? I.w->device_bytes() : 0u;
    r.state_bytes      = I.pool ? I.pool->metrics().total_bytes : 0u;
    r.scratch_bytes    = I.scratch_bytes;
    r.max_tokens       = I.max_tokens;
    r.mtp_on           = I.mtp_on.load(std::memory_order_acquire);
    r.mtp_depth        = I.mtp_depth;
    r.trunk_fp8        = (I.trunk_quant != NcTrunkQuantMode::Bf16);
    r.trunk_quant_mode = static_cast<uint8_t>(I.trunk_quant);
    r.cuda_graphs_on   = I.graphs_on;
    r.graph_captures   = I.graph_captures;
    r.graph_launches   = I.graph_launches;
    return r;
}

} // namespace stator::nemochonk
