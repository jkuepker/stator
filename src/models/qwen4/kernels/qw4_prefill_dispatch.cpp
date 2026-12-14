// src/models/qwen4/kernels/qw4_prefill_dispatch.cpp — Qwen4 v0.2.0 SM121 tensor-core prefill entrypoints
// (stator::qwen4::prefill). Pure C++20 host translation unit: argument validation, env rollback flag, and the
// orchestration of the launchers defined in qw4_prefill_mma.cu / qw4_qsa_prefill.cu plus the exact Qwen4Kernels
// dispatchers (route / swiglu / combine). See qw4_prefill_dispatch.hpp for the calling convention.
//
// Ordering guarantees (fallback safety): the env flag and rows >= 8 are checked first, then EVERY view is validated for
// the full row count, and only then is anything enqueued. Caller-visible outputs (y / out / hc_x) are written by the
// last launches only, so `false` before them leaves the caller's state untouched.

#include "qw4_prefill_dispatch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace stator::qwen4::prefill {

namespace {

inline Status bad(const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, msg);
}

inline bool fail(Status* err, Status st) {
    if (err != nullptr) {
        *err = std::move(st);
    }
    return false;
}

inline void reset(Status* err) {
    if (err != nullptr) {
        *err = Status::Ok();
    }
}

inline bool has(const BufferView& v, uint64_t bytes) noexcept {
    return v.valid() && v.size >= bytes;
}

inline bool aligned(const BufferView& v, uint64_t align) noexcept {
    return (v.dev_addr % align) == 0u;
}

inline bool overlaps(const BufferView& a, const BufferView& b) noexcept {
    return a.dev_addr < b.dev_addr + b.size && b.dev_addr < a.dev_addr + a.size;
}

inline uint32_t ceil_div(uint32_t a, uint32_t b) noexcept {
    return (a + b - 1u) / b;
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

// Bytes of a strided row-major tensor: (rows - 1) * stride + width elements.
inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

#define QW4P_REQUIRE(cond, msg)            \
    do {                                   \
        if (!(cond)) {                     \
            return fail(err, bad(msg));    \
        }                                  \
    } while (0)

#define QW4P_TRY(expr)                     \
    do {                                   \
        Status _st = (expr);               \
        if (!_st.ok()) {                   \
            return fail(err, std::move(_st)); \
        }                                  \
    } while (0)

Qw4GemvParams gemv_params(uint32_t rows, uint32_t n, uint32_t k, uint32_t xs, uint32_t ys) noexcept {
    Qw4GemvParams p{};
    p.n        = n;
    p.k        = k;
    p.rows     = rows;
    p.x_stride = xs;
    p.y_stride = ys;
    return p;
}

// BF16 projection without HcWrite: cuBLASLt when an algorithm exists, else the bitwise exact any-rows GEMV.
// Preconditions (validated by the caller): x / w 16-byte aligned, k % 8 == 0, xs % 8 == 0.
Status gemm_or_exact(void* st, const BufferView& x, uint32_t xs, const BufferView& w, const BufferView& y, uint32_t ys,
                     uint32_t rows, uint32_t n, uint32_t k) {
    bool   handled = false;
    Status s       = detail::lt_gemm_bf16(st, x.dev_ptr<const uint16_t>(), xs, w.dev_ptr<const uint16_t>(),
                                          y.dev_ptr<void>(), ys, rows, n, k, false, &handled);
    if (!s.ok() || handled) {
        return s;
    }
    return detail::launch_prefill_gemv_rows(st, gemv_params(rows, n, k, xs, ys), x.dev_ptr<const uint16_t>(),
                                            w.dev_ptr<const uint16_t>(), y.dev_ptr<void>(), nullptr, nullptr);
}

} // namespace

// =================================================================================================================
// Rollback flag
// =================================================================================================================
bool env_value_disables(const char* v) noexcept {
    if (v == nullptr) {
        return false;
    }
    static constexpr const char* kDisable[] = {"1", "true", "TRUE", "True", "yes", "YES", "Yes", "on", "ON", "On"};
    for (const char* s : kDisable) {
        if (std::strcmp(v, s) == 0) {
            return true;
        }
    }
    return false;
}

bool tc_prefill_enabled() noexcept {
    return !env_value_disables(std::getenv(kTcDisableEnv)); // re-read on every call (tests toggle it at runtime)
}

bool qsa_score_tc_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaScoreTcDisableEnv)); // re-read on every call
}

bool gdn_chunk_tc_enabled() noexcept {
    return !env_value_disables(std::getenv(kGdnChunkTcDisableEnv)); // re-read on every call
}

bool gdn_bf16_tc_enabled() noexcept {
    return !env_value_disables(std::getenv(kGdnBf16DisableEnv)); // re-read on every call
}

bool qsa_union_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaUnionDisableEnv)); // re-read on every call
}

bool qsa_tail_fast_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaTailFastDisableEnv)); // re-read on every launch
}

bool qsa_row512_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaRow512DisableEnv)); // re-read on every call
}

bool gdn_prefill_v2_enabled() noexcept {
    return !env_value_disables(std::getenv(kGdnPrefillV2DisableEnv)); // re-read on every call (tests toggle it live)
}

bool qsa_topk_v2_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaTopkV2DisableEnv)); // re-read on every call (tests toggle it live)
}

bool qsa_br2_v3_enabled() noexcept {
    return !env_value_disables(std::getenv(kQsaBr2V3DisableEnv)); // re-read on every call (tests toggle it live)
}

// =================================================================================================================
// Dense BF16 GEMM (+ HcWrite)
// =================================================================================================================
static bool prepare_bf16_gemm(CudaStream& s, const Bf16GemvArgs& a, bool launch, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || a.rows < kTcMinRows) {
        return false;
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4P_REQUIRE(a.n > 0u && a.k > 0u, "prefill_bf16_gemm: empty shape");
    QW4P_REQUIRE(xs >= a.k && ys >= a.n, "prefill_bf16_gemm: stride smaller than row");
    QW4P_REQUIRE(!(a.hc_fuse && a.out_f32), "prefill_bf16_gemm: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4P_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u), "prefill_bf16_gemm: weight view too small");
    QW4P_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "prefill_bf16_gemm: x view too small");
    QW4P_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "prefill_bf16_gemm: y view too small");
    if (a.hc_fuse) {
        QW4P_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "prefill_bf16_gemm: hc_count out of range");
        QW4P_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)), "prefill_bf16_gemm: hc_x view too small");
        QW4P_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)), "prefill_bf16_gemm: hc_inj view too small");
    }
    if (a.rows > 65535u || (a.x.dev_addr % 2u) != 0u || (a.w.dev_addr % 2u) != 0u || (a.y.dev_addr % yb) != 0u) {
        return false; // HcWrite grid.y limit / element misalignment: not handled
    }

    void* st      = s.raw_stream();
    bool  handled = false;
    if (!launch) {
        QW4P_TRY(detail::lt_prewarm_bf16(st, a.x.dev_ptr<const uint16_t>(), xs, a.w.dev_ptr<const uint16_t>(),
                                         a.y.dev_ptr<const void>(), ys, a.rows, a.n, a.k, a.out_f32, &handled));
        return handled;
    }
    QW4P_TRY(detail::lt_gemm_bf16(st, a.x.dev_ptr<const uint16_t>(), xs, a.w.dev_ptr<const uint16_t>(),
                                  a.y.dev_ptr<void>(), ys, a.rows, a.n, a.k, a.out_f32, &handled));
    if (!handled) {
        return false; // no cuBLASLt algorithm: nothing was written
    }
    if (a.hc_fuse) {
        QW4P_TRY(detail::launch_prefill_hc_write(st, a.hc_x.dev_ptr<uint16_t>(), a.y.dev_ptr<const uint16_t>(),
                                                 a.hc_inj.dev_ptr<const uint16_t>(), a.rows, a.n, ys, a.hc_count, hs,
                                                 is));
    }
    return true;
}

bool prefill_bf16_gemm(CudaStream& s, const Bf16GemvArgs& a, Status* err) {
    return prepare_bf16_gemm(s, a, true, err);
}

bool prewarm_bf16_gemm(CudaStream& s, const Bf16GemvArgs& a, Status* err) {
    return prepare_bf16_gemm(s, a, false, err);
}

// =================================================================================================================
// Exact-replica any-rows GEMV
// =================================================================================================================
bool prefill_bf16_gemv_rows(CudaStream& s, const Bf16GemvArgs& a, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || a.rows < kTcMinRows) {
        return false;
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4P_REQUIRE(a.n > 0u && a.k > 0u, "prefill_bf16_gemv_rows: empty shape");
    QW4P_REQUIRE(xs >= a.k && ys >= a.n, "prefill_bf16_gemv_rows: stride smaller than row");
    QW4P_REQUIRE(!(a.hc_fuse && a.out_f32), "prefill_bf16_gemv_rows: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4P_REQUIRE(has(a.w, uint64_t(a.n) * a.k * 2u), "prefill_bf16_gemv_rows: weight view too small");
    QW4P_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "prefill_bf16_gemv_rows: x view too small");
    QW4P_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "prefill_bf16_gemv_rows: y view too small");
    if (a.hc_fuse) {
        QW4P_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "prefill_bf16_gemv_rows: hc_count out of range");
        QW4P_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)),
                     "prefill_bf16_gemv_rows: hc_x view too small");
        QW4P_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)), "prefill_bf16_gemv_rows: hc_inj view too small");
    }
    if ((a.k % 8u) != 0u || (xs % 8u) != 0u || !aligned(a.x, 16u) || !aligned(a.w, 16u)) {
        return false; // uint4 loads impossible: not handled (the exact dispatcher reports it)
    }
    Qw4GemvParams p = gemv_params(a.rows, a.n, a.k, xs, ys);
    p.out_f32       = a.out_f32 ? 1u : 0u;
    p.hc_fuse       = a.hc_fuse ? 1u : 0u;
    p.hc_count      = a.hc_count;
    p.hc_row_stride = hs;
    p.inj_stride    = is;
    QW4P_TRY(detail::launch_prefill_gemv_rows(s.raw_stream(), p, a.x.dev_ptr<const uint16_t>(),
                                              a.w.dev_ptr<const uint16_t>(), a.y.dev_ptr<void>(),
                                              a.hc_fuse ? a.hc_x.dev_ptr<uint16_t>() : nullptr,
                                              a.hc_fuse ? a.hc_inj.dev_ptr<const uint16_t>() : nullptr));
    return true;
}

// =================================================================================================================
// Sparse-MoE block
// =================================================================================================================
uint64_t moe_group_ws_bytes(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept {
    return detail::moe_ws_layout(rows, top_k, n_experts).words * 4u;
}

bool prefill_moe_layer(const Qwen4Kernels& k, CudaStream& s, const MoeLayerArgs& a, const BufferView& group_ws,
                       Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || a.rows < kTcMinRows) {
        return false;
    }
    const MoeExpertWeights& ew = a.experts;
    const uint32_t R = a.rows, K = a.top_k, D = ew.d_model, I = ew.d_ff, E = ew.n_experts, Is = a.shared_ff;
    QW4P_REQUIRE(k.ready(), "prefill_moe_layer: kernels not initialised");
    QW4P_REQUIRE(D > 0u && I > 0u && E > 0u && Is > 0u, "prefill_moe_layer: empty shape");
    QW4P_REQUIRE(E <= 1024u && K > 0u && K <= 16u && K <= E, "prefill_moe_layer: bad n_experts / top_k");
    if ((D % 128u) != 0u || (I % 128u) != 0u || (Is % 128u) != 0u) {
        return false; // FP8_Block128 / MMA tiling needs 128-multiples: not handled
    }
    const uint64_t P = uint64_t(R) * K;
    if (P > 0xFFFFFFFFull || detail::moe_ws_layout(R, K, E).max_tiles > 65535u || R > 65535u) {
        return false; // grid limits: not handled
    }

    // Weights.
    const uint64_t wb = uint64_t(E) * I * D;
    const uint64_t sb = uint64_t(E) * (I / 128u) * (D / 128u) * 4u;
    QW4P_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb),
                 "prefill_moe_layer: expert weight view too small");
    QW4P_REQUIRE(has(ew.s_gate, sb) && has(ew.s_up, sb) && has(ew.s_down, sb),
                 "prefill_moe_layer: expert scale view too small");
    QW4P_REQUIRE(has(a.w_router, uint64_t(E) * D * 2u), "prefill_moe_layer: router weight view too small");
    QW4P_REQUIRE(has(a.w_sh_gate, uint64_t(Is) * D * 2u) && has(a.w_sh_up, uint64_t(Is) * D * 2u) &&
                     has(a.w_sh_down, uint64_t(D) * Is * 2u) && has(a.w_sh_gate_scalar, uint64_t(D) * 2u),
                 "prefill_moe_layer: shared expert weight view too small");
    // Activations / scratch (all sized for R rows).
    QW4P_REQUIRE(has(a.x, uint64_t(R) * D * 2u), "prefill_moe_layer: x view too small");
    QW4P_REQUIRE(has(a.logits, uint64_t(R) * E * 2u) && has(a.probs, uint64_t(R) * E * 4u),
                 "prefill_moe_layer: logits / probs scratch too small for rows");
    QW4P_REQUIRE(has(a.ids, P * 4u) && has(a.weights, P * 2u), "prefill_moe_layer: ids / weights too small for rows");
    QW4P_REQUIRE(has(a.h, P * I * 2u) && has(a.y_experts, P * D * 2u),
                 "prefill_moe_layer: h / y_experts scratch too small for rows");
    QW4P_REQUIRE(has(a.sh_g, uint64_t(R) * Is * 2u) && has(a.sh_u, uint64_t(R) * Is * 2u) &&
                     has(a.sh_h, uint64_t(R) * Is * 2u) && has(a.sh_out, uint64_t(R) * D * 2u) &&
                     has(a.sh_gate, uint64_t(R) * 2u),
                 "prefill_moe_layer: shared expert scratch too small for rows");
    QW4P_REQUIRE(has(a.out, uint64_t(R) * D * 2u), "prefill_moe_layer: out view too small");
    if (a.hc_fuse) {
        QW4P_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "prefill_moe_layer: hc_count out of range");
        QW4P_REQUIRE(has(a.hc_x, uint64_t(R) * a.hc_count * D * 2u) && has(a.hc_inj, uint64_t(R) * a.hc_count * 2u),
                     "prefill_moe_layer: hc views too small");
    }
    QW4P_REQUIRE(has(group_ws, moe_group_ws_bytes(R, K, E)) && aligned(group_ws, 4u),
                 "prefill_moe_layer: group_ws too small or misaligned");
    // Vector-load alignment of the fast kernels (else: not handled).
    if (!aligned(a.x, 16u) || !aligned(a.h, 16u) || !aligned(a.sh_h, 16u) || !aligned(a.w_router, 16u) ||
        !aligned(a.w_sh_gate, 16u) || !aligned(a.w_sh_up, 16u) || !aligned(a.w_sh_down, 16u) ||
        !aligned(a.w_sh_gate_scalar, 16u) || !aligned(ew.w_gate, 4u) || !aligned(ew.w_up, 4u) ||
        !aligned(ew.w_down, 4u) || !aligned(ew.s_gate, 4u) || !aligned(ew.s_up, 4u) || !aligned(ew.s_down, 4u) ||
        !aligned(a.y_experts, 4u) || !aligned(a.ids, 4u)) {
        return false;
    }

    void* st = s.raw_stream();

    // 1. Router logits + shared-expert scalar gate: bitwise replicas of the exact GEMV (routing == exact path).
    QW4P_TRY(detail::launch_prefill_gemv_rows(st, gemv_params(R, E, D, D, E), a.x.dev_ptr<const uint16_t>(),
                                              a.w_router.dev_ptr<const uint16_t>(), a.logits.dev_ptr<void>(), nullptr,
                                              nullptr));
    QW4P_TRY(detail::launch_prefill_gemv_rows(st, gemv_params(R, 1u, D, D, 1u), a.x.dev_ptr<const uint16_t>(),
                                              a.w_sh_gate_scalar.dev_ptr<const uint16_t>(), a.sh_gate.dev_ptr<void>(),
                                              nullptr, nullptr));
    // 2. Shared expert gate / up projections (tensor cores).
    QW4P_TRY(gemm_or_exact(st, a.x, D, a.w_sh_gate, a.sh_g, Is, R, Is, D));
    QW4P_TRY(gemm_or_exact(st, a.x, D, a.w_sh_up, a.sh_u, Is, R, Is, D));
    // 3. Exact routing (any rows): softmax -> top-k (value desc, id asc) -> renormalised BF16 weights.
    const MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, R, E, K, E};
    QW4P_TRY(k.moe_route(s, ra));
    // 4. Shared expert SwiGLU + down projection.
    const SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, R, Is, 0u, 0u, 0u};
    QW4P_TRY(k.swiglu(s, sw));
    QW4P_TRY(gemm_or_exact(st, a.sh_h, Is, a.w_sh_down, a.sh_out, D, R, D, Is));
    // 5. Routed experts: expert-grouped FP8_Block128 MMA GEMMs.
    detail::MoeGroupLaunch m{};
    m.x         = a.x.dev_ptr<const uint16_t>();
    m.ids       = a.ids.dev_ptr<const int32_t>();
    m.weights   = a.weights.dev_ptr<const uint16_t>();
    m.w_gate    = ew.w_gate.dev_ptr<const uint8_t>();
    m.s_gate    = ew.s_gate.dev_ptr<const float>();
    m.w_up      = ew.w_up.dev_ptr<const uint8_t>();
    m.s_up      = ew.s_up.dev_ptr<const float>();
    m.w_down    = ew.w_down.dev_ptr<const uint8_t>();
    m.s_down    = ew.s_down.dev_ptr<const float>();
    m.h         = a.h.dev_ptr<uint16_t>();
    m.y         = a.y_experts.dev_ptr<uint16_t>();
    m.ws        = group_ws.dev_ptr<void>();
    m.rows      = R;
    m.top_k     = K;
    m.n_experts = E;
    m.d_model   = D;
    m.d_ff      = I;
    QW4P_TRY(detail::launch_prefill_moe_experts(st, m));
    // 6. Exact combine (ascending expert id) + shared expert gate + fused HcWrite: the ONLY caller-visible write.
    MoeCombineArgs cb{};
    cb.y_experts   = a.y_experts;
    cb.ids         = a.ids;
    cb.shared      = a.sh_out;
    cb.shared_gate = a.sh_gate;
    cb.out         = a.out;
    cb.hc_x        = a.hc_x;
    cb.hc_inj      = a.hc_inj;
    cb.rows        = R;
    cb.top_k       = K;
    cb.d_model     = D;
    cb.gate_stride = 1u;
    cb.has_shared  = true;
    cb.hf_bitwise  = a.hf_bitwise;
    cb.hc_fuse     = a.hc_fuse;
    cb.hc_count    = a.hc_count;
    cb.y_discard   = a.y_discard;
    QW4P_TRY(k.moe_combine(s, cb));
    return true;
}

// =================================================================================================================
// Gated (Q)SA attention prefill
// =================================================================================================================
bool prefill_qsa_attn(CudaStream& s, const AttnArgs& a, Status* err, const QsaUnionScratch* union_sc) {
    reset(err);
    if (!tc_prefill_enabled() || a.rows < kTcMinRows) {
        return false;
    }
    QW4P_REQUIRE(a.heads > 0u && a.hk > 0u && (a.heads % a.hk) == 0u, "prefill_qsa_attn: bad head geometry");
    QW4P_REQUIRE(a.head_dim >= 32u && a.head_dim <= QW4_ATTN_MAX_HEAD_DIM && (a.head_dim % 32u) == 0u,
                 "prefill_qsa_attn: head_dim must be multiple 32 in [32, 256]");
    QW4P_REQUIRE(a.page_tokens > 0u, "prefill_qsa_attn: page_tokens must be > 0");
    const uint32_t qhs = or_default(a.q_head_stride, a.head_dim);
    const uint32_t ghs = or_default(a.g_head_stride, a.head_dim);
    const uint32_t ohs = or_default(a.o_head_stride, a.head_dim);
    const uint32_t qrs = or_default(a.q_row_stride, a.heads * qhs);
    const uint32_t grs = or_default(a.g_row_stride, a.heads * ghs);
    const uint32_t ors = or_default(a.o_row_stride, a.heads * ohs);
    const uint64_t last_pos = uint64_t(a.pos0) + a.rows - 1u;
    QW4P_REQUIRE(last_pos < 0x7FFFFFFFull, "prefill_qsa_attn: positions exceed int32");
    const uint64_t last_page = last_pos / a.page_tokens;
    QW4P_REQUIRE(has(a.q, span(a.rows, qrs, 0u, 2u) + span(a.heads, qhs, a.head_dim, 2u)),
                 "prefill_qsa_attn: q view too small");
    QW4P_REQUIRE(has(a.gate, span(a.rows, grs, 0u, 2u) + span(a.heads, ghs, a.head_dim, 2u)),
                 "prefill_qsa_attn: gate too small");
    QW4P_REQUIRE(has(a.out, span(a.rows, ors, 0u, 2u) + span(a.heads, ohs, a.head_dim, 2u)),
                 "prefill_qsa_attn: out too small");
    QW4P_REQUIRE(has(a.page_table, (last_page + 1u) * 4u), "prefill_qsa_attn: page_table too small");
    QW4P_REQUIRE(a.k_pool.valid() && a.v_pool.valid(), "prefill_qsa_attn: pools required");
    if (a.sparse) {
        QW4P_REQUIRE(a.sel_stride > 0u, "prefill_qsa_attn: sel_stride must be > 0");
        QW4P_REQUIRE(has(a.sel, uint64_t(a.rows) * a.sel_stride * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                     "prefill_qsa_attn: sparse selection views too small");
    }
    if (!aligned(a.k_pool, 16u) || !aligned(a.v_pool, 16u)) {
        return false; // 16-byte KV tile loads impossible: not handled
    }
    Qw4AttnParams p{};
    p.rows          = a.rows;
    p.pos0          = a.pos0;
    p.heads         = a.heads;
    p.hk            = a.hk;
    p.head_dim      = a.head_dim;
    p.page_tokens   = a.page_tokens;
    p.q_row_stride  = qrs;
    p.q_head_stride = qhs;
    p.g_row_stride  = grs;
    p.g_head_stride = ghs;
    p.o_row_stride  = ors;
    p.o_head_stride = ohs;
    p.sparse        = a.sparse ? 1u : 0u;
    p.sel_stride    = a.sel_stride;
    p.scale         = a.scale > 0.0f ? a.scale : 1.0f / std::sqrt(static_cast<float>(a.head_dim));

    uint32_t  union_br     = 0u;
    uint32_t  union_stride = 0u;
    int32_t*  u_groups     = nullptr;
    uint8_t*  u_mask       = nullptr;
    uint32_t* u_count      = nullptr;
    if (a.sparse && union_sc != nullptr && qsa_union_enabled() && (a.heads / a.hk) == 8u && a.rows >= 2u &&
        a.sel_stride <= 512u && union_sc->union_groups.valid() && union_sc->union_mask.valid() &&
        union_sc->union_count.valid() && aligned(union_sc->union_groups, 4u) &&
        aligned(union_sc->union_count, 4u)) {
        const uint32_t cand_br = 2u;
        const uint32_t nblk    = ceil_div(a.rows, cand_br);
        const uint32_t u_str   = cand_br * (a.sel_stride + 1u);
        if (nblk <= 65535u && has(union_sc->union_groups, uint64_t(nblk) * u_str * 4u) &&
            has(union_sc->union_mask, uint64_t(nblk) * u_str) && has(union_sc->union_count, uint64_t(nblk) * 4u)) {
            union_br     = cand_br;
            union_stride = u_str;
            u_groups     = union_sc->union_groups.dev_ptr<int32_t>();
            u_mask       = union_sc->union_mask.dev_ptr<uint8_t>();
            u_count      = union_sc->union_count.dev_ptr<uint32_t>();
        }
    }

    QW4P_TRY(detail::launch_qsa_attn_prefill(s.raw_stream(), p, a.q.dev_ptr<const uint16_t>(),
                                             a.gate.dev_ptr<const uint16_t>(), a.k_pool.dev_ptr<const uint16_t>(),
                                             a.v_pool.dev_ptr<const uint16_t>(), a.page_table.dev_ptr<const int32_t>(),
                                             a.sparse ? a.sel.dev_ptr<const int32_t>() : nullptr,
                                             a.sparse ? a.sel_count.dev_ptr<const uint32_t>() : nullptr,
                                             a.out.dev_ptr<uint16_t>(), union_br, union_stride, u_groups, u_mask,
                                             u_count, union_br != 0u && qsa_br2_v3_enabled()));
    return true;
}

// =================================================================================================================
// v0.20.0 QSA top-k prefill (0-bit == Qwen4Kernels::qsa_topk)
// =================================================================================================================
bool prefill_qsa_topk(CudaStream& s, const QsaTopkArgs& a, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || !qsa_topk_v2_enabled()) {
        return false;
    }
    // Validation mirrors Qwen4Kernels::qsa_topk exactly (same defaults, same view checks).
    QW4P_REQUIRE(a.rows > 0u && a.budget_groups > 0u, "prefill_qsa_topk: bad shape");
    const uint32_t ng   = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    const uint32_t ng1  = ng > 1u ? ng : 1u;
    const uint32_t ss   = or_default(a.score_stride, ng1);
    const uint32_t sls  = or_default(a.sel_stride, a.budget_groups);
    const uint32_t need = a.budget_groups < ng1 ? a.budget_groups : ng1;
    QW4P_REQUIRE(sls >= need, "prefill_qsa_topk: sel_stride too small");
    QW4P_REQUIRE(ng == 0u || has(a.scores, span(a.rows, ss, ng, 4u)), "prefill_qsa_topk: scores view too small");
    QW4P_REQUIRE(has(a.sel, uint64_t(a.rows) * sls * 4u) && has(a.sel_count, uint64_t(a.rows) * 4u),
                 "prefill_qsa_topk: sel views too small");
    const Qw4QsaTopkParams p{a.rows, a.pos0, a.budget_groups, ss, sls, 0u, 0u, 0u};
    QW4P_TRY(detail::launch_qsa_topk_v20(s.raw_stream(), p, ng == 0u ? nullptr : a.scores.dev_ptr<const uint32_t>(),
                                         a.sel.dev_ptr<int32_t>(), a.sel_count.dev_ptr<uint32_t>()));
    return true;
}

// =================================================================================================================
// QSA indexer score TC prefill (m16n8k16 BF16 Tensor Core)
// =================================================================================================================
bool prefill_qsa_score(CudaStream& s, const QsaScoreArgs& a, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || !qsa_score_tc_enabled() || a.rows < 16u) {
        return false;
    }
    QW4P_REQUIRE(a.n_heads > 0u, "prefill_qsa_score: bad n_heads");
    const uint32_t ng = (a.pos0 + a.rows) / QW4_QSA_RATIO;
    if (ng < 16u) {
        return false;
    }
    const uint32_t qrs = or_default(a.q_row_stride, a.n_heads * a.q_head_stride);
    const uint32_t ss  = or_default(a.score_stride, ng);
    QW4P_REQUIRE(ss >= ng, "prefill_qsa_score: score_stride smaller than cg");
    QW4P_REQUIRE(has(a.q, span(a.rows, qrs, 0u, 2u) + span(a.n_heads, a.q_head_stride, QW4_QSA_DIM, 2u)),
                 "prefill_qsa_score: q view too small");
    QW4P_REQUIRE(has(a.pool, uint64_t(ng) * QW4_QSA_DIM * 2u), "prefill_qsa_score: pool view too small");
    QW4P_REQUIRE(has(a.scores, span(a.rows, ss, ng, 4u)), "prefill_qsa_score: scores view too small");
    if (ceil_div(a.rows, 64u) > 65535u) {
        return false; // grid.y limit
    }
    const Qw4QsaScoreParams p{a.rows, a.pos0, a.n_heads, qrs, a.q_head_stride, ss, ng, 0u};
    QW4P_TRY(detail::launch_qsa_score_tc(s.raw_stream(), p, a.q.dev_ptr<const uint16_t>(),
                                         a.pool.dev_ptr<const uint16_t>(), a.scores.dev_ptr<float>()));
    return true;
}

// =================================================================================================================
// GDN chunk TF32 TC prefill (n_chunks >= 1)
// =================================================================================================================
bool prefill_gdn_chunk(CudaStream& s, const GdnChunkArgs& a, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || !gdn_chunk_tc_enabled()) {
        return false;
    }
    QW4P_REQUIRE(a.hv > 0u && a.hk > 0u && a.hv >= a.hk && (a.hv % a.hk) == 0u && a.hv <= 65535u,
                 "prefill_gdn_chunk: bad head geometry");
    QW4P_REQUIRE(a.tokens > 0u, "prefill_gdn_chunk: tokens must be > 0");
    const uint32_t nch = ceil_div(a.tokens, QW4_GDN_CHUNK);
    if (nch < 1u || nch > 65535u) {
        return false;
    }
    const uint32_t width  = 2u * a.hk * QW4_GDN_DK + a.hv * QW4_GDN_DV;
    const uint32_t qs     = or_default(a.qkv_stride, width);
    const uint64_t sbytes = uint64_t(a.hv) * QW4_GDN_DK * QW4_GDN_DV * 4u;
    QW4P_REQUIRE(qs >= width, "prefill_gdn_chunk: qkv_stride smaller than width");
    QW4P_REQUIRE(has(a.qkv, span(a.tokens, qs, width, 2u)), "prefill_gdn_chunk: qkv view too small");
    QW4P_REQUIRE(has(a.beta, uint64_t(a.tokens) * a.hv * 4u) && has(a.g, uint64_t(a.tokens) * a.hv * 4u),
                 "prefill_gdn_chunk: gate views too small");
    QW4P_REQUIRE(has(a.work, gdn_chunk_work_bytes(a.tokens, a.hv)), "prefill_gdn_chunk: work view too small");
    QW4P_REQUIRE(has(a.state_in, sbytes) && has(a.state_out, sbytes), "prefill_gdn_chunk: state views too small");
    QW4P_REQUIRE(a.state_in.dev_addr == a.state_out.dev_addr || !overlaps(a.state_in, a.state_out),
                 "prefill_gdn_chunk: state_out must equal or not overlap state_in");
    QW4P_REQUIRE(has(a.out, uint64_t(a.tokens) * a.hv * QW4_GDN_DV * 2u), "prefill_gdn_chunk: out view too small");
    const Qw4GdnChunkParams p{a.tokens, nch, a.hv, a.hk, qs, 0u, 0u, 0u};
    QW4P_TRY(detail::launch_gdn_chunk_tc(s.raw_stream(), p, a.qkv.dev_ptr<const uint16_t>(),
                                         a.beta.dev_ptr<const float>(), a.g.dev_ptr<const float>(),
                                         a.work.dev_ptr<float>(), a.state_in.dev_ptr<const float>(),
                                         a.state_out.dev_ptr<float>(), a.out.dev_ptr<uint16_t>()));
    return true;
}

// =================================================================================================================
// v0.20.0 GDN RMSNormGated prefill (bitwise == Qwen4Kernels::rmsnorm_gated)
// =================================================================================================================
bool prefill_rmsnorm_gated(CudaStream& s, const GatedNormArgs& a, Status* err) {
    reset(err);
    if (!tc_prefill_enabled() || !gdn_prefill_v2_enabled()) {
        return false;
    }
    QW4P_REQUIRE(a.rows > 0u && a.heads > 0u && a.dim > 0u && (a.dim % 32u) == 0u,
                 "prefill_rmsnorm_gated: bad shape");
    const uint32_t width = a.heads * a.dim;
    const uint32_t xs    = or_default(a.x_row_stride, width);
    const uint32_t zs    = or_default(a.z_row_stride, width);
    const uint32_t ys    = or_default(a.y_row_stride, width);
    QW4P_REQUIRE(has(a.x, span(a.rows, xs, width, 2u)) && has(a.z, span(a.rows, zs, width, 2u)) &&
                     has(a.y, span(a.rows, ys, width, 2u)) && has(a.w, uint64_t(a.dim) * 2u),
                 "prefill_rmsnorm_gated: view too small");
    if (a.dim != 128u || a.rows > 65535u || !aligned(a.x, 16u) ||
        !aligned(a.z, 16u) || !aligned(a.y, 16u) || !aligned(a.w, 16u) || (xs % 8u) != 0u || (zs % 8u) != 0u ||
        (ys % 8u) != 0u) {
        return false; // 16 B row IO impossible / unsupported dim: not handled (exact dispatcher is bitwise the same)
    }
    const Qw4GatedNormParams p{a.rows, a.heads, a.dim, xs, zs, ys, a.eps, 0u};
    QW4P_TRY(detail::launch_gdn_rmsnorm_gated_v20(s.raw_stream(), p, a.x.dev_ptr<const uint16_t>(),
                                                  a.z.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint16_t>(),
                                                  a.y.dev_ptr<uint16_t>()));
    return true;
}

#undef QW4P_TRY
#undef QW4P_REQUIRE

} // namespace stator::qwen4::prefill
