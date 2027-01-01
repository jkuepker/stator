// src/models/qwen4/kernels/qw4_nvfp4_dispatch.cpp — Qwen4 v0.3.0 NVFP4_G16 routed-expert entrypoints
// (stator::qwen4::nvfp4). Pure C++20 host translation unit: argument validation, the STATOR_NO_V03_NVFP4_MMA rollback
// flag, and orchestration of the launchers in qw4_nvfp4_exact.cu / qw4_nvfp4_mma.cu plus the exact Qwen4Kernels
// dispatchers (bf16_gemv / route / swiglu / union / combine) and the prefill BF16 helpers (cuBLASLt GEMM, bitwise
// any-rows GEMV replica). See qw4_nvfp4_dispatch.hpp for the contracts. v0.9.0: STATOR_NO_V09_NVFP4_VEC16 rollback,
// vec16 routing of the exact GEMV / routed experts, nvfp4_gemv_multi_exact and nvfp4_swiglu_gemv_exact. v0.11.0:
// STATOR_NO_V11_{B16_GEMV, GROUPED_V16, R1_MOE_TUNING, W4A8_FAST} flags, rows == 1 union skip in nvfp4_moe_exact,
// rows <= 8 pair router / rows <= 16 fused NVFP4 shared SwiGLU in nvfp4_moe_mma (BITWISE == the sequences replaced).
// v0.18.0: STATOR_NO_V18_{NVFP4_GEMV_V2, MOE_EXACT_V2} flags (nvfp4_gemv_v2_enabled / moe_exact_v2_enabled), consumed by
// the vec16 launchers in qw4_nvfp4_exact.cu for rows 1..4 (V2 kernels, BITWISE == the rollback). v0.19.0 / v0.20:
// STATOR_NO_V19_R56_V18_EXACT (rows 5..6) / STATOR_NO_V20_R78_V18_EXACT (rows 7..8), same spelling and contract.
// v0.24.0 (TP = 2 / 1K prefill; read per launch inside the .cu launchers, nothing here caches them):
// STATOR_NO_V24_MXF4_TP2 / STATOR_NO_V24_MXF4_1K (qw4_nvfp4_mma.cu: d_ff == 256 on the A-resident V22 / W4A8 down
// kernels, rows in [512, 1024] on the V22 MoE) and STATOR_NO_V24_MOE_EXACT_TP2 (qw4_nvfp4_exact.cu: 32-lane V2 routed
// gate_up at d_ff = 256 / d_model = 2048). nvfp4_moe_mma passes preserve_h = false and y_experts as m.y; the routed
// kernels never see hc_fuse / y_discard / the TP all-reduce: moe_combine (the last launch) applies them unchanged.
//
// Ordering guarantees: every view is validated for the full row count BEFORE the first launch, and the combine
// (+ fused HcWrite), the only caller-visible write, is always the last launch.

#include "qw4_nvfp4_dispatch.hpp"

#include "qw4_fp8row_dispatch.hpp"
#include "qw4_prefill_dispatch.hpp"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>

namespace stator::qwen4::nvfp4 {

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

// v0.9.0 vec16 weight preconditions: 16-byte aligned packed E2M1 rows (k % 64 == 0 keeps every row aligned) and
// 2-byte aligned E4M3 scale pairs. Shared by every view of the weights => identical for every row count (G0).
inline bool v16_weights(const BufferView& w, const BufferView& s_block) noexcept {
    return aligned(w, 16u) && aligned(s_block, 2u);
}

inline uint32_t or_default(uint32_t v, uint32_t d) noexcept {
    return v != 0u ? v : d;
}

inline uint32_t min_u32(uint32_t a, uint32_t b) noexcept {
    return a < b ? a : b;
}

// Bytes of a strided row-major tensor: (rows - 1) * stride + width elements.
inline uint64_t span(uint32_t rows, uint32_t stride, uint32_t width, uint32_t elem) noexcept {
    return rows == 0u ? 0u : (uint64_t(rows - 1u) * stride + width) * elem;
}

// Status-returning functions.
#define QW4N_REQUIRE(cond, msg) \
    do {                        \
        if (!(cond)) {          \
            return bad(msg);    \
        }                       \
    } while (0)

#define QW4N_TRY(expr)              \
    do {                            \
        Status _st = (expr);        \
        if (!_st.ok()) {            \
            return _st;             \
        }                           \
    } while (0)

// bool + Status* functions (MMA calling convention).
#define QW4N_MREQUIRE(cond, msg)        \
    do {                                \
        if (!(cond)) {                  \
            return fail(err, bad(msg)); \
        }                               \
    } while (0)

#define QW4N_MTRY(expr)                       \
    do {                                      \
        Status _st = (expr);                  \
        if (!_st.ok()) {                      \
            return fail(err, std::move(_st)); \
        }                                     \
    } while (0)

// Sizes of one layer's stacked NVFP4 experts (gate / up: [E, I, D], down: [E, D, I]). Alignment is checked by the
// callers (exact: InvalidArgument for the F32 tensor scales; MMA: not handled).
Status check_experts(const Nvfp4ExpertWeights& ew) {
    const uint32_t E = ew.n_experts, D = ew.d_model, I = ew.d_ff;
    QW4N_REQUIRE(E > 0u && E <= 1024u && D > 0u && I > 0u, "nvfp4 moe: bad expert shape (E must be 1..1024)");
    QW4N_REQUIRE((D % kNvfp4KAlign) == 0u && (I % kNvfp4KAlign) == 0u,
                 "nvfp4 moe: d_model / d_ff must be multiples of 64");
    const uint64_t wb = Nvfp4ExpertWeights::data_bytes(E, I, D); // == data_bytes(E, D, I)
    const uint64_t sb = Nvfp4ExpertWeights::block_scale_bytes(E, I, D);
    const uint64_t tb = uint64_t(E) * 4u;
    QW4N_REQUIRE(has(ew.w_gate, wb) && has(ew.w_up, wb) && has(ew.w_down, wb), "nvfp4 moe: expert weight view too small");
    QW4N_REQUIRE(has(ew.s_gate_block, sb) && has(ew.s_up_block, sb) && has(ew.s_down_block, sb),
                 "nvfp4 moe: expert block-scale view too small");
    QW4N_REQUIRE(has(ew.s_gate_tensor, tb) && has(ew.s_up_tensor, tb) && has(ew.s_down_tensor, tb),
                 "nvfp4 moe: expert tensor-scale view too small");
    return Status::Ok();
}

inline bool tensor_scales_aligned(const Nvfp4ExpertWeights& ew) noexcept {
    return aligned(ew.s_gate_tensor, 4u) && aligned(ew.s_up_tensor, 4u) && aligned(ew.s_down_tensor, 4u);
}

detail::Nvfp4ExpertPtrs expert_ptrs(const Nvfp4ExpertWeights& ew) noexcept {
    detail::Nvfp4ExpertPtrs p{};
    p.w_gate  = ew.w_gate.dev_ptr<const uint8_t>();
    p.sb_gate = ew.s_gate_block.dev_ptr<const uint8_t>();
    p.st_gate = ew.s_gate_tensor.dev_ptr<const float>();
    p.w_up    = ew.w_up.dev_ptr<const uint8_t>();
    p.sb_up   = ew.s_up_block.dev_ptr<const uint8_t>();
    p.st_up   = ew.s_up_tensor.dev_ptr<const float>();
    p.w_down  = ew.w_down.dev_ptr<const uint8_t>();
    p.sb_down = ew.s_down_block.dev_ptr<const uint8_t>();
    p.st_down = ew.s_down_tensor.dev_ptr<const float>();
    return p;
}

// ---------------------------------------------------------------------------------------------------------------
// Shared-expert projections (v0.8.0 QuantKind dispatch). y[rows, n] = W . x[rows, k], dense rows (x stride k,
// y stride n). gate / up: n = I_s, k = D, x = a.x; down: n = D, k = I_s, x = a.sh_h.
// ---------------------------------------------------------------------------------------------------------------
struct ShProj {
    QuantKind   q = QuantKind::None;
    BufferView  w;
    BufferView  aux1; // FP8_PerRow: row_scale F32 [n]; NVFP4_G16: s_block E4M3 [n, k / 16]
    BufferView  aux2; // NVFP4_G16: s_tensor F32 [1] (optional)
    uint32_t    n    = 0;
    uint32_t    k    = 0;
    const char* name = "";
};

ShProj sh_proj(const Nvfp4MoeLayerArgs& a, uint32_t which) noexcept { // 0 = gate, 1 = up, 2 = down
    ShProj p{};
    const uint32_t D = a.experts.d_model, Is = a.shared_ff;
    if (which == 0u) {
        p.q = a.sh_gate_quant; p.w = a.w_sh_gate; p.aux1 = a.sh_gate_aux1; p.aux2 = a.sh_gate_aux2;
        p.n = Is; p.k = D; p.name = "nvfp4 moe: shared gate_proj";
    } else if (which == 1u) {
        p.q = a.sh_up_quant; p.w = a.w_sh_up; p.aux1 = a.sh_up_aux1; p.aux2 = a.sh_up_aux2;
        p.n = Is; p.k = D; p.name = "nvfp4 moe: shared up_proj";
    } else {
        p.q = a.sh_down_quant; p.w = a.w_sh_down; p.aux1 = a.sh_down_aux1; p.aux2 = a.sh_down_aux2;
        p.n = D; p.k = Is; p.name = "nvfp4 moe: shared down_proj";
    }
    return p;
}

inline Status bad_sh(const ShProj& p, const char* msg) {
    return Status::Err(ErrorCode::InvalidArgument, std::string(p.name) + ": " + msg);
}

// View sizes (InvalidArgument) + supported QuantKind (None / FP8_PerRow / NVFP4_G16, else InvalidArgument).
Status check_sh_sizes(const ShProj& p) {
    const uint64_t nk = uint64_t(p.n) * p.k;
    switch (p.q) {
        case QuantKind::None:
            if (!has(p.w, nk * 2u)) {
                return bad_sh(p, "BF16 weight view too small");
            }
            return Status::Ok();
        case QuantKind::FP8_PerRow:
            if (!has(p.w, nk) || !has(p.aux1, uint64_t(p.n) * 4u)) {
                return bad_sh(p, "FP8_PerRow weight / row_scale (aux1) view too small");
            }
            return Status::Ok();
        case QuantKind::NVFP4_G16:
            if ((p.k % kNvfp4GroupSize) != 0u || !has(p.w, Nvfp4ExpertWeights::data_bytes(1u, p.n, p.k)) ||
                !has(p.aux1, Nvfp4ExpertWeights::block_scale_bytes(1u, p.n, p.k))) {
                return bad_sh(p, "NVFP4_G16 weight / s_block (aux1) view too small");
            }
            if (p.aux2.valid() && (p.aux2.size < 4u || !aligned(p.aux2, 4u))) {
                return bad_sh(p, "NVFP4_G16 s_tensor (aux2) must be F32 [1], 4-byte aligned");
            }
            return Status::Ok();
        default:
            return bad_sh(p, "unsupported QuantKind (expected None, FP8_PerRow or NVFP4_G16)");
    }
}

// Shape / alignment preconditions of the exact GEMV serving `p` on activations `x` (dense, stride k).
bool sh_supported(const ShProj& p, const BufferView& x) noexcept {
    switch (p.q) {
        case QuantKind::None: return aligned(p.w, 16u) && (p.k % 8u) == 0u;
        case QuantKind::FP8_PerRow:
            return (p.k % 16u) == 0u && aligned(x, 16u) && aligned(p.w, 16u) && aligned(p.aux1, 4u);
        case QuantKind::NVFP4_G16: return (p.k % kNvfp4KAlign) == 0u && aligned(x, 4u);
        default: return false;
    }
}

// Every view of a full MoE layer for `R` rows (dense layouts, like MoeLayerArgs). `exact` additionally requires the
// union scratch (min(R, 8) rows: the exact path processes at most 8 rows per launch).
Status validate_layer(const Nvfp4MoeLayerArgs& a, uint32_t R, bool exact) {
    const Nvfp4ExpertWeights& ew = a.experts;
    const uint32_t K = a.top_k, D = ew.d_model, I = ew.d_ff, E = ew.n_experts, Is = a.shared_ff;
    QW4N_REQUIRE(R > 0u, "nvfp4 moe: rows must be > 0");
    QW4N_REQUIRE(Is > 0u, "nvfp4 moe: shared_ff must be > 0");
    QW4N_REQUIRE(K > 0u && K <= 16u && K <= E, "nvfp4 moe: top_k must be 1..min(16, n_experts)");
    QW4N_TRY(check_experts(ew));
    const uint64_t P = uint64_t(R) * K;
    QW4N_REQUIRE(has(a.w_router, uint64_t(E) * D * 2u), "nvfp4 moe: router weight view too small");
    for (uint32_t which = 0u; which < 3u; ++which) {
        QW4N_TRY(check_sh_sizes(sh_proj(a, which)));
    }
    QW4N_REQUIRE(has(a.w_sh_gate_scalar, uint64_t(D) * 2u), "nvfp4 moe: shared expert scalar gate view too small");
    QW4N_REQUIRE(has(a.x, uint64_t(R) * D * 2u), "nvfp4 moe: x view too small");
    QW4N_REQUIRE(has(a.logits, uint64_t(R) * E * 2u) && has(a.probs, uint64_t(R) * E * 4u),
                 "nvfp4 moe: logits / probs scratch too small for rows");
    QW4N_REQUIRE(has(a.ids, P * 4u) && has(a.weights, P * 2u), "nvfp4 moe: ids / weights too small for rows");
    QW4N_REQUIRE(has(a.h, P * I * 2u) && has(a.y_experts, P * D * 2u),
                 "nvfp4 moe: h / y_experts scratch too small for rows");
    QW4N_REQUIRE(has(a.sh_g, uint64_t(R) * Is * 2u) && has(a.sh_u, uint64_t(R) * Is * 2u) &&
                     has(a.sh_h, uint64_t(R) * Is * 2u) && has(a.sh_out, uint64_t(R) * D * 2u) &&
                     has(a.sh_gate, uint64_t(R) * 2u),
                 "nvfp4 moe: shared expert scratch too small for rows");
    QW4N_REQUIRE(has(a.out, uint64_t(R) * D * 2u), "nvfp4 moe: out view too small");
    if (a.hc_fuse) {
        QW4N_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "nvfp4 moe: hc_count out of range");
        QW4N_REQUIRE(has(a.hc_x, uint64_t(R) * a.hc_count * D * 2u) && has(a.hc_inj, uint64_t(R) * a.hc_count * 2u),
                     "nvfp4 moe: hc views too small");
    }
    if (exact) {
        const uint64_t ub = uint64_t(min_u32(R, QW4_MAX_ROWS)) * K * 4u;
        QW4N_REQUIRE(has(a.union_ids, ub) && has(a.union_count, 4u), "nvfp4 moe: union scratch too small");
        QW4N_REQUIRE((Is % 8u) == 0u, "nvfp4 moe: shared_ff must be a multiple of 8");
        QW4N_REQUIRE(aligned(a.x, 16u) && aligned(a.sh_h, 16u) && aligned(a.w_router, 16u) &&
                         aligned(a.w_sh_gate_scalar, 16u),
                     "nvfp4 moe: x / sh_h / BF16 weights must be 16-byte aligned");
        QW4N_REQUIRE(sh_supported(sh_proj(a, 0u), a.x) && sh_supported(sh_proj(a, 1u), a.x) &&
                         sh_supported(sh_proj(a, 2u), a.sh_h),
                     "nvfp4 moe: shared expert weights unsupported by the exact GEMV (BF16 / FP8_PerRow weights "
                     "16-byte aligned, FP8_PerRow K % 16, NVFP4_G16 K % 64)");
        QW4N_REQUIRE(aligned(a.h, 4u), "nvfp4 moe: h scratch must be 4-byte aligned");
        QW4N_REQUIRE(tensor_scales_aligned(ew), "nvfp4 moe: expert tensor scales must be 4-byte aligned");
    }
    return Status::Ok();
}

// Rows [r0, r0 + rr) of a dense layer argument set (per-row views sliced; weights / union scratch shared).
Nvfp4MoeLayerArgs slice_rows(const Nvfp4MoeLayerArgs& a, uint32_t r0, uint32_t rr) noexcept {
    const uint32_t K = a.top_k, D = a.experts.d_model, I = a.experts.d_ff, E = a.experts.n_experts, Is = a.shared_ff;
    const uint64_t p0 = uint64_t(r0) * K, pn = uint64_t(rr) * K;
    Nvfp4MoeLayerArgs c = a;
    c.rows      = rr;
    c.x         = a.x.slice(uint64_t(r0) * D * 2u, uint64_t(rr) * D * 2u);
    c.logits    = a.logits.slice(uint64_t(r0) * E * 2u, uint64_t(rr) * E * 2u);
    c.probs     = a.probs.slice(uint64_t(r0) * E * 4u, uint64_t(rr) * E * 4u);
    c.ids       = a.ids.slice(p0 * 4u, pn * 4u);
    c.weights   = a.weights.slice(p0 * 2u, pn * 2u);
    c.h         = a.h.slice(p0 * I * 2u, pn * I * 2u);
    c.y_experts = a.y_experts.slice(p0 * D * 2u, pn * D * 2u);
    c.sh_g      = a.sh_g.slice(uint64_t(r0) * Is * 2u, uint64_t(rr) * Is * 2u);
    c.sh_u      = a.sh_u.slice(uint64_t(r0) * Is * 2u, uint64_t(rr) * Is * 2u);
    c.sh_h      = a.sh_h.slice(uint64_t(r0) * Is * 2u, uint64_t(rr) * Is * 2u);
    c.sh_out    = a.sh_out.slice(uint64_t(r0) * D * 2u, uint64_t(rr) * D * 2u);
    c.sh_gate   = a.sh_gate.slice(uint64_t(r0) * 2u, uint64_t(rr) * 2u);
    c.out       = a.out.slice(uint64_t(r0) * D * 2u, uint64_t(rr) * D * 2u);
    if (a.hc_fuse) {
        c.hc_x   = a.hc_x.slice(uint64_t(r0) * a.hc_count * D * 2u, uint64_t(rr) * a.hc_count * D * 2u);
        c.hc_inj = a.hc_inj.slice(uint64_t(r0) * a.hc_count * 2u, uint64_t(rr) * a.hc_count * 2u);
    }
    return c;
}

Qw4GemvParams gemv_params(uint32_t rows, uint32_t n, uint32_t k, uint32_t xs, uint32_t ys) noexcept {
    Qw4GemvParams p{};
    p.n        = n;
    p.k        = k;
    p.rows     = rows;
    p.x_stride = xs;
    p.y_stride = ys;
    return p;
}

// BF16 projection without HcWrite (MMA path shared expert): cuBLASLt when an algorithm exists, else the bitwise
// exact any-rows GEMV. Preconditions (validated by the caller): x / w 16-byte aligned, k % 8 == 0, xs % 8 == 0.
Status gemm_or_exact(void* st, const BufferView& x, uint32_t xs, const BufferView& w, const BufferView& y, uint32_t ys,
                     uint32_t rows, uint32_t n, uint32_t k) {
    bool   handled = false;
    Status s       = prefill::detail::lt_gemm_bf16(st, x.dev_ptr<const uint16_t>(), xs, w.dev_ptr<const uint16_t>(),
                                                   y.dev_ptr<void>(), ys, rows, n, k, false, &handled);
    if (!s.ok() || handled) {
        return s;
    }
    return prefill::detail::launch_prefill_gemv_rows(st, gemv_params(rows, n, k, xs, ys), x.dev_ptr<const uint16_t>(),
                                                     w.dev_ptr<const uint16_t>(), y.dev_ptr<void>(), nullptr, nullptr);
}

MoeCombineArgs combine_args(const Nvfp4MoeLayerArgs& a) noexcept {
    MoeCombineArgs cb{};
    cb.y_experts   = a.y_experts;
    cb.ids         = a.ids;
    cb.shared      = a.sh_out;
    cb.shared_gate = a.sh_gate;
    cb.out         = a.out;
    cb.hc_x        = a.hc_x;
    cb.hc_inj      = a.hc_inj;
    cb.rows        = a.rows;
    cb.top_k       = a.top_k;
    cb.d_model     = a.experts.d_model;
    cb.gate_stride = 1u;
    cb.has_shared  = true;
    cb.hf_bitwise  = a.hf_bitwise;
    cb.hc_fuse     = a.hc_fuse;
    cb.hc_count    = a.hc_count;
    cb.y_discard   = a.y_discard;
    return cb;
}

// Exact (rows-exact) shared-expert projection: None -> Qwen4Kernels::bf16_gemv, FP8_PerRow -> fp8row_gemv_exact,
// NVFP4_G16 -> nvfp4_gemv_exact (preconditions validated by validate_layer before the first launch).
Status run_sh_exact(const Qwen4Kernels& k, CudaStream& s, const ShProj& p, const BufferView& x, const BufferView& y,
                    uint32_t rows) {
    switch (p.q) {
        case QuantKind::None: {
            Bf16GemvArgs g{};
            g.x    = x;
            g.w    = p.w;
            g.y    = y;
            g.rows = rows;
            g.n    = p.n;
            g.k    = p.k;
            return k.bf16_gemv(s, g);
        }
        case QuantKind::FP8_PerRow: {
            fp8row::Fp8RowGemvArgs f{};
            f.x         = x;
            f.w         = p.w;
            f.row_scale = p.aux1;
            f.y         = y;
            f.rows      = rows;
            f.n         = p.n;
            f.k         = p.k;
            return fp8row::fp8row_gemv_exact(s, f);
        }
        case QuantKind::NVFP4_G16: {
            Nvfp4GemvArgs g{};
            g.x        = x;
            g.w        = p.w;
            g.s_block  = p.aux1;
            g.s_tensor = p.aux2;
            g.y        = y;
            g.rows     = rows;
            g.n        = p.n;
            g.k        = p.k;
            return nvfp4_gemv_exact(s, g);
        }
        default: return bad_sh(p, "unsupported QuantKind (expected None, FP8_PerRow or NVFP4_G16)");
    }
}

// MMA-path shared-expert projection. FP8_PerRow: fp8row_gemm_mma (rows >= 16, sh_x_fp8 / sh_x_scale large enough),
// NVFP4_G16: cached fp8_w/fp8_scale (when populated) or nvfp4_dense_gemm_w4a8 (rows >= 32), each falling back to its
// exact GEMV when declined (false + OK).
// `x_q` (gate / up only, `share_x`): true once a projection's tensor-core path actually quantized `x` (== a.x) into
// sh_x_fp8 / sh_x_scale, so a later sibling may pass prequantized_x (only when share_x && a.sh_gate_quant == a.sh_up_quant).
Status run_sh_mma(void* st, CudaStream& s, const Nvfp4MoeLayerArgs& a, const ShProj& p, uint32_t which,
                  const BufferView& x, const BufferView& y, uint32_t rows, bool share_x, bool* x_q) {
    const bool preq = share_x && *x_q;
    auto try_fp8row = [&](const BufferView& fp8_w, const BufferView& fp8_rs) -> Status {
        fp8row::Fp8RowGemvArgs f{};
        f.x         = x;
        f.w         = p.w;
        f.row_scale = p.aux1;
        f.y         = y;
        f.rows      = rows;
        f.n         = p.n;
        f.k         = p.k;
        const bool scratch = has(a.sh_x_fp8, uint64_t(rows) * p.k) && aligned(a.sh_x_fp8, 16u) &&
                             has(a.sh_x_scale, uint64_t(rows) * 4u) && aligned(a.sh_x_scale, 4u);
        if (rows >= fp8row::kMmaMinRows && scratch && fp8_w.valid() && fp8_rs.valid()) {
            fp8row::Fp8RowGemvArgs m = f;
            m.w                      = fp8_w;
            m.row_scale              = fp8_rs;
            m.x_fp8                  = a.sh_x_fp8;
            m.x_scale                = a.sh_x_scale;
            m.raw_f32 = has(a.sh_raw_f32, uint64_t(rows) * p.n * 4u) ? a.sh_raw_f32 : BufferView{};
            m.prequantized_x = preq;
            Status e;
            if (fp8row::fp8row_gemm_mma(s, m, &e)) {
                if (share_x) {
                    *x_q = true;
                }
                return Status::Ok();
            }
            if (!e.ok()) {
                return e;
            }
        }
        return Status::Err(ErrorCode::Unsupported, "fallback");
    };
    switch (p.q) {
        case QuantKind::None: return gemm_or_exact(st, x, p.k, p.w, y, p.n, rows, p.n, p.k);
        case QuantKind::FP8_PerRow: {
            Status fs = try_fp8row(p.w, p.aux1);
            if (fs.ok() || fs.code != ErrorCode::Unsupported) {
                return fs;
            }
            fp8row::Fp8RowGemvArgs f{};
            f.x = x; f.w = p.w; f.row_scale = p.aux1; f.y = y; f.rows = rows; f.n = p.n; f.k = p.k;
            return fp8row::fp8row_gemv_exact(s, f);
        }
        case QuantKind::NVFP4_G16: {
            if (rows >= kDenseW4A8MinRows) {
                if (dense_fp8_cache_enabled() && dense_w4a8_enabled() && fp8row::tc_fp8_enabled()) {
                    const BufferView cw = (which == 0u) ? a.sh_gate_fp8_w : (which == 1u ? a.sh_up_fp8_w : a.sh_down_fp8_w);
                    const BufferView cs = (which == 0u) ? a.sh_gate_fp8_scale : (which == 1u ? a.sh_up_fp8_scale : a.sh_down_fp8_scale);
                    if (cw.valid() && cs.valid() && (p.k % kNvfp4KAlign) == 0u && (p.n % 16u) == 0u) {
                        Status fs = try_fp8row(cw, cs);
                        if (fs.ok() || fs.code != ErrorCode::Unsupported) {
                            return fs;
                        }
                    }
                }
                Nvfp4DenseMmaArgs d{};
                d.x                   = x;
                d.w                   = p.w;
                d.s_block             = p.aux1;
                d.s_tensor            = p.aux2;
                d.y                   = y;
                d.x_fp8               = a.sh_x_fp8;
                d.x_scale             = a.sh_x_scale;
                d.raw_f32             = a.sh_raw_f32;
                d.w_fp8_scratch       = a.sh_w_fp8;
                d.w_row_scale_scratch = a.sh_w_row_scale;
                d.rows                = rows;
                d.n                   = p.n;
                d.k                   = p.k;
                d.prequantized_x      = preq;
                Status e;
                if (nvfp4_dense_gemm_w4a8(s, d, &e)) {
                    if (share_x) {
                        *x_q = true;
                    }
                    return Status::Ok();
                }
                if (!e.ok()) {
                    return e;
                }
            }
            Nvfp4GemvArgs g{};
            g.x        = x;
            g.w        = p.w;
            g.s_block  = p.aux1;
            g.s_tensor = p.aux2;
            g.y        = y;
            g.rows     = rows;
            g.n        = p.n;
            g.k        = p.k;
            return nvfp4_gemv_exact(s, g);
        }
        default: return bad_sh(p, "unsupported QuantKind (expected None, FP8_PerRow or NVFP4_G16)");
    }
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

bool mma_enabled() noexcept {
    return !env_value_disables(std::getenv(kMmaDisableEnv)); // re-read on every call (tests toggle it at runtime)
}

bool grouped_gemv_enabled() noexcept {
    return !env_value_disables(std::getenv(kGroupedGemvDisableEnv)); // re-read on every call
}

bool dense_w4a8_enabled() noexcept {
    return !env_value_disables(std::getenv(kDenseW4A8DisableEnv)); // re-read on every call
}

bool vec16_enabled() noexcept {
    return !env_value_disables(std::getenv(kVec16DisableEnv)); // re-read on every call (tests toggle it at runtime)
}

// v0.11.0 rollback flags: re-read on every call (tests toggle them at runtime), never cached.
bool b16_gemv_enabled() noexcept {
    return !env_value_disables(std::getenv(kB16GemvDisableEnv));
}

bool grouped_v16_enabled() noexcept {
    return !env_value_disables(std::getenv(kGroupedV16DisableEnv));
}

bool r1_moe_tuning_enabled() noexcept {
    return !env_value_disables(std::getenv(kR1MoeTuningDisableEnv));
}

bool w4a8_fast_enabled() noexcept {
    return !env_value_disables(std::getenv(kW4a8FastDisableEnv));
}

// v0.12.0 rollback flags: re-read on every call (tests toggle them at runtime; CUDA Graph captures read them on the
// host at capture time), never cached in a static.
bool b16_single_read_enabled() noexcept {
    return !env_value_disables(std::getenv(kB16SingleReadDisableEnv));
}

bool moe_gu_l32_enabled() noexcept {
    return !env_value_disables(std::getenv(kMoeGuL32DisableEnv));
}

bool bf16_gemv_fast_enabled() noexcept {
    return !env_value_disables(std::getenv(kBf16GemvFastDisableEnv));
}

bool dense_fp8_cache_enabled() noexcept {
    return !env_value_disables(std::getenv(kDenseFp8CacheDisableEnv));
}

// v0.17.0 MoE W4A8 BM = 64 prefill rollback flags (read by launch_nvfp4_moe_experts_mma's W4A8 dispatch on every
// launch; CUDA Graph captures read them on the host at capture time), never cached in a static.
bool moe_down_ares_enabled() noexcept {
    return !env_value_disables(std::getenv(kMoeDownAresDisableEnv));
}

bool moe_raw_ring_enabled() noexcept {
    return !env_value_disables(std::getenv(kMoeRawRingDisableEnv));
}

// v0.18.0 vec16 V2 exact decode / verify rollback flags (read by launch_nvfp4_gemv_v16 / launch_nvfp4_moe_*_v16 on
// every launch; CUDA Graph captures read them on the host at capture time), never cached in a static. Either value
// yields BITWISE identical outputs (same per-row sequence), so toggling them can never break G0 / T = 0 spec parity.
// Spelling (v0.18.0 flags ONLY, unlike env_value_disables' allowlist): set && != "0" disables, i.e. unset or "0"
// keeps V2, any other value ("1", "yes", "false", "" ...) selects the rollback.
namespace {
bool v18_env_disables(const char* v) noexcept {
    return v != nullptr && std::strcmp(v, "0") != 0;
}
} // namespace

bool nvfp4_gemv_v2_enabled() noexcept {
    return !v18_env_disables(std::getenv(kNvfp4GemvV2DisableEnv));
}

bool moe_exact_v2_enabled() noexcept {
    return !v18_env_disables(std::getenv(kMoeExactV2DisableEnv));
}

// v0.19.0 rows 5..6 on the V2 / zero-predicate exact kernels (read by launch_nvfp4_{gemv,swiglu,moe_*}_v16 on every
// launch; same spelling as the v0.18.0 flags). BITWISE neutral like the v0.18.0 flags.
bool r56_v18_exact_enabled() noexcept {
    return !v18_env_disables(std::getenv(kR56V18ExactDisableEnv));
}

// v0.20 rows 7..8 on the V2 / zero-predicate exact kernels (read by launch_nvfp4_{gemv,swiglu,moe_*}_v16 on every
// launch; same spelling as the v0.18.0 flags). BITWISE neutral like the v0.18.0 / v0.19.0 flags.
bool r78_v18_exact_enabled() noexcept {
    return !v18_env_disables(std::getenv(kR78V18ExactDisableEnv));
}

// v0.22.0 native mxf4nvf4 MoE (read by launch_nvfp4_moe_experts_mma once per launch; CUDA Graph captures read it on
// the host at capture time), never cached in a static. Same spelling as the v0.18.0 flags: unset or "0" keeps V22,
// any other value ("1", "yes", "true", "on", "", "false", "2" ...) selects the W4A8 rollback. NOT bitwise neutral.
bool v22_mxf4_moe_enabled() noexcept {
    return !v18_env_disables(std::getenv(kV22Mxf4MoeDisableEnv));
}

// v0.22.0 activation residual terms: exactly "1" / "2" / "3" select 1 / 2 / 3; unset, "" or any other value (e.g.
// "0", "4", "12", " 1") selects kV22Mxf4DefaultTerms. Re-read on every call, never cached.
uint32_t v22_mxf4_terms() noexcept {
    const char* v = std::getenv(kV22Mxf4TermsEnv);
    if (v != nullptr && v[0] >= '1' && v[0] <= '3' && v[1] == '\0') {
        return static_cast<uint32_t>(v[0] - '0');
    }
    return kV22Mxf4DefaultTerms;
}

bool hw_fp4_mma_enabled() noexcept {
    // Re-read env on every call (tests toggle it at runtime); opt-in on >= sm_120, explicit disable wins.
    return env_value_disables(std::getenv(kHwFp4MmaEnableEnv)) &&
           !env_value_disables(std::getenv(kHwFp4MmaDisableEnv)) && detail::device_supports_hw_fp4_mma();
}

// =================================================================================================================
// Weight binding
// =================================================================================================================
Status Nvfp4ExpertWeights::bind_projection(const BufferView& data, const BufferView& aux, uint32_t e, uint32_t n,
                                           uint32_t k, BufferView* out_w, BufferView* out_s_block,
                                           BufferView* out_s_tensor) {
    QW4N_REQUIRE(out_w != nullptr && out_s_block != nullptr && out_s_tensor != nullptr,
                 "nvfp4 bind_projection: null output view");
    QW4N_REQUIRE(e > 0u && n > 0u && k > 0u && (k % kNvfp4GroupSize) == 0u,
                 "nvfp4 bind_projection: need e, n > 0 and k a positive multiple of 16");
    const uint64_t wb = data_bytes(e, n, k);
    QW4N_REQUIRE(has(data, wb), "nvfp4 bind_projection: data view smaller than E * N * K / 2");
    QW4N_REQUIRE(has(aux, total_aux_bytes(e, n, k)), "nvfp4 bind_projection: aux view smaller than the aux layout");
    *out_w        = data.slice(0u, wb);
    *out_s_block  = aux.slice(0u, block_scale_bytes(e, n, k));
    *out_s_tensor = aux.slice(tensor_scale_offset(e, n, k), uint64_t(e) * 4u);
    return Status::Ok();
}

Status Nvfp4ExpertWeights::bind_stacked(const BufferView& gate_data, const BufferView& gate_aux,
                                        const BufferView& up_data, const BufferView& up_aux,
                                        const BufferView& down_data, const BufferView& down_aux, uint32_t n_experts,
                                        uint32_t d_model, uint32_t d_ff, Nvfp4ExpertWeights* out) {
    QW4N_REQUIRE(out != nullptr, "nvfp4 bind_stacked: null output");
    Nvfp4ExpertWeights ew{};
    QW4N_TRY(bind_projection(gate_data, gate_aux, n_experts, d_ff, d_model, &ew.w_gate, &ew.s_gate_block,
                             &ew.s_gate_tensor));
    QW4N_TRY(bind_projection(up_data, up_aux, n_experts, d_ff, d_model, &ew.w_up, &ew.s_up_block, &ew.s_up_tensor));
    QW4N_TRY(bind_projection(down_data, down_aux, n_experts, d_model, d_ff, &ew.w_down, &ew.s_down_block,
                             &ew.s_down_tensor));
    ew.n_experts = n_experts;
    ew.d_model   = d_model;
    ew.d_ff      = d_ff;
    *out         = ew;
    return Status::Ok();
}

// =================================================================================================================
// Exact GEMV (any rows, 8-row launches; v0.9.0 vec16: 16-row launches)
// =================================================================================================================
namespace {

// Every precondition of nvfp4_gemv_exact (InvalidArgument), shared by the multi / fused entrypoints so that they
// validate every view before their first launch.
Status check_gemv(const Nvfp4GemvArgs& a) {
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    QW4N_REQUIRE(a.rows > 0u && a.n > 0u && a.k > 0u, "nvfp4_gemv: empty shape");
    QW4N_REQUIRE((a.k % kNvfp4KAlign) == 0u, "nvfp4_gemv: k must be a multiple of 64");
    QW4N_REQUIRE((xs % 2u) == 0u && xs >= a.k && ys >= a.n, "nvfp4_gemv: bad strides (x_stride even, >= row)");
    QW4N_REQUIRE(!(a.hc_fuse && a.out_f32), "nvfp4_gemv: hc_fuse requires BF16 output");
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    QW4N_REQUIRE(has(a.w, Nvfp4ExpertWeights::data_bytes(1u, a.n, a.k)), "nvfp4_gemv: weight view too small");
    QW4N_REQUIRE(has(a.s_block, Nvfp4ExpertWeights::block_scale_bytes(1u, a.n, a.k)),
                 "nvfp4_gemv: block-scale view too small");
    if (a.s_tensor.valid()) {
        QW4N_REQUIRE(a.s_tensor.size >= 4u && aligned(a.s_tensor, 4u), "nvfp4_gemv: s_tensor must be F32 [1], aligned");
    }
    QW4N_REQUIRE(has(a.x, span(a.rows, xs, a.k, 2u)), "nvfp4_gemv: x view too small");
    QW4N_REQUIRE(has(a.y, span(a.rows, ys, a.n, yb)), "nvfp4_gemv: y view too small");
    QW4N_REQUIRE(aligned(a.x, 4u) && aligned(a.y, yb), "nvfp4_gemv: x must be 4-byte aligned, y element-aligned");
    if (a.hc_fuse) {
        QW4N_REQUIRE(a.hc_count > 0u && a.hc_count <= 8u, "nvfp4_gemv: hc_count out of range");
        QW4N_REQUIRE(has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)), "nvfp4_gemv: hc_x view too small");
        QW4N_REQUIRE(has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)), "nvfp4_gemv: hc_inj view too small");
    }
    return Status::Ok();
}

// Projection i of a multi-GEMV as a standalone nvfp4_gemv_exact argument set (BF16 output, no HcWrite).
Nvfp4GemvArgs multi_proj_args(const Nvfp4MultiGemvArgs& a, uint32_t i) noexcept {
    const Nvfp4ProjView& p = a.proj[i];
    Nvfp4GemvArgs        g{};
    g.x            = a.x;
    g.w            = p.w;
    g.s_block      = p.s_block;
    g.s_tensor     = p.s_tensor;
    g.y            = p.y;
    g.rows         = a.rows;
    g.n            = p.n;
    g.k            = a.k;
    g.x_stride     = a.x_stride;
    g.y_stride     = p.y_stride;
    g.tensor_scale = p.tensor_scale;
    return g;
}

// Gate (which == 0) / up (which == 1) projection of a fused SwiGLU as a standalone nvfp4_gemv_exact argument set.
Nvfp4GemvArgs swiglu_proj_args(const Nvfp4SwigluGemvArgs& a, uint32_t which) noexcept {
    Nvfp4GemvArgs g{};
    g.x        = a.x;
    g.rows     = a.rows;
    g.n        = a.n;
    g.k        = a.k;
    g.x_stride = a.x_stride;
    if (which == 0u) {
        g.w            = a.w_gate;
        g.s_block      = a.s_gate_block;
        g.s_tensor     = a.s_gate_tensor;
        g.y            = a.g;
        g.y_stride     = a.g_stride;
        g.tensor_scale = a.gate_tensor_scale;
    } else {
        g.w            = a.w_up;
        g.s_block      = a.s_up_block;
        g.s_tensor     = a.s_up_tensor;
        g.y            = a.u;
        g.y_stride     = a.u_stride;
        g.tensor_scale = a.up_tensor_scale;
    }
    return g;
}

inline const float* tensor_ptr(const BufferView& st) noexcept {
    return st.valid() ? st.dev_ptr<const float>() : nullptr;
}

} // namespace

Status nvfp4_gemv_exact(CudaStream& s, const Nvfp4GemvArgs& a) {
    QW4N_TRY(check_gemv(a));
    const uint32_t xs   = or_default(a.x_stride, a.k);
    const uint32_t ys   = or_default(a.y_stride, a.n);
    const uint32_t hs   = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is   = or_default(a.inj_stride, a.hc_count);
    const uint32_t yb   = a.out_f32 ? 4u : 2u;
    const bool     tptr = a.s_tensor.valid();
    void*          st   = s.raw_stream();
    if (vec16_enabled() && v16_weights(a.w, a.s_block)) {
        // v0.9.0 vec16: 16-row launches for every row count (the per-row sequence never depends on the slice size).
        for (uint32_t r0 = 0u; r0 < a.rows; r0 += kNvfp4GemvMaxRows) {
            const uint32_t              rr = min_u32(kNvfp4GemvMaxRows, a.rows - r0);
            detail::Qw4Nvfp4V16GemvParams p{};
            p.n_proj               = 1u;
            p.k                    = a.k;
            p.rows                 = rr;
            p.x_stride             = xs;
            p.out_f32              = a.out_f32 ? 1u : 0u;
            p.hc_fuse              = a.hc_fuse ? 1u : 0u;
            p.hc_count             = a.hc_count;
            p.hc_row_stride        = hs;
            p.inj_stride           = is;
            p.proj[0].w            = a.w.dev_ptr<const uint8_t>();
            p.proj[0].s_block      = a.s_block.dev_ptr<const uint8_t>();
            p.proj[0].s_tensor     = tptr ? a.s_tensor.dev_ptr<const float>() : nullptr;
            p.proj[0].y            = a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb)).dev_ptr<void>();
            p.proj[0].n            = a.n;
            p.proj[0].y_stride     = ys;
            p.proj[0].tensor_scale = a.tensor_scale;
            const BufferView xv    = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2u));
            uint16_t*        hx    = a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2u))
                                                  .dev_ptr<uint16_t>()
                                            : nullptr;
            const uint16_t*  hi    = a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2u))
                                                  .dev_ptr<const uint16_t>()
                                            : nullptr;
            QW4N_TRY(detail::launch_nvfp4_gemv_v16(st, p, xv.dev_ptr<const uint16_t>(), hx, hi));
        }
        return Status::Ok();
    }
    // rows <= 8: one launch (unchanged); rows > 8: 16-row slices (qw4_nvfp4_gemv<16>), every view advanced by
    // r0 * stride exactly like the 8-row slicing. Rows-exact: the per-row sequence never depends on the slice size.
    const uint32_t step = a.rows > QW4_MAX_ROWS ? kNvfp4GemvMaxRows : QW4_MAX_ROWS;
    for (uint32_t r0 = 0u; r0 < a.rows; r0 += step) {
        const uint32_t rr = min_u32(step, a.rows - r0);
        detail::Qw4Nvfp4GemvParams p{};
        p.n              = a.n;
        p.k              = a.k;
        p.rows           = rr;
        p.x_stride       = xs;
        p.y_stride       = ys;
        p.out_f32        = a.out_f32 ? 1u : 0u;
        p.hc_fuse        = a.hc_fuse ? 1u : 0u;
        p.hc_count       = a.hc_count;
        p.hc_row_stride  = hs;
        p.inj_stride     = is;
        p.has_tensor_ptr = tptr ? 1u : 0u;
        p.tensor_scale   = a.tensor_scale;
        const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2u));
        const BufferView yv = a.y.slice(uint64_t(r0) * ys * yb, span(rr, ys, a.n, yb));
        uint16_t*        hx = a.hc_fuse ? a.hc_x.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.hc_count * a.n, 2u))
                                              .dev_ptr<uint16_t>()
                                        : nullptr;
        const uint16_t*  hi = a.hc_fuse ? a.hc_inj.slice(uint64_t(r0) * is * 2u, span(rr, is, a.hc_count, 2u))
                                              .dev_ptr<const uint16_t>()
                                        : nullptr;
        QW4N_TRY(detail::launch_nvfp4_gemv(st, p, xv.dev_ptr<const uint16_t>(), a.w.dev_ptr<const uint8_t>(),
                                           a.s_block.dev_ptr<const uint8_t>(),
                                           tptr ? a.s_tensor.dev_ptr<const float>() : nullptr, yv.dev_ptr<void>(), hx,
                                           hi));
    }
    return Status::Ok();
}

// =================================================================================================================
// v0.9.0 multi-GEMV (1..4 projections sharing x) and fused shared-expert gate + up + SwiGLU
// =================================================================================================================
Status nvfp4_gemv_multi_exact(CudaStream& s, const Nvfp4MultiGemvArgs& a) {
    QW4N_REQUIRE(a.n_proj >= 1u && a.n_proj <= kNvfp4MultiMaxProj, "nvfp4_gemv_multi: n_proj must be 1..4");
    bool fused = vec16_enabled();
    for (uint32_t i = 0u; i < a.n_proj; ++i) {
        QW4N_TRY(check_gemv(multi_proj_args(a, i))); // every view of every projection before the first launch
        fused = fused && v16_weights(a.proj[i].w, a.proj[i].s_block);
    }
    if (!fused) {
        // Rollback / non-vec16 weights: exactly the separate calls (BITWISE == by construction).
        for (uint32_t i = 0u; i < a.n_proj; ++i) {
            QW4N_TRY(nvfp4_gemv_exact(s, multi_proj_args(a, i)));
        }
        return Status::Ok();
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    void*          st = s.raw_stream();
    for (uint32_t r0 = 0u; r0 < a.rows; r0 += kNvfp4GemvMaxRows) {
        const uint32_t                rr = min_u32(kNvfp4GemvMaxRows, a.rows - r0);
        detail::Qw4Nvfp4V16GemvParams p{};
        p.n_proj   = a.n_proj;
        p.k        = a.k;
        p.rows     = rr;
        p.x_stride = xs;
        for (uint32_t i = 0u; i < a.n_proj; ++i) {
            const Nvfp4ProjView& v  = a.proj[i];
            const uint32_t       ys = or_default(v.y_stride, v.n);
            p.proj[i].w             = v.w.dev_ptr<const uint8_t>();
            p.proj[i].s_block       = v.s_block.dev_ptr<const uint8_t>();
            p.proj[i].s_tensor      = tensor_ptr(v.s_tensor);
            p.proj[i].y             = v.y.slice(uint64_t(r0) * ys * 2u, span(rr, ys, v.n, 2u)).dev_ptr<void>();
            p.proj[i].n             = v.n;
            p.proj[i].y_stride      = ys;
            p.proj[i].tensor_scale  = v.tensor_scale;
        }
        const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2u));
        QW4N_TRY(detail::launch_nvfp4_gemv_v16(st, p, xv.dev_ptr<const uint16_t>(), nullptr, nullptr));
    }
    return Status::Ok();
}

Status nvfp4_swiglu_gemv_exact(CudaStream& s, const Nvfp4SwigluGemvArgs& a) {
    const Nvfp4GemvArgs gg = swiglu_proj_args(a, 0u);
    const Nvfp4GemvArgs gu = swiglu_proj_args(a, 1u);
    QW4N_TRY(check_gemv(gg));
    QW4N_TRY(check_gemv(gu));
    const uint32_t hs = or_default(a.h_stride, a.n);
    QW4N_REQUIRE(hs >= a.n && has(a.h, span(a.rows, hs, a.n, 2u)) && aligned(a.h, 2u),
                 "nvfp4_swiglu_gemv: h view too small / misaligned (h_stride >= n)");
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t gs = or_default(a.g_stride, a.n);
    const uint32_t us = or_default(a.u_stride, a.n);
    void*          st = s.raw_stream();
    if (vec16_enabled() && v16_weights(a.w_gate, a.s_gate_block) && v16_weights(a.w_up, a.s_up_block)) {
        for (uint32_t r0 = 0u; r0 < a.rows; r0 += kNvfp4GemvMaxRows) {
            const uint32_t                  rr = min_u32(kNvfp4GemvMaxRows, a.rows - r0);
            detail::Qw4Nvfp4V16SwigluParams p{};
            p.w_gate   = a.w_gate.dev_ptr<const uint8_t>();
            p.sb_gate  = a.s_gate_block.dev_ptr<const uint8_t>();
            p.st_gate  = tensor_ptr(a.s_gate_tensor);
            p.w_up     = a.w_up.dev_ptr<const uint8_t>();
            p.sb_up    = a.s_up_block.dev_ptr<const uint8_t>();
            p.st_up    = tensor_ptr(a.s_up_tensor);
            p.g        = a.g.slice(uint64_t(r0) * gs * 2u, span(rr, gs, a.n, 2u)).dev_ptr<uint16_t>();
            p.u        = a.u.slice(uint64_t(r0) * us * 2u, span(rr, us, a.n, 2u)).dev_ptr<uint16_t>();
            p.h        = a.h.slice(uint64_t(r0) * hs * 2u, span(rr, hs, a.n, 2u)).dev_ptr<uint16_t>();
            p.n        = a.n;
            p.k        = a.k;
            p.rows     = rr;
            p.x_stride = xs;
            p.g_stride = gs;
            p.u_stride = us;
            p.h_stride = hs;
            p.ts_gate  = a.gate_tensor_scale;
            p.ts_up    = a.up_tensor_scale;
            const BufferView xv = a.x.slice(uint64_t(r0) * xs * 2u, span(rr, xs, a.k, 2u));
            QW4N_TRY(detail::launch_nvfp4_swiglu_v16(st, p, xv.dev_ptr<const uint16_t>()));
        }
        return Status::Ok();
    }
    // Rollback / non-vec16 weights: literally the unfused reference sequence.
    QW4N_TRY(nvfp4_gemv_exact(s, gg));
    QW4N_TRY(nvfp4_gemv_exact(s, gu));
    return detail::launch_nvfp4_swiglu_ew(st, a.g.dev_ptr<const uint16_t>(), a.u.dev_ptr<const uint16_t>(),
                                          a.h.dev_ptr<uint16_t>(), a.rows, a.n, gs, us, hs);
}

// =================================================================================================================
// Exact routed experts (R = 1..8)
// =================================================================================================================
Status nvfp4_moe_gate_up_exact(CudaStream& s, const Nvfp4MoeGateUpArgs& a) {
    QW4N_TRY(check_experts(a.ew));
    QW4N_REQUIRE(tensor_scales_aligned(a.ew), "nvfp4_moe_gate_up: expert tensor scales must be 4-byte aligned");
    const uint32_t xs = or_default(a.x_stride, a.ew.d_model);
    QW4N_REQUIRE(a.rows > 0u && a.rows <= QW4_MAX_ROWS && a.top_k > 0u && a.top_k <= 16u,
                 "nvfp4_moe_gate_up: rows must be 1..8 and top_k 1..16");
    QW4N_REQUIRE((xs % 2u) == 0u && xs >= a.ew.d_model, "nvfp4_moe_gate_up: x_stride must be even and >= d_model");
    QW4N_REQUIRE(has(a.x, span(a.rows, xs, a.ew.d_model, 2u)), "nvfp4_moe_gate_up: x view too small");
    QW4N_REQUIRE(aligned(a.x, 4u), "nvfp4_moe_gate_up: x must be 4-byte aligned");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    QW4N_REQUIRE(has(a.ids, P * 4u) && has(a.union_ids, P * 4u) && has(a.union_count, 4u),
                 "nvfp4_moe_gate_up: routing views too small");
    QW4N_REQUIRE(has(a.h, P * a.ew.d_ff * 2u), "nvfp4_moe_gate_up: h view too small");
    const detail::Qw4Nvfp4ExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, xs, a.ew.n_experts, 0u, 0u};
    // v0.9.0 vec16: the choice depends only on the (shared) weight views, never on rows => R = 1 and R = 2..8 agree.
    if (vec16_enabled() && v16_weights(a.ew.w_gate, a.ew.s_gate_block) && v16_weights(a.ew.w_up, a.ew.s_up_block)) {
        return detail::launch_nvfp4_moe_gate_up_v16(
            s.raw_stream(), p, a.rows * a.top_k, a.x.dev_ptr<const uint16_t>(), a.ids.dev_ptr<const int32_t>(),
            a.union_ids.dev_ptr<const int32_t>(), a.union_count.dev_ptr<const uint32_t>(), expert_ptrs(a.ew),
            a.h.dev_ptr<uint16_t>());
    }
    return detail::launch_nvfp4_moe_gate_up(s.raw_stream(), p, a.rows * a.top_k, a.x.dev_ptr<const uint16_t>(),
                                            a.ids.dev_ptr<const int32_t>(), a.union_ids.dev_ptr<const int32_t>(),
                                            a.union_count.dev_ptr<const uint32_t>(), expert_ptrs(a.ew),
                                            a.h.dev_ptr<uint16_t>());
}

Status nvfp4_moe_down_exact(CudaStream& s, const Nvfp4MoeDownArgs& a) {
    QW4N_TRY(check_experts(a.ew));
    QW4N_REQUIRE(tensor_scales_aligned(a.ew), "nvfp4_moe_down: expert tensor scales must be 4-byte aligned");
    QW4N_REQUIRE(a.rows > 0u && a.rows <= QW4_MAX_ROWS && a.top_k > 0u && a.top_k <= 16u,
                 "nvfp4_moe_down: rows must be 1..8 and top_k 1..16");
    const uint64_t P = uint64_t(a.rows) * a.top_k;
    QW4N_REQUIRE(has(a.h, P * a.ew.d_ff * 2u), "nvfp4_moe_down: h view too small");
    QW4N_REQUIRE(aligned(a.h, 4u), "nvfp4_moe_down: h must be 4-byte aligned");
    QW4N_REQUIRE(has(a.ids, P * 4u) && has(a.weights, P * 2u) && has(a.union_ids, P * 4u) && has(a.union_count, 4u),
                 "nvfp4_moe_down: routing views too small");
    QW4N_REQUIRE(has(a.y, P * a.ew.d_model * 2u), "nvfp4_moe_down: y view too small");
    const detail::Qw4Nvfp4ExpertParams p{a.rows, a.top_k, a.ew.d_model, a.ew.d_ff, a.ew.d_ff, a.ew.n_experts, 0u, 0u};
    if (vec16_enabled() && v16_weights(a.ew.w_down, a.ew.s_down_block)) {
        return detail::launch_nvfp4_moe_down_v16(
            s.raw_stream(), p, a.rows * a.top_k, a.h.dev_ptr<const uint16_t>(), a.ids.dev_ptr<const int32_t>(),
            a.weights.dev_ptr<const uint16_t>(), a.union_ids.dev_ptr<const int32_t>(),
            a.union_count.dev_ptr<const uint32_t>(), expert_ptrs(a.ew), a.y.dev_ptr<uint16_t>());
    }
    return detail::launch_nvfp4_moe_down(s.raw_stream(), p, a.rows * a.top_k, a.h.dev_ptr<const uint16_t>(),
                                         a.ids.dev_ptr<const int32_t>(), a.weights.dev_ptr<const uint16_t>(),
                                         a.union_ids.dev_ptr<const int32_t>(), a.union_count.dev_ptr<const uint32_t>(),
                                         expert_ptrs(a.ew), a.y.dev_ptr<uint16_t>());
}

namespace {

// Router + shared scalar gate through ONE bf16_gemv_pair launch (v0.9.0 STATOR_NO_V09_SMALLN_PAIR rollback). The single
// predicate of nvfp4_moe_exact AND the v0.11.0 nvfp4_moe_mma rows <= 8 shortcut, so both paths always produce the
// same (BITWISE) router logits / scalar gate for the same rows.
bool pair_router_ok(const Nvfp4MoeLayerArgs& a, uint32_t rows) noexcept {
    const uint32_t D = a.experts.d_model, E = a.experts.n_experts;
    return !env_value_disables(std::getenv("STATOR_NO_V09_SMALLN_PAIR")) && rows >= 1u && rows <= QW4_MAX_ROWS &&
           D >= 1024u && (D % 8u) == 0u && E >= 1u && E <= 512u && aligned(a.x, 16u) && aligned(a.w_router, 16u) &&
           aligned(a.w_sh_gate_scalar, 16u);
}

Status run_pair_router(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a, uint32_t rows) {
    Bf16GemvPairArgs pa{};
    pa.x    = a.x;
    pa.w0   = a.w_router;
    pa.w1   = a.w_sh_gate_scalar;
    pa.y0   = a.logits;
    pa.y1   = a.sh_gate;
    pa.rows = rows;
    pa.n0   = a.experts.n_experts;
    pa.n1   = 1u;
    pa.k    = a.experts.d_model;
    return k.bf16_gemv_pair(s, pa);
}

// Fused NVFP4_G16 shared gate + up + SwiGLU (writes sh_g / sh_u / sh_h; BITWISE == nvfp4_gemv_exact x 2 + swiglu).
Status run_sh_swiglu(CudaStream& s, const Nvfp4MoeLayerArgs& a, uint32_t rows) {
    Nvfp4SwigluGemvArgs fs{};
    fs.x             = a.x;
    fs.w_gate        = a.w_sh_gate;
    fs.s_gate_block  = a.sh_gate_aux1;
    fs.s_gate_tensor = a.sh_gate_aux2;
    fs.w_up          = a.w_sh_up;
    fs.s_up_block    = a.sh_up_aux1;
    fs.s_up_tensor   = a.sh_up_aux2;
    fs.g             = a.sh_g;
    fs.u             = a.sh_u;
    fs.h             = a.sh_h;
    fs.rows          = rows;
    fs.n             = a.shared_ff;
    fs.k             = a.experts.d_model;
    return nvfp4_swiglu_gemv_exact(s, fs);
}

} // namespace

Status nvfp4_moe_exact(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a) {
    QW4N_REQUIRE(a.rows > 0u && a.rows <= QW4_MAX_ROWS, "nvfp4_moe_exact: rows must be 1..8");
    QW4N_REQUIRE(k.ready(), "nvfp4_moe_exact: kernels not initialised");
    QW4N_TRY(validate_layer(a, a.rows, true));
    const Nvfp4ExpertWeights& ew = a.experts;
    const uint32_t D = ew.d_model, E = ew.n_experts, Is = a.shared_ff;

    // Router logits + shared expert gate / up + scalar gate (independent of routing), exactly like moe_layer.
    const bool pair_router = !a.skip_route && pair_router_ok(a, a.rows);
    if (!a.skip_route) {
        if (pair_router) {
            QW4N_TRY(run_pair_router(k, s, a, a.rows));
        } else {
            Bf16GemvArgs g{};
            g.x = a.x; g.w = a.w_router; g.y = a.logits; g.rows = a.rows; g.n = E; g.k = D;
            QW4N_TRY(k.bf16_gemv(s, g));
        }
    }
    // v0.9.0: NVFP4_G16 shared gate AND up => one fused gate + up + SwiGLU (writes sh_g / sh_u / sh_h, BITWISE ==
    // the unfused nvfp4_gemv_exact x 2 + swiglu below; it falls back to exactly that sequence when not fusable).
    const bool fuse_sh = a.sh_gate_quant == QuantKind::NVFP4_G16 && a.sh_up_quant == QuantKind::NVFP4_G16;
    if (fuse_sh) {
        QW4N_TRY(run_sh_swiglu(s, a, a.rows));
    } else {
        QW4N_TRY(run_sh_exact(k, s, sh_proj(a, 0u), a.x, a.sh_g, a.rows));
        QW4N_TRY(run_sh_exact(k, s, sh_proj(a, 1u), a.x, a.sh_u, a.rows));
    }
    if (!pair_router) {
        Bf16GemvArgs g{};
        g.x = a.x; g.w = a.w_sh_gate_scalar; g.y = a.sh_gate; g.rows = a.rows; g.n = 1u; g.k = D;
        QW4N_TRY(k.bf16_gemv(s, g));
    }

    if (!a.skip_route) {
        const MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, a.rows, E, a.top_k, E};
        QW4N_TRY(k.moe_route(s, ra));
    }
    if (!fuse_sh) {
        const SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, a.rows, Is, 0u, 0u, 0u};
        QW4N_TRY(k.swiglu(s, sw));
    }

    // v0.11.0 rows == 1 (STATOR_NO_V11_R1_MOE_TUNING rollback): moe_route already selected top_k distinct experts for
    // the single row, so the vec16 routed-expert kernels serve slot y of row 0 directly (block y: expert ids[y]) and
    // moe_union is skipped (union scratch untouched). Decided ONCE for both projections; only when BOTH take the vec16
    // kernels (the legacy kernels dereference union_count). Every view was validated by validate_layer above (a
    // superset of nvfp4_moe_{gate_up,down}_exact's checks for a dense layer). Same rows / slots / sequence: BITWISE ==.
    const bool r1_direct = a.rows == 1u && r1_moe_tuning_enabled() && vec16_enabled() &&
                           v16_weights(ew.w_gate, ew.s_gate_block) && v16_weights(ew.w_up, ew.s_up_block) &&
                           v16_weights(ew.w_down, ew.s_down_block);
    if (!r1_direct && !a.skip_route) {
        const MoeUnionArgs ua{a.ids, a.union_ids, a.union_count, a.rows, a.top_k, E};
        QW4N_TRY(k.moe_union(s, ua));
    }
    QW4N_TRY(run_sh_exact(k, s, sh_proj(a, 2u), a.sh_h, a.sh_out, a.rows));

    if (r1_direct) {
        const detail::Qw4Nvfp4ExpertParams gp{1u, a.top_k, D, ew.d_ff, D, E, 0u, 0u};
        const detail::Qw4Nvfp4ExpertParams dp{1u, a.top_k, D, ew.d_ff, ew.d_ff, E, 0u, 0u};
        const detail::Nvfp4ExpertPtrs      wp  = expert_ptrs(ew);
        const int32_t*                     ids = a.ids.dev_ptr<const int32_t>();
        QW4N_TRY(detail::launch_nvfp4_moe_gate_up_v16(s.raw_stream(), gp, a.top_k, a.x.dev_ptr<const uint16_t>(), ids,
                                                      ids, nullptr, wp, a.h.dev_ptr<uint16_t>()));
        QW4N_TRY(detail::launch_nvfp4_moe_down_v16(s.raw_stream(), dp, a.top_k, a.h.dev_ptr<const uint16_t>(), ids,
                                                   a.weights.dev_ptr<const uint16_t>(), ids, nullptr, wp,
                                                   a.y_experts.dev_ptr<uint16_t>()));
        return k.moe_combine(s, combine_args(a));
    }

    Nvfp4MoeGateUpArgs gu{};
    gu.x = a.x; gu.ids = a.ids; gu.union_ids = a.union_ids; gu.union_count = a.union_count; gu.h = a.h;
    gu.ew = ew; gu.rows = a.rows; gu.top_k = a.top_k;
    QW4N_TRY(nvfp4_moe_gate_up_exact(s, gu));

    Nvfp4MoeDownArgs dn{};
    dn.h = a.h; dn.ids = a.ids; dn.weights = a.weights; dn.union_ids = a.union_ids; dn.union_count = a.union_count;
    dn.y = a.y_experts; dn.ew = ew; dn.rows = a.rows; dn.top_k = a.top_k;
    QW4N_TRY(nvfp4_moe_down_exact(s, dn));

    return k.moe_combine(s, combine_args(a));
}

Status nvfp4_moe_exact_chunked(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a) {
    QW4N_REQUIRE(a.rows > 0u, "nvfp4_moe_exact_chunked: rows must be > 0");
    QW4N_REQUIRE(k.ready(), "nvfp4_moe_exact_chunked: kernels not initialised");
    if (a.rows <= QW4_MAX_ROWS) {
        return nvfp4_moe_exact(k, s, a);
    }
    QW4N_TRY(validate_layer(a, a.rows, true)); // every slice is in bounds before the first launch
    for (uint32_t r0 = 0u; r0 < a.rows; r0 += QW4_MAX_ROWS) {
        const uint32_t rr = min_u32(QW4_MAX_ROWS, a.rows - r0);
        QW4N_TRY(nvfp4_moe_exact(k, s, slice_rows(a, r0, rr)));
    }
    return Status::Ok();
}

// =================================================================================================================
// MMA fast path (rows >= 8)
// =================================================================================================================
uint64_t nvfp4_group_ws_bytes(uint32_t rows, uint32_t top_k, uint32_t n_experts) noexcept {
    return detail::nvfp4_ws_layout(rows, top_k, n_experts).words * 4u;
}

bool nvfp4_moe_mma(const Qwen4Kernels& k, CudaStream& s, const Nvfp4MoeLayerArgs& a, const BufferView& group_ws,
                   Status* err) {
    reset(err);
    const uint32_t min_rows = a.mma_min_rows < kMmaMinRowsB4 ? kMmaMinRowsB4
                              : a.mma_min_rows > kMmaMinRows ? kMmaMinRows
                                                             : a.mma_min_rows;
    if (!mma_enabled() || a.rows < min_rows) {
        return false;
    }
    const Nvfp4ExpertWeights& ew = a.experts;
    const uint32_t R = a.rows, K = a.top_k, D = ew.d_model, I = ew.d_ff, E = ew.n_experts, Is = a.shared_ff;
    QW4N_MREQUIRE(k.ready(), "nvfp4_moe_mma: kernels not initialised");
    QW4N_MREQUIRE(D > 0u && I > 0u && E > 0u && Is > 0u, "nvfp4_moe_mma: empty shape");
    QW4N_MREQUIRE(E <= 1024u && K > 0u && K <= 16u && K <= E, "nvfp4_moe_mma: bad n_experts / top_k");
    if ((D % kNvfp4KAlign) != 0u || (I % kNvfp4KAlign) != 0u || (Is % 8u) != 0u) {
        return false; // MMA tiling (64-wide N tiles, 64-wide K steps) / uint4 GEMV loads impossible: not handled
    }
    const uint64_t P = uint64_t(R) * K;
    if (P > 0xFFFFFFFFull || detail::nvfp4_ws_layout(R, K, E).max_tiles > 65535u || R > 65535u) {
        return false; // grid limits: not handled
    }
    QW4N_MTRY(validate_layer(a, R, false));
    QW4N_MREQUIRE(has(group_ws, nvfp4_group_ws_bytes(R, K, E)) && aligned(group_ws, 4u),
                  "nvfp4_moe_mma: group_ws too small or misaligned");
    // Vector-load alignment of the fast kernels (else: not handled).
    if (!aligned(a.x, 16u) || !aligned(a.h, 16u) || !aligned(a.sh_h, 16u) || !aligned(a.w_router, 16u) ||
        !sh_supported(sh_proj(a, 0u), a.x) || !sh_supported(sh_proj(a, 1u), a.x) ||
        !sh_supported(sh_proj(a, 2u), a.sh_h) ||
        !aligned(a.w_sh_gate_scalar, 16u) || !aligned(ew.w_gate, 16u) || !aligned(ew.w_up, 16u) ||
        !aligned(ew.w_down, 16u) || !aligned(ew.s_gate_block, 2u) || !aligned(ew.s_up_block, 2u) ||
        !aligned(ew.s_down_block, 2u) || !tensor_scales_aligned(ew) || !aligned(a.y_experts, 4u) ||
        !aligned(a.ids, 4u)) {
        return false;
    }

    void* st = s.raw_stream();
    detail::prewarm_gemv16_smem(st); // arm the 16-row exact-GEMV SMEM cap while uncaptured (no-op if capturing)

    // v0.11.0 small-row shortcuts (STATOR_NO_V11_GROUPED_V16 rollback; read once per call):
    //   * rows <= 8: router + scalar gate through bf16_gemv_pair under nvfp4_moe_exact's own predicate
    //     (pair_router_ok) => logits / sh_gate BITWISE == the exact path (which runs the same launch on these rows).
    //   * rows <= 16 and NVFP4_G16 shared gate AND up: one nvfp4_swiglu_gemv_exact instead of nvfp4_gemv_exact x 2 +
    //     swiglu (the W4A8 shared GEMM only starts at kDenseW4A8MinRows = 32 rows, so this replaces exactly that
    //     sequence: sh_g / sh_u / sh_h BITWISE ==).
    const bool v11       = grouped_v16_enabled();
    const bool pair_mma  = v11 && pair_router_ok(a, R);
    const bool fuse_mma  = v11 && R <= kNvfp4GemvMaxRows && R < kDenseW4A8MinRows &&
                          a.sh_gate_quant == QuantKind::NVFP4_G16 && a.sh_up_quant == QuantKind::NVFP4_G16;
    // 1. Router logits + shared-expert scalar gate: BF16 cuBLASLt Tensor Cores for MoE router when R > 32
    //    (STATOR_NO_V15_ROUTER_TC rollback; small rows / fallback stay bitwise exact).
    if (!a.skip_route && pair_mma) {
        QW4N_MTRY(run_pair_router(k, s, a, R));
    } else {
        if (!a.skip_route) {
            bool router_handled = false;
            if (R > 32u && !prefill::env_value_disables(std::getenv("STATOR_NO_V15_ROUTER_TC"))) {
                QW4N_MTRY(prefill::detail::lt_gemm_bf16(st, a.x.dev_ptr<const uint16_t>(), D,
                                                        a.w_router.dev_ptr<const uint16_t>(), a.logits.dev_ptr<void>(),
                                                        E, R, E, D, /*out_f32=*/false, &router_handled));
            }
            if (!router_handled) {
                QW4N_MTRY(prefill::detail::launch_prefill_gemv_rows(st, gemv_params(R, E, D, D, E),
                                                                    a.x.dev_ptr<const uint16_t>(),
                                                                    a.w_router.dev_ptr<const uint16_t>(),
                                                                    a.logits.dev_ptr<void>(), nullptr, nullptr));
            }
        }
        QW4N_MTRY(prefill::detail::launch_prefill_gemv_rows(st, gemv_params(R, 1u, D, D, 1u),
                                                            a.x.dev_ptr<const uint16_t>(),
                                                            a.w_sh_gate_scalar.dev_ptr<const uint16_t>(),
                                                            a.sh_gate.dev_ptr<void>(), nullptr, nullptr));
    }
    // 2. Shared expert gate / up projections by QuantKind (tensor cores, one BF16 rounding). up reuses the FP8
    //    activations only if gate's tensor-core path actually quantized a.x into sh_x_fp8 / sh_x_scale.
    if (fuse_mma) {
        QW4N_MTRY(run_sh_swiglu(s, a, R)); // writes sh_g / sh_u / sh_h
    } else {
        bool x_q = false;
        QW4N_MTRY(run_sh_mma(st, s, a, sh_proj(a, 0u), 0u, a.x, a.sh_g, R, true, &x_q));
        QW4N_MTRY(run_sh_mma(st, s, a, sh_proj(a, 1u), 1u, a.x, a.sh_u, R, a.sh_gate_quant == a.sh_up_quant, &x_q));
    }
    // 3. Exact routing (any rows): softmax -> top-k (value desc, id asc) -> renormalised BF16 weights.
    if (!a.skip_route) {
        const MoeRouteArgs ra{a.logits, a.ids, a.weights, a.probs, R, E, K, E};
        QW4N_MTRY(k.moe_route(s, ra));
    }
    // 4. Shared expert SwiGLU + down projection.
    if (!fuse_mma) {
        const SwigluArgs sw{a.sh_g, a.sh_u, a.sh_h, R, Is, 0u, 0u, 0u};
        QW4N_MTRY(k.swiglu(s, sw));
    }
    bool down_q = false; // never prequantized: x = sh_h, not a.x
    QW4N_MTRY(run_sh_mma(st, s, a, sh_proj(a, 2u), 2u, a.sh_h, a.sh_out, R, false, &down_q));
    // 5. Routed experts: expert-grouped NVFP4 W4A16 MMA GEMMs.
    detail::Nvfp4GroupLaunch m{};
    m.x         = a.x.dev_ptr<const uint16_t>();
    m.ids       = a.ids.dev_ptr<const int32_t>();
    m.weights   = a.weights.dev_ptr<const uint16_t>();
    m.w         = expert_ptrs(ew);
    m.h         = a.h.dev_ptr<uint16_t>();
    m.y         = a.y_experts.dev_ptr<uint16_t>();
    m.ws        = group_ws.dev_ptr<void>();
    m.rows      = R;
    m.top_k     = K;
    m.n_experts = E;
    m.d_model    = D;
    m.d_ff       = I;
    m.preserve_h = false;
    QW4N_MTRY(detail::launch_nvfp4_moe_experts_mma(st, m));
    // 6. Exact combine (ascending expert id) + shared expert gate + fused HcWrite: the ONLY caller-visible write.
    QW4N_MTRY(k.moe_combine(s, combine_args(a)));
    return true;
}

// =================================================================================================================
// Dense NVFP4_G16 W4A8 prefill GEMM (rows >= 32): qw4_nvfp4_dequant_to_fp8_row -> fp8row::fp8row_gemm_mma
// =================================================================================================================
bool nvfp4_dense_gemm_w4a8(CudaStream& s, const Nvfp4DenseMmaArgs& a, Status* err) {
    reset(err);
    // Every decline below happens BEFORE the first launch: nothing (caller-visible or scratch) is written. The checks
    // are a superset of fp8row_gemm_mma's own preconditions (its InvalidArgument cases become clean declines here) so
    // the dequant kernel never runs for a GEMM that fp8row would refuse.
    if (!dense_w4a8_enabled() || !fp8row::tc_fp8_enabled() || a.rows < kDenseW4A8MinRows || a.rows > 65535u) {
        return false;
    }
    if (a.n == 0u || a.k == 0u || (a.k % kNvfp4KAlign) != 0u || (a.n % 16u) != 0u) {
        return false; // unsupported shape (FP8 TN GEMM: n, k multiples of 16; NVFP4 64-wide K steps)
    }
    const uint32_t xs = or_default(a.x_stride, a.k);
    const uint32_t ys = or_default(a.y_stride, a.n);
    const uint32_t hs = or_default(a.hc_row_stride, a.hc_count * a.n);
    const uint32_t is = or_default(a.inj_stride, a.hc_count);
    if (xs < a.k || ys < a.n || (a.hc_fuse && a.out_f32)) {
        return false;
    }
    const uint32_t yb = a.out_f32 ? 4u : 2u;
    const uint64_t nk = uint64_t(a.n) * a.k;
    // Weights: packed E2M1 rows are read as 8-byte chunks.
    if (!has(a.w, Nvfp4ExpertWeights::data_bytes(1u, a.n, a.k)) || !aligned(a.w, 16u) ||
        !has(a.s_block, Nvfp4ExpertWeights::block_scale_bytes(1u, a.n, a.k))) {
        return false;
    }
    const bool tptr = a.s_tensor.valid();
    if (tptr && (a.s_tensor.size < 4u || !aligned(a.s_tensor, 4u))) {
        return false;
    }
    // Activations / output / HcWrite.
    if (!a.prequantized_x && (!has(a.x, span(a.rows, xs, a.k, 2u)) || !aligned(a.x, 2u))) {
        return false;
    }
    if (!a.hc_mix_fuse && (!has(a.y, span(a.rows, ys, a.n, yb)) || !aligned(a.y, yb))) {
        return false;
    }
    if (a.hc_mix_fuse && (a.out_f32 || a.hc_fuse || !fp8row::hc_fuse_enabled() || a.hc_mix_count == 0u ||
                          a.hc_mix_count > 8u || a.hc_mix_d_model == 0u || (a.hc_mix_d_model % 8u) != 0u ||
                          a.n != a.hc_mix_count * a.hc_mix_d_model ||
                          !has(a.hc_mix_normed, uint64_t(a.rows) * a.n * 2u) ||
                          !aligned(a.hc_mix_normed, 16u) ||
                          !has(a.hc_mix_out, uint64_t(a.rows) * a.hc_mix_d_model * 2u) ||
                          !aligned(a.hc_mix_out, 16u))) {
        return false;
    }
    if (a.hc_fuse && (a.hc_count == 0u || a.hc_count > 8u || !has(a.hc_x, span(a.rows, hs, a.hc_count * a.n, 2u)) ||
                      !has(a.hc_inj, span(a.rows, is, a.hc_count, 2u)))) {
        return false;
    }
    // Scratch (all required; raw_f32 guarantees fp8row's F32 epilogue path is always available).
    if (!has(a.x_fp8, uint64_t(a.rows) * a.k) || !aligned(a.x_fp8, 16u) || !has(a.x_scale, uint64_t(a.rows) * 4u) ||
        !aligned(a.x_scale, 4u) || !has(a.raw_f32, uint64_t(a.rows) * a.n * 4u) || !aligned(a.raw_f32, 16u) ||
        !has(a.w_fp8_scratch, nk) || !aligned(a.w_fp8_scratch, 16u) ||
        !has(a.w_row_scale_scratch, uint64_t(a.n) * 4u) || !aligned(a.w_row_scale_scratch, 4u)) {
        return false;
    }
    // cuBLASLt FP8 plan probe: enqueues nothing and touches no tensor (cached after the first call per shape).
    {
        Status     pe;
        const bool plan = fp8row::prewarm_fp8row_gemm(s, a.rows, a.n, a.k, &pe);
        if (!pe.ok()) {
            return fail(err, std::move(pe));
        }
        if (!plan) {
            return false;
        }
    }

    // Uncaptured prefill arms the 16-row exact-GEMV SMEM cap before decode graphs are captured (no-op if capturing).
    detail::prewarm_gemv16_smem(s.raw_stream());
    // 1. NVFP4_G16 -> FP8 E4M3 [n, k] + F32 row_scale [n] (scratch only).
    const BufferView wf = a.w_fp8_scratch.slice(0u, nk);
    const BufferView rs = a.w_row_scale_scratch.slice(0u, uint64_t(a.n) * 4u);
    QW4N_MTRY(detail::launch_nvfp4_dequant_to_fp8_row(s.raw_stream(), a.w.dev_ptr<const uint8_t>(),
                                                      a.s_block.dev_ptr<const uint8_t>(),
                                                      tptr ? a.s_tensor.dev_ptr<const float>() : nullptr,
                                                      a.tensor_scale, a.n, a.k, wf.dev_ptr<uint8_t>(),
                                                      rs.dev_ptr<float>()));
    // 2. fp8row FP8 TN GEMM (+ per-row activation quantization unless prequantized, + fused HcWrite).
    fp8row::Fp8RowGemvArgs f{};
    f.x              = a.x;
    f.w              = wf;
    f.row_scale      = rs;
    f.y              = a.y;
    f.hc_x           = a.hc_x;
    f.hc_inj         = a.hc_inj;
    f.x_fp8          = a.x_fp8;
    f.x_scale        = a.x_scale;
    f.raw_f32        = a.raw_f32;
    f.rows           = a.rows;
    f.n              = a.n;
    f.k              = a.k;
    f.x_stride       = xs;
    f.y_stride       = ys;
    f.out_f32        = a.out_f32;
    f.hc_fuse        = a.hc_fuse;
    f.hc_count       = a.hc_count;
    f.hc_row_stride  = hs;
    f.inj_stride     = is;
    f.prequantized_x = a.prequantized_x;
    f.hc_mix_fuse    = a.hc_mix_fuse;
    f.hc_mix_normed  = a.hc_mix_normed;
    f.hc_mix_out     = a.hc_mix_out;
    f.hc_mix_d_model = a.hc_mix_d_model;
    f.hc_mix_count   = a.hc_mix_count;
    Status fe;
    if (fp8row::fp8row_gemm_mma(s, f, &fe)) {
        return true;
    }
    if (!fe.ok()) {
        return fail(err, std::move(fe));
    }
    return false; // late cuBLASLt decline (unexpected after the probe): only scratch was written, never y / hc_x
}

#undef QW4N_MTRY
#undef QW4N_MREQUIRE
#undef QW4N_TRY
#undef QW4N_REQUIRE

} // namespace stator::qwen4::nvfp4
