// src/models/qwen4/qwen4_tp.cpp — Qwen4 TP = 1 | 2 layout validation, wired-byte estimates, host weight slicers,
// vocab-parallel collectives and the lockstep step-command channel. See qwen4_tp.hpp for the sharding contract; the
// device side (pure bit-move slicing, comparison-only top-1 merge) is kernels/qw4_tp_exact.cu.

#include "qwen4_tp.hpp"

#include "kernels/qw4_graph_ctrl.cuh"  // Qw4DraftTop2, kDraftShortlistTailRows, qw4_env_flag_set (pure C++ safe)
#include "kernels/qw4_nvfp4_dispatch.hpp"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <utility>

namespace stator::qwen4 {

static_assert(kTpNvfp4Group == nvfp4::kNvfp4GroupSize, "NVFP4 group size mirrors qw4_nvfp4_dispatch.hpp");
static_assert(kTpNvfp4KAlign == nvfp4::kNvfp4KAlign, "NVFP4 K alignment mirrors qw4_nvfp4_dispatch.hpp");
static_assert(kTpMaxCmdTokens >= kRowsPerStepMax, "a verify step's tokens fit one TpStepCommand");
static_assert(kTpDraftTop2Bytes == sizeof(Qw4DraftTop2) && (kTpDraftTop2Bytes % 2u) == 0u,
              "the draft top-2 wire record is a whole number of bf16 transport elements");
static_assert(kMaxHeadScreenBatch == 16u, "mode-A HeadScreen all-reduce rows: batch buckets 1..16");

namespace {

constexpr uint64_t kTpAllocAlign = 256;

Status inval(const std::string& msg) { return Status::Err(ErrorCode::InvalidArgument, "qwen4 tp: " + msg); }
Status unsupported(const std::string& msg) { return Status::Err(ErrorCode::Unsupported, "qwen4 tp: " + msg); }
Status format_err(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "qwen4 tp: " + msg); }

#define QW4TPC_TRY(expr)             \
    do {                             \
        const Status _st = (expr);   \
        if (!_st.ok()) {             \
            return _st;              \
        }                            \
    } while (0)

uint64_t align_up64(uint64_t v, uint64_t a) noexcept { return ((v + a - 1u) / a) * a; }

std::string u32s(uint32_t v) { return std::to_string(v); }

bool dense_quant_supported(QuantKind q) noexcept {
    return q == QuantKind::None || q == QuantKind::FP8_PerRow || q == QuantKind::NVFP4_G16;
}

// One device allocation of `bytes` appended to `st` (views stay valid: CudaBuffer owns a shared impl).
Status alloc_view(CudaDevice& dev, uint64_t bytes, TpShardStorage* st, BufferView* out) {
    if (st == nullptr || out == nullptr) return inval("alloc: null storage / out");
    CudaBuffer b;
    QW4TPC_TRY(dev.alloc_device(bytes, kTpAllocAlign, &b));
    *out = b.view(0, bytes);
    st->bytes += bytes;
    st->buffers.push_back(std::move(b));
    return Status::Ok();
}

// Two regions carved from one allocation: [0, a) and [align_up(a, 256), + b).
Status alloc_pair(CudaDevice& dev, uint64_t a, uint64_t b, TpShardStorage* st, BufferView* va, BufferView* vb) {
    const uint64_t off = align_up64(a, kTpAllocAlign);
    BufferView     all;
    QW4TPC_TRY(alloc_view(dev, off + b, st, &all));
    *va = all.slice(0, a);
    *vb = all.slice(off, b);
    return Status::Ok();
}

// NVFP4 aux region `s_block | zero pad to 16 B | F32 [e]`: zero it, then copy the replicated tensor scales.
Status fill_nvfp4_tensor_scales(CudaStream& s, const BufferView& aux, const BufferView& s_tensor_src, uint32_t e,
                                uint32_t n, uint32_t k) {
    if (!s_tensor_src.valid() || s_tensor_src.size < uint64_t(e) * 4u) {
        return inval("NVFP4 slice: source tensor scales missing / too small");
    }
    const uint64_t off = nvfp4::Nvfp4ExpertWeights::tensor_scale_offset(e, n, k);
    QW4TPC_TRY(s.memset_async(aux, 0, aux.size));
    return s.copy_d2d_async(aux.slice(off, uint64_t(e) * 4u), s_tensor_src, uint64_t(e) * 4u);
}

// FP8_PerRow [N, K] (+ row_scale [N]) rows / columns into freshly allocated views.
Status slice_fp8_perrow(CudaDevice& dev, CudaStream& s, const BufferView& w, const BufferView& scale, uint32_t n,
                        uint32_t k, TpSplitAxis axis, TpRange r, TpShardStorage* st, BufferView* w_out,
                        BufferView* s_out) {
    const uint32_t n_l = axis == TpSplitAxis::Rows ? r.count : n;
    const uint32_t k_l = axis == TpSplitAxis::Cols ? r.count : k;
    QW4TPC_TRY(alloc_pair(dev, uint64_t(n_l) * k_l, uint64_t(n_l) * 4u, st, w_out, s_out));
    tp::Fp8SliceArgs a;
    a.w_src = w;
    a.w_dst = *w_out;
    a.s_src = scale;
    a.s_dst = *s_out;
    a.batch = 1;
    a.n     = n;
    a.k     = k;
    a.range = r;
    a.scale = tp::Fp8ScaleMode::PerRow;
    return axis == TpSplitAxis::Rows ? tp::slice_fp8_rows(s, a) : tp::slice_fp8_cols(s, a);
}

// NVFP4 `.stator` projection of `e` experts [e, n_l, k_l] (data + aux) bound through bind_projection.
struct Nvfp4Local {
    BufferView data, aux;
};
Status alloc_nvfp4(CudaDevice& dev, uint32_t e, uint32_t n_l, uint32_t k_l, TpShardStorage* st, Nvfp4Local* out) {
    const uint64_t db = nvfp4::Nvfp4ExpertWeights::data_bytes(e, n_l, k_l);
    const uint64_t ab = nvfp4::Nvfp4ExpertWeights::total_aux_bytes(e, n_l, k_l);
    return alloc_pair(dev, db, ab, st, &out->data, &out->aux);
}

Status slice_nvfp4_proj(CudaDevice& dev, CudaStream& s, const BufferView& w, const BufferView& s_block,
                        const BufferView& s_tensor, uint32_t e, uint32_t n, uint32_t k, TpSplitAxis axis, TpRange r,
                        TpShardStorage* st, Nvfp4Local* out) {
    const uint32_t n_l = axis == TpSplitAxis::Rows ? r.count : n;
    const uint32_t k_l = axis == TpSplitAxis::Cols ? r.count : k;
    if ((k % kTpNvfp4Group) != 0 || (k_l % kTpNvfp4Group) != 0) return inval("NVFP4 slice: K and local K must be % 16");
    QW4TPC_TRY(alloc_nvfp4(dev, e, n_l, k_l, st, out));
    QW4TPC_TRY(fill_nvfp4_tensor_scales(s, out->aux, s_tensor, e, n_l, k_l));
    tp::Nvfp4SliceArgs a;
    a.w_src  = w;
    a.w_dst  = out->data;
    a.sb_src = s_block;
    a.sb_dst = out->aux.slice(0, nvfp4::Nvfp4ExpertWeights::block_scale_bytes(e, n_l, k_l));
    a.batch  = e;
    a.n      = n;
    a.k      = k;
    a.range  = r;
    return axis == TpSplitAxis::Rows ? tp::slice_nvfp4_rows(s, a) : tp::slice_nvfp4_cols(s, a);
}

// GDN fused [q | k | v] rows of a dense projection (`row_bytes` per row) into a fresh allocation.
Status gdn_rows(CudaStream& s, const Qwen4TpLayout& L, const BufferView& src, const BufferView& dst,
                uint64_t row_bytes) {
    tp::GdnQkvSliceArgs a;
    a.src       = src;
    a.dst       = dst;
    a.hk        = L.gdn_hk;
    a.hv        = L.gdn_hv;
    a.dk        = L.gdn_dk;
    a.dv        = L.gdn_dv;
    a.tp_size   = L.tp_size;
    a.tp_rank   = L.tp_rank;
    a.row_bytes = row_bytes;
    return tp::slice_gdn_qkv(s, a);
}

Status slice_gdn_qkv_dense(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const DenseWeight& full,
                           TpShardStorage* st, DenseWeight* out) {
    const uint32_t C = L.gdn_conv_dim, C_l = L.gdn_conv_dim_local, D = full.k_cols;
    if (full.n_rows != C || D == 0) return inval("gdn qkv: shape [" + u32s(full.n_rows) + ", " + u32s(D) + "] != [C, D]");
    DenseWeight o{};
    o.n_rows = C_l;
    o.k_cols = D;
    o.quant  = full.quant;
    switch (full.quant) {
        case QuantKind::None:
            QW4TPC_TRY(alloc_view(dev, uint64_t(C_l) * D * 2u, st, &o.w));
            QW4TPC_TRY(gdn_rows(s, L, full.w, o.w, uint64_t(D) * 2u));
            break;
        case QuantKind::FP8_PerRow:
            QW4TPC_TRY(alloc_pair(dev, uint64_t(C_l) * D, uint64_t(C_l) * 4u, st, &o.w, &o.row_scale));
            QW4TPC_TRY(gdn_rows(s, L, full.w, o.w, D));
            QW4TPC_TRY(gdn_rows(s, L, full.row_scale, o.row_scale, 4u));
            break;
        case QuantKind::NVFP4_G16: {
            if ((D % kTpNvfp4Group) != 0) return inval("gdn qkv: NVFP4 K % 16 != 0");
            Nvfp4Local nl;
            QW4TPC_TRY(alloc_nvfp4(dev, 1u, C_l, D, st, &nl));
            QW4TPC_TRY(fill_nvfp4_tensor_scales(s, nl.aux, full.s_tensor, 1u, C_l, D));
            QW4TPC_TRY(gdn_rows(s, L, full.w, nl.data, D / 2u));
            QW4TPC_TRY(gdn_rows(s, L, full.s_block, nl.aux, D / kTpNvfp4Group));
            QW4TPC_TRY(nvfp4::Nvfp4ExpertWeights::bind_projection(nl.data, nl.aux, 1u, C_l, D, &o.w, &o.s_block,
                                                                  &o.s_tensor));
            break;
        }
        default: return unsupported("gdn qkv: unsupported quant_kind " + std::to_string(int(full.quant)));
    }
    if (full.fp8_w.valid() && full.fp8_row_scale.valid()) {
        QW4TPC_TRY(alloc_pair(dev, uint64_t(C_l) * D, uint64_t(C_l) * 4u, st, &o.fp8_w, &o.fp8_row_scale));
        QW4TPC_TRY(gdn_rows(s, L, full.fp8_w, o.fp8_w, D));
        QW4TPC_TRY(gdn_rows(s, L, full.fp8_row_scale, o.fp8_row_scale, 4u));
    }
    *out = o;
    return Status::Ok();
}

} // namespace

// =================================================================================================================
// Byte math
// =================================================================================================================
uint64_t tp_dense_bytes(QuantKind q, uint64_t n, uint64_t k) noexcept {
    switch (q) {
        case QuantKind::FP8_PerRow: return n * k + n * 4u;
        case QuantKind::NVFP4_G16: return n * (k / 2u) + align_up64(n * (k / kTpNvfp4Group), 16u) + 4u;
        default: return n * k * 2u;
    }
}

uint64_t tp_expert_bytes(QuantKind q, uint64_t e, uint64_t n, uint64_t k) noexcept {
    switch (q) {
        case QuantKind::NVFP4_G16: return e * n * (k / 2u) + align_up64(e * n * (k / kTpNvfp4Group), 16u) + e * 4u;
        case QuantKind::FP8_Block128: {
            const uint64_t nb = (n + kTpFp8Block - 1u) / kTpFp8Block, kb = (k + kTpFp8Block - 1u) / kTpFp8Block;
            return e * n * k + e * nb * kb * 4u;
        }
        default: return e * n * k * 2u;
    }
}

// =================================================================================================================
// Qwen4TpLayout
// =================================================================================================================
Status Qwen4TpLayout::create(const Qwen4Config& c, uint32_t tp_size, uint32_t tp_rank, Qwen4TpLayout* out) {
    if (out == nullptr) return inval("create: null out");
    if (tp_size == 0 || tp_size > kTpMaxSize) return inval("tp_size must be 1 or 2 (got " + u32s(tp_size) + ")");
    if (tp_rank >= tp_size) return inval("tp_rank " + u32s(tp_rank) + " must be < tp_size " + u32s(tp_size));
    if (c.hidden == 0 || c.vocab == 0 || c.num_layers == 0) return inval("config: hidden / vocab / num_layers == 0");
    if (c.num_gdn() + c.num_full() != c.num_layers) return inval("config: gdn + full layer counts != num_layers");

    Qwen4TpLayout L;
    L.tp_size    = tp_size;
    L.tp_rank    = tp_rank;
    L.hidden     = c.hidden;
    L.vocab      = c.vocab;
    L.num_layers = c.num_layers + (c.mtp_usable() ? 1u : 0u);
    L.num_gdn    = c.num_gdn();
    L.num_full   = c.num_full();
    L.hc_count   = c.hc_count;
    L.hc_lowrank = c.hc_lowrank;

    // ---- Gated DeltaNet --------------------------------------------------------------------------------------------
    if (L.num_gdn > 0) {
        if (c.lin_k_heads == 0 || c.lin_v_heads == 0 || c.lin_k_dim == 0 || c.lin_v_dim == 0) {
            return inval("GDN: lin_k_heads / lin_v_heads / head dims must be non-zero");
        }
        if ((c.lin_v_heads % c.lin_k_heads) != 0) return inval("GDN: Hv % Hk != 0");
        if ((c.lin_k_heads % tp_size) != 0) return inval("GDN: Hq = Hk = " + u32s(c.lin_k_heads) + " % tp_size != 0");
        if ((c.lin_v_heads % tp_size) != 0) return inval("GDN: Hv = " + u32s(c.lin_v_heads) + " % tp_size != 0");
        L.gdn_hk       = c.lin_k_heads;
        L.gdn_hv       = c.lin_v_heads;
        L.gdn_dk       = c.lin_k_dim;
        L.gdn_dv       = c.lin_v_dim;
        L.conv_kernel  = c.conv_kernel;
        L.gdn_hk_local = c.lin_k_heads / tp_size;
        L.gdn_hv_local = c.lin_v_heads / tp_size;
        if ((L.gdn_hv_local % L.gdn_hk_local) != 0) return inval("GDN: Hv_local % Hq_local != 0");
        L.gdn_k_heads        = tp_even_range(c.lin_k_heads, tp_size, tp_rank);
        L.gdn_v_heads        = tp_even_range(c.lin_v_heads, tp_size, tp_rank);
        L.gdn_conv_dim       = 2u * L.gdn_hk * L.gdn_dk + L.gdn_hv * L.gdn_dv;
        L.gdn_conv_dim_local = 2u * L.gdn_hk_local * L.gdn_dk + L.gdn_hv_local * L.gdn_dv;
    }

    // ---- Full attention (+ the MTP layer, which is a full-attention layer) ----------------------------------------
    if (L.num_full > 0 || c.mtp_usable()) {
        if (c.num_heads == 0 || c.num_kv_heads == 0 || c.head_dim == 0) {
            return inval("attention: num_heads / num_kv_heads / head_dim must be non-zero");
        }
        if ((c.num_heads % c.num_kv_heads) != 0) return inval("attention: Hq % Hkv != 0");
        if ((c.num_heads % tp_size) != 0) return inval("attention: Hq = " + u32s(c.num_heads) + " % tp_size != 0");
        if ((c.num_kv_heads % tp_size) != 0) {
            return inval("attention: Hkv = " + u32s(c.num_kv_heads) + " % tp_size != 0 (KV heads cannot be split)");
        }
        L.attn_hq        = c.num_heads;
        L.attn_hkv       = c.num_kv_heads;
        L.head_dim       = c.head_dim;
        L.attn_hq_local  = c.num_heads / tp_size;
        L.attn_hkv_local = c.num_kv_heads / tp_size;
        if ((L.attn_hq_local % L.attn_hkv_local) != 0) return inval("attention: Hq_local % Hkv_local != 0");
        L.attn_q_heads  = tp_even_range(c.num_heads, tp_size, tp_rank);
        L.attn_kv_heads = tp_even_range(c.num_kv_heads, tp_size, tp_rank);
        L.idx_heads     = c.idx_heads;
        L.idx_head_dim  = c.idx_head_dim;
    }

    // ---- MoE ------------------------------------------------------------------------------------------------------
    if (c.num_experts == 0 || c.moe_inter == 0 || c.shared_inter == 0) {
        return inval("MoE: num_experts / moe_inter / shared_inter must be non-zero");
    }
    if ((c.moe_inter % tp_size) != 0) return inval("MoE: d_ff = " + u32s(c.moe_inter) + " % tp_size != 0");
    if ((c.shared_inter % tp_size) != 0) return inval("MoE: shared_d_ff = " + u32s(c.shared_inter) + " % tp_size != 0");
    L.num_experts        = c.num_experts;
    L.moe_inter          = c.moe_inter;
    L.moe_inter_local    = c.moe_inter / tp_size;
    L.shared_inter       = c.shared_inter;
    L.shared_inter_local = c.shared_inter / tp_size;
    L.moe_ff             = tp_even_range(c.moe_inter, tp_size, tp_rank);
    L.shared_ff          = tp_even_range(c.shared_inter, tp_size, tp_rank);

    // ---- Vocab-parallel lm_head -----------------------------------------------------------------------------------
    L.vocab_split = tp_vocab_split(c.vocab, tp_size);
    L.vocab_rows  = tp_vocab_range(c.vocab, tp_size, tp_rank);

    // ---- PLE / MTP ------------------------------------------------------------------------------------------------
    L.ple_present   = c.ple.present;
    L.ple_embed_dim = c.ple.present ? c.ple.embed_dim : 0u;
    L.mtp_present   = c.mtp_usable();

    *out = L;
    return Status::Ok();
}

Status Qwen4TpLayout::validate_quant(const TpQuantPlan& p) const {
    if (!dense_quant_supported(p.dense) || !dense_quant_supported(p.hc) || !dense_quant_supported(p.shared) ||
        !dense_quant_supported(p.mtp_fc)) {
        return unsupported("dense / hc / shared / mtp_fc quant must be None, FP8_PerRow or NVFP4_G16");
    }
    if (p.experts == QuantKind::FP8_Block128) {
        if ((moe_inter_local % kTpFp8Block) != 0 || (hidden % kTpFp8Block) != 0) {
            return inval("FP8_Block128 routed experts need d_ff_local % 128 == 0 and D % 128 == 0 (d_ff_local = " +
                         u32s(moe_inter_local) + ", D = " + u32s(hidden) + ")");
        }
    } else if (p.experts == QuantKind::NVFP4_G16) {
        if ((moe_inter_local % kTpNvfp4Group) != 0) {
            return inval("NVFP4_G16 routed experts need d_ff_local % 16 == 0 (block-scale groups), d_ff_local = " +
                         u32s(moe_inter_local));
        }
        if ((moe_inter_local % kTpNvfp4KAlign) != 0 || (hidden % kTpNvfp4KAlign) != 0) {
            return inval("NVFP4_G16 routed experts need d_ff_local % 64 == 0 and D % 64 == 0 (kernel K contract)");
        }
    } else {
        return unsupported("routed experts must be FP8_Block128 or NVFP4_G16");
    }
    if (p.shared != QuantKind::None && p.experts != QuantKind::NVFP4_G16) {
        return inval("quantised shared-expert weights require NVFP4_G16 routed experts");
    }
    if (p.shared == QuantKind::NVFP4_G16 && ((shared_inter_local % kTpNvfp4KAlign) != 0 || (hidden % kTpNvfp4KAlign) != 0)) {
        return inval("NVFP4 shared expert needs shared_d_ff_local % 64 == 0 and D % 64 == 0");
    }
    if (p.dense == QuantKind::NVFP4_G16) {
        if ((hidden % kTpNvfp4KAlign) != 0) return inval("NVFP4 dense: D % 64 != 0");
        if (num_gdn > 0 && ((gdn_hv_local * gdn_dv) % kTpNvfp4KAlign) != 0) {
            return inval("NVFP4 dense: gdn.out local K = Hv_local * Dv % 64 != 0");
        }
        if (attn_hq_local > 0 && ((attn_hq_local * head_dim) % kTpNvfp4KAlign) != 0) {
            return inval("NVFP4 dense: attn.o local K = Hq_local * head_dim % 64 != 0");
        }
    }
    if (p.hc == QuantKind::NVFP4_G16 &&
        (((uint64_t(hc_count) * hidden) % kTpNvfp4KAlign) != 0 || (hc_lowrank % kTpNvfp4KAlign) != 0)) {
        return inval("NVFP4 hyper-connections: hc * D and hc_lowrank must be % 64");
    }
    if (p.mtp_fc == QuantKind::NVFP4_G16 && (hidden % kTpNvfp4KAlign) != 0) return inval("NVFP4 MTP fc: D % 64 != 0");
    return Status::Ok();
}

Qwen4Config Qwen4TpLayout::make_local_config(const Qwen4Config& full) const {
    Qwen4Config c  = full;
    c.lin_k_heads  = gdn_hk_local;
    c.lin_v_heads  = gdn_hv_local;
    c.num_heads    = attn_hq_local;
    c.num_kv_heads = attn_hkv_local;
    c.moe_inter    = moe_inter_local;
    c.shared_inter = shared_inter_local;
    return c;
}

TpWiredEstimate Qwen4TpLayout::estimate_wired_bytes(const TpQuantPlan& p) const noexcept {
    const uint64_t D = hidden, V = vocab, W = uint64_t(hc_count) * hidden, E = num_experts;
    auto hc_bytes = [&](bool inject) {
        return W * 2u + tp_dense_bytes(p.hc, hc_lowrank, W) + tp_dense_bytes(p.hc, W, hc_lowrank) +
               (inject ? uint64_t(hc_count) * W * 2u : 0u);
    };
    // GDN (sharded: qkv, z, b, a, conv, A_log, dt_bias, out; replicated: norm [Dv])
    const uint64_t c_l    = gdn_conv_dim_local, vrows = uint64_t(gdn_hv_local) * gdn_dv;
    const uint64_t gdn_sh = tp_dense_bytes(p.dense, c_l, D) + tp_dense_bytes(p.dense, vrows, D) +
                            2u * uint64_t(gdn_hv_local) * D * 2u + c_l * conv_kernel * 2u + 2u * uint64_t(gdn_hv_local) * 2u +
                            tp_dense_bytes(p.dense, D, vrows);
    const uint64_t gdn_rep = uint64_t(gdn_dv) * 2u;
    // Full attention (sharded: q, k, v, o; replicated: q_norm, k_norm, indexer)
    const uint64_t hd      = head_dim;
    const uint64_t attn_sh = tp_dense_bytes(p.dense, 2u * attn_hq_local * hd, D) +
                             2u * tp_dense_bytes(p.dense, uint64_t(attn_hkv_local) * hd, D) +
                             tp_dense_bytes(p.dense, D, uint64_t(attn_hq_local) * hd);
    const uint64_t attn_rep = 2u * hd * 2u + tp_dense_bytes(p.dense, uint64_t(idx_heads + 1u) * idx_head_dim, D) +
                              2u * uint64_t(idx_head_dim) * 2u;
    // MoE (sharded: routed experts + shared expert; replicated: router, scalar gate)
    const uint64_t moe_exp = 2u * tp_expert_bytes(p.experts, E, moe_inter_local, D) +
                             tp_expert_bytes(p.experts, E, D, moe_inter_local);
    const uint64_t moe_sh = moe_exp + 2u * tp_dense_bytes(p.shared, shared_inter_local, D) +
                            tp_dense_bytes(p.shared, D, shared_inter_local);
    const uint64_t layer_rep = 2u * hc_bytes(true) + E * D * 2u + D * 2u;

    TpWiredEstimate est;
    uint64_t        rep = V * D * 2u + hc_bytes(false);  // embed_tokens + final mixer
    est.lm_head_bytes   = uint64_t(vocab_rows.count) * D * 2u;
    const uint32_t trunk_layers = num_gdn + num_full;
    uint64_t       sh = est.lm_head_bytes + uint64_t(num_gdn) * gdn_sh + uint64_t(num_full) * attn_sh +
                  uint64_t(trunk_layers) * moe_sh;
    rep += uint64_t(num_gdn) * gdn_rep + uint64_t(num_full) * attn_rep + uint64_t(trunk_layers) * layer_rep;
    est.routed_expert_bytes = uint64_t(trunk_layers) * moe_exp;
    if (ple_present) {
        const uint64_t P = ple_embed_dim;
        rep += W * P * 2u + D * P * 2u + 3u * W * 2u + W * 4u * 2u;  // key, value, 3 norms, conv (table is unwired)
    }
    if (mtp_present && p.include_mtp) {
        rep += 2u * tp_dense_bytes(p.mtp_fc, D, D) + D * 2u + W * 2u + hc_bytes(false) + attn_rep + layer_rep;
        sh += attn_sh + moe_sh;
        est.routed_expert_bytes += moe_exp;
    }
    est.replicated_bytes = rep;
    est.sharded_bytes    = sh;
    est.total_bytes      = rep + sh;
    return est;
}

// =================================================================================================================
// Weight slicers
// =================================================================================================================
Status tp_slice_dense(CudaDevice& dev, CudaStream& s, const DenseWeight& full, TpSplitAxis axis, TpRange r,
                      TpShardStorage* st, DenseWeight* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_dense: null out / storage");
    const uint32_t N = full.n_rows, K = full.k_cols;
    if (N == 0 || K == 0 || !full.w.valid()) return inval("tp_slice_dense: empty / unbound source weight");
    const uint32_t extent = axis == TpSplitAxis::Rows ? N : K;
    if (r.count == 0 || uint64_t(r.offset) + r.count > extent) {
        return inval("tp_slice_dense: range [" + u32s(r.offset) + ", +" + u32s(r.count) + ") outside " + u32s(extent));
    }
    const uint32_t n_l = axis == TpSplitAxis::Rows ? r.count : N;
    const uint32_t k_l = axis == TpSplitAxis::Cols ? r.count : K;
    DenseWeight    o{};
    o.n_rows = n_l;
    o.k_cols = k_l;
    o.quant  = full.quant;
    switch (full.quant) {
        case QuantKind::None:
            QW4TPC_TRY(alloc_view(dev, uint64_t(n_l) * k_l * 2u, st, &o.w));
            QW4TPC_TRY(axis == TpSplitAxis::Rows ? tp::slice_bf16_rows(s, full.w, o.w, 1u, N, K, r)
                                                 : tp::slice_bf16_cols(s, full.w, o.w, 1u, N, K, r));
            break;
        case QuantKind::FP8_PerRow:
            QW4TPC_TRY(slice_fp8_perrow(dev, s, full.w, full.row_scale, N, K, axis, r, st, &o.w, &o.row_scale));
            break;
        case QuantKind::NVFP4_G16: {
            Nvfp4Local nl;
            QW4TPC_TRY(slice_nvfp4_proj(dev, s, full.w, full.s_block, full.s_tensor, 1u, N, K, axis, r, st, &nl));
            QW4TPC_TRY(nvfp4::Nvfp4ExpertWeights::bind_projection(nl.data, nl.aux, 1u, n_l, k_l, &o.w, &o.s_block,
                                                                  &o.s_tensor));
            break;
        }
        default: return unsupported("tp_slice_dense: unsupported quant_kind " + std::to_string(int(full.quant)));
    }
    if (full.fp8_w.valid() && full.fp8_row_scale.valid()) {
        QW4TPC_TRY(slice_fp8_perrow(dev, s, full.fp8_w, full.fp8_row_scale, N, K, axis, r, st, &o.fp8_w,
                                    &o.fp8_row_scale));
    }
    *out = o;
    return Status::Ok();
}

Status tp_slice_bf16_rows(CudaDevice& dev, CudaStream& s, const BufferView& full, uint32_t n, uint32_t k, TpRange rows,
                          TpShardStorage* st, BufferView* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_bf16_rows: null out / storage");
    if (uint64_t(rows.offset) + rows.count > n) return inval("tp_slice_bf16_rows: row range outside the tensor");
    if (rows.count == 0 || k == 0) {
        *out = BufferView{};
        return Status::Ok();
    }
    QW4TPC_TRY(alloc_view(dev, uint64_t(rows.count) * k * 2u, st, out));
    return tp::slice_bf16_rows(s, full, *out, 1u, n, k, rows);
}

Status tp_slice_experts(CudaDevice& dev, CudaStream& s, const ExpertStack& full, TpRange ff, TpShardStorage* st,
                        ExpertStack* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_experts: null out / storage");
    const uint32_t E = full.n_experts, D = full.d_model, I = full.d_ff;
    if (E == 0 || D == 0 || I == 0) return inval("tp_slice_experts: empty expert stack");
    if (ff.count == 0 || uint64_t(ff.offset) + ff.count > I) return inval("tp_slice_experts: d_ff range outside [0, I)");
    const uint32_t I_l = ff.count;
    ExpertStack    o   = full;
    o.d_ff             = I_l;
    if (full.is_nvfp4) {
        const nvfp4::Nvfp4ExpertWeights& nv = full.nvfp4;
        Nvfp4Local g, u, d;
        QW4TPC_TRY(slice_nvfp4_proj(dev, s, nv.w_gate, nv.s_gate_block, nv.s_gate_tensor, E, I, D, TpSplitAxis::Rows, ff,
                                    st, &g));
        QW4TPC_TRY(slice_nvfp4_proj(dev, s, nv.w_up, nv.s_up_block, nv.s_up_tensor, E, I, D, TpSplitAxis::Rows, ff, st,
                                    &u));
        QW4TPC_TRY(slice_nvfp4_proj(dev, s, nv.w_down, nv.s_down_block, nv.s_down_tensor, E, D, I, TpSplitAxis::Cols, ff,
                                    st, &d));
        QW4TPC_TRY(nvfp4::Nvfp4ExpertWeights::bind_stacked(g.data, g.aux, u.data, u.aux, d.data, d.aux, E, D, I_l,
                                                           &o.nvfp4));
        o.w_gate = o.s_gate = o.w_up = o.s_up = o.w_down = o.s_down = BufferView{};
    } else {
        // FP8_Block128: U8 [E, I, D] + F32 [E, I/128, D/128] (gate / up rows), U8 [E, D, I] + F32 [E, D/128, I/128]
        // (down columns).
        const uint64_t wb = uint64_t(E) * I_l * D;
        const uint64_t sb = uint64_t(E) * (I_l / kTpFp8Block) * (D / kTpFp8Block) * 4u;
        BufferView*    wv[3] = {&o.w_gate, &o.w_up, &o.w_down};
        BufferView*    sv[3] = {&o.s_gate, &o.s_up, &o.s_down};
        const BufferView wsrc[3] = {full.w_gate, full.w_up, full.w_down};
        const BufferView ssrc[3] = {full.s_gate, full.s_up, full.s_down};
        for (uint32_t pi = 0; pi < 3u; ++pi) {
            QW4TPC_TRY(alloc_pair(dev, wb, sb, st, wv[pi], sv[pi]));
            tp::Fp8SliceArgs a;
            a.w_src = wsrc[pi];
            a.w_dst = *wv[pi];
            a.s_src = ssrc[pi];
            a.s_dst = *sv[pi];
            a.batch = E;
            a.n     = pi < 2u ? I : D;
            a.k     = pi < 2u ? D : I;
            a.range = ff;
            a.scale = tp::Fp8ScaleMode::Block128;
            QW4TPC_TRY(pi < 2u ? tp::slice_fp8_rows(s, a) : tp::slice_fp8_cols(s, a));
        }
    }
    *out = o;
    return Status::Ok();
}

Status tp_slice_gdn(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const GdnWeights& full, TpShardStorage* st,
                    GdnWeights* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_gdn: null out / storage");
    if (L.tp_size == 1u) {
        *out = full;
        return Status::Ok();
    }
    if (L.num_gdn == 0) return inval("tp_slice_gdn: layout has no GDN geometry");
    GdnWeights     o = full;  // norm [Dv] stays replicated
    const uint32_t D = L.hidden;
    QW4TPC_TRY(slice_gdn_qkv_dense(L, dev, s, full.qkv, st, &o.qkv));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.z, TpSplitAxis::Rows, L.gdn_z_rows(), st, &o.z));
    QW4TPC_TRY(tp_slice_bf16_rows(dev, s, full.b, L.gdn_hv, D, L.gdn_head_rows(), st, &o.b));
    QW4TPC_TRY(tp_slice_bf16_rows(dev, s, full.a, L.gdn_hv, D, L.gdn_head_rows(), st, &o.a));
    QW4TPC_TRY(tp_slice_bf16_rows(dev, s, full.a_log, L.gdn_hv, 1u, L.gdn_head_rows(), st, &o.a_log));
    QW4TPC_TRY(tp_slice_bf16_rows(dev, s, full.dt_bias, L.gdn_hv, 1u, L.gdn_head_rows(), st, &o.dt_bias));
    const uint32_t conv_k = L.conv_kernel == 0 ? kGdnConvTaps : L.conv_kernel;
    QW4TPC_TRY(alloc_view(dev, uint64_t(L.gdn_conv_dim_local) * conv_k * 2u, st, &o.conv));
    QW4TPC_TRY(gdn_rows(s, L, full.conv, o.conv, uint64_t(conv_k) * 2u));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.out, TpSplitAxis::Cols, L.gdn_out_cols(), st, &o.out));
    *out = o;
    return Status::Ok();
}

Status tp_slice_attn(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const AttnWeights& full,
                     TpShardStorage* st, AttnWeights* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_attn: null out / storage");
    if (L.tp_size == 1u) {
        *out = full;
        return Status::Ok();
    }
    if (L.attn_hq_local == 0) return inval("tp_slice_attn: layout has no attention geometry");
    AttnWeights o = full;  // q_norm / k_norm [head_dim] and the QSA indexer stay replicated
    QW4TPC_TRY(tp_slice_dense(dev, s, full.q, TpSplitAxis::Rows, L.attn_q_rows(), st, &o.q));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.k, TpSplitAxis::Rows, L.attn_kv_rows(), st, &o.k));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.v, TpSplitAxis::Rows, L.attn_kv_rows(), st, &o.v));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.o, TpSplitAxis::Cols, L.attn_o_cols(), st, &o.o));
    *out = o;
    return Status::Ok();
}

Status tp_slice_moe(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const MoeWeights& full, TpShardStorage* st,
                    MoeWeights* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_moe: null out / storage");
    if (L.tp_size == 1u) {
        *out = full;
        return Status::Ok();
    }
    MoeWeights o = full;  // router + sh_gate_scalar stay replicated
    QW4TPC_TRY(tp_slice_experts(dev, s, full.experts, L.moe_ff, st, &o.experts));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.sh_gate, TpSplitAxis::Rows, L.shared_ff, st, &o.sh_gate));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.sh_up, TpSplitAxis::Rows, L.shared_ff, st, &o.sh_up));
    QW4TPC_TRY(tp_slice_dense(dev, s, full.sh_down, TpSplitAxis::Cols, L.shared_ff, st, &o.sh_down));
    *out = o;
    return Status::Ok();
}

Status tp_slice_layer(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const LayerWeights& full,
                      TpShardStorage* st, LayerWeights* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_layer: null out / storage");
    LayerWeights o = full;  // attn_hc / mlp_hc replicated
    if (full.full) {
        QW4TPC_TRY(tp_slice_attn(L, dev, s, full.attn, st, &o.attn));
    } else {
        QW4TPC_TRY(tp_slice_gdn(L, dev, s, full.gdn, st, &o.gdn));
    }
    QW4TPC_TRY(tp_slice_moe(L, dev, s, full.moe, st, &o.moe));
    *out = o;
    return Status::Ok();
}

Status tp_slice_mtp(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const MtpWeights& full, TpShardStorage* st,
                    MtpWeights* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_mtp: null out / storage");
    MtpWeights o = full;  // fc_embedding / fc_hidden / pre-fc norms / mixer replicated
    if (full.present) {
        QW4TPC_TRY(tp_slice_layer(L, dev, s, full.layer, st, &o.layer));
    }
    *out = o;
    return Status::Ok();
}

Status tp_slice_lm_head(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const BufferView& full,
                        TpShardStorage* st, BufferView* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_lm_head: null out / storage");
    // Validate the BF16 [V, D] geometry up front for EVERY tp_size (tp = 1 aliases, so it would otherwise pass a
    // mismatched buffer through silently) and name the expected shape in the error.
    const uint64_t need = uint64_t(L.vocab) * L.hidden * 2u;
    if (!full.valid() || full.size < need) {
        return inval("tp_slice_lm_head: BF16 lm_head view holds " + std::to_string(full.size) + " B < V * D * 2 = " +
                     std::to_string(need) + " B (layout V = " + u32s(L.vocab) + ", D = " + u32s(L.hidden) + ")");
    }
    if (L.tp_size == 1u) {
        *out = full;
        return Status::Ok();
    }
    return tp_slice_bf16_rows(dev, s, full, L.vocab, L.hidden, L.vocab_rows, st, out);
}

Status tp_slice_lm_head_dense(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const DenseWeight& full,
                              TpShardStorage* st, DenseWeight* out) {
    if (out == nullptr || st == nullptr) return inval("tp_slice_lm_head_dense: null out / storage");
    if (full.n_rows != L.vocab || full.k_cols != L.hidden || !full.w.valid()) {
        return inval("tp_slice_lm_head_dense: weight [" + u32s(full.n_rows) + ", " + u32s(full.k_cols) +
                     "] != layout [V = " + u32s(L.vocab) + ", D = " + u32s(L.hidden) + "] (or unbound)");
    }
    if (L.tp_size == 1u) {
        *out = full;
        return Status::Ok();
    }
    if (L.vocab_rows.count == 0) {  // rank owns no token ids (tiny vocab)
        *out = DenseWeight{};
        return Status::Ok();
    }
    return tp_slice_dense(dev, s, full, TpSplitAxis::Rows, L.vocab_rows, st, out);
}

Status tp_shard_weights(const Qwen4TpLayout& L, CudaDevice& dev, CudaStream& s, const Qwen4Weights& full,
                        Qwen4TpWeights* out) {
    if (out == nullptr) return inval("tp_shard_weights: null out");
    Qwen4TpWeights o;
    o.embed             = full.embed;
    o.mixer             = full.mixer;
    o.ple               = full.ple;
    o.has_nvfp4_experts = full.has_nvfp4_experts;
    QW4TPC_TRY(tp_slice_lm_head(L, dev, s, full.lm_head, &o.storage, &o.lm_head));
    o.layers.resize(full.layers.size());
    for (size_t l = 0; l < full.layers.size(); ++l) {
        QW4TPC_TRY(tp_slice_layer(L, dev, s, full.layers[l], &o.storage, &o.layers[l]));
    }
    QW4TPC_TRY(tp_slice_mtp(L, dev, s, full.mtp, &o.storage, &o.mtp));
    *out = std::move(o);
    return Status::Ok();
}

// =================================================================================================================
// Vocab-parallel collectives
// =================================================================================================================
namespace {

Status check_comm(const CollectiveBackend& comm, const Qwen4TpLayout& L, const char* what) {
    if (comm.world_size() != int(L.tp_size) || comm.rank() != int(L.tp_rank)) {
        return inval(std::string(what) + ": communicator (rank " + std::to_string(comm.rank()) + " of " +
                     std::to_string(comm.world_size()) + ") does not match the layout (rank " + u32s(L.tp_rank) +
                     " of " + u32s(L.tp_size) + ")");
    }
    return Status::Ok();
}

} // namespace

Status qw4_tp_vocab_top1_allreduce(CollectiveBackend& comm, CudaStream& s, const Qwen4TpLayout& L,
                                   const TpVocabTop1Args& a) {
    QW4TPC_TRY(check_comm(comm, L, "vocab_top1_allreduce"));
    if (a.rows == 0) return inval("vocab_top1_allreduce: rows == 0");
    const uint64_t rec_bytes = uint64_t(a.rows) * 8u;
    if (!a.packed.valid() || a.packed.size < rec_bytes) return inval("vocab_top1_allreduce: packed view too small");

    tp::VocabTop1PackArgs pa;
    pa.local_logits = a.local_logits;
    pa.logit_stride = a.logit_stride;
    pa.local_ids    = a.local_ids;
    pa.local_vals   = a.local_vals;
    pa.packed       = a.packed;
    pa.rows         = a.rows;
    pa.vocab_local  = L.vocab_local();
    pa.vocab_offset = L.vocab_offset();
    QW4TPC_TRY(tp::vocab_top1_pack(s, pa));

    BufferView gathered = a.packed;
    if (L.tp_size > 1u) {
        if (!a.gathered.valid() || a.gathered.size < tp_top1_gathered_bytes(L.tp_size, a.rows)) {
            return inval("vocab_top1_allreduce: gathered view too small");
        }
        // Raw byte transport: rec_bytes / 2 "bf16 elements" per rank.
        QW4TPC_TRY(comm.all_gather_bf16(a.packed.slice(0, rec_bytes), a.gathered, rec_bytes / 2u, s));
        gathered = a.gathered;
    }
    tp::VocabTop1ReduceArgs ra;
    ra.gathered = gathered;
    ra.out_ids  = a.out_ids;
    ra.out_vals = a.out_vals;
    ra.rows     = a.rows;
    ra.tp_size  = L.tp_size;
    return tp::vocab_top1_reduce(s, ra);
}

Status qw4_tp_vocab_allgather_or_merge(CollectiveBackend& comm, CudaStream& s, const Qwen4TpLayout& L,
                                       const TpVocabMergeArgs& a) {
    QW4TPC_TRY(check_comm(comm, L, "vocab_allgather_or_merge"));
    if (a.rows == 0) return inval("vocab_allgather_or_merge: rows == 0");
    if (a.elem_bytes != 2u && a.elem_bytes != 4u) return inval("vocab_allgather_or_merge: elem_bytes must be 2 or 4");
    const uint64_t eb           = a.elem_bytes;
    const uint32_t v_loc        = L.vocab_local();
    const uint32_t local_stride = a.local_stride == 0 ? v_loc : a.local_stride;
    const uint32_t full_stride  = a.full_stride == 0 ? L.vocab : a.full_stride;
    if (local_stride < v_loc || full_stride < L.vocab) return inval("vocab_allgather_or_merge: stride too small");

    if (L.tp_size == 1u) {
        if (a.full.dev_addr == a.local_logits.dev_addr && full_stride == local_stride) {
            return Status::Ok();  // in place
        }
        tp::CopyBoxArgs c;
        c.src             = a.local_logits;
        c.dst             = a.full;
        c.batch           = 1u;
        c.src_rows        = a.rows;
        c.src_pitch       = uint64_t(local_stride) * eb;
        c.row_offset      = 0;
        c.row_count       = a.rows;
        c.col_byte_offset = 0;
        c.col_bytes       = uint64_t(L.vocab) * eb;
        c.dst_pitch       = uint64_t(full_stride) * eb;
        return tp::copy_box(s, c);
    }

    const uint32_t v0         = L.vocab_split;
    const uint64_t send_bytes = uint64_t(a.rows) * v0 * eb;
    if (!a.gathered.valid() || a.gathered.size < uint64_t(L.tp_size) * send_bytes) {
        return inval("vocab_allgather_or_merge: gathered view too small");
    }
    BufferView send;
    if (local_stride == v0 && a.local_logits.valid() && a.local_logits.size >= send_bytes) {
        send = a.local_logits.slice(0, send_bytes);  // already [rows, V0]: zero-copy send
    } else {
        if (!a.send.valid() || a.send.size < send_bytes) return inval("vocab_allgather_or_merge: send view too small");
        send = a.send.slice(0, send_bytes);
        tp::CopyBoxArgs c;  // pad [rows, V_local] -> [rows, V0] (pad columns are never read)
        c.src             = a.local_logits;
        c.dst             = send;
        c.batch           = 1u;
        c.src_rows        = a.rows;
        c.src_pitch       = uint64_t(local_stride) * eb;
        c.row_offset      = 0;
        c.row_count       = a.rows;
        c.col_byte_offset = 0;
        c.col_bytes       = uint64_t(v_loc) * eb;
        c.dst_pitch       = uint64_t(v0) * eb;
        QW4TPC_TRY(tp::copy_box(s, c));
    }
    QW4TPC_TRY(comm.all_gather_bf16(send, a.gathered, send_bytes / 2u, s));
    tp::VocabMergeArgs m;
    m.gathered    = a.gathered;
    m.full        = a.full;
    m.rows        = a.rows;
    m.vocab       = L.vocab;
    m.v0_pitch    = v0;
    m.full_stride = full_stride;
    m.tp_size     = L.tp_size;
    m.elem_bytes  = a.elem_bytes;
    return tp::vocab_merge(s, m);
}

// =================================================================================================================
// v24 TP2_HEADSCREEN: sharded NVFP4 draft head top-2
// =================================================================================================================
TpDraftScan tp_draft_scan_range(const Qwen4TpLayout& L, uint32_t shortlist_n) noexcept {
    // TP = 1 legacy rule (qw4_draft_scan_plan with kDraftScanLegacyTail): shortlist iff 0 < N and N + tail < V.
    const Qw4DraftScanPlan g = qw4_draft_scan_plan(L.vocab, shortlist_n, kDraftScanLegacyTail);
    if (g.n_rows == L.vocab) {
        // Full vocabulary on TP = 1 => the full shard on every rank (an empty shard scans nothing).
        TpDraftScan full{};
        full.skip = L.vocab_local() == 0u;
        return full;
    }
    return tp_draft_scan_split(L.vocab, L.tp_size, L.tp_rank, shortlist_n, kDraftShortlistTailRows);
}

Status qw4_tp_draft_top2_allreduce(CollectiveBackend& comm, CudaStream& s, const Qwen4TpLayout& L,
                                   const TpDraftTop2Args& a) {
    QW4TPC_TRY(check_comm(comm, L, "draft_top2_allreduce"));
    if (!a.packed.valid() || a.packed.size < kTpDraftTop2Bytes) return inval("draft_top2_allreduce: packed view too small");
    if (!a.out_token.valid() || a.out_token.size < 4u) return inval("draft_top2_allreduce: out_token view too small");
    if (L.tp_size > 1u && (!a.gathered.valid() || a.gathered.size < tp_draft_top2_gathered_bytes(L.tp_size))) {
        return inval("draft_top2_allreduce: gathered view too small");
    }
    if (a.local_top2.valid() && a.local_top2.size < kTpDraftTop2Bytes) {
        return inval("draft_top2_allreduce: local_top2 view too small");
    }

    tp::DraftTop2PackArgs pa;
    pa.local_top2   = a.local_top2;
    pa.packed       = a.packed;
    pa.vocab_local  = L.vocab_local();
    pa.vocab_offset = L.vocab_offset();
    QW4TPC_TRY(tp::draft_top2_pack(s, pa));

    BufferView gathered = a.packed;
    if (L.tp_size > 1u) {
        // Raw byte transport: 16 B = 8 "bf16 elements" per rank (no arithmetic => value / id bits travel exactly).
        QW4TPC_TRY(comm.all_gather_bf16(a.packed.slice(0, kTpDraftTop2Bytes), a.gathered, kTpDraftTop2Bytes / 2u, s));
        gathered = a.gathered;
    }
    tp::DraftTop2ReduceArgs ra;
    ra.gathered   = gathered;
    ra.out_token  = a.out_token;
    ra.out_margin = a.out_margin;
    ra.out_top2   = a.out_top2;
    ra.tp_size    = L.tp_size;
    return tp::draft_top2_reduce(s, ra);
}

bool tp2_headscreen_v24_enabled() noexcept { return !qw4_env_flag_set("STATOR_NO_V24_TP2_HEADSCREEN"); }

// =================================================================================================================
// v25 TP = 2 DFlash2 collectives
// =================================================================================================================
Status qw4_tp_dflash_broadcast_h(CollectiveBackend& comm, CudaStream& s, const Qwen4TpLayout& L,
                                 const TpDFlashBroadcastHArgs& a, BufferView* out_h) {
    if (out_h == nullptr) return inval("dflash_broadcast_h: null out_h");
    QW4TPC_TRY(check_comm(comm, L, "dflash_broadcast_h"));
    if (a.rows == 0u || a.rows > kMaxSpecDraft) return inval("dflash_broadcast_h: rows must be in 1..kMaxSpecDraft");
    if (L.hidden == 0u) return inval("dflash_broadcast_h: hidden == 0");
    const uint64_t bytes = uint64_t(a.rows) * L.hidden * 2u;
    if (!a.local_h.valid() || a.local_h.size < bytes) return inval("dflash_broadcast_h: local_h view too small");
    if (L.tp_size == 1u) {
        *out_h = a.local_h.slice(0, bytes);
        return Status::Ok();
    }
    if (!a.gathered.valid() || a.gathered.size < uint64_t(L.tp_size) * bytes) {
        return inval("dflash_broadcast_h: gathered view too small");
    }
    QW4TPC_TRY(comm.all_gather_bf16(a.local_h.slice(0, bytes), a.gathered, bytes / 2u, s));
    *out_h = a.gathered.slice(0, bytes);  // rank 0's block
    return Status::Ok();
}

Status qw4_tp_dflash_gather_top16(CollectiveBackend& comm, CudaStream& s, const Qwen4TpLayout& L,
                                  const TpDFlashGatherTop16Args& a, TpDFlashGatheredTop16* out) {
    if (out == nullptr) return inval("dflash_gather_top16: null out");
    QW4TPC_TRY(check_comm(comm, L, "dflash_gather_top16"));
    if (a.rows == 0u || a.rows > kMaxSpecDraft) return inval("dflash_gather_top16: rows must be in 1..kMaxSpecDraft");
    const uint64_t half       = uint64_t(a.rows) * kTpDFlashTopK * 4u;
    const uint64_t pack_bytes = half * 2u + kTpDFlashStatusTrailerBytes;
    if (!a.local_ids.valid() || a.local_ids.size < half) return inval("dflash_gather_top16: local_ids view too small");
    if (!a.local_vals.valid() || a.local_vals.size < half) return inval("dflash_gather_top16: local_vals view too small");
    if (L.tp_size == 1u) {
        out->ids0    = a.local_ids.slice(0, half);
        out->vals0   = a.local_vals.slice(0, half);
        out->status0 = a.local_status;
        out->ids1    = BufferView{};
        out->vals1   = BufferView{};
        out->status1 = BufferView{};
        return Status::Ok();
    }
    if (!a.packed.valid() || a.packed.size < pack_bytes) return inval("dflash_gather_top16: packed view too small");
    if (!a.gathered.valid() || a.gathered.size < uint64_t(L.tp_size) * pack_bytes) {
        return inval("dflash_gather_top16: gathered view too small");
    }
    if (a.local_status.valid() && a.local_status.size < kTpDFlashStatusTrailerBytes) {
        return inval("dflash_gather_top16: local_status view too small");
    }
    // Zero-copy when the caller already wrote a slot in place (exact alias of the packed slot); otherwise pack it.
    const BufferView ids_slot  = a.packed.slice(0, half);
    const BufferView vals_slot = a.packed.slice(half, half);
    const BufferView st_slot   = a.packed.slice(2u * half, kTpDFlashStatusTrailerBytes);
    if (a.local_ids.dev_addr != ids_slot.dev_addr) {
        QW4TPC_TRY(s.copy_d2d_async(ids_slot, a.local_ids.slice(0, half), half));
    }
    if (a.local_vals.dev_addr != vals_slot.dev_addr) {
        QW4TPC_TRY(s.copy_d2d_async(vals_slot, a.local_vals.slice(0, half), half));
    }
    if (a.local_status.valid()) {
        if (a.local_status.dev_addr != st_slot.dev_addr) {
            QW4TPC_TRY(s.copy_d2d_async(st_slot, a.local_status.slice(0, kTpDFlashStatusTrailerBytes),
                                        kTpDFlashStatusTrailerBytes));
        }
    } else {
        QW4TPC_TRY(s.memset_async(st_slot, 1, kTpDFlashStatusTrailerBytes));
    }
    QW4TPC_TRY(comm.all_gather_bf16(a.packed.slice(0, pack_bytes), a.gathered, pack_bytes / 2u, s));
    *out = tp_dflash_gathered_top16_views(a.gathered, a.rows);
    return Status::Ok();
}

TpDFlashGatheredTop16 tp_dflash_gathered_top16_views(const BufferView& gathered, uint32_t rows) noexcept {
    const uint64_t half       = uint64_t(rows) * kTpDFlashTopK * 4u;
    const uint64_t pack_bytes = tp_dflash_top16_pack_bytes(rows);
    TpDFlashGatheredTop16 v{};
    v.ids0    = gathered.slice(0, half);
    v.vals0   = gathered.slice(half, half);
    v.status0 = gathered.slice(2u * half, kTpDFlashStatusTrailerBytes);
    v.ids1    = gathered.slice(pack_bytes, half);
    v.vals1   = gathered.slice(pack_bytes + half, half);
    v.status1 = gathered.slice(pack_bytes + 2u * half, kTpDFlashStatusTrailerBytes);
    return v;
}

// =================================================================================================================
// Lockstep step command
// =================================================================================================================
uint64_t tp_step_checksum(const TpStepCommand& cmd) noexcept {
    unsigned char bytes[offsetof(TpStepCommand, checksum)];
    std::memcpy(bytes, &cmd, sizeof(bytes));
    uint64_t h = 0xCBF29CE484222325ULL;  // FNV-1a 64
    for (unsigned char b : bytes) {
        h ^= b;
        h *= 0x100000001B3ULL;
    }
    return h;
}

TpStepCommand make_step_command(TpCmdKind kind, uint64_t seq, uint32_t slot_id, uint32_t pos0, const int32_t* tokens,
                                uint32_t n_tokens, uint32_t k_draft, uint32_t rows) noexcept {
    TpStepCommand c{};
    c.magic    = kTpStepMagic;
    c.cmd_kind = static_cast<uint32_t>(kind);
    c.seq      = seq;
    c.slot_id  = slot_id;
    c.pos0     = pos0;
    c.n_tokens = n_tokens < kTpMaxCmdTokens ? n_tokens : kTpMaxCmdTokens;
    c.rows     = rows == 0 ? c.n_tokens : rows;
    c.k_draft  = k_draft;
    if (tokens != nullptr) {
        for (uint32_t i = 0; i < c.n_tokens; ++i) c.tokens[i] = tokens[i];
    }
    c.checksum = tp_step_checksum(c);
    return c;
}

Status validate_step_command(const TpStepCommand& cmd) {
    if (cmd.magic != kTpStepMagic) return format_err("step command: bad magic " + std::to_string(cmd.magic));
    if (cmd.cmd_kind >= kTpCmdKindCount) return format_err("step command: unknown cmd_kind " + u32s(cmd.cmd_kind));
    if (cmd.n_tokens > kTpMaxCmdTokens) return format_err("step command: n_tokens > 64");
    const TpCmdKind kind = static_cast<TpCmdKind>(cmd.cmd_kind);
    if ((kind == TpCmdKind::kStepVerify || kind == TpCmdKind::kStepDraft) &&
        (cmd.rows > kRowsPerStepMax || cmd.k_draft > kMaxSpecDraft)) {
        return format_err("step command: verify / draft rows > 8 or k_draft > 7");
    }
    if (cmd.k_draft >= kTpMaxCmdTokens) return format_err("step command: k_draft out of range");
    if (cmd.checksum != tp_step_checksum(cmd)) return format_err("step command: checksum mismatch");
    return Status::Ok();
}

Status broadcast_step_command(CollectiveBackend& comm, TpStepCommand& cmd, CUstream_st* stream) {
    if (stream != nullptr) {
        QW4TPC_TRY(tp::stream_synchronize(stream));
    }
    if (comm.rank() == 0) {
        cmd.checksum   = tp_step_checksum(cmd);
        const Status v = validate_step_command(cmd);
        if (!v.ok()) return inval("broadcast_step_command (root): " + v.message);
        return comm.broadcast_bytes(&cmd, sizeof(cmd));
    }
    QW4TPC_TRY(comm.broadcast_bytes(&cmd, sizeof(cmd)));
    return validate_step_command(cmd);
}

#undef QW4TPC_TRY

} // namespace stator::qwen4
