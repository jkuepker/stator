// src/models/qwen4/qwen4_weights.cpp — Qwen4 weight resolution (device BufferViews), expert stacking, MTP module,
// PLE table binding + CPU gather, and the unwired-overlap audit. See qwen4_weights.hpp for the residency model.

#include "qwen4_weights.hpp"

#include "qwen4_constants.hpp"
#include "qwen4_tensor_names.hpp"
#include "qwen4_tp.hpp" // Qwen4TpLayout + tp_shard_weights (TP = 2 per-rank load)

#include "format/bundle_mmap.hpp" // stator::BundleMmap / TensorEntry / BundleLoadOptions (src/format, format lane)

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace stator::qwen4 {

namespace {

Status werr(const std::string& msg) { return Status::Err(ErrorCode::FormatError, "qwen4 weights: " + msg); }

#define QW4W_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

constexpr uint64_t kPage = kPageAlign;

uint64_t align_up(uint64_t v, uint64_t a) noexcept { return ((v + a - 1u) / a) * a; }

// ---- the ONLY places that touch BundleMmap's unwired accessors (isolates the format-lane naming) -------------------
const uint8_t* bundle_unwired_ptr(const BundleMmap& b) noexcept { return static_cast<const uint8_t*>(b.unwired_host_ptr()); }
uint64_t       bundle_unwired_len(const BundleMmap& b) noexcept { return b.unwired_mapped_bytes(); }

// Same semantics as qw4_env_flag_set (qw4_graph_ctrl.cuh): set, non-empty and not exactly "0" => flag set.
bool env_flag_set(const char* name) noexcept {
    const char* v = std::getenv(name);
    return v != nullptr && v[0] != '\0' && !(v[0] == '0' && v[1] == '\0');
}

// v0.22 test-only MemAvailable override for build_dense_fp8_cache (qw4_build_dense_fp8_cache_for_test). Thread-local:
// only the calling test thread's build sees it; production never sets it. The planned size of the last build on this
// thread (whether it allocated or skipped) is reported back to the test.
thread_local bool     t_dense_fp8_avail_override_set = false;
thread_local uint64_t t_dense_fp8_avail_override     = 0;
thread_local uint64_t t_dense_fp8_planned_bytes      = 0;
thread_local uint32_t t_dense_fp8_planned_count      = 0;

// ---- TP = 2: every BufferView a Qwen4Weights exposes (walked to evict replicated aliases from the wired slab) --------
template <class F> void visit_dense(DenseWeight& d, F& f) {
    f(d.w);
    f(d.row_scale);
    f(d.s_block);
    f(d.s_tensor);
    f(d.fp8_w);
    f(d.fp8_row_scale);
}
template <class F> void visit_hc(HcWeights& h, F& f) {
    f(h.norm);
    visit_dense(h.down, f);
    visit_dense(h.up, f);
    f(h.inject);
}
template <class F> void visit_experts(ExpertStack& e, F& f) {
    f(e.w_gate);
    f(e.s_gate);
    f(e.w_up);
    f(e.s_up);
    f(e.w_down);
    f(e.s_down);
    nvfp4::Nvfp4ExpertWeights& n = e.nvfp4;
    f(n.w_gate);
    f(n.s_gate_block);
    f(n.s_gate_tensor);
    f(n.w_up);
    f(n.s_up_block);
    f(n.s_up_tensor);
    f(n.w_down);
    f(n.s_down_block);
    f(n.s_down_tensor);
}
template <class F> void visit_layer(LayerWeights& L, F& f) {
    visit_hc(L.attn_hc, f);
    visit_hc(L.mlp_hc, f);
    GdnWeights& g = L.gdn;
    visit_dense(g.qkv, f);
    visit_dense(g.z, f);
    f(g.b);
    f(g.a);
    f(g.conv);
    f(g.a_log);
    f(g.dt_bias);
    f(g.norm);
    visit_dense(g.out, f);
    AttnWeights& a = L.attn;
    visit_dense(a.q, f);
    visit_dense(a.k, f);
    visit_dense(a.v, f);
    visit_dense(a.o, f);
    f(a.q_norm);
    f(a.k_norm);
    visit_dense(a.idx_qk, f);
    f(a.idx_q_norm);
    f(a.idx_k_norm);
    MoeWeights& m = L.moe;
    f(m.router);
    visit_experts(m.experts, f);
    visit_dense(m.sh_gate, f);
    visit_dense(m.sh_up, f);
    visit_dense(m.sh_down, f);
    f(m.sh_gate_scalar);
}
template <class F> void visit_weights(Qwen4Weights& w, F& f) {
    f(w.embed);
    f(w.lm_head);
    visit_hc(w.mixer, f);
    for (LayerWeights& L : w.layers) visit_layer(L, f);
    PleWeights& p = w.ple;  // p.table is an UNWIRED host pointer, not a wired view
    f(p.key);
    f(p.value);
    f(p.norm_key);
    f(p.norm_query);
    f(p.norm_conv);
    f(p.conv);
    MtpWeights& t = w.mtp;
    visit_dense(t.fc_embedding, f);
    visit_dense(t.fc_hidden, f);
    f(t.pre_fc_norm_embedding);
    f(t.pre_fc_norm_hidden);
    visit_hc(t.mixer, f);
    visit_layer(t.layer, f);
}

// Device address range [lo, lo + len) of one allocation.
struct DevRange {
    uint64_t lo  = 0;
    uint64_t len = 0;
    bool overlaps(const BufferView& v) const noexcept {
        return v.valid() && len > 0 && v.dev_addr < lo + len && lo < v.dev_addr + v.size;
    }
};

// Copies every byte range of the wired slab that `w` still references (the replicated tensors aliased by the TP
// slicers) into ONE owned device buffer and rebinds those views to it. Overlapping / touching references are merged so
// views that share bytes (NVFP4 data + aux bindings, tied tensors) keep their relative layout; each merged run starts
// at a 256 B-aligned slab offset and lands at a 256 B-aligned pool offset, so every address keeps its alignment mod 256.
// Enqueued on `s` (the caller synchronises before freeing the slab).
Status relocate_out_of_slab(Qwen4Weights& w, CudaDevice& dev, CudaStream& s, const BufferView& slab,
                            std::vector<CudaBuffer>* owned, uint64_t* out_bytes) {
    constexpr uint64_t kAlign = 256;
    const DevRange     sr{slab.dev_addr, slab.size};
    struct Run {
        uint64_t start = 0, end = 0, pool_off = 0;  // slab-relative [start, end)
    };
    std::vector<Run> runs;
    Status           err = Status::Ok();
    auto collect = [&](BufferView& v) {
        if (!err.ok() || !sr.overlaps(v)) return;
        if (v.dev_addr < sr.lo || v.size > sr.len - (v.dev_addr - sr.lo)) {
            err = werr("TP relocate: a weight view straddles the wired slab boundary");
            return;
        }
        const uint64_t rel = v.dev_addr - sr.lo;
        runs.push_back({rel - (rel % kAlign), rel + v.size, 0});
    };
    visit_weights(w, collect);
    if (!err.ok()) return err;
    *out_bytes = 0;
    if (runs.empty()) return Status::Ok();

    std::sort(runs.begin(), runs.end(), [](const Run& a, const Run& b) { return a.start < b.start; });
    std::vector<Run> merged;
    for (const Run& r : runs) {
        if (!merged.empty() && r.start <= merged.back().end) {
            merged.back().end = std::max(merged.back().end, r.end);
        } else {
            merged.push_back(r);
        }
    }
    uint64_t total = 0;
    for (Run& r : merged) {
        r.pool_off = align_up(total, kAlign);
        total      = r.pool_off + (r.end - r.start);
    }
    total = align_up(total, kAlign);
    CudaBuffer pool;
    QW4W_TRY(dev.alloc_device(total, kPage, &pool));
    for (const Run& r : merged) {
        QW4W_TRY(s.copy_d2d_async(pool.view(r.pool_off, r.end - r.start), slab.slice(r.start, r.end - r.start),
                                  r.end - r.start));
    }
    auto rebind = [&](BufferView& v) {
        if (!sr.overlaps(v)) return;
        const uint64_t rel = v.dev_addr - sr.lo;
        // Last merged run whose start <= rel (it contains [rel, rel + size) by construction).
        auto it = std::upper_bound(merged.begin(), merged.end(), rel,
                                   [](uint64_t x, const Run& r) { return x < r.start; });
        if (it == merged.begin()) {
            err = werr("TP relocate: internal error (view outside every merged run)");
            return;
        }
        --it;
        if (rel + v.size > it->end) {
            err = werr("TP relocate: internal error (view crosses a merged run)");
            return;
        }
        v = pool.view(it->pool_off + (rel - it->start), v.size);
    };
    visit_weights(w, rebind);
    if (!err.ok()) return err;
    *out_bytes = total;
    owned->push_back(std::move(pool));
    return Status::Ok();
}

// Fail-closed audit: number of views of `w` that still overlap `r`.
uint32_t count_views_in(Qwen4Weights& w, const DevRange& r) {
    uint32_t n = 0;
    auto f = [&](BufferView& v) {
        if (r.overlaps(v)) ++n;
    };
    visit_weights(w, f);
    return n;
}

} // namespace

// =============================================================================================================
// CPU PLE helpers
// =============================================================================================================
uint16_t f32_to_bf16_rne(float f) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return 0x7FC0u;
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float e4m3_to_f32(uint8_t b) noexcept {
    const uint32_t s = b >> 7, e = (b >> 3) & 0xFu, m = b & 7u;
    if (e == 0xFu && m == 7u) return std::numeric_limits<float>::quiet_NaN();
    const float v = (e == 0) ? std::ldexp(float(m) / 8.0f, -6) : std::ldexp(1.0f + float(m) / 8.0f, int(e) - 7);
    return s ? -v : v;
}

void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const PleHashConsts35b& hc, uint32_t* out) {
    auto hist = [&](int64_t t) -> int32_t { return t == 0 ? ctx[0] : (t == 1 ? ctx[1] : ids[t - 2]); };
    for (uint32_t r = 0; r < rows; ++r) {
        const int64_t t = int64_t(r) + 2;
        const int32_t s0 = hist(t);
        const int32_t s1 = hist(t - 1);
        const int32_t s2 = (s1 == eos) ? eos : hist(t - 2);
        const uint64_t m2 = (uint64_t(uint32_t(s0)) * hc.mult[0]) ^ (uint64_t(uint32_t(s1)) * hc.mult[1]);
        const uint64_t m3 = m2 ^ (uint64_t(uint32_t(s2)) * hc.mult[2]);
        for (uint32_t h = 0; h < kPleHeads; ++h) {
            const uint64_t mixed = h < 8 ? m2 : m3;
            out[size_t(r) * kPleHeads + h] = uint32_t(mixed % hc.prime[h]) + hc.off[h];
        }
    }
}

Status ple_gather_rows_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           uint32_t* row_scratch, uint16_t* out_bf16) {
    if (!p.present || p.table == nullptr) return werr("PLE gather: no table bound");
    static const std::vector<float> lut = [] {
        std::vector<float> t(256);
        for (uint32_t b = 0; b < 256; ++b) t[b] = e4m3_to_f32(static_cast<uint8_t>(b));
        return t;
    }();
    ple_ngram_row_ids_cpu(ids, rows, ctx, eos, p.consts, row_scratch);
    const uint32_t hd = p.head_dim, nh = p.num_heads, Pd = p.embed_dim;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < nh; ++h) {
            const uint32_t row = row_scratch[size_t(r) * kPleHeads + h];
            if (row >= p.table_rows) return Status::Err(ErrorCode::FormatError, "qwen4 PLE row id out of range");
            const uint8_t* src = p.table + uint64_t(row) * hd;
            uint16_t* dst = out_bf16 + size_t(r) * Pd + size_t(h) * hd;
            for (uint32_t d = 0; d < hd; ++d) dst[d] = f32_to_bf16_rne(lut[src[d]] * p.scale);
        }
    }
    return Status::Ok();
}

// =============================================================================================================
// Qwen4Weights
// =============================================================================================================
struct Qwen4Weights::Impl {
    std::unique_ptr<BundleMmap> bundle;
    std::vector<CudaBuffer>     restacked;   // per-layer expert buffers that could not alias the slab
    std::vector<CudaBuffer>     tp_owned;    // TP > 1: per-rank shards + owned copies of the replicated tensors
    Qwen4TpLayout               tp_layout;   // TP geometry of this rank (trivial for tp_size == 1)
    CudaBuffer                  dense_fp8_cache_buf;
    uint64_t                    dense_fp8_cache_bytes = 0;
    std::vector<std::pair<uintptr_t, uint64_t>> tracked; // [lo, len) ranges (host + device) of engine buffers
    uint32_t zero_copy_layers = 0;
    uint64_t wired_bytes = 0;
    bool     has_fp8_dense = false;
    bool     has_nvfp4_dense = false;
    Hash256  model_fp{};
    CudaDevice*  device = nullptr;
    CudaStream*  stream = nullptr;

    void track(const BufferView& v) {
        if (v.size == 0) return;
        if (v.host_ptr != nullptr) tracked.emplace_back(reinterpret_cast<uintptr_t>(v.host_ptr), v.size);
        if (v.dev_addr != 0) tracked.emplace_back(static_cast<uintptr_t>(v.dev_addr), v.size);
    }

    Status view(const std::string& name, uint64_t expect_bytes, DType dtype, BufferView* out) {
        const TensorEntry* e = bundle->find_tensor(name);
        if (e == nullptr) return werr("missing tensor " + name);
        if (e->unwired) return werr(name + ": unexpectedly in the unwired slab");
        if (e->desc.dtype != static_cast<uint16_t>(dtype)) return werr(name + ": unexpected dtype");
        if (expect_bytes != 0 && e->desc.byte_length != expect_bytes) {
            return werr(name + ": byte length " + std::to_string(e->desc.byte_length) + " != expected " +
                        std::to_string(expect_bytes));
        }
        if (!e->data.valid()) return werr(name + ": no device view (wired slab not resident)");
        if ((e->data.dev_addr % kTensorAlign) != 0) return werr(name + ": device address not 128 B aligned");
        *out = e->data;
        wired_bytes += e->desc.byte_length;
        return Status::Ok();
    }

    Status bf16(const std::string& name, uint64_t elems, BufferView* out) {
        return view(name, elems * 2u, DType::BF16, out);
    }

    Status dense(const std::string& name, uint64_t n, uint64_t k, DenseWeight* out) {
        const TensorEntry* e = bundle->find_tensor(name);
        if (e == nullptr) return werr("missing tensor " + name);
        if (e->unwired) return werr(name + ": unexpectedly in the unwired slab");
        if (!e->data.valid()) return werr(name + ": no device view (wired slab not resident)");
        if ((e->data.dev_addr % kTensorAlign) != 0) return werr(name + ": device address not 128 B aligned");
        if (e->desc.quant_kind == static_cast<uint16_t>(QuantKind::None)) {
            if (e->desc.dtype != static_cast<uint16_t>(DType::BF16)) return werr(name + ": unexpected dtype");
            const uint64_t expect_bytes = n * k * 2u;
            if (e->desc.byte_length != expect_bytes) {
                return werr(name + ": byte length " + std::to_string(e->desc.byte_length) + " != expected " +
                            std::to_string(expect_bytes));
            }
            if (e->desc.aux_bytes != 0) return werr(name + ": unexpected aux bytes on BF16 dense tensor");
            *out = DenseWeight{};
            out->w      = e->data;
            out->n_rows = static_cast<uint32_t>(n);
            out->k_cols = static_cast<uint32_t>(k);
            wired_bytes += e->desc.byte_length;
            return Status::Ok();
        }
        if (e->desc.quant_kind == static_cast<uint16_t>(QuantKind::FP8_PerRow)) {
            if (e->desc.dtype != static_cast<uint16_t>(DType::FP8_E4M3)) {
                return werr(name + ": FP8_PerRow requires FP8_E4M3 dtype");
            }
            if (e->desc.group_size != 0) {
                return werr(name + ": FP8_PerRow requires group_size == 0");
            }
            if (e->desc.ndim != 2 || e->desc.shape[0] != n || e->desc.shape[1] != k) {
                return werr(name + ": FP8_PerRow shape mismatch vs [" + std::to_string(n) + ", " + std::to_string(k) +
                            "]");
            }
            const uint64_t expect_data = n * k;
            const uint64_t expect_aux  = n * 4u;
            if (e->desc.byte_length != expect_data) {
                return werr(name + ": FP8_PerRow byte length " + std::to_string(e->desc.byte_length) +
                            " != expected " + std::to_string(expect_data));
            }
            if (e->desc.aux_bytes != expect_aux) {
                return werr(name + ": FP8_PerRow aux bytes " + std::to_string(e->desc.aux_bytes) + " != expected " +
                            std::to_string(expect_aux));
            }
            if (!e->aux.valid()) return werr(name + ": FP8_PerRow missing device row_scale aux");
            if ((e->aux.dev_addr % 4u) != 0) return werr(name + ": FP8_PerRow aux device address not 4 B aligned");
            *out = DenseWeight{};
            out->w         = e->data;
            out->row_scale = e->aux;
            out->n_rows    = static_cast<uint32_t>(n);
            out->k_cols    = static_cast<uint32_t>(k);
            out->quant     = QuantKind::FP8_PerRow;
            has_fp8_dense  = true;
            wired_bytes += e->desc.byte_length + e->desc.aux_bytes;
            return Status::Ok();
        }
        if (e->desc.quant_kind == static_cast<uint16_t>(QuantKind::NVFP4_G16)) {
            // Same byte layout as one expert of a stacked NVFP4 projection (E = 1): data U8 [n, k / 2], aux = E4M3 block
            // scales [n, k / 16] | zero pad to 16 B | F32 [1] tensor scale. The tensor scale is read by the kernels through
            // `s_tensor` (a valid view takes precedence over `tensor_scale`), so nothing from `desc.scalar_scale` is used.
            if (e->desc.dtype != static_cast<uint16_t>(DType::FP4_E2M1_PACKED)) {
                return werr(name + ": NVFP4_G16 requires FP4_E2M1_PACKED dtype");
            }
            if (static_cast<uint32_t>(e->desc.group_size) != nvfp4::kNvfp4GroupSize) {
                return werr(name + ": NVFP4_G16 requires group_size == 16");
            }
            const bool shape2 = e->desc.ndim == 2 && e->desc.shape[0] == n && e->desc.shape[1] == k;
            const bool shape3 = e->desc.ndim == 3 && e->desc.shape[0] == 1u && e->desc.shape[1] == n && e->desc.shape[2] == k;
            if (!shape2 && !shape3) {
                return werr(name + ": NVFP4_G16 shape mismatch vs [" + std::to_string(n) + ", " + std::to_string(k) + "]");
            }
            // bind_projection itself needs only K % 16 == 0, but EVERY consumer of a dense NVFP4 weight needs K % 64:
            // nvfp4_gemv_exact rejects K % 64 != 0 (InvalidArgument at the first decode; its kernel lane mapping covers 64
            // columns per step) and the W4A8 GEMM declines it. Fail at load instead of at the first token. Qwen4-35B
            // shapes are all multiples of 64 (K in {D = 2048, hc*D = 8192, hc_lowrank = 256, Is = 512, Hv*128, Hq*hd}).
            if (k == 0 || n == 0 || (k % nvfp4::kNvfp4KAlign) != 0 || n > 0xFFFFFFFFull || k > 0xFFFFFFFFull) {
                return werr(name + ": NVFP4_G16 dense requires K % 64 == 0 (nvfp4_gemv_exact contract; got N=" +
                            std::to_string(n) + ", K=" + std::to_string(k) + ")");
            }
            const uint32_t n32 = static_cast<uint32_t>(n), k32 = static_cast<uint32_t>(k);
            const uint64_t expect_data = nvfp4::Nvfp4ExpertWeights::data_bytes(1u, n32, k32);
            const uint64_t expect_aux  = nvfp4::Nvfp4ExpertWeights::total_aux_bytes(1u, n32, k32);
            if (e->desc.byte_length != expect_data) {
                return werr(name + ": NVFP4_G16 byte length " + std::to_string(e->desc.byte_length) + " != expected " +
                            std::to_string(expect_data));
            }
            if (e->desc.aux_bytes != expect_aux) {
                return werr(name + ": NVFP4_G16 aux bytes " + std::to_string(e->desc.aux_bytes) + " != expected " +
                            std::to_string(expect_aux));
            }
            if (!e->aux.valid()) return werr(name + ": NVFP4_G16 missing device block/tensor-scale aux");
            if ((e->aux.dev_addr % 16u) != 0) return werr(name + ": NVFP4_G16 aux device address not 16 B aligned");
            DenseWeight dw{};
            QW4W_TRY(nvfp4::Nvfp4ExpertWeights::bind_projection(e->data, e->aux, 1u, n32, k32, &dw.w, &dw.s_block,
                                                                &dw.s_tensor));
            dw.n_rows = n32;
            dw.k_cols = k32;
            dw.quant  = QuantKind::NVFP4_G16;
            *out = dw;
            has_nvfp4_dense = true;
            wired_bytes += e->desc.byte_length + e->desc.aux_bytes;
            return Status::Ok();
        }
        return werr(name + ": unsupported quant_kind " + std::to_string(e->desc.quant_kind) + " for dense weight");
    }

    Status hc(const std::string& prefix, const Qwen4Config& c, bool inject, HcWeights* out) {
        const uint64_t W = c.hc_width();
        QW4W_TRY(bf16(prefix + names::kHcNorm, W, &out->norm));
        QW4W_TRY(dense(prefix + names::kHcDown, c.hc_lowrank, W, &out->down));
        QW4W_TRY(dense(prefix + names::kHcUp, W, c.hc_lowrank, &out->up));
        if (inject) QW4W_TRY(bf16(prefix + names::kHcInject, uint64_t(c.hc_count) * W, &out->inject));
        return Status::Ok();
    }

    // Stack the routed experts of one layer (`mp` = "<layer>.mlp.") into [E, ...] views.
    Status stack_experts(const std::string& mp, const Qwen4Config& c, ExpertStack* ew) {
        const uint64_t E = c.num_experts, Iff = c.moe_inter, D = c.hidden;
        if (const TensorEntry* tg = bundle->find_tensor(mp + "experts.gate_proj.nvfp4"); tg != nullptr) {
            const TensorEntry* tu = bundle->find_tensor(mp + "experts.up_proj.nvfp4");
            const TensorEntry* td = bundle->find_tensor(mp + "experts.down_proj.nvfp4");
            if (tu == nullptr || td == nullptr) return werr(mp + "missing stacked NVFP4 up/down projection");
            const TensorEntry* ts[3] = {tg, tu, td};
            const uint64_t ns[3] = {Iff, Iff, D};
            const uint64_t ks[3] = {D, D, Iff};
            for (uint32_t pi = 0; pi < 3; ++pi) {
                const TensorEntry* t = ts[pi];
                if (t->desc.quant_kind != static_cast<uint16_t>(QuantKind::NVFP4_G16) || t->desc.group_size != 16 ||
                    t->desc.shape[0] != E || t->desc.shape[1] != ns[pi] || t->desc.shape[2] != ks[pi] ||
                    !t->data.valid() || !t->aux.valid()) {
                    return werr(std::string(t->desc.name) + ": expected stacked NVFP4_G16 [" + std::to_string(E) +
                                ", " + std::to_string(ns[pi]) + ", " + std::to_string(ks[pi]) + "] in device memory");
                }
            }
            QW4W_TRY(nvfp4::Nvfp4ExpertWeights::bind_stacked(
                tg->data, tg->aux, tu->data, tu->aux, td->data, td->aux,
                static_cast<uint32_t>(E), static_cast<uint32_t>(D), static_cast<uint32_t>(Iff), &ew->nvfp4));
            ew->is_nvfp4  = true;
            ew->n_experts = c.num_experts;
            ew->d_model   = c.hidden;
            ew->d_ff      = c.moe_inter;
            ++zero_copy_layers;
            wired_bytes += tg->desc.byte_length + tg->desc.aux_bytes + tu->desc.byte_length + tu->desc.aux_bytes +
                           td->desc.byte_length + td->desc.aux_bytes;
            return Status::Ok();
        }
        const uint64_t eg = Iff * D;                         // bytes of one expert gate/up/down (E4M3)
        const uint64_t es = (Iff / 128u) * (D / 128u) * 4u;  // bytes of one expert scale block (F32)
        struct Proj { const char* name; uint64_t n, k; };
        const Proj projs[3] = {{"gate_proj", Iff, D}, {"up_proj", Iff, D}, {"down_proj", D, Iff}};

        std::vector<const TensorEntry*> te(3 * E, nullptr);
        bool contiguous = true;
        for (uint64_t e = 0; e < E; ++e) {
            for (uint32_t pi = 0; pi < 3; ++pi) {
                const std::string nm = mp + "experts." + std::to_string(e) + "." + projs[pi].name + ".weight";
                const TensorEntry* t = bundle->find_tensor(nm);
                if (t == nullptr) return werr("missing expert tensor " + nm);
                if (t->desc.quant_kind != static_cast<uint16_t>(QuantKind::FP8_Block128) || t->desc.group_size != 128 ||
                    t->desc.shape[0] != projs[pi].n || t->desc.shape[1] != projs[pi].k ||
                    t->desc.byte_length != projs[pi].n * projs[pi].k || t->desc.aux_bytes != es ||
                    !t->data.valid() || !t->aux.valid()) {
                    return werr(nm + ": expected FP8_Block128 [" + std::to_string(projs[pi].n) + ", " +
                                std::to_string(projs[pi].k) + "] with an F32 weight_scale_inv aux in device memory");
                }
                te[e * 3 + pi] = t;
                if (e > 0) {
                    const TensorEntry* t0 = te[pi];
                    contiguous = contiguous && t->data.dev_addr == t0->data.dev_addr + e * eg &&
                                 t->aux.dev_addr == t0->aux.dev_addr + e * es;
                }
            }
        }
        BufferView* wv[3] = {&ew->w_gate, &ew->w_up, &ew->w_down};
        BufferView* sv[3] = {&ew->s_gate, &ew->s_up, &ew->s_down};
        if (contiguous) {
            for (uint32_t pi = 0; pi < 3; ++pi) {
                *wv[pi] = te[pi]->data.slice(0, E * eg);
                *sv[pi] = te[pi]->aux.slice(0, E * es);
            }
            ++zero_copy_layers;
        } else {
            const uint64_t off_up = align_up(E * eg, kPage), off_down = off_up + align_up(E * eg, kPage);
            const uint64_t off_sg = off_down + align_up(E * eg, kPage), off_su = off_sg + align_up(E * es, kPage);
            const uint64_t off_sd = off_su + align_up(E * es, kPage), total = off_sd + align_up(E * es, kPage);
            const uint64_t woff[3] = {0, off_up, off_down};
            const uint64_t soff[3] = {off_sg, off_su, off_sd};
            CudaBuffer eb;
            QW4W_TRY(device->alloc_device(total, kPage, &eb));
            for (uint32_t pi = 0; pi < 3; ++pi) {
                *wv[pi] = eb.view(woff[pi], E * eg);
                *sv[pi] = eb.view(soff[pi], E * es);
            }
            for (uint64_t e = 0; e < E; ++e) {
                for (uint32_t pi = 0; pi < 3; ++pi) {
                    const TensorEntry* t = te[e * 3 + pi];
                    QW4W_TRY(stream->copy_d2d_async(wv[pi]->slice(e * eg, eg), t->data, eg));
                    QW4W_TRY(stream->copy_d2d_async(sv[pi]->slice(e * es, es), t->aux, es));
                }
            }
            restacked.push_back(std::move(eb));
        }
        ew->n_experts = c.num_experts;
        ew->d_model   = c.hidden;
        ew->d_ff      = c.moe_inter;
        wired_bytes += 3u * E * eg + 3u * E * es;
        return Status::Ok();
    }

    // One decoder layer under prefix `lp` ("model.language_model.layers.N." or "mtp.layers.0.").
    Status layer(const std::string& lp, const Qwen4Config& c, bool full, uint32_t sub, LayerWeights* L) {
        const uint64_t D = c.hidden, E = c.num_experts, Is = c.shared_inter;
        L->full = full;
        L->sub  = sub;
        QW4W_TRY(hc(lp + "attn_hyper_connection.", c, true, &L->attn_hc));
        QW4W_TRY(hc(lp + "mlp_hyper_connection.", c, true, &L->mlp_hc));
        if (full) {
            const std::string p = lp + "self_attn.";
            const uint64_t hd = c.head_dim, Hq = c.num_heads, Hk = c.num_kv_heads;
            QW4W_TRY(dense(p + "q_proj.weight", 2u * Hq * hd, D, &L->attn.q));
            QW4W_TRY(dense(p + "k_proj.weight", Hk * hd, D, &L->attn.k));
            QW4W_TRY(dense(p + "v_proj.weight", Hk * hd, D, &L->attn.v));
            QW4W_TRY(dense(p + "o_proj.weight", D, Hq * hd, &L->attn.o));
            QW4W_TRY(bf16(p + "q_norm.weight", hd, &L->attn.q_norm));
            QW4W_TRY(bf16(p + "k_norm.weight", hd, &L->attn.k_norm));
            QW4W_TRY(dense(p + "indexer.index_qk_proj.weight", uint64_t(c.idx_heads + 1u) * c.idx_head_dim, D,
                           &L->attn.idx_qk));
            QW4W_TRY(bf16(p + "indexer.q_layernorm.weight", c.idx_head_dim, &L->attn.idx_q_norm));
            QW4W_TRY(bf16(p + "indexer.k_layernorm.weight", c.idx_head_dim, &L->attn.idx_k_norm));
        } else {
            const std::string p = lp + "linear_attn.";
            const uint64_t C = c.gdn_conv_dim(), Hv = c.lin_v_heads;
            QW4W_TRY(dense(p + "in_proj_qkv.weight", C, D, &L->gdn.qkv));
            QW4W_TRY(dense(p + "in_proj_z.weight", Hv * 128u, D, &L->gdn.z));
            QW4W_TRY(bf16(p + "in_proj_b.weight", Hv * D, &L->gdn.b));
            QW4W_TRY(bf16(p + "in_proj_a.weight", Hv * D, &L->gdn.a));
            QW4W_TRY(bf16(p + "conv1d.weight", C * 4u, &L->gdn.conv));
            QW4W_TRY(bf16(p + "A_log", Hv, &L->gdn.a_log));
            QW4W_TRY(bf16(p + "dt_bias", Hv, &L->gdn.dt_bias));
            QW4W_TRY(bf16(p + "norm.weight", 128u, &L->gdn.norm));
            QW4W_TRY(dense(p + "out_proj.weight", D, Hv * 128u, &L->gdn.out));
        }
        const std::string mp = lp + "mlp.";
        QW4W_TRY(bf16(mp + "gate.weight", E * D, &L->moe.router));
        QW4W_TRY(dense(mp + "shared_expert.gate_proj.weight", Is, D, &L->moe.sh_gate));
        QW4W_TRY(dense(mp + "shared_expert.up_proj.weight", Is, D, &L->moe.sh_up));
        QW4W_TRY(dense(mp + "shared_expert.down_proj.weight", D, Is, &L->moe.sh_down));
        QW4W_TRY(bf16(mp + "shared_expert_gate.weight", D, &L->moe.sh_gate_scalar));
        QW4W_TRY(stack_experts(mp, c, &L->moe.experts));
        // The non-NVFP4 (FP8_Block128) routed-expert MoE kernels take BF16 shared-expert views only: a quantised shared
        // expert is supported on the NVFP4 MoE path alone.
        if (!L->moe.experts.is_nvfp4 &&
            (L->moe.sh_gate.quant != QuantKind::None || L->moe.sh_up.quant != QuantKind::None ||
             L->moe.sh_down.quant != QuantKind::None)) {
            return werr(mp + "shared_expert: quantised (FP8_PerRow / NVFP4_G16) shared-expert weights require NVFP4 routed experts");
        }
        return Status::Ok();
    }

    // Small device tensor -> host (hash buffers etc.), via the host mapping when present, else a stream readback.
    Status read_small(const BufferView& v, uint64_t bytes, void* dst) {
        if (bytes > v.size) return werr("small read beyond tensor");
        if (v.host_ptr != nullptr) {
            std::memcpy(dst, v.host_ptr, static_cast<size_t>(bytes));
            return Status::Ok();
        }
        QW4W_TRY(stream->copy_d2h_async(dst, v, bytes));
        return stream->synchronize();
    }

    // TP > 1, after every tensor (trunk, PLE, MTP) is resolved against the full slab and the restack copies completed:
    // slice this rank's shards, evict every still-referenced replicated view into an owned buffer, prove nothing points
    // into the slab / the full restacked experts any more, then free both so the KV pool sees the per-rank footprint.
    Status shard_tp(Qwen4Weights& w) {
        const Qwen4TpLayout& L = tp_layout;
        if (!bundle->wired_on_device()) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "qwen4 weights: tensor parallelism requires a device-resident wired slab "
                               "(wire_weights_on_start; --no-wire is unsupported with --tp 2)");
        }
        const BufferView slab = bundle->wired_slice(0, bundle->wired_mapped_bytes());
        if (!slab.valid()) return werr("TP: wired slab has no device view");

        // Quantisation alignment rules of qwen4_tp.hpp, from the tiers actually loaded (fail before any allocation).
        TpQuantPlan plan;
        plan.dense   = has_nvfp4_dense ? QuantKind::NVFP4_G16 : (has_fp8_dense ? QuantKind::FP8_PerRow : QuantKind::None);
        plan.hc      = w.mixer.down.quant;
        plan.experts = w.has_nvfp4_experts ? QuantKind::NVFP4_G16 : QuantKind::FP8_Block128;
        plan.shared  = w.layers.empty() ? QuantKind::None : w.layers[0].moe.sh_gate.quant;
        plan.mtp_fc  = w.mtp.present ? w.mtp.fc_embedding.quant : QuantKind::None;
        plan.include_mtp = w.mtp.present;
        QW4W_TRY(L.validate_quant(plan));
        const TpWiredEstimate est = L.estimate_wired_bytes(plan);
        QW4W_TRY(OomGuard::check_budget(est.total_bytes, OomGuard::recommended_os_reserve_bytes(),
                                        "qwen4 TP per-rank weight shards"));

        // 1. Sharded tensors -> fresh per-rank allocations (replicated views still alias the slab).
        Qwen4TpWeights tw;
        QW4W_TRY(tp_shard_weights(L, *device, *stream, w, &tw));
        w.lm_head = tw.lm_head;  // [vocab_local, D]; `embed` stays the full replicated table
        w.layers  = std::move(tw.layers);
        w.mtp     = tw.mtp;
        uint64_t owned_bytes = tw.storage.bytes;
        for (CudaBuffer& b : tw.storage.buffers) tp_owned.push_back(std::move(b));

        // 2. Replicated tensors (embed, mixer, HC, norms, router, QSA indexer, PLE, MTP fc / norms) -> owned copies.
        uint64_t repl_bytes = 0;
        QW4W_TRY(relocate_out_of_slab(w, *device, *stream, slab, &tp_owned, &repl_bytes));
        owned_bytes += repl_bytes;

        // 3. Fail closed: no view may still reference the slab or a full-size restacked expert buffer.
        if (const uint32_t n = count_views_in(w, DevRange{slab.dev_addr, slab.size}); n != 0) {
            return werr("TP: " + std::to_string(n) + " weight views still reference the wired slab after sharding");
        }
        for (const CudaBuffer& b : restacked) {
            if (const uint32_t n = count_views_in(w, DevRange{b.dev_addr, b.size}); n != 0) {
                return werr("TP: " + std::to_string(n) + " weight views still reference a full restacked expert buffer");
            }
        }

        // 4. Every slice / copy has landed before the sources are freed.
        QW4W_TRY(stream->synchronize());
        restacked.clear();
        bundle->release_wired();
        for (const CudaBuffer& b : tp_owned) track(b.view());
        wired_bytes = owned_bytes;  // actual per-rank device bytes (shards + replicated copies)
        std::fprintf(stderr,
                     "[qwen4] TP rank %u/%u: %.2f GiB wired weights (%.2f GiB replicated copies), full slab released; "
                     "lm_head vocab [%u, %u)\n",
                     L.tp_rank, L.tp_size, double(owned_bytes) / double(1ULL << 30),
                     double(repl_bytes) / double(1ULL << 30), L.vocab_offset(), L.vocab_offset() + L.vocab_local());
        return Status::Ok();
    }
};

Qwen4Weights::Qwen4Weights() : impl_(std::make_unique<Impl>()) {}
Qwen4Weights::~Qwen4Weights() = default;

const void* Qwen4Weights::unwired_base() const noexcept { return impl_->bundle ? bundle_unwired_ptr(*impl_->bundle) : nullptr; }
uint64_t Qwen4Weights::unwired_bytes() const noexcept { return impl_->bundle ? bundle_unwired_len(*impl_->bundle) : 0; }
const Hash256& Qwen4Weights::model_fp() const noexcept { return impl_->model_fp; }
const Qwen4TpLayout& Qwen4Weights::tp_layout() const noexcept { return impl_->tp_layout; }

void Qwen4Weights::track_buffer(const BufferView& buf) { impl_->track(buf); }
uint64_t Qwen4Weights::dense_fp8_cache_bytes() const noexcept { return impl_->dense_fp8_cache_bytes; }

Status Qwen4Weights::build_dense_fp8_cache(CudaDevice& device, CudaStream& stream) {
    t_dense_fp8_planned_bytes = 0;
    t_dense_fp8_planned_count = 0;
    if (impl_->dense_fp8_cache_buf.valid() || nvfp4::env_value_disables(std::getenv(nvfp4::kDenseFp8CacheDisableEnv))) {
        return Status::Ok();
    }
    std::vector<DenseWeight*> targets;
    auto maybe_add = [&](DenseWeight* dw) {
        if (dw != nullptr && dw->is_nvfp4() && dw->n_rows >= 16u && dw->k_cols >= nvfp4::kNvfp4KAlign &&
            (dw->n_rows % 16u) == 0u && (dw->k_cols % nvfp4::kNvfp4KAlign) == 0u &&
            (dw->w.dev_addr % 16u) == 0u) {
            targets.push_back(dw);
        }
    };
    for (LayerWeights& L : layers) {
        maybe_add(&L.attn_hc.down);
        maybe_add(&L.attn_hc.up);
        maybe_add(&L.mlp_hc.down);
        maybe_add(&L.mlp_hc.up);
        if (L.full) {
            maybe_add(&L.attn.q);
            maybe_add(&L.attn.k);
            maybe_add(&L.attn.v);
            maybe_add(&L.attn.o);
        } else {
            maybe_add(&L.gdn.qkv);
            maybe_add(&L.gdn.z);
            maybe_add(&L.gdn.out);
        }
        maybe_add(&L.moe.sh_gate);
        maybe_add(&L.moe.sh_up);
        maybe_add(&L.moe.sh_down);
    }
    // v0.22: the MTP module's prefill projections (rows = prompt chunk >= 32 => W4A8 / FP8 tensor-core path). The
    // default MTP_PREFILL_KV_ONLY body runs fc_embedding / fc_hidden / attn_hc / k / v / idx_qk; q / o / mlp_hc and the
    // shared expert run at rows >= 32 only under the STATOR_NO_V22_MTP_PREFILL_KV_ONLY=1 full-layer fallback (drafting
    // is 1 row and never reads fp8_w), so they are cached only when that rollback is set at build time. Either way the
    // K / V / indexer-k inputs see identical weights, so the MTP KV state is bitwise the same in both modes.
    if (mtp.present) {
        maybe_add(&mtp.fc_embedding);
        maybe_add(&mtp.fc_hidden);
        maybe_add(&mtp.layer.attn_hc.down);
        maybe_add(&mtp.layer.attn_hc.up);
        if (mtp.layer.full) {
            maybe_add(&mtp.layer.attn.k);
            maybe_add(&mtp.layer.attn.v);
            maybe_add(&mtp.layer.attn.idx_qk);
        }
        if (env_flag_set("STATOR_NO_V22_MTP_PREFILL_KV_ONLY")) {
            if (mtp.layer.full) {
                maybe_add(&mtp.layer.attn.q);
                maybe_add(&mtp.layer.attn.o);
            }
            maybe_add(&mtp.layer.mlp_hc.down);
            maybe_add(&mtp.layer.mlp_hc.up);
            maybe_add(&mtp.layer.moe.sh_gate);
            maybe_add(&mtp.layer.moe.sh_up);
            maybe_add(&mtp.layer.moe.sh_down);
        }
    }
    if (targets.empty()) {
        return Status::Ok();
    }
    struct Entry {
        DenseWeight* dw;
        uint64_t     w_off, w_sz;
        uint64_t     s_off, s_sz;
    };
    std::vector<Entry> entries;
    entries.reserve(targets.size());
    uint64_t total = 0;
    for (DenseWeight* dw : targets) {
        const uint64_t ws = uint64_t(dw->n_rows) * dw->k_cols;
        const uint64_t ss = uint64_t(dw->n_rows) * 4u;
        const uint64_t wo = align_up(total, 256u);
        const uint64_t so = align_up(wo + ws, 256u);
        total             = so + ss;
        entries.push_back({dw, wo, ws, so, ss});
    }
    total = align_up(total, 256u);
    t_dense_fp8_planned_bytes = total;
    t_dense_fp8_planned_count = static_cast<uint32_t>(entries.size());
    MemInfoSnapshot mi{};
    // Production: 0 == MemAvailable unknown => build. A test override is taken literally (0 => no room).
    const bool avail_overridden = t_dense_fp8_avail_override_set;
    if (avail_overridden) {
        mi.mem_available_bytes = t_dense_fp8_avail_override;
    } else {
        QW4W_TRY(OomGuard::read_meminfo(&mi));
    }
    constexpr uint64_t kHeadroom = 16ULL << 30;
    // Overflow-safe form of `avail < total + kHeadroom`.
    const bool too_small = mi.mem_available_bytes < kHeadroom || mi.mem_available_bytes - kHeadroom < total;
    if ((avail_overridden || mi.mem_available_bytes > 0) && too_small) {
        std::fprintf(stderr,
                     "[qwen4] dense_fp8_cache skipped: avail=%.2f GiB < need %.2f GiB + 16 GiB headroom\n",
                     double(mi.mem_available_bytes) / double(1ULL << 30), double(total) / double(1ULL << 30));
        return Status::Ok();
    }
    QW4W_TRY(device.alloc_device(total, kPage, &impl_->dense_fp8_cache_buf));
    impl_->track(impl_->dense_fp8_cache_buf.view());
    for (const Entry& e : entries) {
        const BufferView wv = impl_->dense_fp8_cache_buf.view(e.w_off, e.w_sz);
        const BufferView sv = impl_->dense_fp8_cache_buf.view(e.s_off, e.s_sz);
        QW4W_TRY(nvfp4::detail::launch_nvfp4_dequant_to_fp8_row(
            stream.raw_stream(), e.dw->w.dev_ptr<const uint8_t>(), e.dw->s_block.dev_ptr<const uint8_t>(),
            e.dw->s_tensor.valid() ? e.dw->s_tensor.dev_ptr<const float>() : nullptr, 1.0f, e.dw->n_rows, e.dw->k_cols,
            wv.dev_ptr<uint8_t>(), sv.dev_ptr<float>()));
    }
    QW4W_TRY(stream.synchronize());
    for (const Entry& e : entries) {
        e.dw->fp8_w         = impl_->dense_fp8_cache_buf.view(e.w_off, e.w_sz);
        e.dw->fp8_row_scale = impl_->dense_fp8_cache_buf.view(e.s_off, e.s_sz);
    }
    impl_->dense_fp8_cache_bytes = total;
    std::fprintf(stderr, "[qwen4] dense_fp8_cache enabled: %.1f MiB (%zu tensors)\n",
                 double(total) / double(1ULL << 20), entries.size());
    return Status::Ok();
}

uint64_t Qwen4Weights::unwired_bytes_overlapping_engine_buffers() const noexcept {
    return audit().unwired_bytes_overlapping_engine_buffers;
}

ResidencyAudit Qwen4Weights::audit() const noexcept {
    ResidencyAudit a{};
    const uintptr_t ub = reinterpret_cast<uintptr_t>(unwired_base());
    const uint64_t  ul = unwired_bytes();
    a.unwired_slab_bytes = ul;
    a.wired_weight_bytes = impl_->wired_bytes;
    a.restacked_expert_buffers = static_cast<uint32_t>(impl_->restacked.size());
    a.zero_copy_expert_layers  = impl_->zero_copy_layers;
    for (const auto& [p, n] : impl_->tracked) {
        ++a.audited_buffers;
        if (ub == 0 || ul == 0) continue;
        const uintptr_t lo = std::max(p, ub);
        const uintptr_t hi = std::min<uintptr_t>(p + n, ub + ul);
        if (hi > lo) a.unwired_bytes_overlapping_engine_buffers += hi - lo;
    }
    return a;
}

Status Qwen4Weights::load(CudaDevice& device, CudaStream& stream, const std::string& bundle_path, const Qwen4Config& c,
                          const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4Weights::load: null out");
    std::unique_ptr<Qwen4Weights> w(new Qwen4Weights());
    Impl& I = *w->impl_;
    I.device = &device;
    I.stream = &stream;

    // ---- tensor-parallel geometry (validated BEFORE the multi-GiB wired slab is streamed) ------------------------------
    if (opts.tp_size != 1u && opts.tp_size != 2u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "qwen4 weights: tp_size must be 1 or 2 (got " + std::to_string(opts.tp_size) + ")");
    }
    if (opts.tp_rank >= opts.tp_size) {
        return Status::Err(ErrorCode::InvalidArgument, "qwen4 weights: tp_rank " + std::to_string(opts.tp_rank) +
                                                           " must be < tp_size " + std::to_string(opts.tp_size));
    }
    if (opts.tp_size > 1u) {
        if (!opts.wire_weights_on_start) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "qwen4 weights: tensor parallelism requires wire_weights_on_start (--no-wire is unsupported "
                               "with --tp 2)");
        }
        QW4W_TRY(Qwen4TpLayout::create(c, opts.tp_size, opts.tp_rank, &I.tp_layout));
    } else if (!Qwen4TpLayout::create(c, 1u, 0u, &I.tp_layout).ok()) {
        // tp_size == 1 never fails on TP geometry (zero behaviour change): fall back to the trivial whole-vocab layout.
        I.tp_layout             = Qwen4TpLayout{};
        I.tp_layout.hidden      = c.hidden;
        I.tp_layout.vocab       = c.vocab;
        I.tp_layout.num_layers  = c.num_layers;
        I.tp_layout.vocab_split = c.vocab;
        I.tp_layout.vocab_rows  = TpRange{0u, c.vocab};
    }
    w->tp_size      = I.tp_layout.tp_size;
    w->tp_rank      = I.tp_layout.tp_rank;
    w->vocab_offset = I.tp_layout.vocab_offset();
    w->vocab_local  = I.tp_layout.vocab_local();

    BundleLoadOptions bo{};
    bo.verify_xxh64_checksums = opts.verify_checksums;
    bo.require_nonzero_blake3 = false;
    bo.wire_weights_on_start  = opts.wire_weights_on_start;
    bo.prefault_unwired       = opts.prefault_unwired;
    QW4W_TRY(BundleMmap::load(bundle_path, &device, bo, &I.bundle));
    const BundleInfo& info = I.bundle->info();
    if (info.family != ModelFamily::Qwen4 || info.format_version != kFormatVersionV2) {
        return werr("bundle is not a Qwen4 v2 bundle");
    }
    I.model_fp = info.model_fp;

    // ---- trunk tensors ----------------------------------------------------------------------------------------------
    const uint64_t D = c.hidden, V = c.vocab;
    QW4W_TRY(I.bf16(names::kEmbed, V * D, &w->embed));
    QW4W_TRY(I.bf16(names::kLmHead, V * D, &w->lm_head));
    QW4W_TRY(I.hc(names::kMixer, c, /*inject=*/false, &w->mixer));
    w->layers.resize(c.num_layers);
    for (uint32_t l = 0; l < c.num_layers; ++l) {
        QW4W_TRY(I.layer(names::layer(l), c, c.is_full[l] != 0, c.sub_index[l], &w->layers[l]));
    }
    w->has_nvfp4_experts = !w->layers.empty() && w->layers[0].moe.experts.is_nvfp4;
    w->has_fp8_dense     = I.has_fp8_dense;
    w->has_nvfp4_dense   = I.has_nvfp4_dense;

    // ---- PLE ----------------------------------------------------------------------------------------------------------
    if (c.ple.present) {
        PleWeights& P = w->ple;
        const uint64_t W = c.hc_width();
        const std::string pp = names::ple(c.ple.layer);
        P.present = true;
        QW4W_TRY(I.bf16(pp + names::kPleKey, W * c.ple.embed_dim, &P.key));
        QW4W_TRY(I.bf16(pp + names::kPleValue, D * c.ple.embed_dim, &P.value));
        QW4W_TRY(I.bf16(pp + names::kPleNormKey, W, &P.norm_key));
        QW4W_TRY(I.bf16(pp + names::kPleNormQuery, W, &P.norm_query));
        QW4W_TRY(I.bf16(pp + names::kPleNormConv, W, &P.norm_conv));
        QW4W_TRY(I.bf16(pp + names::kPleConv, W * 4u, &P.conv));

        const TensorEntry* t = I.bundle->find_tensor(pp + names::kPleTable);
        if (t == nullptr) return werr("missing PLE table " + pp + names::kPleTable);
        if (!t->unwired || (t->desc.tensor_flags & kTensorUnwired) == 0) return werr("PLE table must live in the unwired slab");
        if (t->desc.quant_kind != static_cast<uint16_t>(QuantKind::FP8_Embedding) || t->desc.aux_bytes != 0) {
            return werr("PLE table must be FP8_Embedding without aux");
        }
        if (t->desc.shape[0] != c.ple.padded_rows || t->desc.shape[1] != c.ple.head_dim ||
            t->desc.byte_length != c.ple.padded_rows * c.ple.head_dim) {
            return werr("PLE table shape mismatch vs config");
        }
        if (t->desc.scalar_scale != kPleScalarScaleContract) return werr("PLE scalar_scale != 0.005126953125f (BF16 0x3BA8)");
        P.table      = static_cast<const uint8_t*>(t->data.host_ptr);
        P.table_rows = c.ple.padded_rows;
        P.head_dim   = c.ple.head_dim;
        P.num_heads  = c.ple.num_heads;
        P.embed_dim  = c.ple.embed_dim;
        P.scale      = t->desc.scalar_scale;
        if (P.table == nullptr) return werr("PLE table has no host mapping");
        const uint8_t* ub = bundle_unwired_ptr(*I.bundle);
        if (ub == nullptr || P.table < ub || P.table + t->desc.byte_length > ub + bundle_unwired_len(*I.bundle)) {
            return werr("PLE table outside the unwired mapping");
        }

        // I64 hash buffers stored as U64: every element <= INT64_MAX and equal to the closed-form formulas.
        auto check_u64 = [&](const char* suffix, uint32_t n, const uint64_t* expect) -> Status {
            const std::string nm = pp + suffix;
            const TensorEntry* b = I.bundle->find_tensor(nm);
            if (b == nullptr) return werr("missing PLE hash buffer " + nm);
            if (b->desc.dtype != static_cast<uint16_t>(DType::U64) || b->desc.byte_length != uint64_t(n) * 8u) {
                return werr(nm + ": expected U64 [" + std::to_string(n) + "]");
            }
            std::vector<uint64_t> got(n, 0);
            QW4W_TRY(I.read_small(b->data, uint64_t(n) * 8u, got.data()));
            for (uint32_t i = 0; i < n; ++i) {
                if (got[i] > uint64_t(std::numeric_limits<int64_t>::max())) return werr(nm + ": element exceeds INT64_MAX");
                if (got[i] != expect[i]) return werr(nm + "[" + std::to_string(i) + "] != contract §5.1 formula");
            }
            return Status::Ok();
        };
        QW4W_TRY(check_u64(names::kPleMultipliers, c.ple.ngram_size, c.ple.multipliers.data()));
        QW4W_TRY(check_u64(names::kPleVocabSizes, c.ple.num_heads, c.ple.primes.data()));
        QW4W_TRY(check_u64(names::kPleOffsets, c.ple.num_heads, c.ple.offsets.data()));
        for (uint32_t i = 0; i < 3; ++i) P.consts.mult[i] = c.ple.multipliers[i];
        P.consts.mult[3] = 0;
        for (uint32_t h = 0; h < kPleHeads; ++h) {
            P.consts.prime[h] = static_cast<uint32_t>(c.ple.primes[h]);
            P.consts.off[h]   = static_cast<uint32_t>(c.ple.offsets[h]);
        }
    }

    // ---- MTP module (mtp.layers.0) -------------------------------------------------------------------------------------
    if (opts.load_mtp) {
        if (!c.mtp_usable()) return werr("MTP requested but the bundle carries no mtp.* tensors (--no-mtp bundle?)");
        MtpWeights& M = w->mtp;
        const uint64_t W = c.hc_width();
        M.present = true;
        QW4W_TRY(I.dense("mtp.fc_embedding.weight", D, D, &M.fc_embedding));
        QW4W_TRY(I.dense("mtp.fc_hidden.weight", D, D, &M.fc_hidden));
        QW4W_TRY(I.bf16("mtp.pre_fc_norm_embedding.weight", D, &M.pre_fc_norm_embedding));
        QW4W_TRY(I.bf16("mtp.pre_fc_norm_hidden.weight", W, &M.pre_fc_norm_hidden));
        QW4W_TRY(I.hc("mtp.hyper_connection_mixer.", c, /*inject=*/false, &M.mixer));
        QW4W_TRY(I.layer(names::mtp_layer(0), c, /*full=*/true, c.num_full(), &M.layer));
        w->has_fp8_dense   = I.has_fp8_dense;
        w->has_nvfp4_dense = I.has_nvfp4_dense;
    }

    QW4W_TRY(stream.synchronize()); // restack copies complete before any kernel reads the stacks
    // TP = 2: slice / copy out of the full slab, then free it (and the full restacks) before the KV pool is sized.
    if (I.tp_layout.tp_size > 1u) QW4W_TRY(I.shard_tp(*w));
    for (const CudaBuffer& b : I.restacked) I.track(b.view());
    *out = std::move(w);
    return Status::Ok();
}

// v0.22 test-only hook (declared only in tests/property/prop_batch_longctx.cu; no public header change):
// build_dense_fp8_cache with MemAvailable simulated as `mem_avail_override_bytes` (taken literally, 0 => no room), so
// the 16 GiB OomGuard headroom boundary is testable on any host without touching real memory pressure. Reports the
// planned cache size / tensor count of this build (also when it was skipped for lack of headroom).
Status qw4_build_dense_fp8_cache_for_test(Qwen4Weights* w, CudaDevice& device, CudaStream& stream,
                                          uint64_t mem_avail_override_bytes, uint64_t* planned_bytes,
                                          uint32_t* planned_tensors) {
    if (w == nullptr) return Status::Err(ErrorCode::InvalidArgument, "qw4_build_dense_fp8_cache_for_test: null weights");
    struct OverrideGuard {
        explicit OverrideGuard(uint64_t v) {
            t_dense_fp8_avail_override_set = true;
            t_dense_fp8_avail_override     = v;
        }
        ~OverrideGuard() {
            t_dense_fp8_avail_override_set = false;
            t_dense_fp8_avail_override     = 0;
        }
        OverrideGuard(const OverrideGuard&)            = delete;
        OverrideGuard& operator=(const OverrideGuard&) = delete;
    };
    Status s;
    {
        const OverrideGuard g(mem_avail_override_bytes);
        s = w->build_dense_fp8_cache(device, stream);
    }
    if (planned_bytes != nullptr) *planned_bytes = t_dense_fp8_planned_bytes;
    if (planned_tensors != nullptr) *planned_tensors = t_dense_fp8_planned_count;
    return s;
}

} // namespace stator::qwen4
