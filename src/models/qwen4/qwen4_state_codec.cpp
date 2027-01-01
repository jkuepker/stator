// src/models/qwen4/qwen4_state_codec.cpp — Qwen4SlotState allocation + RecurrentStateCodec (sectioned snapshots).

#include "qwen4_state_codec.hpp"

#include "cache/kv_pool_views.hpp" // get_full_layer_kv_views / FullLayerKVViews (src/cache, cache lane)

#include <algorithm>
#include <cstring>
#include <string>
#include <utility>

namespace stator::qwen4 {

namespace {

constexpr uint64_t kAlign        = kSsdFileAlign; // 16 KiB
constexpr uint64_t kKeyRowBytes  = uint64_t(kQsaDim) * 2u;

uint64_t align_up(uint64_t v) noexcept { return ((v + kAlign - 1u) / kAlign) * kAlign; }

Status cerr(const std::string& m) { return Status::Err(ErrorCode::FormatError, "qwen4 codec: " + m); }

#define QW4S_TRY(expr)                    \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

uint64_t kv_row_bytes(const Qwen4Config& c) noexcept { return uint64_t(c.num_kv_heads) * c.head_dim * 2u; }

// ---- StateIO bindings ----------------------------------------------------------------------------------------------
Status stream_d2h(void* ctx, void* dst, const BufferView& src, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->copy_d2h_async(dst, src, bytes);
}
Status stream_h2d(void* ctx, const BufferView& dst, const void* src, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->copy_h2d_async(dst, src, bytes);
}
Status stream_d2d(void* ctx, const BufferView& dst, const BufferView& src, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->copy_d2d_async(dst, src, bytes);
}
Status stream_zero(void* ctx, const BufferView& dst, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->memset_async(dst, 0, bytes);
}
Status stream_sync(void* ctx) { return static_cast<CudaStream*>(ctx)->synchronize(); }

Status host_check(const BufferView& v, uint64_t bytes, const char* what) {
    if (v.host_ptr == nullptr || bytes > v.size) return cerr(std::string("host io: view not host-addressable: ") + what);
    return Status::Ok();
}
Status host_d2h(void*, void* dst, const BufferView& src, uint64_t bytes) {
    QW4S_TRY(host_check(src, bytes, "d2h src"));
    if (bytes > 0) std::memcpy(dst, src.host_ptr, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_h2d(void*, const BufferView& dst, const void* src, uint64_t bytes) {
    QW4S_TRY(host_check(dst, bytes, "h2d dst"));
    if (bytes > 0) std::memcpy(dst.host_ptr, src, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_d2d(void*, const BufferView& dst, const BufferView& src, uint64_t bytes) {
    QW4S_TRY(host_check(src, bytes, "d2d src"));
    QW4S_TRY(host_check(dst, bytes, "d2d dst"));
    if (bytes > 0) std::memmove(dst.host_ptr, src.host_ptr, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_zero(void*, const BufferView& dst, uint64_t bytes) {
    QW4S_TRY(host_check(dst, bytes, "zero dst"));
    if (bytes > 0) std::memset(dst.host_ptr, 0, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_sync(void*) { return Status::Ok(); }

// Buffer-size bookkeeping shared by the two slot factories.
struct SlotSizes {
    uint64_t gdn_state, gdn_conv, ple_ring, qsa_tail, gdn_tape, xprev;
    uint32_t kv_layers;
};
SlotSizes slot_sizes(const Qwen4Config& c, bool mtp) noexcept {
    SlotSizes s{};
    s.kv_layers = c.num_full() + (mtp ? 1u : 0u);
    s.gdn_state = std::max<uint64_t>(gdn_state_bytes(c), 16);
    s.gdn_conv  = std::max<uint64_t>(gdn_conv_bytes(c), 16);
    s.ple_ring  = std::max<uint64_t>(ple_ring_bytes(c), 16);
    s.qsa_tail  = std::max<uint64_t>(qsa_tail_bytes(s.kv_layers), 16);
    s.gdn_tape  = std::max<uint64_t>(gdn_tape_bytes(c), 16);
    s.xprev     = mtp ? uint64_t(c.hc_width()) * 2u : 0u;
    return s;
}

} // namespace

StateIO make_stream_io(CudaStream& stream) noexcept {
    StateIO io;
    io.ctx  = &stream;
    io.d2h  = &stream_d2h;
    io.h2d  = &stream_h2d;
    io.d2d  = &stream_d2d;
    io.zero = &stream_zero;
    io.sync = &stream_sync;
    return io;
}

StateIO make_host_io() noexcept {
    StateIO io;
    io.d2h  = &host_d2h;
    io.h2d  = &host_h2d;
    io.d2d  = &host_d2d;
    io.zero = &host_zero;
    io.sync = &host_sync;
    return io;
}

uint64_t gdn_state_bytes(const Qwen4Config& c) noexcept { return uint64_t(c.num_gdn()) * c.lin_v_heads * 128u * 128u * 4u; }
uint64_t gdn_conv_bytes(const Qwen4Config& c) noexcept { return uint64_t(c.num_gdn()) * 3u * c.gdn_conv_dim() * 2u; }
uint64_t ple_ring_bytes(const Qwen4Config& c) noexcept { return uint64_t(kPleConvLags) * c.hc_width() * 2u; }
uint64_t qsa_tail_bytes(uint32_t kv_layers) noexcept { return uint64_t(kv_layers) * kQsaRatio * kQsaDim * 2u; }
uint64_t gdn_tape_bytes(const Qwen4Config& c) noexcept {
    return uint64_t(kGdnTapeRows) * c.num_gdn() * tape_layout_row_bytes(c.lin_k_heads, c.lin_v_heads);
}

// =============================================================================================================
// Qwen4SlotState
// =============================================================================================================
Status Qwen4SlotState::create(CudaDevice& dev, CudaStream& stream, const Qwen4Config& c, uint32_t max_model_len,
                              bool with_mtp, std::unique_ptr<Qwen4SlotState>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4SlotState::create: null out");
    auto s = std::make_unique<Qwen4SlotState>();
    const SlotSizes sz = slot_sizes(c, with_mtp);
    s->mtp = with_mtp;
    s->num_kv_layers = sz.kv_layers;
    s->storage.reserve(16 + sz.kv_layers);
    const StateIO io = make_stream_io(stream);

    auto alloc = [&](uint64_t bytes, bool unwired, BufferView* v) -> Status {
        CudaBuffer b;
        Status st = unwired ? dev.alloc_unwired_host(align_up(bytes), &b) : dev.alloc_device(bytes, kSlotAlign, &b);
        if (!st.ok()) return st;
        *v = b.view(0, bytes);
        s->storage.push_back(std::move(b));
        // Unwired (pageable) QSA key pools are write-before-read: never touched here (no page is faulted at startup).
        return unwired ? Status::Ok() : io.zero(io.ctx, *v, bytes);
    };
    for (uint32_t i = 0; i < 2; ++i) {
        QW4S_TRY(alloc(sz.gdn_state, false, &s->gdn_state[i]));
        QW4S_TRY(alloc(sz.gdn_conv, false, &s->gdn_conv[i]));
        QW4S_TRY(alloc(sz.ple_ring, false, &s->ple_ring[i]));
    }
    QW4S_TRY(alloc(sz.gdn_tape, false, &s->gdn_tape));
    QW4S_TRY(alloc(sz.qsa_tail, false, &s->qsa_tail));
    if (with_mtp) QW4S_TRY(alloc(sz.xprev, false, &s->spec_xprev));
    s->qsa_groups_cap = (max_model_len + kQsaRatio - 1u) / kQsaRatio + 1u;
    s->qsa_keys.resize(sz.kv_layers);
    for (BufferView& kb : s->qsa_keys) {
        // Demand-paged (unwired) host memory read by the QSA kernels through the GB10 coherent address space.
        QW4S_TRY(alloc(uint64_t(s->qsa_groups_cap) * kKeyRowBytes, true, &kb));
    }
    QW4S_TRY(io.sync(io.ctx));
    s->gdn_cur = s->conv_cur = s->ple_cur = 0;
    s->ple_ctx[0] = s->ple_ctx[1] = c.eos_id;
    *out = std::move(s);
    return Status::Ok();
}

Status Qwen4SlotState::create_host(const Qwen4Config& c, uint32_t max_model_len, bool with_mtp,
                                   std::unique_ptr<Qwen4SlotState>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "Qwen4SlotState::create_host: null out");
    auto s = std::make_unique<Qwen4SlotState>();
    const SlotSizes sz = slot_sizes(c, with_mtp);
    s->mtp = with_mtp;
    s->num_kv_layers = sz.kv_layers;
    s->qsa_groups_cap = (max_model_len + kQsaRatio - 1u) / kQsaRatio + 1u;
    const uint64_t key_bytes = uint64_t(s->qsa_groups_cap) * kKeyRowBytes;
    s->host_backing.reserve(16 + sz.kv_layers);
    auto alloc = [&](uint64_t bytes, BufferView* v) {
        s->host_backing.emplace_back(static_cast<size_t>(bytes), uint8_t{0});
        uint8_t* p = s->host_backing.back().data();
        *v = BufferView{nullptr, 0, bytes, p, static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p))};
    };
    for (uint32_t i = 0; i < 2; ++i) {
        alloc(sz.gdn_state, &s->gdn_state[i]);
        alloc(sz.gdn_conv, &s->gdn_conv[i]);
        alloc(sz.ple_ring, &s->ple_ring[i]);
    }
    alloc(sz.gdn_tape, &s->gdn_tape);
    alloc(sz.qsa_tail, &s->qsa_tail);
    if (with_mtp) alloc(sz.xprev, &s->spec_xprev);
    s->qsa_keys.resize(sz.kv_layers);
    for (BufferView& kb : s->qsa_keys) alloc(key_bytes, &kb);
    s->ple_ctx[0] = s->ple_ctx[1] = c.eos_id;
    *out = std::move(s);
    return Status::Ok();
}

Status Qwen4SlotState::reset(const StateIO& io, int32_t eos) {
    for (uint32_t i = 0; i < 2; ++i) {
        QW4S_TRY(io.zero(io.ctx, gdn_state[i], gdn_state[i].size));
        QW4S_TRY(io.zero(io.ctx, gdn_conv[i], gdn_conv[i].size));
        QW4S_TRY(io.zero(io.ctx, ple_ring[i], ple_ring[i].size));
    }
    QW4S_TRY(io.zero(io.ctx, qsa_tail, qsa_tail.size));
    // gdn_tape / spec_xprev are write-before-read; qsa_keys rows are always written (compress) before they are read.
    gdn_cur = conv_cur = ple_cur = 0;
    ple_ctx[0] = ple_ctx[1] = eos;
    return io.sync(io.ctx);
}

uint64_t Qwen4SlotState::wired_bytes() const noexcept {
    uint64_t b = 0;
    for_each_wired([&](const BufferView& v) { b += v.size; });
    return b;
}

// =============================================================================================================
// Qwen4StateCodec
// =============================================================================================================
Qwen4StateCodec::Qwen4StateCodec(const Qwen4Config& cfg, uint32_t page_tokens, bool mtp)
    : cfg_(cfg), page_tokens_(page_tokens == 0 ? kDefaultGlobalPageTokens : page_tokens), mtp_(mtp) {}

FullLayerKVViews Qwen4StateCodec::pool_views(const SequenceKVState& slot, uint32_t layer) const {
    if (pool_fn_ != nullptr) return pool_fn_(pool_ctx_, slot, layer);
    return get_full_layer_kv_views(*mgr_, slot, layer);
}

uint16_t Qwen4StateCodec::layout_version() const noexcept { return kCodecLayoutVersion; }
uint32_t Qwen4StateCodec::resume_granularity() const noexcept { return kResumeGranularity; }

bool Qwen4StateCodec::is_snapshot_boundary(int32_t token_id) const noexcept {
    return token_id >= 0 && (token_id == cfg_.eos_id || token_id == cfg_.im_end_id);
}

Qwen4StateCodec::Layout Qwen4StateCodec::compute_layout(const Qwen4Config& cfg, uint32_t page_tokens, bool mtp,
                                                        uint32_t prompt_len) noexcept {
    Layout L{};
    const uint32_t pt = page_tokens == 0 ? kDefaultGlobalPageTokens : page_tokens;
    const uint32_t kvl = cfg.num_full() + (mtp ? 1u : 0u);
    L.base           = (prompt_len / pt) * pt;
    L.partial_rows   = prompt_len - L.base;
    L.partial_groups = prompt_len / kQsaRatio - L.base / kQsaRatio;
    L.gdn_state = gdn_state_bytes(cfg);
    L.gdn_conv  = gdn_conv_bytes(cfg);
    L.qsa_tail  = qsa_tail_bytes(kvl);
    L.ple       = cfg.ple.present ? ple_ring_bytes(cfg) + 2u * sizeof(int32_t) : 0;
    L.pkv       = uint64_t(kvl) * (2u * uint64_t(L.partial_rows) * kv_row_bytes(cfg) +
                                   uint64_t(L.partial_groups) * kKeyRowBytes);
    uint64_t off = 0;
    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
        L.off[i] = off;
        off = align_up(off + L.size_of(i));
    }
    L.total = std::max<uint64_t>(off, kAlign);
    return L;
}

void Qwen4StateCodec::describe_snapshot(const Layout& L, uint32_t prompt_len, RecurrentStateSnapshot* snap) {
    const uint32_t tags[kNumSnapshotSections] = {kTagGdnState, kTagGdnConv, kTagQsaTail, kTagPleConv, kTagPartialKv};
    snap->num_sections = kNumSnapshotSections;
    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
        snap->sections[i] = SnapshotSectionDesc{tags[i], 0u, L.off[i], L.size_of(i)};
    }
    snap->prompt_len     = prompt_len;
    snap->family         = ModelFamily::Qwen4;
    snap->layout_version = kCodecLayoutVersion;
}

Status Qwen4StateCodec::validate_snapshot(const Layout& L, const RecurrentStateSnapshot& snap, uint32_t resume_len) {
    if (snap.family != ModelFamily::Qwen4) return cerr("restore: foreign snapshot (family)");
    if (snap.layout_version != kCodecLayoutVersion) return cerr("restore: foreign snapshot (layout_version)");
    if (resume_len != snap.prompt_len || (resume_len % kResumeGranularity) != 0) {
        return cerr("restore: Qwen4 resumes only exactly at the 64-aligned snapshot length");
    }
    if (snap.num_sections != kNumSnapshotSections || !snap.payload.valid()) return cerr("restore: bad section count");
    if (snap.payload.size < L.total) return cerr("restore: payload smaller than the expected layout");
    const uint32_t tags[kNumSnapshotSections] = {kTagGdnState, kTagGdnConv, kTagQsaTail, kTagPleConv, kTagPartialKv};
    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
        const SnapshotSectionDesc& d = snap.sections[i];
        // Overflow-safe: offset <= size && bytes <= size - offset.
        const bool in_bounds = d.offset <= snap.payload.size && d.bytes <= snap.payload.size - d.offset;
        if (d.tag != tags[i] || d.bytes != L.size_of(i) || d.offset != L.off[i] || (d.offset % kAlign) != 0 || !in_bounds) {
            return cerr("restore: section " + std::to_string(i) + " mismatch (geometry changed or corrupted?)");
        }
    }
    return Status::Ok();
}

uint64_t Qwen4StateCodec::snapshot_bytes(const SequenceKVState&, uint32_t prompt_len) const noexcept {
    return compute_layout(cfg_, page_tokens_, mtp_, prompt_len).total;
}

Status Qwen4StateCodec::mirror_qsa_keys_to_pool_async(const StateIO& io, const SequenceKVState& slot,
                                                      uint32_t n_tokens) const {
    if (!pool_bound() || slot.family == nullptr) return cerr("mirror: codec not bound");
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const uint32_t pt = page_tokens_;
    const uint64_t gpp = pt / kQsaRatio;                    // groups per page
    const uint64_t page_key_bytes = gpp * kKeyRowBytes;
    const uint32_t full_pages = std::min<uint32_t>(n_tokens / pt, static_cast<uint32_t>(slot.full_page_ids.size()));
    for (uint32_t f = 0; f < kv_layers(); ++f) {
        const FullLayerKVViews v = pool_views(slot, f);
        if (!v.index_keys.valid()) return cerr("mirror: pool index plane missing");
        for (uint32_t i = 0; i < full_pages; ++i) {
            const int32_t pid = slot.full_page_ids[i];
            if (pid < 0 || uint64_t(pid + 1) * page_key_bytes > v.index_keys.size) return cerr("mirror: bad page id");
            QW4S_TRY(io.d2d(io.ctx, v.index_keys.slice(uint64_t(pid) * page_key_bytes, page_key_bytes),
                            st->qsa_keys[f].slice(uint64_t(i) * page_key_bytes, page_key_bytes), page_key_bytes));
        }
    }
    return Status::Ok();
}

Status Qwen4StateCodec::mirror_qsa_keys_to_pool(const StateIO& io, const SequenceKVState& slot, uint32_t n_tokens) const {
    QW4S_TRY(mirror_qsa_keys_to_pool_async(io, slot, n_tokens));
    return io.sync(io.ctx);
}

void Qwen4StateCodec::set_prebuilt_snapshot(const SequenceKVState* slot, uint32_t prompt_len,
                                            RecurrentStateSnapshot&& snap) noexcept {
    prebuilt_slot_       = slot;
    prebuilt_prompt_len_ = prompt_len;
    prebuilt_snap_       = std::move(snap);
}

void Qwen4StateCodec::clear_prebuilt_snapshot() noexcept {
    prebuilt_slot_       = nullptr;
    prebuilt_prompt_len_ = 0;
    prebuilt_snap_       = RecurrentStateSnapshot{};
}

Status Qwen4StateCodec::stage_snapshot_d2h_async(const StateIO& io, const SequenceKVState& slot,
                                                 const MidSnapSource* mid_src, uint32_t prompt_len,
                                                 void* dst_pinned, uint64_t dst_bytes, Layout* out_layout) const {
    if (dst_pinned == nullptr || slot.family == nullptr) return cerr("stage: codec/slot/dst not bound");
    if ((prompt_len % kResumeGranularity) != 0) return cerr("stage: prompt_len off the 64-token grid");
    if (prompt_len > slot.seq_len) return cerr("stage: prompt_len beyond committed tokens");
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const Layout L = compute_layout(cfg_, page_tokens_, mtp_, prompt_len);
    if (dst_bytes < L.total) return cerr("stage: pinned destination buffer smaller than snapshot layout");
    if (L.pkv > 0 && !pool_bound()) return cerr("stage: codec not bound to a KV manager");
    if (st->num_kv_layers != kv_layers()) return cerr("stage: slot state / codec KV layer count mismatch");

    const bool use_mid = (mid_src != nullptr && mid_src->slot == &slot && mid_src->prompt_len == prompt_len);
    const BufferView src_gdn  = use_mid ? mid_src->gdn_state : st->gdn_state[st->gdn_cur];
    const BufferView src_conv = use_mid ? mid_src->gdn_conv : st->gdn_conv[st->conv_cur];
    const BufferView src_tail = use_mid ? mid_src->qsa_tail : st->qsa_tail;
    const BufferView src_ple  = use_mid ? mid_src->ple_ring : st->ple_ring[st->ple_cur];
    const int32_t*   src_pctx = use_mid ? mid_src->ple_ctx : st->ple_ctx;

    auto* p = static_cast<uint8_t*>(dst_pinned);
    // Zero ONLY inter-section alignment padding gaps (<= 5 * 16 KiB = 80 KiB, ~2 us) rather than the entire ~65 MB
    // payload; every byte inside [L.off[i], L.off[i] + L.size_of(i)) is overwritten by the D2H copies below.
    for (uint32_t i = 0; i < kNumSnapshotSections; ++i) {
        const uint64_t end  = L.off[i] + L.size_of(i);
        const uint64_t next = (i + 1u < kNumSnapshotSections) ? L.off[i + 1u] : L.total;
        if (next > end) {
            std::memset(p + end, 0, static_cast<size_t>(next - end));
        }
    }

    QW4S_TRY(io.d2h(io.ctx, p + L.off[0], src_gdn, L.gdn_state));
    QW4S_TRY(io.d2h(io.ctx, p + L.off[1], src_conv, L.gdn_conv));
    QW4S_TRY(io.d2h(io.ctx, p + L.off[2], src_tail, L.qsa_tail));
    if (L.ple > 0) {
        const uint64_t rb = ple_ring_bytes(cfg_);
        QW4S_TRY(io.d2h(io.ctx, p + L.off[3], src_ple, rb));
        std::memcpy(p + L.off[3] + rb, src_pctx, 2u * sizeof(int32_t));
    }
    if (L.pkv > 0) {
        const uint32_t pt = page_tokens_;
        const uint32_t pidx = L.base / pt;
        if (pidx >= slot.full_page_ids.size()) return cerr("stage: partial page not allocated");
        const int32_t pid = slot.full_page_ids[pidx];
        if (pid < 0) return cerr("stage: bad partial page id");
        const uint64_t row_bytes  = uint64_t(cfg_.num_kv_heads) * uint64_t(cfg_.head_dim) * 2u;
        const uint64_t page_bytes = uint64_t(pt) * row_bytes;
        const uint64_t run        = uint64_t(L.partial_rows) * row_bytes;
        uint8_t* q = p + L.off[4];
        for (uint32_t f = 0; f < kv_layers(); ++f) {
            const FullLayerKVViews v = pool_views(slot, f);
            if (!v.kv_cache_k.valid() || !v.kv_cache_v.valid()) return cerr("stage: pool planes missing");
            for (const BufferView* plane : {&v.kv_cache_k, &v.kv_cache_v}) {
                QW4S_TRY(io.d2h(io.ctx, q, plane->slice(uint64_t(pid) * page_bytes, run), run));
                q += run;
            }
            const uint64_t kn = uint64_t(L.partial_groups) * kKeyRowBytes;
            QW4S_TRY(io.d2h(io.ctx, q, st->qsa_keys[f].slice(uint64_t(L.base / kQsaRatio) * kKeyRowBytes, kn), kn));
            q += kn;
        }
    }
    if (out_layout != nullptr) *out_layout = L;
    return Status::Ok();
}

Status Qwen4StateCodec::capture_io(const StateIO& io, const SequenceKVState& slot, uint32_t prompt_len,
                                   RecurrentStateSnapshot* out) {
    if (out == nullptr || slot.family == nullptr) return cerr("capture: codec/slot not bound");
    if ((prompt_len % kResumeGranularity) != 0) return cerr("capture: prompt_len off the 64-token grid");
    if (prompt_len > slot.seq_len) return cerr("capture: prompt_len beyond committed tokens");
    if (prebuilt_slot_ == &slot && prebuilt_prompt_len_ == prompt_len && prebuilt_snap_.payload.valid()) {
        *out = std::move(prebuilt_snap_);
        clear_prebuilt_snapshot();
        return Status::Ok();
    }
    const auto* st = static_cast<const Qwen4SlotState*>(slot.family);
    const Layout L = compute_layout(cfg_, page_tokens_, mtp_, prompt_len);
    if (L.pkv > 0 && !pool_bound()) return cerr("capture: codec not bound to a KV manager");
    if (st->num_kv_layers != kv_layers()) return cerr("capture: slot state / codec KV layer count mismatch");
    RecurrentStateSnapshot snap;
    Status s = cache::AlignedBuffer::allocate(L.total, &snap.payload);
    if (!s.ok()) return s;
    QW4S_TRY(stage_snapshot_d2h_async(io, slot, mid_snap_src_, prompt_len, snap.payload.ptr, L.total, nullptr));
    QW4S_TRY(io.sync(io.ctx));
    describe_snapshot(L, prompt_len, &snap);
    *out = std::move(snap);
    return Status::Ok();
}

Status Qwen4StateCodec::restore_io(const StateIO& io, SequenceKVState& slot, const RecurrentStateSnapshot& snap,
                                   uint32_t resume_len) {
    if (slot.family == nullptr) return cerr("restore: codec/slot not bound");
    auto* st = static_cast<Qwen4SlotState*>(slot.family);
    const Layout L = compute_layout(cfg_, page_tokens_, mtp_, resume_len);
    QW4S_TRY(validate_snapshot(L, snap, resume_len)); // nothing is mutated before this passes
    if (st->num_kv_layers != kv_layers()) return cerr("restore: slot state / codec KV layer count mismatch");
    const uint32_t pt = page_tokens_;
    const uint32_t full_pages = L.base / pt;
    if (full_pages > 0 || L.partial_rows > 0) {
        if (!pool_bound()) return cerr("restore: codec not bound to a KV manager");
        if (slot.full_page_ids.size() < full_pages + (L.partial_rows > 0 ? 1u : 0u)) return cerr("restore: pages not allocated");
    }
    const uint8_t* p = snap.payload.ptr;
    QW4S_TRY(io.h2d(io.ctx, st->gdn_state[st->gdn_cur], p + snap.sections[0].offset, L.gdn_state));
    QW4S_TRY(io.h2d(io.ctx, st->gdn_conv[st->conv_cur], p + snap.sections[1].offset, L.gdn_conv));
    QW4S_TRY(io.h2d(io.ctx, st->qsa_tail, p + snap.sections[2].offset, L.qsa_tail));
    if (L.ple > 0) {
        const uint64_t rb = ple_ring_bytes(cfg_);
        QW4S_TRY(io.h2d(io.ctx, st->ple_ring[st->ple_cur], p + snap.sections[3].offset, rb));
        std::memcpy(st->ple_ctx, p + snap.sections[3].offset + rb, 2u * sizeof(int32_t));
    }

    const uint64_t gpp = pt / kQsaRatio, page_key_bytes = gpp * kKeyRowBytes;
    const uint64_t row_bytes  = uint64_t(cfg_.num_kv_heads) * uint64_t(cfg_.head_dim) * 2u;
    const uint64_t page_bytes = uint64_t(pt) * row_bytes;
    const uint64_t run        = uint64_t(L.partial_rows) * row_bytes;
    const uint8_t* q = p + snap.sections[4].offset;
    for (uint32_t f = 0; f < kv_layers() && (full_pages > 0 || L.partial_rows > 0); ++f) {
        const FullLayerKVViews v = pool_views(slot, f);
        // Completed groups of restored FULL pages come from the pool's index plane (mirrored at capture time).
        for (uint32_t i = 0; i < full_pages; ++i) {
            const int32_t pid = slot.full_page_ids[i];
            if (pid < 0 || !v.index_keys.valid() || uint64_t(pid + 1) * page_key_bytes > v.index_keys.size) {
                return cerr("restore: bad page id");
            }
            QW4S_TRY(io.d2d(io.ctx, st->qsa_keys[f].slice(uint64_t(i) * page_key_bytes, page_key_bytes),
                            v.index_keys.slice(uint64_t(pid) * page_key_bytes, page_key_bytes), page_key_bytes));
        }
        if (L.partial_rows > 0) {
            const int32_t pid = slot.full_page_ids[full_pages];
            if (pid < 0 || !v.kv_cache_k.valid() || !v.kv_cache_v.valid()) return cerr("restore: bad partial page");
            for (const BufferView* plane : {&v.kv_cache_k, &v.kv_cache_v}) {
                QW4S_TRY(io.h2d(io.ctx, plane->slice(uint64_t(pid) * page_bytes, run), q, run));
                q += run;
            }
            const uint64_t kn = uint64_t(L.partial_groups) * kKeyRowBytes;
            QW4S_TRY(io.h2d(io.ctx, st->qsa_keys[f].slice(uint64_t(L.base / kQsaRatio) * kKeyRowBytes, kn), q, kn));
            q += kn;
        }
    }
    // `slot.seq_len` / `snapshot_len` stay with the KV manager (it advances them after a successful restore).
    return io.sync(io.ctx);
}

Status Qwen4StateCodec::capture(const SequenceKVState& slot, CudaStream& stream, uint32_t prompt_len,
                                RecurrentStateSnapshot* out) {
    return capture_io(make_stream_io(stream), slot, prompt_len, out);
}

Status Qwen4StateCodec::restore(SequenceKVState& slot, CudaStream& stream, const RecurrentStateSnapshot& snap,
                                uint32_t resume_len) {
    return restore_io(make_stream_io(stream), slot, snap, resume_len);
}

} // namespace stator::qwen4
