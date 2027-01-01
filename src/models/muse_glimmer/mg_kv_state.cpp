// src/models/muse_glimmer/mg_kv_state.cpp — Muse-Glimmer SWA ring pool, verify cursor, paged-KV geometry and the
// prefix-cache snapshot codec (see mg_kv_state.hpp for the layouts and the ring-cursor invariant).

#include "mg_kv_state.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

namespace stator::muse_glimmer {

namespace {

#define MGK_TRY(expr)                     \
    do {                                  \
        Status _st = (expr);              \
        if (!_st.ok()) return _st;        \
    } while (0)

constexpr uint64_t kPoolAlign = 4096;

constexpr uint64_t align_up(uint64_t v, uint64_t a) noexcept { return (v + a - 1u) / a * a; }

Status cerr(const std::string& msg) { return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer codec: " + msg); }
Status kerr(const std::string& msg) { return Status::Err(ErrorCode::InvalidArgument, "muse_glimmer kv: " + msg); }

// ---- MgStateIO bindings -------------------------------------------------------------------------------------------------
Status stream_d2h(void* ctx, void* dst, const BufferView& src, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->copy_d2h_async(dst, src, bytes);
}
Status stream_h2d(void* ctx, const BufferView& dst, const void* src, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->copy_h2d_async(dst, src, bytes);
}
Status stream_zero(void* ctx, const BufferView& dst, uint64_t bytes) {
    return static_cast<CudaStream*>(ctx)->memset_async(dst, 0, bytes);
}
Status stream_sync(void* ctx) { return static_cast<CudaStream*>(ctx)->synchronize(); }

Status host_d2h(void*, void* dst, const BufferView& src, uint64_t bytes) {
    if (bytes == 0) return Status::Ok();
    if (src.host_ptr == nullptr || src.size < bytes || dst == nullptr) return kerr("host io: d2h on a non-host view");
    std::memcpy(dst, src.host_ptr, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_h2d(void*, const BufferView& dst, const void* src, uint64_t bytes) {
    if (bytes == 0) return Status::Ok();
    if (dst.host_ptr == nullptr || dst.size < bytes || src == nullptr) return kerr("host io: h2d on a non-host view");
    std::memcpy(dst.host_ptr, src, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_zero(void*, const BufferView& dst, uint64_t bytes) {
    if (bytes == 0) return Status::Ok();
    if (dst.host_ptr == nullptr || dst.size < bytes) return kerr("host io: zero on a non-host view");
    std::memset(dst.host_ptr, 0, static_cast<size_t>(bytes));
    return Status::Ok();
}
Status host_sync(void*) { return Status::Ok(); }

bool same_geometry(const MgSwaGeometry& a, const MgSwaGeometry& b) noexcept {
    return a.num_swa == b.num_swa && a.ring_cap == b.ring_cap && a.window == b.window && a.kv_heads == b.kv_heads &&
           a.head_dim == b.head_dim;
}

} // namespace

// =====================================================================================================================
// MgSeqCursor
// =====================================================================================================================
void MgSeqCursor::reset() noexcept { *this = MgSeqCursor{}; }

Status MgSeqCursor::open_verify(uint32_t rows) noexcept {
    if (open) return kerr("verify transaction already open");
    if (rows == 0u || rows > kMaxVerifyRows) return kerr("verify rows must be in [1, 16]");
    open      = true;
    open_pos0 = seq_len;
    open_rows = rows;  // step rows live in the step buffer only: the ring is untouched until commit
    return Status::Ok();
}

Status MgSeqCursor::commit_open(uint32_t n_commit) noexcept {
    if (!open) return kerr("commit without an open verify");
    if (n_commit == 0u || n_commit > open_rows) return kerr("commit count out of range");
    open       = false;
    seq_len    = open_pos0 + n_commit;
    hi_written = std::max(hi_written, seq_len);  // mg_swa_kv_write_exact commits exactly the accepted rows
    return Status::Ok();
}

void MgSeqCursor::advance(uint32_t n) noexcept {
    hi_written = std::max(hi_written, seq_len + n);
    seq_len += n;
}

bool MgSeqCursor::truncate(uint32_t new_len, uint32_t window, uint32_t ring_cap) noexcept {
    open = false;
    if (new_len >= seq_len) return true;
    seq_len = new_len;
    if (mg_window_lo(new_len, window) >= new_len) {
        // Nothing before new_len is ever read again (new_len == 0 / window 1): restart the trusted range at new_len.
        // Keeping the old cursor would leave ring_lo > seq_len (non-contiguous) or a stale hi_written that makes every
        // later intact check fail (both found by prop_mg_engine P2). Every later commit is newer than the stale rows.
        ring_lo    = new_len;
        hi_written = new_len;
        return true;
    }
    if (mg_ring_intact(new_len, ring_lo, hi_written, window, ring_cap)) return true;
    // The window is gone: no position before new_len is trusted any more (the caller rebuilds it, then `restored`).
    ring_lo    = new_len;
    hi_written = new_len;
    return false;
}

void MgSeqCursor::restored(uint32_t n, uint32_t w) noexcept {
    seq_len    = n;
    ring_lo    = n - std::min(n, w);
    hi_written = n;
    open       = false;
    open_pos0  = 0;
    open_rows  = 0;
}

// =====================================================================================================================
// Geometry / planning
// =====================================================================================================================
MgSwaGeometry mg_swa_geometry(const MgConfig& c) noexcept {
    MgSwaGeometry g{};
    g.num_swa  = c.num_swa_layers;
    g.ring_cap = c.ring_cap();
    g.window   = c.sliding_window;
    g.kv_heads = c.kv_heads_local();
    g.head_dim = c.head_dim;
    return g;
}

KVGeometrySpec mg_kv_geometry_spec(const MgConfig& c) noexcept {
    KVGeometrySpec s{};
    s.num_full_layers      = std::max<uint32_t>(1u, c.num_full_layers);
    s.num_kv_heads         = c.kv_heads_local();
    s.head_dim             = c.head_dim;
    s.sink_anchor_tokens   = 0;
    s.hot_tail_tokens      = 0;  // SWA rings are family-owned (MgSwaRingPool), not a pool hot tail
    s.index_key_dim        = 0;
    s.index_compress_ratio = 0;
    return s;
}

uint64_t mg_slot_state_bytes(const MgConfig& c) noexcept { return mg_swa_geometry(c).slot_bytes(); }

uint32_t mg_slots_for_budget(bool meminfo_ok, uint64_t requested_budget, uint64_t effective_budget, uint64_t slot_bytes,
                             uint32_t requested_slots) noexcept {
    const uint32_t want = std::max<uint32_t>(1u, requested_slots);
    if (slot_bytes == 0u) return want;  // no per-slot device state (all-full-attention config)
    // Unbounded ONLY when nothing can be measured AND no explicit budget was given.
    if (!meminfo_ok && requested_budget == 0u) return want;
    return static_cast<uint32_t>(std::min<uint64_t>(want, effective_budget / slot_bytes));
}

Status mg_plan_slots(CudaDevice& dev, uint64_t kv_budget_bytes, uint64_t slot_bytes, uint32_t requested,
                     uint32_t* out_slots) {
    if (out_slots == nullptr) return kerr("mg_plan_slots: null out");
    MemInfoSnapshot snap{};
    const bool meminfo_ok = OomGuard::read_meminfo(&snap).ok();
    const uint64_t budget = dev.kv_budget_bytes(kv_budget_bytes);
    const uint32_t slots = mg_slots_for_budget(meminfo_ok, kv_budget_bytes, budget, slot_bytes, requested);
    if (slots == 0u) {
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "muse_glimmer kv: one slot needs %.2f GiB of SWA rings but the KV budget is %.2f GiB (raise "
                      "--kv-budget-gb or lower --max-num-seqs)",
                      double(slot_bytes) / double(1ull << 30), double(budget) / double(1ull << 30));
        return Status::Err(ErrorCode::OutOfMemory, buf);
    }
    if (slot_bytes > 0u) {
        MGK_TRY(OomGuard::check_budget(uint64_t(slots) * slot_bytes, OomGuard::recommended_os_reserve_bytes(),
                                       "muse_glimmer per-slot SWA rings"));
    }
    *out_slots = slots;
    return Status::Ok();
}

// =====================================================================================================================
// MgStateIO
// =====================================================================================================================
MgStateIO mg_make_stream_io(CudaStream& stream) noexcept {
    MgStateIO io;
    io.ctx  = &stream;
    io.d2h  = &stream_d2h;
    io.h2d  = &stream_h2d;
    io.zero = &stream_zero;
    io.sync = &stream_sync;
    return io;
}

MgStateIO mg_make_host_io() noexcept {
    MgStateIO io;
    io.d2h  = &host_d2h;
    io.h2d  = &host_h2d;
    io.zero = &host_zero;
    io.sync = &host_sync;
    return io;
}

// =====================================================================================================================
// MgSwaRingPool / MgSlotState
// =====================================================================================================================
Status MgSwaRingPool::create(CudaDevice& dev, CudaStream& stream, const MgConfig& c, uint32_t num_slots,
                             std::unique_ptr<MgSwaRingPool>* out) {
    if (out == nullptr) return kerr("MgSwaRingPool::create: null out");
    out->reset();
    if (num_slots == 0u) return kerr("MgSwaRingPool::create: num_slots 0");
    std::unique_ptr<MgSwaRingPool> p(new MgSwaRingPool());
    p->geo_ = mg_swa_geometry(c);
    p->num_slots_ = num_slots;
    const uint64_t bytes = uint64_t(num_slots) * p->geo_.slot_bytes();
    if (bytes > 0u) {
        MGK_TRY(dev.alloc_device(align_up(bytes, kPoolAlign), kPoolAlign, &p->buf_));
        p->all_ = p->buf_.view(0, bytes);
        // Deterministic contents (stale rows are never read, but zeroed rings keep dumps / tests reproducible).
        MGK_TRY(stream.memset_async(p->all_, 0, bytes));
    }
    *out = std::move(p);
    return Status::Ok();
}

Status MgSwaRingPool::create_host(const MgConfig& c, uint32_t num_slots, std::unique_ptr<MgSwaRingPool>* out) {
    if (out == nullptr) return kerr("MgSwaRingPool::create_host: null out");
    out->reset();
    if (num_slots == 0u) return kerr("MgSwaRingPool::create_host: num_slots 0");
    std::unique_ptr<MgSwaRingPool> p(new MgSwaRingPool());
    p->geo_ = mg_swa_geometry(c);
    p->num_slots_ = num_slots;
    const uint64_t bytes = uint64_t(num_slots) * p->geo_.slot_bytes();
    if (bytes > 0u) {
        p->host_.assign(static_cast<size_t>(bytes), 0u);
        BufferView v{};
        v.size     = bytes;
        v.host_ptr = p->host_.data();
        v.dev_addr = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(p->host_.data()));
        p->all_ = v;
    }
    *out = std::move(p);
    return Status::Ok();
}

BufferView MgSwaRingPool::slot(uint32_t s) const noexcept {
    const uint64_t sb = geo_.slot_bytes();
    if (s >= num_slots_ || sb == 0u) return BufferView{};
    return all_.slice(uint64_t(s) * sb, sb);
}

BufferView MgSlotState::plane(uint32_t swa_idx, uint32_t kv) const noexcept {
    if (swa_idx >= geo.num_swa || kv > 1u) return BufferView{};
    const uint64_t pb = geo.plane_bytes();
    return rings.slice((uint64_t(swa_idx) * 2u + kv) * pb, pb);
}

Status MgSlotState::bind(const MgSwaRingPool& pool, uint32_t s, MgSlotState* out) {
    if (out == nullptr) return kerr("MgSlotState::bind: null out");
    if (s >= pool.num_slots()) return kerr("MgSlotState::bind: slot index out of range");
    out->geo        = pool.geometry();
    out->rings      = pool.slot(s);
    out->slot_index = s;
    out->cursor.reset();
    if (out->geo.num_swa > 0u && !out->rings.valid()) return kerr("MgSlotState::bind: empty ring view");
    return Status::Ok();
}

// =====================================================================================================================
// MgStateCodec
// =====================================================================================================================
MgStateCodec::MgStateCodec(const MgConfig& cfg, uint32_t page_tokens)
    : cfg_(cfg), geo_(mg_swa_geometry(cfg)), page_tokens_(page_tokens == 0u ? kv_page_tokens : page_tokens) {}

FullLayerKVViews MgStateCodec::pool_views(const SequenceKVState& slot, uint32_t layer) const {
    if (pool_fn_ != nullptr) return pool_fn_(pool_ctx_, slot, layer);
    return get_full_layer_kv_views(*mgr_, slot, layer);
}

bool MgStateCodec::is_snapshot_boundary(int32_t token_id) const noexcept {
    return token_id >= 0 &&
           (token_id == cfg_.eos_token_id || token_id == cfg_.eot_token_id || token_id == cfg_.eom_token_id);
}

MgStateCodec::Layout MgStateCodec::compute_layout(const MgConfig& c, uint32_t page_tokens, uint32_t prompt_len) noexcept {
    Layout L{};
    const uint32_t pt = page_tokens == 0u ? kv_page_tokens : page_tokens;
    const MgSwaGeometry g = mg_swa_geometry(c);
    L.window_rows  = std::min(prompt_len, c.sliding_window);
    L.partial_rows = prompt_len % pt;
    L.base         = prompt_len - L.partial_rows;
    L.swa          = uint64_t(g.num_swa) * 2u * uint64_t(L.window_rows) * g.row_bytes();
    L.pkv          = uint64_t(c.num_full_layers) * 2u * uint64_t(L.partial_rows) * g.row_bytes();
    uint64_t off = 0;
    for (uint32_t i = 0; i < kMgNumSnapshotSections; ++i) {
        L.off[i] = off;
        off = align_up(off + L.size_of(i), kMgSnapshotAlign);
    }
    L.total = std::max<uint64_t>(off, kMgSnapshotAlign);
    return L;
}

void MgStateCodec::describe_snapshot(const Layout& L, uint32_t prompt_len, RecurrentStateSnapshot* snap) {
    const uint32_t tags[kMgNumSnapshotSections] = {kMgTagSwaWindow, kMgTagPartialKv};
    snap->num_sections = kMgNumSnapshotSections;
    for (uint32_t i = 0; i < kMgNumSnapshotSections; ++i) {
        snap->sections[i] = SnapshotSectionDesc{tags[i], 0u, L.off[i], L.size_of(i)};
    }
    snap->prompt_len     = prompt_len;
    snap->family         = ModelFamily::MuseGlimmer;
    snap->layout_version = kMgCodecLayoutVersion;
}

Status MgStateCodec::validate_snapshot(const Layout& L, const RecurrentStateSnapshot& snap, uint32_t resume_len) {
    if (snap.family != ModelFamily::MuseGlimmer) return cerr("restore: foreign snapshot (family)");
    if (snap.layout_version != kMgCodecLayoutVersion) return cerr("restore: foreign snapshot (layout_version)");
    if (snap.prompt_len != resume_len) return cerr("restore: resume_len must equal the snapshot prompt_len");
    if (snap.num_sections != kMgNumSnapshotSections) return cerr("restore: bad section count");
    const uint32_t tags[kMgNumSnapshotSections] = {kMgTagSwaWindow, kMgTagPartialKv};
    for (uint32_t i = 0; i < kMgNumSnapshotSections; ++i) {
        const SnapshotSectionDesc& s = snap.sections[i];
        if (s.tag != tags[i]) return cerr("restore: bad section tag");
        if (s.bytes != L.size_of(i)) return cerr("restore: section size mismatch (geometry changed?)");
        if ((s.offset % kMgSnapshotAlign) != 0u) return cerr("restore: section offset not 16 KiB aligned");
        if (s.bytes > 0u && (snap.payload.ptr == nullptr || s.offset > snap.payload.size ||
                             s.bytes > snap.payload.size - s.offset)) {
            return cerr("restore: section out of payload bounds");
        }
    }
    return Status::Ok();
}

uint64_t MgStateCodec::snapshot_bytes(const SequenceKVState& /*slot*/, uint32_t prompt_len) const noexcept {
    return compute_layout(cfg_, page_tokens_, prompt_len).total;
}

Status MgStateCodec::capture_io(const MgStateIO& io, const SequenceKVState& slot, uint32_t prompt_len,
                                RecurrentStateSnapshot* out) {
    if (out == nullptr || slot.family == nullptr) return cerr("capture: codec/slot not bound");
    const auto* st = dynamic_cast<const MgSlotState*>(slot.family);
    if (st == nullptr) return cerr("capture: slot family state is not MgSlotState");
    if (!same_geometry(st->geo, geo_)) return cerr("capture: slot ring geometry != codec geometry");
    if (prompt_len > st->cursor.seq_len) return cerr("capture: prompt_len beyond committed tokens");
    const Layout L = compute_layout(cfg_, page_tokens_, prompt_len);
    const uint32_t cap = geo_.ring_cap;
    const uint32_t w = L.window_rows;
    if (w > 0u && L.swa > 0u) {
        const uint32_t first_pos = prompt_len - w;
        if (st->cursor.ring_lo > first_pos || uint64_t(st->cursor.hi_written) > uint64_t(first_pos) + cap) {
            return cerr("capture: SWA window of prompt_len is no longer resident in the rings");
        }
    }
    if (L.pkv > 0u && !pool_bound()) return cerr("capture: codec not bound to a KV manager");

    RecurrentStateSnapshot snap;
    MGK_TRY(cache::AlignedBuffer::allocate(L.total, &snap.payload));
    uint8_t* p = snap.payload.ptr;
    std::memset(p, 0, static_cast<size_t>(L.total));  // deterministic padding (snapshots are hashed / written to SSD)

    const uint64_t rb = geo_.row_bytes();
    if (L.swa > 0u) {
        uint8_t* q = p + L.off[0];
        const uint32_t s0 = mg_ring_slot(prompt_len - w, cap);
        const uint32_t first = std::min(w, cap - s0);
        for (uint32_t i = 0; i < geo_.num_swa; ++i) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                const BufferView pl = st->plane(i, kv);
                MGK_TRY(io.d2h(io.ctx, q, pl.slice(uint64_t(s0) * rb, uint64_t(first) * rb), uint64_t(first) * rb));
                if (w > first) {
                    MGK_TRY(io.d2h(io.ctx, q + uint64_t(first) * rb, pl.slice(0, uint64_t(w - first) * rb),
                                   uint64_t(w - first) * rb));
                }
                q += uint64_t(w) * rb;
            }
        }
    }
    if (L.pkv > 0u) {
        const uint32_t pidx = L.base / page_tokens_;
        if (pidx >= slot.full_page_ids.size()) return cerr("capture: partial page not allocated");
        const int32_t pid = slot.full_page_ids[pidx];
        if (pid < 0) return cerr("capture: bad partial page id");
        const uint64_t page_bytes = uint64_t(page_tokens_) * rb;
        const uint64_t run = uint64_t(L.partial_rows) * rb;
        uint8_t* q = p + L.off[1];
        for (uint32_t f = 0; f < cfg_.num_full_layers; ++f) {
            const FullLayerKVViews v = pool_views(slot, f);
            for (const BufferView* plane : {&v.kv_cache_k, &v.kv_cache_v}) {
                if (!plane->valid() || uint64_t(pid + 1) * page_bytes > plane->size) {
                    return cerr("capture: pool plane missing / page out of range");
                }
                MGK_TRY(io.d2h(io.ctx, q, plane->slice(uint64_t(pid) * page_bytes, run), run));
                q += run;
            }
        }
    }
    MGK_TRY(io.sync(io.ctx));
    describe_snapshot(L, prompt_len, &snap);
    *out = std::move(snap);
    return Status::Ok();
}

Status MgStateCodec::restore_io(const MgStateIO& io, SequenceKVState& slot, const RecurrentStateSnapshot& snap,
                                uint32_t resume_len) {
    if (slot.family == nullptr) return cerr("restore: codec/slot not bound");
    auto* st = dynamic_cast<MgSlotState*>(slot.family);
    if (st == nullptr) return cerr("restore: slot family state is not MgSlotState");
    const Layout L = compute_layout(cfg_, page_tokens_, resume_len);
    MGK_TRY(validate_snapshot(L, snap, resume_len));  // nothing is mutated before this passes
    if (!same_geometry(st->geo, geo_)) return cerr("restore: slot ring geometry != codec geometry");
    const uint32_t pidx = L.base / page_tokens_;
    if (L.pkv > 0u) {
        if (!pool_bound()) return cerr("restore: codec not bound to a KV manager");
        if (pidx >= slot.full_page_ids.size() || slot.full_page_ids[pidx] < 0) return cerr("restore: partial page missing");
    }
    const uint8_t* p = snap.payload.ptr;
    const uint64_t rb = geo_.row_bytes();
    const uint32_t cap = geo_.ring_cap;
    const uint32_t w = L.window_rows;
    if (L.swa > 0u) {
        const uint8_t* q = p + snap.sections[0].offset;
        const uint32_t s0 = mg_ring_slot(resume_len - w, cap);
        const uint32_t first = std::min(w, cap - s0);
        for (uint32_t i = 0; i < geo_.num_swa; ++i) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                const BufferView pl = st->plane(i, kv);
                MGK_TRY(io.h2d(io.ctx, pl.slice(uint64_t(s0) * rb, uint64_t(first) * rb), q, uint64_t(first) * rb));
                if (w > first) {
                    MGK_TRY(io.h2d(io.ctx, pl.slice(0, uint64_t(w - first) * rb), q + uint64_t(first) * rb,
                                   uint64_t(w - first) * rb));
                }
                q += uint64_t(w) * rb;
            }
        }
    }
    if (L.pkv > 0u) {
        const int32_t pid = slot.full_page_ids[pidx];
        const uint64_t page_bytes = uint64_t(page_tokens_) * rb;
        const uint64_t run = uint64_t(L.partial_rows) * rb;
        const uint8_t* q = p + snap.sections[1].offset;
        for (uint32_t f = 0; f < cfg_.num_full_layers; ++f) {
            const FullLayerKVViews v = pool_views(slot, f);
            for (const BufferView* plane : {&v.kv_cache_k, &v.kv_cache_v}) {
                if (!plane->valid() || uint64_t(pid + 1) * page_bytes > plane->size) {
                    return cerr("restore: pool plane missing / page out of range");
                }
                MGK_TRY(io.h2d(io.ctx, plane->slice(uint64_t(pid) * page_bytes, run), q, run));
                q += run;
            }
        }
    }
    MGK_TRY(io.sync(io.ctx));  // the snapshot payload may be released right after restore returns
    st->cursor.restored(resume_len, w);
    // `slot.seq_len` / `snapshot_len` stay with the KV manager (it advances them after a successful restore).
    return Status::Ok();
}

Status MgStateCodec::stage_d2h_async(CudaStream& stream, const SequenceKVState& slot, uint32_t prompt_len,
                                     void* dst, uint64_t dst_bytes) const {
    if (dst == nullptr || slot.family == nullptr) return cerr("stage_d2h_async: codec/slot/dst not bound");
    const auto* st = dynamic_cast<const MgSlotState*>(slot.family);
    if (st == nullptr) return cerr("stage_d2h_async: slot family state is not MgSlotState");
    if (!same_geometry(st->geo, geo_)) return cerr("stage_d2h_async: slot ring geometry != codec geometry");
    if (prompt_len > st->cursor.seq_len) return cerr("stage_d2h_async: prompt_len beyond committed tokens");
    const Layout L = compute_layout(cfg_, page_tokens_, prompt_len);
    if (dst_bytes < L.total) return cerr("stage_d2h_async: destination buffer too small");
    const uint32_t cap = geo_.ring_cap;
    const uint32_t w   = L.window_rows;
    if (w > 0u && L.swa > 0u) {
        const uint32_t first_pos = prompt_len - w;
        if (st->cursor.ring_lo > first_pos || uint64_t(st->cursor.hi_written) > uint64_t(first_pos) + cap) {
            return cerr("stage_d2h_async: SWA window of prompt_len is no longer resident in the rings");
        }
    }
    if (L.pkv > 0u && !pool_bound()) return cerr("stage_d2h_async: codec not bound to a KV manager");

    auto*          p  = static_cast<uint8_t*>(dst);
    const uint64_t rb = geo_.row_bytes();
    // Zero only the alignment padding gaps between sections (deterministic checksums, no full-buffer memset).
    if (L.off[1] > L.off[0] + L.swa) {
        std::memset(p + L.off[0] + L.swa, 0, static_cast<size_t>(L.off[1] - (L.off[0] + L.swa)));
    }
    if (L.total > L.off[1] + L.pkv) {
        std::memset(p + L.off[1] + L.pkv, 0, static_cast<size_t>(L.total - (L.off[1] + L.pkv)));
    }

    if (L.swa > 0u) {
        uint8_t*       q     = p + L.off[0];
        const uint32_t s0    = mg_ring_slot(prompt_len - w, cap);
        const uint32_t first = std::min(w, cap - s0);
        for (uint32_t i = 0; i < geo_.num_swa; ++i) {
            for (uint32_t kv = 0; kv < 2u; ++kv) {
                const BufferView pl = st->plane(i, kv);
                MGK_TRY(stream.copy_d2h_async(q, pl.slice(uint64_t(s0) * rb, uint64_t(first) * rb),
                                              uint64_t(first) * rb));
                if (w > first) {
                    MGK_TRY(stream.copy_d2h_async(q + uint64_t(first) * rb, pl.slice(0, uint64_t(w - first) * rb),
                                                  uint64_t(w - first) * rb));
                }
                q += uint64_t(w) * rb;
            }
        }
    }
    if (L.pkv > 0u) {
        const uint32_t pidx = L.base / page_tokens_;
        if (pidx >= slot.full_page_ids.size()) return cerr("stage_d2h_async: partial page not allocated");
        const int32_t pid = slot.full_page_ids[pidx];
        if (pid < 0) return cerr("stage_d2h_async: bad partial page id");
        const uint64_t page_bytes = uint64_t(page_tokens_) * rb;
        const uint64_t run        = uint64_t(L.partial_rows) * rb;
        uint8_t*       q          = p + L.off[1];
        for (uint32_t f = 0; f < cfg_.num_full_layers; ++f) {
            const FullLayerKVViews v = pool_views(slot, f);
            for (const BufferView* plane : {&v.kv_cache_k, &v.kv_cache_v}) {
                if (!plane->valid() || uint64_t(pid + 1) * page_bytes > plane->size) {
                    return cerr("stage_d2h_async: pool plane missing / page out of range");
                }
                MGK_TRY(stream.copy_d2h_async(q, plane->slice(uint64_t(pid) * page_bytes, run), run));
                q += run;
            }
        }
    }
    return Status::Ok();
}

Status MgStateCodec::capture(const SequenceKVState& slot, CudaStream& stream, uint32_t prompt_len,
                             RecurrentStateSnapshot* out) {
    return capture_io(mg_make_stream_io(stream), slot, prompt_len, out);
}

Status MgStateCodec::restore(SequenceKVState& slot, CudaStream& stream, const RecurrentStateSnapshot& snap,
                             uint32_t resume_len) {
    return restore_io(mg_make_stream_io(stream), slot, snap, resume_len);
}

} // namespace stator::muse_glimmer
