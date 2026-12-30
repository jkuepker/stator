// src/models/nemochonk/nc_state.cpp — Per-rank persistent state pool for NemoChonk.

#include "nc_state.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace stator::nemochonk {

namespace {

Status serr(const std::string& m) { return Status::Err(ErrorCode::InvalidArgument, "nc_state: " + m); }

} // namespace

Status NcStateConfig::validate() const {
    if (num_slots == 0u || num_slots > kNcMaxBatchSeqs) return serr("num_slots must be in [1, 64]");
    if (max_model_len == 0u) return serr("max_model_len must be > 0");
    if (page_tokens == 0u || (page_tokens % 16u) != 0u) return serr("page_tokens must be positive multiple of 16");
    if (num_gdp_layers > 0u && (gdp_heads_local == 0u || gdp_conv_channels == 0u || gdp_conv_kernel < 2u)) {
        return serr("invalid GDP geometry");
    }
    if (num_dsa_layers > 0u && (dsa_kv_heads != 1u || dsa_head_dim == 0u || index_head_dim == 0u)) {
        return serr("invalid DSA geometry");
    }
    if (spec_records_per_slot > kNcMtpMaxDepth) return serr("spec_records_per_slot > 3");
    if (snap_records > 4u) return serr("snap_records > 4");
    return Status::Ok();
}

NcStatePool::~NcStatePool() = default;

Status NcStatePool::create(const NcStateConfig& cfg_in, CudaDevice& dev, CudaStream& stream,
                           std::unique_ptr<NcStatePool>* out) {
    if (out == nullptr) return serr("null out");
    out->reset();
    NcStateConfig cfg = cfg_in;
    Status st = cfg.validate();
    if (!st.ok()) return st;

    const uint64_t pbytes = cfg.page_bytes_all_layers();
    if (cfg.num_pages == 0u && cfg.num_dsa_layers > 0u) {
        const uint64_t max_needed_pages = uint64_t(cfg.num_slots) * cfg.max_pages_per_slot();
        uint64_t budget = cfg.kv_budget_bytes;
        if (budget == 0u) {
            const uint64_t avail = dev.kv_budget_bytes(0u);
            // Default cap: enough for max_needed_pages, bounded by avail / 2 (or at least 1 slot).
            const uint64_t want = max_needed_pages * pbytes;
            budget = std::min<uint64_t>(want, std::max<uint64_t>(pbytes * cfg.max_pages_per_slot(), avail / 2u));
        }
        uint64_t pages = pbytes > 0u ? (budget / pbytes) : 0u;
        pages = std::min<uint64_t>(pages, max_needed_pages);
        if (pages == 0u) pages = 1u;
        cfg.num_pages = static_cast<uint32_t>(pages);
    }

    std::unique_ptr<NcStatePool> p(new NcStatePool());
    p->cfg_ = cfg;

    const uint32_t nrec = cfg.total_records();
    const uint64_t gdp_state_bytes = cfg.gdp_state_record_bytes() * nrec;
    const uint64_t gdp_conv_bytes  = cfg.gdp_conv_record_bytes() * nrec;
    if (gdp_state_bytes > 0u) {
        st = dev.alloc_device(gdp_state_bytes, 256u, &p->gdp_state_);
        if (!st.ok()) return st;
        st = stream.memset_async(p->gdp_state_.view(), 0, gdp_state_bytes);
        if (!st.ok()) return st;
    }
    if (gdp_conv_bytes > 0u) {
        st = dev.alloc_device(gdp_conv_bytes, 256u, &p->gdp_conv_);
        if (!st.ok()) return st;
        st = stream.memset_async(p->gdp_conv_.view(), 0, gdp_conv_bytes);
        if (!st.ok()) return st;
    }

    if (cfg.num_dsa_layers > 0u && cfg.num_pages > 0u) {
        p->k_layer_bytes_  = nc_align256(uint64_t(cfg.num_pages) * cfg.kv_page_layer_bytes());
        p->ik_layer_bytes_ = nc_align256(uint64_t(cfg.num_pages) * cfg.ik_page_layer_bytes());
        p->ks_layer_bytes_ = cfg.kv_fp8 ? nc_align256(uint64_t(cfg.num_pages) * cfg.kv_scale_page_layer_bytes()) : 0u;

        p->k_slab_bytes_  = p->k_layer_bytes_ * cfg.num_dsa_layers;
        p->v_slab_bytes_  = p->k_layer_bytes_ * cfg.num_dsa_layers;
        p->ik_slab_bytes_ = p->ik_layer_bytes_ * cfg.num_dsa_layers;
        p->ks_slab_bytes_ = p->ks_layer_bytes_ * cfg.num_dsa_layers;
        p->vs_slab_bytes_ = p->ks_layer_bytes_ * cfg.num_dsa_layers;
        p->iks_slab_bytes_ = p->ks_layer_bytes_ * cfg.num_dsa_layers;

        p->v_off_   = p->k_slab_bytes_;
        p->ik_off_  = p->v_off_ + p->v_slab_bytes_;
        p->ks_off_  = p->ik_off_ + p->ik_slab_bytes_;
        p->vs_off_  = p->ks_off_ + p->ks_slab_bytes_;
        p->iks_off_ = p->vs_off_ + p->vs_slab_bytes_;
        const uint64_t kv_total = p->iks_off_ + p->iks_slab_bytes_;

        st = dev.alloc_device(kv_total, 256u, &p->kv_);
        if (!st.ok()) return st;
        st = stream.memset_async(p->kv_.view(), 0, kv_total);
        if (!st.ok()) return st;
    }

    const uint64_t pt_bytes =
        nc_align256(uint64_t(cfg.num_slots) * cfg.max_pages_per_slot() * sizeof(int32_t));
    st = dev.alloc_device(pt_bytes, 256u, &p->page_table_);
    if (!st.ok()) return st;
    st = stream.memset_async(p->page_table_.view(), 0xFF, pt_bytes);  // -1 = unmapped
    if (!st.ok()) return st;
    st = stream.synchronize();
    if (!st.ok()) return st;

    p->slots_.resize(cfg.num_slots);
    for (uint32_t s = 0; s < cfg.num_slots; ++s) {
        p->slots_[s].cur_record = static_cast<int32_t>(s);
        p->slots_[s].spec_recs.resize(cfg.spec_records_per_slot);
        for (uint32_t j = 0; j < cfg.spec_records_per_slot; ++j) {
            p->slots_[s].spec_recs[j] = static_cast<int32_t>(cfg.num_slots + s * cfg.spec_records_per_slot + j);
        }
    }
    p->free_pages_.reserve(cfg.num_pages);
    for (uint32_t i = cfg.num_pages; i > 0u; --i) {
        p->free_pages_.push_back(static_cast<int32_t>(i - 1u));
    }

    *out = std::move(p);
    return Status::Ok();
}

Status NcStatePool::allocate_slot(uint32_t slot) {
    if (slot >= cfg_.num_slots) return serr("slot out of range");
    SlotHost& s = slots_[slot];
    if (s.active) return Status::Err(ErrorCode::Busy, "nc_state: slot already active");
    s.active      = true;
    s.state_valid = false;
    s.seq_len     = 0;
    s.pages.clear();
    return Status::Ok();
}

Status NcStatePool::acquire_any_slot(uint32_t* out_slot) {
    if (out_slot == nullptr) return serr("null out_slot");
    for (uint32_t s = 0; s < cfg_.num_slots; ++s) {
        if (!slots_[s].active) {
            Status st = allocate_slot(s);
            if (!st.ok()) return st;
            *out_slot = s;
            return Status::Ok();
        }
    }
    return Status::Err(ErrorCode::Busy, "nc_state: all slots busy");
}

void NcStatePool::free_slot(uint32_t slot) noexcept {
    if (slot >= cfg_.num_slots) return;
    SlotHost& s = slots_[slot];
    for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) {
        free_pages_.push_back(*it);
    }
    s.pages.clear();
    s.active      = false;
    s.state_valid = false;
    s.seq_len     = 0;
}

Status NcStatePool::reset_slot(uint32_t slot) {
    if (slot >= cfg_.num_slots) return serr("slot out of range");
    SlotHost& s = slots_[slot];
    for (auto it = s.pages.rbegin(); it != s.pages.rend(); ++it) {
        free_pages_.push_back(*it);
    }
    s.pages.clear();
    s.state_valid = false;
    s.seq_len     = 0;
    return Status::Ok();
}

bool NcStatePool::slot_active(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].active;
}

uint32_t NcStatePool::seq_len(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots ? slots_[slot].seq_len : 0u;
}

bool NcStatePool::state_valid(uint32_t slot) const noexcept {
    return slot < cfg_.num_slots && slots_[slot].state_valid;
}

uint32_t NcStatePool::active_slots() const noexcept {
    uint32_t n = 0;
    for (const auto& s : slots_) n += s.active ? 1u : 0u;
    return n;
}

Status NcStatePool::ensure_capacity(uint32_t slot, uint32_t target_len, CudaStream& stream) {
    if (slot >= cfg_.num_slots || !slots_[slot].active) return serr("ensure_capacity: inactive slot");
    if (target_len > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "nc_state: target_len exceeds max_model_len");
    }
    if (cfg_.num_dsa_layers == 0u || target_len == 0u) return Status::Ok();
    SlotHost& s = slots_[slot];
    const uint32_t need_pages = (target_len + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    if (need_pages <= s.pages.size()) return Status::Ok();
    const uint32_t add = need_pages - static_cast<uint32_t>(s.pages.size());
    if (add > free_pages_.size()) {
        return Status::Err(ErrorCode::OutOfMemory, "nc_state: KV page pool exhausted");
    }
    const uint32_t old_n = static_cast<uint32_t>(s.pages.size());
    for (uint32_t i = 0; i < add; ++i) {
        s.pages.push_back(free_pages_.back());
        free_pages_.pop_back();
    }
    const uint64_t row_off = (uint64_t(slot) * cfg_.max_pages_per_slot() + old_n) * sizeof(int32_t);
    Status st = stream.copy_h2d_async(page_table_.view(row_off, uint64_t(add) * sizeof(int32_t)),
                                      s.pages.data() + old_n, uint64_t(add) * sizeof(int32_t));
    if (!st.ok()) return st;
    return stream.synchronize();
}

int32_t NcStatePool::state_in_record(uint32_t slot) const noexcept {
    if (slot >= cfg_.num_slots || !slots_[slot].state_valid) return -1;
    return slots_[slot].cur_record;
}

int32_t NcStatePool::current_record(uint32_t slot) const noexcept {
    if (slot >= cfg_.num_slots) return -1;
    return slots_[slot].cur_record;
}

int32_t NcStatePool::spec_record(uint32_t slot, uint32_t j) const noexcept {
    if (slot >= cfg_.num_slots || j >= slots_[slot].spec_recs.size()) return -1;
    return slots_[slot].spec_recs[j];
}

int32_t NcStatePool::snap_record(uint32_t j) const noexcept {
    if (j >= cfg_.snap_records) return -1;
    return static_cast<int32_t>(cfg_.num_slots * (1u + cfg_.spec_records_per_slot) + j);
}

void NcStatePool::commit_tokens(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= cfg_.num_slots) return;
    slots_[slot].seq_len     = new_len;
    slots_[slot].state_valid = new_len > 0u;
}

void NcStatePool::truncate(uint32_t slot, uint32_t new_len) noexcept {
    if (slot >= cfg_.num_slots) return;
    if (new_len < slots_[slot].seq_len) slots_[slot].seq_len = new_len;
    if (new_len == 0u) slots_[slot].state_valid = false;
}

void NcStatePool::accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept {
    if (slot >= cfg_.num_slots || accepted_rows == 0u) return;
    SlotHost& s = slots_[slot];
    // Row 0 wrote to cur_record; row r >= 1 wrote to spec_recs[r - 1].
    if (accepted_rows >= 2u) {
        const uint32_t idx = accepted_rows - 2u;
        if (idx < s.spec_recs.size()) {
            std::swap(s.cur_record, s.spec_recs[idx]);
        }
    }
    s.seq_len     = new_len;
    s.state_valid = new_len > 0u;
}

uint64_t NcStatePool::prefix_snapshot_bytes(uint32_t prefix_tokens) const noexcept {
    if (prefix_tokens == 0u || cfg_.page_tokens == 0u || (prefix_tokens % cfg_.page_tokens) != 0u) return 0u;
    const uint64_t n_pages = prefix_tokens / cfg_.page_tokens;
    return cfg_.gdp_state_record_bytes() + cfg_.gdp_conv_record_bytes() + n_pages * cfg_.page_bytes_all_layers();
}

Status NcStatePool::export_prefix(uint32_t slot, uint32_t prefix_tokens, CudaStream& stream,
                                  std::span<uint8_t> out) const {
    if (slot >= cfg_.num_slots || !slots_[slot].active || !slots_[slot].state_valid) {
        return serr("export_prefix: slot inactive or state invalid");
    }
    if (slots_[slot].seq_len != prefix_tokens) {
        return serr("export_prefix: slot seq_len must match prefix_tokens for recurrent state snapshot");
    }
    return export_prefix_from_record(slot, prefix_tokens, slots_[slot].cur_record, stream, out);
}

Status NcStatePool::export_prefix_from_record(uint32_t slot, uint32_t prefix_tokens, int32_t gdp_record,
                                              CudaStream& stream, std::span<uint8_t> out) const {
    if (slot >= cfg_.num_slots || !slots_[slot].active || !slots_[slot].state_valid) {
        return serr("export_prefix: slot inactive or state invalid");
    }
    if (prefix_tokens == 0u || (prefix_tokens % cfg_.page_tokens) != 0u) {
        return serr("export_prefix: prefix_tokens must be a positive multiple of page_tokens");
    }
    if (gdp_record < 0 || static_cast<uint32_t>(gdp_record) >= cfg_.total_records()) {
        return serr("export_prefix: gdp_record out of range");
    }
    const SlotHost& s = slots_[slot];
    if (s.seq_len < prefix_tokens) {
        return serr("export_prefix: slot seq_len smaller than prefix_tokens");
    }
    const uint32_t n_pages = prefix_tokens / cfg_.page_tokens;
    if (cfg_.num_dsa_layers > 0u && s.pages.size() < n_pages) {
        return serr("export_prefix: insufficient allocated KV pages on slot");
    }
    const uint64_t total = prefix_snapshot_bytes(prefix_tokens);
    if (out.size() != total) return serr("export_prefix: output buffer size mismatch");

    uint8_t*       dst       = out.data();
    uint64_t       off       = 0u;
    const uint64_t gdp_s_len = cfg_.gdp_state_record_bytes();
    const uint64_t gdp_c_len = cfg_.gdp_conv_record_bytes();
    const uint32_t cur       = static_cast<uint32_t>(gdp_record);

    if (gdp_s_len > 0u) {
        Status st = stream.copy_d2h_async(dst + off, gdp_state_.view(uint64_t(cur) * gdp_s_len, gdp_s_len), gdp_s_len);
        if (!st.ok()) return st;
        off += gdp_s_len;
    }
    if (gdp_c_len > 0u) {
        Status st = stream.copy_d2h_async(dst + off, gdp_conv_.view(uint64_t(cur) * gdp_c_len, gdp_c_len), gdp_c_len);
        if (!st.ok()) return st;
        off += gdp_c_len;
    }

    if (cfg_.num_dsa_layers > 0u && n_pages > 0u) {
        const uint64_t kv_pb = cfg_.kv_page_layer_bytes();
        const uint64_t ik_pb = cfg_.ik_page_layer_bytes();
        const uint64_t sc_pb = cfg_.kv_scale_page_layer_bytes();
        for (uint32_t d = 0; d < cfg_.num_dsa_layers; ++d) {
            const uint64_t k_base  = uint64_t(d) * k_layer_bytes_;
            const uint64_t v_base  = v_off_ + uint64_t(d) * k_layer_bytes_;
            const uint64_t ik_base = ik_off_ + uint64_t(d) * ik_layer_bytes_;
            const uint64_t ks_base = ks_off_ + uint64_t(d) * ks_layer_bytes_;
            const uint64_t vs_base = vs_off_ + uint64_t(d) * ks_layer_bytes_;
            const uint64_t is_base = iks_off_ + uint64_t(d) * ks_layer_bytes_;
            for (uint32_t p = 0; p < n_pages; ++p) {
                const uint64_t pid = static_cast<uint64_t>(static_cast<uint32_t>(s.pages[p]));
                Status st = stream.copy_d2h_async(dst + off, kv_.view(k_base + pid * kv_pb, kv_pb), kv_pb);
                if (!st.ok()) return st;
                off += kv_pb;
                st = stream.copy_d2h_async(dst + off, kv_.view(v_base + pid * kv_pb, kv_pb), kv_pb);
                if (!st.ok()) return st;
                off += kv_pb;
                st = stream.copy_d2h_async(dst + off, kv_.view(ik_base + pid * ik_pb, ik_pb), ik_pb);
                if (!st.ok()) return st;
                off += ik_pb;
                if (cfg_.kv_fp8 && sc_pb > 0u) {
                    st = stream.copy_d2h_async(dst + off, kv_.view(ks_base + pid * sc_pb, sc_pb), sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                    st = stream.copy_d2h_async(dst + off, kv_.view(vs_base + pid * sc_pb, sc_pb), sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                    st = stream.copy_d2h_async(dst + off, kv_.view(is_base + pid * sc_pb, sc_pb), sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                }
            }
        }
    }

    return stream.synchronize();
}

Status NcStatePool::import_prefix(uint32_t slot, uint32_t prefix_tokens, CudaStream& stream,
                                  std::span<const uint8_t> data) {
    if (slot >= cfg_.num_slots || !slots_[slot].active) return serr("import_prefix: inactive slot");
    if (prefix_tokens == 0u || (prefix_tokens % cfg_.page_tokens) != 0u) {
        return serr("import_prefix: prefix_tokens must be a positive multiple of page_tokens");
    }
    if (prefix_tokens > cfg_.max_model_len) {
        return Status::Err(ErrorCode::ContextOverflow, "nc_state: import_prefix exceeds max_model_len");
    }
    const uint64_t total = prefix_snapshot_bytes(prefix_tokens);
    if (data.size() != total) return serr("import_prefix: input buffer size mismatch");

    Status st = reset_slot(slot);
    if (!st.ok()) return st;
    st = ensure_capacity(slot, prefix_tokens, stream);
    if (!st.ok()) return st;

    const SlotHost& s        = slots_[slot];
    const uint8_t*  src      = data.data();
    uint64_t        off      = 0u;
    const uint64_t gdp_s_len = cfg_.gdp_state_record_bytes();
    const uint64_t gdp_c_len = cfg_.gdp_conv_record_bytes();
    const uint32_t cur       = static_cast<uint32_t>(s.cur_record);
    const uint32_t n_pages   = prefix_tokens / cfg_.page_tokens;

    if (gdp_s_len > 0u) {
        st = stream.copy_h2d_async(gdp_state_.view(uint64_t(cur) * gdp_s_len, gdp_s_len), src + off, gdp_s_len);
        if (!st.ok()) return st;
        off += gdp_s_len;
    }
    if (gdp_c_len > 0u) {
        st = stream.copy_h2d_async(gdp_conv_.view(uint64_t(cur) * gdp_c_len, gdp_c_len), src + off, gdp_c_len);
        if (!st.ok()) return st;
        off += gdp_c_len;
    }

    if (cfg_.num_dsa_layers > 0u && n_pages > 0u) {
        const uint64_t kv_pb = cfg_.kv_page_layer_bytes();
        const uint64_t ik_pb = cfg_.ik_page_layer_bytes();
        const uint64_t sc_pb = cfg_.kv_scale_page_layer_bytes();
        for (uint32_t d = 0; d < cfg_.num_dsa_layers; ++d) {
            const uint64_t k_base  = uint64_t(d) * k_layer_bytes_;
            const uint64_t v_base  = v_off_ + uint64_t(d) * k_layer_bytes_;
            const uint64_t ik_base = ik_off_ + uint64_t(d) * ik_layer_bytes_;
            const uint64_t ks_base = ks_off_ + uint64_t(d) * ks_layer_bytes_;
            const uint64_t vs_base = vs_off_ + uint64_t(d) * ks_layer_bytes_;
            const uint64_t is_base = iks_off_ + uint64_t(d) * ks_layer_bytes_;
            for (uint32_t p = 0; p < n_pages; ++p) {
                const uint64_t pid = static_cast<uint64_t>(static_cast<uint32_t>(s.pages[p]));
                st = stream.copy_h2d_async(kv_.view(k_base + pid * kv_pb, kv_pb), src + off, kv_pb);
                if (!st.ok()) return st;
                off += kv_pb;
                st = stream.copy_h2d_async(kv_.view(v_base + pid * kv_pb, kv_pb), src + off, kv_pb);
                if (!st.ok()) return st;
                off += kv_pb;
                st = stream.copy_h2d_async(kv_.view(ik_base + pid * ik_pb, ik_pb), src + off, ik_pb);
                if (!st.ok()) return st;
                off += ik_pb;
                if (cfg_.kv_fp8 && sc_pb > 0u) {
                    st = stream.copy_h2d_async(kv_.view(ks_base + pid * sc_pb, sc_pb), src + off, sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                    st = stream.copy_h2d_async(kv_.view(vs_base + pid * sc_pb, sc_pb), src + off, sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                    st = stream.copy_h2d_async(kv_.view(is_base + pid * sc_pb, sc_pb), src + off, sc_pb);
                    if (!st.ok()) return st;
                    off += sc_pb;
                }
            }
        }
    }

    st = stream.synchronize();
    if (!st.ok()) return st;
    commit_tokens(slot, prefix_tokens);
    return Status::Ok();
}

NcRecordView NcStatePool::gdp_state(uint32_t gdp_ordinal) const noexcept {
    if (!gdp_state_.valid() || gdp_ordinal >= cfg_.num_gdp_layers) return {};
    const uint64_t off    = uint64_t(gdp_ordinal) * cfg_.gdp_state_layer_bytes();
    const uint64_t stride = cfg_.gdp_state_record_bytes();
    return NcRecordView{gdp_state_.view(off, gdp_state_.size - off), stride};
}

NcRecordView NcStatePool::gdp_conv(uint32_t gdp_ordinal) const noexcept {
    if (!gdp_conv_.valid() || gdp_ordinal >= cfg_.num_gdp_layers) return {};
    const uint64_t off    = uint64_t(gdp_ordinal) * cfg_.gdp_conv_layer_bytes();
    const uint64_t stride = cfg_.gdp_conv_record_bytes();
    return NcRecordView{gdp_conv_.view(off, gdp_conv_.size - off), stride};
}

NcDsaCacheView NcStatePool::dsa_cache(uint32_t dsa_ordinal) const noexcept {
    NcDsaCacheView v{};
    if (!kv_.valid() || dsa_ordinal >= cfg_.num_dsa_layers) return v;
    v.k                  = kv_.view(uint64_t(dsa_ordinal) * k_layer_bytes_, k_layer_bytes_);
    v.v                  = kv_.view(v_off_ + uint64_t(dsa_ordinal) * k_layer_bytes_, k_layer_bytes_);
    v.ik                 = kv_.view(ik_off_ + uint64_t(dsa_ordinal) * ik_layer_bytes_, ik_layer_bytes_);
    if (cfg_.kv_fp8) {
        v.ks  = kv_.view(ks_off_ + uint64_t(dsa_ordinal) * ks_layer_bytes_, ks_layer_bytes_);
        v.vs  = kv_.view(vs_off_ + uint64_t(dsa_ordinal) * ks_layer_bytes_, ks_layer_bytes_);
        v.iks = kv_.view(iks_off_ + uint64_t(dsa_ordinal) * ks_layer_bytes_, ks_layer_bytes_);
    }
    v.fp8                = cfg_.kv_fp8;
    v.page_table         = page_table_.view();
    v.page_tokens        = cfg_.page_tokens;
    v.max_pages_per_slot = cfg_.max_pages_per_slot();
    v.num_pages          = cfg_.num_pages;
    return v;
}

NcStateMetrics NcStatePool::metrics() const noexcept {
    NcStateMetrics m{};
    m.num_slots          = cfg_.num_slots;
    m.slots_active       = active_slots();
    m.total_records      = cfg_.total_records();
    m.gdp_state_bytes    = gdp_state_.size;
    m.gdp_conv_bytes     = gdp_conv_.size;
    m.kv_bytes           = kv_.size;
    m.page_table_bytes   = page_table_.size;
    m.total_bytes        = gdp_state_.size + gdp_conv_.size + kv_.size + page_table_.size;
    m.page_tokens        = cfg_.page_tokens;
    m.num_pages          = cfg_.num_pages;
    m.free_pages         = free_pages();
    m.kv_capacity_tokens = uint64_t(cfg_.num_pages) * cfg_.page_tokens;
    return m;
}

} // namespace stator::nemochonk
