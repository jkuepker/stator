#pragma once

// src/models/nemochonk/nc_state.hpp — Per-rank persistent state pool for NemoChonk (GDP recurrent records +
// paged DSA KV/IK slabs + O(1) MTP spec verify record swap + prefix export/import).
// Pure C++20 (zero CUDA headers). Zero runtime allocations after create().

#include "nc_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace stator::nemochonk {

constexpr uint64_t nc_align256(uint64_t b) noexcept { return (b + 255u) & ~uint64_t(255u); }

struct NcStateConfig {
    uint32_t num_slots             = 16;
    uint32_t max_model_len         = 65536;
    uint32_t page_tokens           = kNcKvPageTokens;
    uint32_t num_pages             = 0;  // > 0: explicit physical pages
    uint64_t kv_budget_bytes       = 0;  // > 0 when num_pages == 0
    uint32_t spec_records_per_slot = 0;  // mtp_depth (0 when MTP off; 1..3 when MTP on)
    uint32_t snap_records          = 0;  // shared mid-chunk prefix snapshot records (0..2; avoids splitting 4K chunks)
    bool     kv_fp8                = false;

    // Geometry (TP-local for GDP, replicated for DSA MQA)
    uint32_t num_gdp_layers    = 0;
    uint32_t gdp_heads_local   = 0;
    uint32_t gdp_conv_channels = 0;
    uint32_t gdp_conv_kernel   = kGdpConvKernel;
    uint32_t num_dsa_layers    = 0;  // trunk DSA layers (+1 if MTP enabled)
    uint32_t dsa_kv_heads      = 1;
    uint32_t dsa_head_dim      = kDsaHeadDim;
    uint32_t index_head_dim    = kDsaIndexHeadDim;

    Status validate() const;

    uint32_t max_pages_per_slot() const noexcept { return (max_model_len + page_tokens - 1u) / page_tokens; }
    uint32_t conv_history() const noexcept { return gdp_conv_kernel > 0u ? gdp_conv_kernel - 1u : 0u; }
    uint32_t total_records() const noexcept { return num_slots * (1u + spec_records_per_slot) + snap_records; }

    uint64_t gdp_state_layer_bytes() const noexcept {
        return nc_align256(uint64_t(gdp_heads_local) * kGdpVHeadDim * kGdpQkHeadDim * 4u);
    }
    uint64_t gdp_conv_layer_bytes() const noexcept {
        return nc_align256(uint64_t(conv_history()) * gdp_conv_channels * 2u);
    }
    uint64_t gdp_state_record_bytes() const noexcept { return gdp_state_layer_bytes() * num_gdp_layers; }
    uint64_t gdp_conv_record_bytes() const noexcept { return gdp_conv_layer_bytes() * num_gdp_layers; }

    uint64_t kv_elem_bytes() const noexcept { return kv_fp8 ? 1u : 2u; }
    uint64_t kv_page_layer_bytes() const noexcept {
        return uint64_t(page_tokens) * dsa_kv_heads * dsa_head_dim * kv_elem_bytes();
    }
    uint64_t ik_page_layer_bytes() const noexcept {
        return uint64_t(page_tokens) * index_head_dim * kv_elem_bytes();
    }
    uint64_t kv_scale_page_layer_bytes() const noexcept { return kv_fp8 ? uint64_t(page_tokens) * 4u : 0u; }
    uint64_t page_bytes_all_layers() const noexcept {
        return (2u * kv_page_layer_bytes() + ik_page_layer_bytes() + 3u * kv_scale_page_layer_bytes()) *
               num_dsa_layers;
    }
};

struct NcRecordView {
    BufferView layer0;
    uint64_t   record_stride = 0;
};

struct NcDsaCacheView {
    BufferView k;
    BufferView v;
    BufferView ik;
    BufferView ks, vs, iks;  // FP8 only
    bool       fp8                = false;
    BufferView page_table;   // I32 [num_slots][max_pages_per_slot]
    uint32_t   page_tokens        = kNcKvPageTokens;
    uint32_t   max_pages_per_slot = 0;
    uint32_t   num_pages          = 0;
};

struct NcStateMetrics {
    uint32_t num_slots            = 0;
    uint32_t slots_active         = 0;
    uint32_t total_records        = 0;
    uint64_t gdp_state_bytes      = 0;
    uint64_t gdp_conv_bytes       = 0;
    uint64_t kv_bytes             = 0;
    uint64_t page_table_bytes     = 0;
    uint64_t total_bytes          = 0;
    uint32_t page_tokens          = 0;
    uint32_t num_pages            = 0;
    uint32_t free_pages           = 0;
    uint64_t kv_capacity_tokens   = 0;
};

class NcStatePool final {
public:
    static Status create(const NcStateConfig& cfg, CudaDevice& dev, CudaStream& stream,
                         std::unique_ptr<NcStatePool>* out);
    ~NcStatePool();
    NcStatePool(const NcStatePool&) = delete;
    NcStatePool& operator=(const NcStatePool&) = delete;

    const NcStateConfig& config() const noexcept { return cfg_; }
    uint32_t             num_slots() const noexcept { return cfg_.num_slots; }

    // Slot lifecycle
    Status   allocate_slot(uint32_t slot);
    Status   acquire_any_slot(uint32_t* out_slot);
    void     free_slot(uint32_t slot) noexcept;
    Status   reset_slot(uint32_t slot);
    bool     slot_active(uint32_t slot) const noexcept;
    uint32_t seq_len(uint32_t slot) const noexcept;
    bool     state_valid(uint32_t slot) const noexcept;
    uint32_t active_slots() const noexcept;

    // KV pages
    Status   ensure_capacity(uint32_t slot, uint32_t target_len, CudaStream& stream);
    uint32_t free_pages() const noexcept { return static_cast<uint32_t>(free_pages_.size()); }
    uint32_t num_pages() const noexcept { return cfg_.num_pages; }

    // Recurrent records
    int32_t state_in_record(uint32_t slot) const noexcept;
    int32_t current_record(uint32_t slot) const noexcept;
    int32_t spec_record(uint32_t slot, uint32_t j) const noexcept;
    int32_t snap_record(uint32_t j) const noexcept;
    void    commit_tokens(uint32_t slot, uint32_t new_len) noexcept;
    void    truncate(uint32_t slot, uint32_t new_len) noexcept;
    void    accept_spec(uint32_t slot, uint32_t new_len, uint32_t accepted_rows) noexcept;

    // Page-aligned prefix snapshot export / import (GDP recurrent state + GDP conv history + paged DSA KV/IK slabs)
    uint64_t prefix_snapshot_bytes(uint32_t prefix_tokens) const noexcept;
    Status   export_prefix(uint32_t slot, uint32_t prefix_tokens, CudaStream& stream, std::span<uint8_t> out) const;
    Status   export_prefix_from_record(uint32_t slot, uint32_t prefix_tokens, int32_t gdp_record, CudaStream& stream,
                                       std::span<uint8_t> out) const;
    Status   import_prefix(uint32_t slot, uint32_t prefix_tokens, CudaStream& stream, std::span<const uint8_t> data);

    // Kernel views
    NcRecordView   gdp_state(uint32_t gdp_ordinal) const noexcept;
    NcRecordView   gdp_conv(uint32_t gdp_ordinal) const noexcept;
    NcDsaCacheView dsa_cache(uint32_t dsa_ordinal) const noexcept;
    BufferView     page_table() const noexcept { return page_table_.view(); }

    NcStateMetrics metrics() const noexcept;

private:
    NcStatePool() = default;

    struct SlotHost {
        bool                 active      = false;
        bool                 state_valid = false;
        uint32_t             seq_len     = 0;
        int32_t              cur_record  = 0;
        std::vector<int32_t> spec_recs;
        std::vector<int32_t> pages;
    };

    NcStateConfig         cfg_;
    CudaBuffer            gdp_state_;
    CudaBuffer            gdp_conv_;
    CudaBuffer            kv_;
    CudaBuffer            page_table_;
    uint64_t              k_slab_bytes_     = 0;
    uint64_t              v_slab_bytes_     = 0;
    uint64_t              ik_slab_bytes_    = 0;
    uint64_t              ks_slab_bytes_    = 0;
    uint64_t              vs_slab_bytes_    = 0;
    uint64_t              iks_slab_bytes_   = 0;
    uint64_t              k_layer_bytes_    = 0;
    uint64_t              ik_layer_bytes_   = 0;
    uint64_t              ks_layer_bytes_   = 0;
    uint64_t              v_off_            = 0;
    uint64_t              ik_off_           = 0;
    uint64_t              ks_off_           = 0;
    uint64_t              vs_off_           = 0;
    uint64_t              iks_off_          = 0;
    std::vector<SlotHost> slots_;
    std::vector<int32_t>  free_pages_;
};

} // namespace stator::nemochonk
