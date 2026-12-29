#pragma once

// src/models/nemochonk/nc_weights.hpp — O_DIRECT `.stator` v2 bundle reader & per-rank device weight slab for
// NemoChonk-Nano-95B-A7B-Preview (TP = 1 | 2; supports both pre-sharded and unsharded bundles).
// Pure C++20 (zero CUDA headers).

#include "nc_config.hpp"
#include "nc_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stator::nemochonk {

// ---------------------------------------------------------------------------------------------------------------------
// O_DIRECT bundle reader (host only, zero page-cache double-buffering)
// ---------------------------------------------------------------------------------------------------------------------
struct NcReadStats {
    bool     used_direct_io     = false;
    bool     direct_io_rejected = false;
    uint64_t bytes_read         = 0;
    uint64_t read_calls         = 0;
    uint64_t peak_host_bytes    = 0;
};

class NcBundleReader {
public:
    static Status open(const std::string& path, bool allow_direct_io, std::unique_ptr<NcBundleReader>* out);
    ~NcBundleReader();
    NcBundleReader(const NcBundleReader&) = delete;
    NcBundleReader& operator=(const NcBundleReader&) = delete;

    const BundleInfo&                    info() const noexcept { return info_; }
    const StatorHeader&                  header() const noexcept { return header_; }
    const std::vector<StatorTensorDesc>& descs() const noexcept { return descs_; }
    const StatorTensorDesc*              find(std::string_view name) const noexcept;
    uint64_t                             data_file_offset(const StatorTensorDesc& d) const noexcept;
    uint64_t                             aux_file_offset(const StatorTensorDesc& d) const noexcept;

    Status read(uint64_t file_off, uint64_t len, void* dst);
    const NcReadStats& stats() const noexcept { return stats_; }
    NcReadStats&       stats() noexcept { return stats_; }

private:
    NcBundleReader() = default;
    void drop_cache(uint64_t off, uint64_t len) noexcept;

    std::string                             path_;
    int                                     fd_buf_       = -1;
    int                                     fd_direct_    = -1;
    uint8_t*                                bounce_       = nullptr;
    uint64_t                                bounce_bytes_ = 0;
    StatorHeader                            header_{};
    BundleInfo                              info_;
    std::vector<StatorTensorDesc>           descs_;
    std::unordered_map<std::string, size_t> index_;
    NcReadStats                             stats_;
};

// ---------------------------------------------------------------------------------------------------------------------
// Device-resident per-rank weight views
// ---------------------------------------------------------------------------------------------------------------------
struct NcWideResidualViews {
    BufferView read_logits;       // F32 [num_residuals]
    BufferView write_logits;      // F32 [num_residuals]
    BufferView retention_logits;  // F32 [num_residuals]
};

enum class NcTrunkQuantMode : uint8_t {
    Bf16 = 0,
    Fp8  = 1,
    E32  = 2,
};

struct NcQuantView {
    BufferView q;      // U8 FP8 E4M3FN [N, K]
    BufferView scale;  // F32 [N]
    bool valid() const noexcept { return q.valid() && scale.valid(); }
};

struct NcInt4View {
    BufferView q;      // U8 packed INT4 [N, K / 2] (8 x uint4 per uint32)
    BufferView meta;   // U32 [N, K / 32] (low 16b BF16 scale, bits 16..19 uint4 zp)
    bool valid() const noexcept { return q.valid() && meta.valid(); }
};

struct NcInt2View {
    BufferView q;      // U8 packed INT2 [N, K / 4] (16 x uint2 per uint32)
    BufferView scale;  // F32 [N]
    bool valid() const noexcept { return q.valid() && scale.valid(); }
};

enum NcLin : uint32_t {
    kNcLinGdpWq = 0,
    kNcLinGdpWk,
    kNcLinGdpWv,
    kNcLinGdpWoGate,
    kNcLinGdpWo,
    kNcLinDsaWq,
    kNcLinDsaWk,
    kNcLinDsaWv,
    kNcLinDsaWo,
    kNcLinIdxWqB,
    kNcLinIdxWk,
    kNcLinFfnW1,
    kNcLinFfnW2,
    kNcLinMoeDown,
    kNcLinMoeUp,
    kNcLinSharedW1,
    kNcLinSharedW2,
    kNcLinCount
};

struct NcBlockWeights {
    NcBlockSpec spec;

    // Mixer common
    NcWideResidualViews attn_wr;
    BufferView          attention_norm;  // BF16 [dim]

    // GDP (spec.is_gdp())
    BufferView gdp_wq;                   // BF16 [q_dim_local, dim]
    BufferView gdp_wk;                   // BF16 [k_dim_local, dim]
    BufferView gdp_wv;                   // BF16 [v_dim_local, dim]
    BufferView gdp_wo_gate;              // BF16 [o_dim_local, dim]
    BufferView gdp_w_decay;              // BF16 [nh_local, dim]
    BufferView gdp_w_beta;               // BF16 [nh_local * Hr, dim]
    BufferView gdp_q_conv;               // BF16 [q_dim_local, K]
    BufferView gdp_k_conv;               // BF16 [k_dim_local, K]
    BufferView gdp_v_conv;               // BF16 [v_dim_local, K]
    BufferView gdp_A_log;                // F32  [nh_local]
    BufferView gdp_dt_bias;              // F32  [nh_local]
    BufferView gdp_o_norm;               // BF16 [o_dim_local] or [dv]
    BufferView gdp_wo;                   // BF16 [dim, o_dim_local]

    // DSA (spec.is_dsa())
    BufferView dsa_wq;                   // BF16 [nq_local * hd, dim]
    BufferView dsa_wk;                   // BF16 [hd, dim]
    BufferView dsa_wv;                   // BF16 [hd, dim]
    BufferView dsa_wo;                   // BF16 [dim, nq_local * hd]
    BufferView idx_wq_b;                 // BF16 [ih * ihd, dim]
    BufferView idx_wk;                   // BF16 [ihd, dim]
    BufferView idx_weights_proj;         // BF16 [ih, dim]
    BufferView idx_q_norm_w;             // BF16 [dim]
    BufferView idx_q_norm_b;             // BF16 [dim]
    BufferView idx_k_norm_w;             // BF16 [ihd]
    BufferView idx_k_norm_b;             // BF16 [ihd]

    // FFN common
    NcWideResidualViews ffn_wr;
    BufferView          ffn_norm;        // BF16 [dim]

    // Dense FFN (spec.is_dense())
    BufferView ffn_w1;                   // BF16 [hidden_local, dim]
    BufferView ffn_w2;                   // BF16 [dim, hidden_local]

    // Shortcut Latent MoE (spec.is_moe())
    BufferView moe_reader_logits;        // F32  [num_residuals]
    BufferView moe_pre_norm;             // BF16 [dim]
    BufferView moe_gate;                 // BF16 [E, dim]
    BufferView moe_router_bias;          // F32  [E]
    BufferView moe_down_proj;            // BF16 [latent, dim]
    BufferView moe_expert_norm;          // BF16 [latent]
    BufferView moe_up_proj;              // BF16 [dim, latent]
    BufferView moe_w1_blocks;            // U8   [E, I_local, latent / 2]
    BufferView moe_w1_scales;            // U8   [E, I_local, latent / 32]
    BufferView moe_w2_blocks;            // U8   [E, latent, I_local / 2]
    BufferView moe_w2_scales;            // U8   [E, latent, I_local / 32]
    BufferView shared_w1;                // BF16 [shared_hidden_local, dim]
    BufferView shared_w2;                // BF16 [dim, shared_hidden_local]

    // Optional load-time quantized overlays (populated when trunk_quant != Bf16; corresponding BF16 views stay invalid)
    std::array<NcQuantView, kNcLinCount> q{};
    std::array<NcInt4View, kNcLinCount>  q4{};
};

struct NcMtpWeights {
    bool                 valid = false;
    NcBlockWeights       blk;            // DSA + Shortcut MoE (mtp_layers.0)
    BufferView           norm_e;         // BF16 [dim]
    BufferView           norm_h;         // BF16 [dim]
    BufferView           norm;           // BF16 [dim]
    // mtp_linear column halves:
    //   TP = 1: lin[0] = [dim, dim] cols [0, dim), lin[1] = [dim, dim] cols [dim, 2*dim)
    //   TP = 2: lin[0] = [dim, dim] cols [rank*dim, (rank+1)*dim), lin[1] invalid
    std::array<BufferView, 2>  lin{};
    std::array<NcQuantView, 2> lin_q{};
    std::array<NcInt4View, 2>  lin_q4{};
};

struct NcWeightOptions {
    bool             allow_direct_io      = true;
    bool             load_mtp             = true;
    bool             want_mtp_head_screen = false;
    NcTrunkQuantMode trunk_quant          = NcTrunkQuantMode::Bf16;
};

class NcWeights {
public:
    static Status load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const NcConfig& cfg,
                       const NcWeightOptions& opts, std::unique_ptr<NcWeights>* out);
    ~NcWeights();
    NcWeights(const NcWeights&) = delete;
    NcWeights& operator=(const NcWeights&) = delete;

    BufferView                  embed;           // BF16 [vocab_local, dim]
    BufferView                  output;          // BF16 [vocab_local, dim] (invalid when output_q / output_q4 valid)
    NcQuantView                 output_q;        // optional FP8 lm_head [vocab_local, dim]
    NcInt4View                  output_q4;       // optional INT4-g32 lm_head [vocab_local, dim]
    NcInt2View                  output_q2;       // optional 2-bit MTP draft head screen shadow [vocab_local, dim]
    BufferView                  final_norm;      // BF16 [dim]
    BufferView                  readout_logits;  // F32  [num_residuals]
    std::vector<NcBlockWeights> blocks;
    NcMtpWeights                mtp;

    uint32_t           vocab_begin() const noexcept { return vocab_begin_; }
    uint32_t           vocab_end() const noexcept { return vocab_end_; }
    bool               has_mtp() const noexcept { return mtp.valid; }
    const Hash256&     model_fp() const noexcept { return model_fp_; }
    uint64_t           device_bytes() const noexcept { return slab_.size; }
    uint64_t           max_dequant_bf16_bytes() const noexcept { return max_dequant_bf16_bytes_; }
    NcTrunkQuantMode   trunk_quant() const noexcept { return trunk_quant_; }
    const NcReadStats& read_stats() const noexcept { return stats_; }

private:
    NcWeights() = default;

    CudaBuffer       slab_;
    Hash256          model_fp_{};
    NcReadStats      stats_{};
    uint32_t         vocab_begin_            = 0;
    uint32_t         vocab_end_              = 0;
    uint64_t         max_dequant_bf16_bytes_ = 0;
    NcTrunkQuantMode trunk_quant_            = NcTrunkQuantMode::Bf16;
};

} // namespace stator::nemochonk
