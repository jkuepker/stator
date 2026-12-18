#pragma once

// src/models/muse_glimmer/mg_weights.hpp — Muse-Glimmer `.stator` v2 bundle -> per-rank POD device views (TP = 1 | 2).
//
// ---- Residency (AGENTS.md §2.3) -----------------------------------------------------------------------------------------
// `MgBundleReader` reads the header / descriptor table with pread and every tensor span through an O_DIRECT aligned
// bounce buffer (buffered pread + posix_fadvise(POSIX_FADV_DONTNEED) fallback when the filesystem rejects O_DIRECT;
// F_NOCACHE on macOS), so the page cache never keeps a second copy of the weights. Each tensor is read ONLY for the
// rank's shard (row-sharded tensors: one contiguous span; column-sharded tensors: whole-row chunks gathered on the host),
// copied into ONE consolidated device slab, and its host temporary is freed right after the H2D copy completes
// (host peak = the largest rank-local tensor, ~0.8 GB for the replicated embedding).
//
// ---- Bundle tensor-name contract (verified against mg-packer in Phase 2) -------------------------------------------------
// Stem S is looked up as P + S + ".weight" (then P + S) for P in {"", "model.language_model.", "model.",
// "language_model.model.", "language_model."}:
//   embed_tokens                     NVFP4_G16 [V, D]          replicated (gathered row-wise by token id)
//   lm_head                          NVFP4_G16 [V, D]          vocab-sharded rows [rank * V/tp, (rank + 1) * V/tp)
//   norm                             BF16 [D]                  replicated (standard RMSNorm x * w)
//   layers.{l}.{input,post_attention,pre_feedforward,post_feedforward}_layernorm   BF16 [D] replicated (x * (1 + w))
//   layers.{l}.self_attn.{q,gate}_proj   NVFP4 [Hq*Dh, D]      column-parallel: rows split (Hq/tp heads per rank)
//   layers.{l}.self_attn.{k,v}_proj      NVFP4 [Hkv*Dh, D]     column-parallel: rows split (Hkv/tp heads per rank)
//   layers.{l}.self_attn.o_proj          NVFP4 [D, Hq*Dh]      row-parallel: K split (K_local = Hq*Dh/tp), AllReduce
//   layers.{l}.mlp.{gate,up}_proj        NVFP4 [I, D]          column-parallel: rows split (I/tp)
//   layers.{l}.mlp.down_proj             NVFP4 [D, I]          row-parallel: K split (K_local = I/tp), AllReduce
// NVFP4 tensor = main descriptor (dtype FP4_E2M1_PACKED shape [N, K] or [1, N, K], or U8 shape [N, K/2];
// byte_length N*K/2) + E4M3 block scales [N, K/16] taken from (in order) the descriptor aux region (`aux_bytes` ==
// N*K/16, or the qwen4 layout `scales | zero pad to 16 B | F32 weight_scale_2`), or a companion tensor
// "<S>.weight_scale". The F32 tensor scale (`weight_scale_2`) comes from the aux trailer when present, else from
// `StatorTensorDesc::scalar_scale` (non-zero), else from a companion "<S>.weight_scale_2" tensor. Optional W4A4
// activation scales come from MgConfig::input_scales or a companion "<S>.input_scale" tensor.
// Scales laid out with kLayoutCutlassNvfp4ScaleSwizzle are accepted only when no slicing is needed (TP = 1).
//
// ---- Device layout of one NVFP4 view (each region 256 B aligned inside the slab) -----------------------------------------
//   data U8 [n, k/2] | scales U8 E4M3 [n, k/16] linear | zero pad to 16 B | F32 scale2
// i.e. `scales` and `scale2_dev` are adjacent exactly like the qwen4 `.stator` NVFP4 aux layout.
//
// Pure C++ header (no <cuda_runtime.h>).

#include "mg_config.hpp"
#include "mg_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stator::muse_glimmer {

// ---------------------------------------------------------------------------------------------------------------------
// Sharding (pure host math)
// ---------------------------------------------------------------------------------------------------------------------
enum class MgShard : uint8_t {
    Replicated = 0,
    Rows       = 1,  // column-parallel linear: output rows N split
    Cols       = 2,  // row-parallel linear: input columns K split (partial sums AllReduced)
    Vocab      = 3,  // lm_head: token-id rows split (same byte math as Rows)
};

struct MgShardRange {
    uint64_t row0 = 0, rows = 0;  // logical rows [row0, row0 + rows)
    uint64_t col0 = 0, cols = 0;  // logical K columns [col0, col0 + cols)
};

// Rank `rank` of `tp`: Replicated {0, n, 0, k}; Rows / Vocab {rank * n/tp, n/tp, 0, k}; Cols {0, n, rank * k/tp, k/tp}.
MgShardRange mg_shard_range(MgShard s, uint64_t n, uint64_t k, uint32_t tp, uint32_t rank) noexcept;

// Can [n, k] NVFP4 be sharded `s` over `tp` ranks with whole packed bytes / whole 16-element scale groups per rank?
// Rows / Vocab: n % tp == 0. Cols: k % tp == 0 and (k / tp) % 16 == 0. All: k % 16 == 0.
Status mg_check_shardable(MgShard s, uint64_t n, uint64_t k, uint32_t tp);

// Host NVFP4 tensor (logical [n, k]): packed data [n, k/2], E4M3 scales [n, k/16], tensor scale, optional input scale.
struct MgHostNvfp4 {
    std::vector<uint8_t> data;
    std::vector<uint8_t> scales;
    float    scale2      = 1.0f;
    float    input_scale = 0.0f;
    uint32_t n = 0, k = 0;
    bool     scales_swizzled = false;
    bool consistent() const noexcept {
        return n > 0 && k > 0 && (k % kNvfp4Group) == 0 && data.size() == nvfp4_data_bytes(n, k) &&
               scales.size() == nvfp4_scale_bytes(n, k);
    }
};

// Gather the logical block `r` of `full` (consistent, [n, k]) into `out` (scale2 / input_scale copied).
Status mg_slice_nvfp4_host(const MgHostNvfp4& full, const MgShardRange& r, MgHostNvfp4* out);

// Copy `nbytes` starting at byte column `byte0` of each of `rows` rows (stride `src_row_bytes`) into a dense dst.
void mg_gather_byte_cols(const uint8_t* src, uint64_t rows, uint64_t src_row_bytes, uint64_t byte0, uint64_t nbytes,
                         uint8_t* dst) noexcept;

// ModelOpt NVFP4 decoding (contract §2): E2M1 LUT {0, .5, 1, 1.5, 2, 3, 4, 6, -0, ..., -6}, low nibble = even k.
float mg_e2m1_value(uint8_t nibble) noexcept;
float mg_e4m3_to_f32(uint8_t b) noexcept;  // float8_e4m3fn (no inf; 0x7F / 0xFF = NaN)
// w[r, c] = e2m1 * e4m3(scale[r, c / 16]) * scale2, out = F32 [n, k].
void mg_dequant_nvfp4_host(const MgHostNvfp4& t, std::vector<float>* out);

// ---------------------------------------------------------------------------------------------------------------------
// Synthetic full-model host weights (tests)
// ---------------------------------------------------------------------------------------------------------------------
struct MgHostLayer {
    std::vector<uint16_t> input_norm, post_attn_norm, pre_ff_norm, post_ff_norm;  // BF16 [D]
    MgHostNvfp4 q, k, v, gate, o;                                                 // self_attn.{q,k,v,gate,o}_proj
    MgHostNvfp4 mlp_gate, mlp_up, mlp_down;
};

struct MgHostWeights {
    MgHostNvfp4              embed;       // [V, D]
    MgHostNvfp4              lm_head;     // [V, D]
    std::vector<uint16_t>    final_norm;  // BF16 [D]
    std::vector<MgHostLayer> layers;
};

// Deterministic random FULL-model (unsharded) weights for `cfg` (decoded weight std ~0.02, norm weights ~N(0, 0.05)
// for the centered norms and ~1 for the final norm).
Status make_mg_synthetic_host_weights(const MgConfig& cfg, uint64_t seed, MgHostWeights* out);

// ---------------------------------------------------------------------------------------------------------------------
// O_DIRECT bundle reader (host only, no CUDA)
// ---------------------------------------------------------------------------------------------------------------------
struct MgReadStats {
    bool     used_direct_io     = false;
    bool     direct_io_rejected = false;
    uint64_t bytes_read         = 0;  // payload bytes delivered to callers
    uint64_t read_calls         = 0;
    uint64_t peak_host_bytes    = 0;  // largest rank-local host temporary (loader)
};

class MgBundleReader {
public:
    static Status open(const std::string& path, bool allow_direct_io, std::unique_ptr<MgBundleReader>* out);
    ~MgBundleReader();
    MgBundleReader(const MgBundleReader&) = delete;
    MgBundleReader& operator=(const MgBundleReader&) = delete;

    const BundleInfo&             info() const noexcept { return info_; }
    const StatorHeader&           header() const noexcept { return header_; }
    const std::vector<StatorTensorDesc>& descs() const noexcept { return descs_; }
    const StatorTensorDesc*       find(std::string_view name) const noexcept;
    // Absolute file offsets of a descriptor's payload / aux region (wired or unwired slab).
    uint64_t data_file_offset(const StatorTensorDesc& d) const noexcept;
    uint64_t aux_file_offset(const StatorTensorDesc& d) const noexcept;

    // Read exactly [file_off, file_off + len) into `dst` (any alignment). O_DIRECT through the aligned bounce buffer
    // when possible; page-cache pages a buffered fallback created are dropped (POSIX_FADV_DONTNEED).
    Status read(uint64_t file_off, uint64_t len, void* dst);
    const MgReadStats& stats() const noexcept { return stats_; }
    MgReadStats&       stats() noexcept { return stats_; }

private:
    MgBundleReader() = default;
    void drop_cache(uint64_t off, uint64_t len) noexcept;

    std::string                   path_;
    int                           fd_buf_    = -1;
    int                           fd_direct_ = -1;
    uint8_t*                      bounce_    = nullptr;
    uint64_t                      bounce_bytes_ = 0;
    StatorHeader                  header_{};
    BundleInfo                    info_;
    std::vector<StatorTensorDesc> descs_;
    std::unordered_map<std::string, size_t> index_;
    MgReadStats                   stats_;
};

// Resolved bundle sources of one NVFP4 linear (stem S, e.g. "layers.3.self_attn.q_proj").
struct MgNvfp4Source {
    const StatorTensorDesc* main   = nullptr;
    const StatorTensorDesc* scales = nullptr;  // companion "<S>.weight_scale" (null: scales live in main's aux)
    uint64_t data_off   = 0;                   // absolute file offsets
    uint64_t scales_off = 0;
    float    scale2      = 0.0f;
    float    input_scale = 0.0f;
    uint32_t n = 0, k = 0;                     // logical shape as stored in the bundle
    bool     swizzled = false;
    std::string name;                          // resolved main tensor name
};
Status mg_resolve_nvfp4(MgBundleReader& r, std::string_view stem, MgNvfp4Source* out);

// Read the rank-local block `range` of a resolved NVFP4 tensor into `out` (row-split: contiguous spans; column-split:
// whole-row chunks of <= `chunk_bytes` gathered on the host).
Status mg_read_nvfp4_local(MgBundleReader& r, const MgNvfp4Source& src, const MgShardRange& range, MgHostNvfp4* out,
                           uint64_t chunk_bytes = 32ull << 20);

// Read a BF16 [n] parameter (stem S; F32 sources are converted RNE).
Status mg_read_norm(MgBundleReader& r, std::string_view stem, uint64_t n, std::vector<uint16_t>* out);

// ---------------------------------------------------------------------------------------------------------------------
// Device views
// ---------------------------------------------------------------------------------------------------------------------
struct MgNvfp4View {
    BufferView data;         // U8 [n, k/2] packed E2M1 (low nibble = even k)
    BufferView scales;       // U8 E4M3 [n, k/16] (row-major, linear unless `scales_swizzled`)
    BufferView scale2_dev;   // F32 [1] weight_scale_2 (adjacent to `scales` after a 16 B pad)
    float      scale2      = 1.0f;
    float      input_scale = 0.0f;  // W4A4 activation scale (0 = W4A16)
    uint32_t   n = 0, k = 0;        // rank-local logical shape
    bool       scales_swizzled = false;
    bool valid() const noexcept { return data.valid() && scales.valid() && scale2_dev.valid() && n > 0 && k > 0; }
};

struct MgLayerWeights {
    BufferView  input_norm;       // BF16 [D] centered (x * (1 + w)), eps 1e-5
    BufferView  post_attn_norm;   // BF16 [D] centered, eps 1e-8
    BufferView  pre_ff_norm;      // BF16 [D] centered, eps 1e-5
    BufferView  post_ff_norm;     // BF16 [D] centered, eps 1e-8
    MgNvfp4View q, k, v, gate;    // [Hq_l*Dh | Hkv_l*Dh | Hkv_l*Dh | Hq_l*Dh, D]
    MgNvfp4View o;                // [D, Hq_l*Dh] (partial sum at TP = 2)
    MgNvfp4View mlp_gate, mlp_up; // [I_l, D]
    MgNvfp4View mlp_down;         // [D, I_l] (partial sum at TP = 2)
};

struct MgWeightOptions {
    bool allow_direct_io = true;
};

// Device bytes of the rank-local weight slab for `cfg` (tp_size / tp_rank of the config).
uint64_t mg_weights_device_bytes(const MgConfig& cfg) noexcept;

class MgWeights {
public:
    // Bundle -> rank shard (cfg.tp_size / tp_rank; pre-sharded bundles are copied as-is).
    static Status load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const MgConfig& cfg,
                       const MgWeightOptions& opts, std::unique_ptr<MgWeights>* out);
    // Synthetic FULL-model host weights -> rank shard (same slicer, same device layout).
    static Status from_host(CudaDevice& dev, CudaStream& stream, const MgConfig& cfg, const MgHostWeights& full,
                            std::unique_ptr<MgWeights>* out);
    ~MgWeights();
    MgWeights(const MgWeights&) = delete;
    MgWeights& operator=(const MgWeights&) = delete;

    MgNvfp4View                 embed;       // [V, D] replicated
    MgNvfp4View                 lm_head;     // [V_local, D]
    BufferView                  final_norm;  // BF16 [D]
    std::vector<MgLayerWeights> layers;      // [num_layers]

    const Hash256&     model_fp() const noexcept { return model_fp_; }
    uint64_t           device_bytes() const noexcept { return slab_.size; }
    const MgReadStats& read_stats() const noexcept { return stats_; }

    struct Builder;

private:
    MgWeights() = default;
    friend struct Builder;

    CudaBuffer  slab_;
    Hash256     model_fp_{};
    MgReadStats stats_;
};

} // namespace stator::muse_glimmer
