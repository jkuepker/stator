#pragma once

// src/models/qwen4/qwen4_weights.hpp — Qwen4 `.stator` / `.dynamo` v2 weight resolution into POD layer structs (CUDA).
//
// Residency model (AGENTS.md §2.3, architecture §4.2):
//   * `BundleMmap::load(path, &device, ...)` streams the WIRED slab with O_DIRECT into device memory; every wired
//     tensor then carries a device `BufferView` (`TensorEntry::data` / `aux`). Dense BF16 tensors are used in place
//     (no wrapping / spans on CUDA).
//   * The UNWIRED PLE `FP8_Embedding` table (19.074 GiB on 35B) is read ONLY through the bundle's `mmap(MADV_RANDOM)`
//     host pointer by the CPU gather, which dequantises the 16 selected rows per token into a pinned host staging
//     buffer that the engine copies H2D. It is never registered with CUDA and never copied to device memory.
//   * Routed experts are packed one tensor per expert (+ its F32 `weight_scale_inv` aux) by the packer, but the MoE
//     kernels index stacked `[E, I, D]` / `[E, I/128, D/128]` arrays. When the per-expert tensors are already laid out
//     contiguously in the wired slab the stacked views alias them (zero copy); otherwise they are restacked with D2D
//     copies into one device buffer per layer.
// Pure C++ header (no <cuda_runtime.h>).

#include "qwen4_config.hpp"
#include "qwen4_constants.hpp"
#include "kernels/qw4_nvfp4_dispatch.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stator {
class BundleMmap; // src/format/bundle_mmap.hpp
}

namespace stator::qwen4 {

// qwen4_tp.hpp includes this header (it slices DenseWeight / ExpertStack / ...), so the TP layout is only
// forward-declared here and lives in Qwen4Weights::Impl (see Qwen4Weights::tp_layout()).
struct Qwen4TpLayout;

// Dense projection `[N, K]`: BF16 (`quant == None`), FP8_PerRow (`w` U8 E4M3 + F32 `row_scale[N]`) or NVFP4_G16 (`w` packed
// E2M1 U8 `[N, K / 2]`, `s_block` E4M3 `[N, K / 16]`, `s_tensor` F32 `[1]`). CAUTION: the implicit `BufferView` conversion
// yields the raw payload `w`; only BF16 weights may be handed to BF16 kernels through it.
struct DenseWeight {
    BufferView w;
    BufferView row_scale;     // valid F32 [N] iff QuantKind::FP8_PerRow
    BufferView s_block;       // valid U8 E4M3 [N, K / 16] iff QuantKind::NVFP4_G16
    BufferView s_tensor;      // valid F32 [1] iff QuantKind::NVFP4_G16
    BufferView fp8_w;         // v0.16 startup cache: U8 E4M3 [N, K] (when quant == NVFP4_G16)
    BufferView fp8_row_scale; // v0.16 startup cache: F32 [N]
    uint32_t   n_rows = 0;
    uint32_t   k_cols = 0;
    QuantKind  quant = QuantKind::None;
    bool is_fp8_row() const noexcept { return quant == QuantKind::FP8_PerRow || row_scale.valid(); }
    bool is_nvfp4() const noexcept { return quant == QuantKind::NVFP4_G16; }
    operator const BufferView&() const noexcept { return w; }
};

struct HcWeights {
    BufferView  norm;   // BF16 [hc * D] raw w (1 + w applied in-kernel)
    DenseWeight down;   // BF16 or FP8_PerRow [rank, hc * D]
    DenseWeight up;     // BF16 or FP8_PerRow [hc * D, rank]
    BufferView  inject; // BF16 [hc, hc * D] (invalid for the final mixer)
};

struct GdnWeights {
    DenseWeight qkv, z;             // BF16 or FP8_PerRow projections
    BufferView  b, a;               // BF16 projections
    BufferView  conv;               // BF16 [C, 4]
    BufferView  a_log, dt_bias;     // BF16 [Hv]
    BufferView  norm;               // BF16 [128] (plain w, gated)
    DenseWeight out;                // BF16 or FP8_PerRow [D, Hv * 128]
};

struct AttnWeights {
    DenseWeight q, k, v, o;         // BF16 or FP8_PerRow
    BufferView  q_norm, k_norm;     // BF16 [head_dim]
    DenseWeight idx_qk;             // BF16 or FP8_PerRow [(ih + 1) * 128, D]
    BufferView  idx_q_norm, idx_k_norm; // BF16 [128]
};

// Stacked routed experts (FP8_Block128 E4M3 or NVFP4_G16), owned here so the hot path indexes POD views.
struct ExpertStack {
    BufferView w_gate;         // U8 [E, I, D]
    BufferView s_gate;         // F32 [E, I/128, D/128]
    BufferView w_up;           // U8 [E, I, D]
    BufferView s_up;           // F32 [E, I/128, D/128]
    BufferView w_down;         // U8 [E, D, I]
    BufferView s_down;         // F32 [E, D/128, I/128]
    bool       is_nvfp4 = false;
    nvfp4::Nvfp4ExpertWeights nvfp4;
    uint32_t   n_experts = 0;
    uint32_t   d_model   = 0;
    uint32_t   d_ff      = 0;
};

struct MoeWeights {
    BufferView router;             // BF16 [E, D]
    ExpertStack experts;
    DenseWeight sh_gate, sh_up, sh_down; // shared expert: BF16 / FP8_PerRow / NVFP4_G16 [Is, D] / [Is, D] / [D, Is]
    BufferView  sh_gate_scalar;
};

struct LayerWeights {
    bool        full = false;
    uint32_t    sub  = 0;          // index among full or GDN layers (MTP layer: num_full())
    HcWeights   attn_hc, mlp_hc;
    GdnWeights  gdn;
    AttnWeights attn;
    MoeWeights  moe;
};

struct MtpWeights {
    bool       present = false;
    DenseWeight fc_embedding;      // BF16 / FP8_PerRow / NVFP4_G16 [D, D]
    DenseWeight fc_hidden;         // BF16 / FP8_PerRow / NVFP4_G16 [D, D]
    BufferView pre_fc_norm_embedding; // BF16 [D]           (1 + w RMSNorm)
    BufferView pre_fc_norm_hidden;    // BF16 [hc * D]      (ONE global RMS over all hc * D, contract §8.3)
    HcWeights  mixer;              // no inject
    LayerWeights layer;            // full attention + QSA + MoE
};

struct PleWeights {
    bool             present = false;
    BufferView       key, value, norm_key, norm_query, norm_conv, conv;
    const uint8_t*   table      = nullptr; // UNWIRED host pointer (E4M3 [rows, head_dim])
    uint64_t         table_rows = 0;
    uint32_t         head_dim   = 0;
    uint32_t         num_heads  = 0;
    uint32_t         embed_dim  = 0;
    float            scale      = 0.0f;
    PleHashConsts35b consts{};
};

struct ResidencyAudit {
    uint64_t unwired_bytes_overlapping_engine_buffers = 0; // MUST be 0 (host or device range of any engine buffer)
    uint32_t audited_buffers                 = 0;
    uint32_t bundle_unwired_device_buffers   = 0; // device-registered unwired wrappers in BundleMmap (MUST be 0)
    uint64_t unwired_slab_bytes              = 0;
    uint64_t wired_weight_bytes              = 0; // bytes of dense wired tensors + restacked experts in use
    uint32_t restacked_expert_buffers        = 0;
    uint32_t zero_copy_expert_layers         = 0;
};

struct WeightLoadOptions {
    bool wire_weights_on_start = true;
    bool prefault_unwired      = false;
    bool verify_checksums      = false;
    bool load_mtp              = false; // resolve + restack `mtp.*` (only when cfg.mtp_usable())
    // Tensor parallelism (qwen4_tp.hpp sharding contract). tp_size == 1: unchanged single-GPU load. tp_size == 2: every
    // sharded tensor is sliced to this rank, every replicated tensor still referenced is copied into an owned device
    // buffer, and the full wired slab is freed before returning (requires wire_weights_on_start).
    uint32_t tp_size = 1;
    uint32_t tp_rank = 0;
};

class Qwen4Weights final {
public:
    Qwen4Weights();
    ~Qwen4Weights();
    Qwen4Weights(const Qwen4Weights&) = delete;
    Qwen4Weights& operator=(const Qwen4Weights&) = delete;

    // `stream` is used only during load (expert restack D2D copies, small hash-buffer readback) and is synchronised
    // before this returns.
    static Status load(CudaDevice& device, CudaStream& stream, const std::string& bundle_path, const Qwen4Config& cfg,
                       const WeightLoadOptions& opts, std::unique_ptr<Qwen4Weights>* out);

    // Resolved views (load-time POD; the hot path indexes `layers[l]` directly).
    BufferView                embed;
    BufferView                lm_head;
    HcWeights                 mixer;
    std::vector<LayerWeights> layers;
    PleWeights                ple;
    MtpWeights                mtp;
    bool                      has_nvfp4_experts = false;
    bool                      has_fp8_dense     = false;
    bool                      has_nvfp4_dense   = false; // any dense / shared-expert / MTP-fc projection is NVFP4_G16

    // Tensor parallelism. `embed` is ALWAYS the full [V, D] table (token lookups); `lm_head` holds this rank's vocab rows
    // [vocab_offset, vocab_offset + vocab_local) (tp_size == 1: [0, V)). Layer / MTP projections carry the per-rank
    // n_rows / k_cols of qwen4_tp.hpp; the norms, router, hyper-connections, QSA indexer and PLE weights are replicated.
    uint32_t tp_size      = 1;
    uint32_t tp_rank      = 0;
    uint32_t vocab_offset = 0;
    uint32_t vocab_local  = 0;
    // Validated per-rank slice geometry (include qwen4_tp.hpp for the definition). tp_size == 1: the trivial layout.
    const Qwen4TpLayout& tp_layout() const noexcept;

    // Register an engine-created buffer for the residency audit (host / device range overlap check vs the PLE slab).
    void track_buffer(const BufferView& buf);
    // v0.16: populate startup FP8_PerRow cache for static NVFP4 dense projections across trunk layers (OOM-guarded).
    Status build_dense_fp8_cache(CudaDevice& device, CudaStream& stream);
    uint64_t dense_fp8_cache_bytes() const noexcept;
    uint64_t       unwired_bytes_overlapping_engine_buffers() const noexcept;
    ResidencyAudit audit() const noexcept;

    const void* unwired_base() const noexcept;
    uint64_t    unwired_bytes() const noexcept;
    const Hash256& model_fp() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// ---- CPU PLE (contract §5.2–§5.4) --------------------------------------------------------------------------------
uint16_t f32_to_bf16_rne(float f) noexcept;
float    e4m3_to_f32(uint8_t b) noexcept;

// n-gram row ids for `rows` consecutive tokens: `ctx` = the two ids before ids[0] (initially {EOS, EOS}). Writes
// rows * 16 ids into `out`. Same closed form as the reference tape / `qw4_ple_ngram_ids`.
void ple_ngram_row_ids_cpu(const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           const PleHashConsts35b& hc, uint32_t* out);

// Gather + dequantise the PLE embedding rows for `rows` tokens into `out_bf16` [rows, embed_dim] (BF16 bit patterns):
// out[r, h * head_dim + d] = bf16_rne(e4m3(table[row_id[r, h], d]) * scale). `row_scratch` needs rows * 16 u32.
Status ple_gather_rows_cpu(const PleWeights& p, const int32_t* ids, uint32_t rows, const int32_t ctx[2], int32_t eos,
                           uint32_t* row_scratch, uint16_t* out_bf16);

} // namespace stator::qwen4
