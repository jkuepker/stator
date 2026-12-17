#pragma once

// src/models/deepseek_v41/dsv41_weights.hpp — DeepSeek-V4.1 pre-sharded per-rank `.stator` v2 bundle -> POD device views.
//
// Residency (AGENTS.md §2.3): `BundleMmap::load(path, &device)` streams the WIRED slab with O_DIRECT straight into ONE
// device allocation; every EXL3 / plain tensor is used IN PLACE through its `TensorEntry::data` view. Only the small
// dtype-normalised parameters (norms, mHC, router gate / bias, attn sinks, indexer weights_proj, Engram qk, DSpark
// Markov / confidence heads) are re-materialised once into one consolidated device buffer via a host round-trip
// (D2H -> exact convert -> H2D; no conversion kernels exist). Routed expert banks alias the slab when the packer laid
// the per-expert tensors out contiguously (or packed them stacked); otherwise they are restacked once with D2D copies
// after an OomGuard budget check (synthetic bundles only in practice: 1214 per-rank experts are ~80 GiB).
//
// ---- Bundle tensor-name contract (packer + test fixture writer) -------------------------------------------------------
// Prefix P = "layers.{L}." (backbone) or "mtp.{b}." (DSpark block b). EXL3 linear <x> = three tensors
//   <x>.trellis I16 [K/16, N/16, 8*k2]   <x>.suh F16 [K]   <x>.svh F16 [N]   (+ optional <x>.mul1 I32 scalar 0x83DCD12D)
// with k2 = trellis.shape[2] / 8 (5 = 2.5 bpw, 6 = 3, 10 = 5, 12 = 6), K = len(suh), N = len(svh). Per-rank shapes
// (TP = 2: vocab / heads / d_ff already sliced by the packer, contract §7).
//   embed.weight                             BF16 [V_local, D]            head (EXL3, K = D, N = V_local)
//   norm.weight                              [D]
//   P attn_norm.weight, P ffn_norm.weight    [D]
//   P hc_attn_fn / P hc_ffn_fn               [24, 4D]   (+ "_base" [24], "_scale" [3]; optional ".weight" suffix)
//   P attn.wq_a, P attn.wq_b, P attn.wkv, P attn.wo_b                      (EXL3)
//   P attn.wo_a.slice.{g}                    (EXL3; global group ids rank*G_local + j, or local ids 0..G_local-1)
//   P attn.q_norm.weight [q_lora], P attn.kv_norm.weight [512], P attn.attn_sink [H_local] (optional ".weight")
//   P attn.compressor.{wkv,wgate}.weight     F16/BF16 [512, D]  (wgate only for ratio 2), P attn.compressor.norm.weight
//   P attn.indexer.wq_b (EXL3), P attn.indexer.wk.weight F16 [128, 512], P attn.indexer.k_norm.weight [128],
//   P attn.indexer.weights_proj.weight [32, D]
//   P ffn.gate.weight [E, D], P ffn.gate.bias [E]
//   P ffn.experts.{w1,w2,w3}.{trellis,suh,svh}       stacked [E, ...]   OR   P ffn.experts.{e}.{w1,w2,w3} (EXL3)
//   P ffn.shared_experts.{w1,w2,w3}          (EXL3)
//   layers.{L}.engram.wkv.weight F16/BF16 [5D, 6144], layers.{L}.engram.{q_weight,k_weight} [4, D] (opt. ".weight")
//   mtp.0.main_proj (EXL3, K = 3D), mtp.0.main_norm.weight [D], mtp.{N-1}.norm.weight [D]
//   mtp.{N-1}.markov_head.markov_w1.weight [V, 256] (alias markov_head.embed.weight)
//   mtp.{N-1}.markov_head.markov_w2.weight [V, 256] (alias markov_head.head.weight)
//   mtp.{N-1}.confidence_head.proj.weight   [1, D + 256]
// Plain parameters may be stored F32 / BF16 / F16; they are normalised to the kernel dtypes listed below.
//
// Pure C++ header (no <cuda_runtime.h>).

#include "dsv41_config.hpp"
#include "dsv41_constants.hpp"

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace stator {
class BundleMmap;  // src/format/bundle_mmap.hpp
}

namespace stator::deepseek_v41 {

struct Dsv41HcWeights {
    BufferView fn;     // F32 [24, 4D]
    BufferView base;   // F32 [24]
    BufferView scale;  // F32 [3]
};

struct Dsv41AttnWeights {
    Exl3MatrixView wq_a;                 // D -> q_lora
    Exl3MatrixView wq_b;                 // q_lora -> H_local * 512
    Exl3MatrixView wkv;                  // D -> 512
    std::vector<Exl3MatrixView> wo_a;    // [G_local] 4096 -> 1024
    Exl3MatrixView wo_b;                 // G_local * 1024 -> D (row-split partial at TP = 2)
    BufferView q_norm;                   // F32 [q_lora]
    BufferView kv_norm;                  // F32 [512]
    BufferView attn_sink;                // F32 [H_local]
    // Compressor (kv_source layers only).
    BufferView comp_wkv;                 // F16 / BF16 [512, D]
    BufferView comp_wgate;               // F16 / BF16 [512, D] (ratio 2 only)
    bool       comp_wkv_f16   = true;
    bool       comp_wgate_f16 = true;
    BufferView comp_norm;                // F32 [512]
    BufferView idx_wk;                   // F16 [128, 512]
    BufferView idx_knorm;                // F32 [128]
    // Indexer query side (index_source layers only).
    Exl3MatrixView idx_wq_b;             // q_lora -> 32 * 128
    BufferView idx_wproj;                // BF16 [32, D]
};

struct Dsv41MoeWeights {
    BufferView gate_w;                   // BF16 [E, D]
    BufferView gate_b;                   // F32 [E]
    Exl3ExpertBankView w1, w3, w2;       // routed banks (w1 / w3: D -> I_local, w2: I_local -> D)
    Exl3MatrixView sh_w1, sh_w3, sh_w2;  // shared expert
    uint32_t num_experts = 0;
    uint32_t top_k       = 0;
};

struct Dsv41EngramWeights {
    BufferView wkv;                      // F16 / BF16 [5D, 6144]
    bool       wkv_f16 = true;
    BufferView qk;                       // F32 [4, D] = fp32(bf16(q_weight)) * fp32(bf16(k_weight))
};

struct Dsv41LayerWeights {
    BufferView         attn_norm;        // F32 [D]
    BufferView         ffn_norm;         // F32 [D]
    Dsv41HcWeights     hc_attn, hc_ffn;
    Dsv41AttnWeights   attn;
    Dsv41MoeWeights    moe;
    bool               has_engram = false;
    Dsv41EngramWeights engram;
};

struct Dsv41DsparkWeights {
    bool present = false;
    std::vector<Dsv41LayerWeights> blocks;  // mtp.0 .. mtp.{N-1}
    Exl3MatrixView main_proj;               // 3D -> D
    BufferView     main_norm;               // F32 [D]
    BufferView     final_norm;              // F32 [D] (mtp.{N-1}.norm)
    BufferView     markov_w1;               // BF16 [V, 256]
    BufferView     markov_w2;               // BF16 [V, 256]
    BufferView     conf_w;                  // F32 [D + 256]
};

struct Dsv41WeightOptions {
    bool wire_weights_on_start = true;
    bool verify_checksums      = false;
    bool load_dspark           = true;   // bind mtp.* when present
    bool require_dspark        = false;  // fail when mtp.* is absent (spec == DSpark)
};

// Tensor-name helpers (shared with the test fixture writer).
std::string dsv41_layer_prefix(uint32_t layer);   // "layers.{L}."
std::string dsv41_mtp_prefix(uint32_t block);     // "mtp.{b}."

class Dsv41Weights {
public:
    static Status load(CudaDevice& dev, CudaStream& stream, const std::string& bundle_path, const Dsv41Config& cfg,
                       const Dsv41WeightOptions& opts, std::unique_ptr<Dsv41Weights>* out);
    ~Dsv41Weights();
    Dsv41Weights(const Dsv41Weights&) = delete;
    Dsv41Weights& operator=(const Dsv41Weights&) = delete;

    BufferView                     embed;       // BF16 [V_local, D]
    Exl3MatrixView                 head;        // D -> V_local
    BufferView                     final_norm;  // F32 [D]
    std::vector<Dsv41LayerWeights> layers;      // [num_layers]
    Dsv41DsparkWeights             dspark;

    const Hash256&    model_fp() const noexcept { return model_fp_; }
    const BundleInfo& info() const noexcept;
    uint64_t          wired_bytes() const noexcept;
    uint64_t          normalized_bytes() const noexcept { return normalized_.size; }
    uint64_t          restacked_bytes() const noexcept { return restacked_bytes_; }
    uint32_t          zero_copy_banks() const noexcept { return zero_copy_banks_; }

private:
    Dsv41Weights();
    struct Loader;
    friend struct Loader;

    std::unique_ptr<BundleMmap> bundle_;
    CudaBuffer                  normalized_;   // consolidated dtype-normalised parameters
    std::vector<CudaBuffer>     restacked_;    // expert banks that could not alias the slab
    Hash256                     model_fp_{};
    uint64_t                    restacked_bytes_ = 0;
    uint32_t                    zero_copy_banks_ = 0;
};

} // namespace stator::deepseek_v41
