// src/cache/kv_pool.cpp — Family-agnostic paged full-attention KV pool:
//   1. `KVPoolGeometry::compute` from a backend `KVGeometrySpec` (byte-exact)
//   2. Asymmetric WHT-128 & block-quantized KV row codec (CPU reference)
//   3. `KVCacheManagerImpl`: managed paged pool + per-slot page tables / hot BF16 tails, open-verify
//      zero-rollback cursor, BLAKE3 radix prefix cache, O_DIRECT SSD tier, and recurrent / ring state
//      capture & restore delegated to the family `RecurrentStateCodec` (opaque sectioned snapshots).

#include "cache_internal.hpp"
#include "kv_pool_views.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(STATOR_HAS_CUDA)
#  if defined(__has_include)
#    if __has_include(<cuda_runtime.h>)
#      define STATOR_HAS_CUDA 1
#    endif
#  endif
#endif
#if !defined(STATOR_HAS_CUDA)
#  define STATOR_HAS_CUDA 0
#endif

#if STATOR_HAS_CUDA
#  include <cuda_runtime.h>
#endif

namespace {

bool kv_device_alloc_enabled() noexcept {
    const char* v = std::getenv("STATOR_NO_V15_KV_DEVICE");
    return v == nullptr || v[0] == '\0' || (v[0] == '0' && v[1] == '\0');
}

} // namespace

// ============================================================================
// 1. Geometry
// ============================================================================
namespace stator {

Status KVPoolGeometry::compute(const KVGeometrySpec& spec, KVDtype kv_dtype, uint32_t page_tokens,
                               KVPoolGeometry* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: out is null");
    }
    if (spec.num_full_layers == 0 || spec.num_kv_heads == 0 || spec.head_dim == 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: num_full_layers, num_kv_heads and head_dim must be > 0");
    }
    if (page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: page_tokens must be > 0");
    }
    const uint64_t elems = static_cast<uint64_t>(spec.num_kv_heads) * spec.head_dim;
    cache::KVRowBytes rb{};
    if (!cache::kv_row_bytes(kv_dtype, elems, &rb)) {
        return Status::Err(ErrorCode::InvalidArgument, "KVPoolGeometry::compute: unknown KVDtype");
    }
    if (kv_dtype != KVDtype::BF16 && (elems % 32ULL) != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: quantized KV needs num_kv_heads * head_dim % 32 == 0");
    }
    if (cache::is_wht_kv_dtype(kv_dtype) && spec.head_dim != 128) {
        return Status::Err(ErrorCode::Unsupported,
                           "KVPoolGeometry::compute: WHT KV dtypes require head_dim == 128 (WHT-128)");
    }

    uint64_t index_tok_bytes = 0;
    if (spec.index_key_dim > 0) {
        if (spec.index_compress_ratio == 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: index_key_dim > 0 requires index_compress_ratio > 0");
        }
        if ((page_tokens % spec.index_compress_ratio) != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: page_tokens must be a multiple of index_compress_ratio");
        }
        const uint64_t row_bytes = static_cast<uint64_t>(spec.index_key_dim) * 2ULL; // BF16
        if ((row_bytes % spec.index_compress_ratio) != 0) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVPoolGeometry::compute: index_key_dim * 2 must divide by index_compress_ratio");
        }
        index_tok_bytes = row_bytes / spec.index_compress_ratio;
    } else if (spec.index_compress_ratio != 0) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "KVPoolGeometry::compute: index_compress_ratio set without index_key_dim");
    }

    KVPoolGeometry g{};
    g.spec              = spec;
    g.kv_dtype          = kv_dtype;
    g.page_tokens       = page_tokens;
    g.layer_token_bytes = rb.total() + index_tok_bytes;
    g.token_bytes       = g.layer_token_bytes * spec.num_full_layers;
    g.page_bytes        = g.token_bytes * page_tokens;
    g.page_disk_bytes   = cache::align_up(g.page_bytes, kSsdFileAlign);
    *out = g;
    return Status::Ok();
}

} // namespace stator

namespace stator::cache {

// ============================================================================
// 2. Asymmetric WHT-128 & Block Quantization Codec
// ============================================================================
namespace quant {

void wht128_inplace(float x[128]) noexcept {
    for (size_t len = 1; len < 128; len <<= 1) {
        for (size_t i = 0; i < 128; i += (len << 1)) {
            for (size_t j = 0; j < len; ++j) {
                const float u = x[i + j];
                const float v = x[i + len + j];
                x[i + j]       = u + v;
                x[i + len + j] = u - v;
            }
        }
    }
    constexpr float kInvSqrt128 = 0.08838834764831845f; // 1.0f / sqrt(128.0f)
    for (size_t i = 0; i < 128; ++i) {
        x[i] *= kInvSqrt128;
    }
}

uint16_t fp32_to_bf16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    if ((bits & 0x7F800000u) == 0x7F800000u) {
        if ((bits & 0x007FFFFFu) != 0u) {
            return static_cast<uint16_t>((bits >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(bits >> 16);
    }
    const uint32_t lsb           = (bits >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    bits += rounding_bias;
    return static_cast<uint16_t>(bits >> 16);
}

float bf16_to_fp32(uint16_t b) noexcept {
    const uint32_t bits = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// Portable IEEE-754 binary16 round-to-nearest-even conversion (pure ISO C++20).
uint16_t fp32_to_fp16(float f) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x007FFFFFu;

    if (exp == 0xFFu) {
        // Inf or NaN
        if (mant != 0u) {
            return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(mant >> 13));
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }

    int32_t new_exp = static_cast<int32_t>(exp) - 127 + 15;
    if (new_exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u); // overflow to Inf
    }
    if (new_exp <= 0) {
        if (new_exp < -10) {
            return sign; // underflow to signed zero
        }
        const uint32_t full_mant = mant | 0x00800000u;
        const uint32_t shift     = static_cast<uint32_t>(14 - new_exp);
        const uint32_t half_mant = full_mant >> shift;
        const uint32_t rem_mask  = (1u << shift) - 1u;
        const uint32_t rem       = full_mant & rem_mask;
        const uint32_t halfway   = 1u << (shift - 1u);
        uint32_t rounded = half_mant;
        if (rem > halfway || (rem == halfway && (half_mant & 1u) != 0u)) {
            rounded += 1u;
        }
        return static_cast<uint16_t>(sign | rounded);
    }

    uint32_t half_mant = mant >> 13;
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u) != 0u)) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            new_exp += 1;
            if (new_exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(new_exp) << 10) | half_mant);
}

float fp16_to_fp32(uint16_t h_bits) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h_bits & 0x8000u) << 16;
    const uint32_t exp  = (h_bits >> 10) & 0x1Fu;
    const uint32_t mant = h_bits & 0x03FFu;

    uint32_t out = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            out = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

namespace {

constexpr uint32_t kChunk = 128; // processing chunk (one WHT-128 head); multiple of every block size

void quantize_q8_blocks(const float* in, uint32_t num_elems, uint32_t block_size,
                        int8_t* out_codes, uint16_t* out_scales) noexcept {
    const uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * block_size;
        float amax = 0.0f;
        for (uint32_t i = 0; i < block_size; ++i) {
            amax = std::max(amax, std::fabs(blk[i]));
        }
        const uint16_t s_fp16 = fp32_to_fp16(amax / 127.0f);
        out_scales[b] = s_fp16;
        const float s_f32 = fp16_to_fp32(s_fp16);
        const float inv   = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        int8_t* q_blk = out_codes + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            const float scaled = std::clamp(std::rint(blk[i] * inv), -127.0f, 127.0f);
            q_blk[i] = static_cast<int8_t>(scaled);
        }
    }
}

void dequantize_q8_blocks(const int8_t* in_codes, const uint16_t* in_scales,
                          uint32_t num_elems, uint32_t block_size, float* out) noexcept {
    const uint32_t num_blocks = num_elems / block_size;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float s = fp16_to_fp32(in_scales[b]);
        const int8_t* q_blk = in_codes + b * block_size;
        float* dst_blk = out + b * block_size;
        for (uint32_t i = 0; i < block_size; ++i) {
            dst_blk[i] = static_cast<float>(q_blk[i]) * s;
        }
    }
}

void quantize_q4_b32(const float* in, uint32_t num_elems, uint8_t* out_packed, uint16_t* out_scales) noexcept {
    constexpr uint32_t kBlock = 32;
    const uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float* blk = in + b * kBlock;
        float amax = 0.0f;
        for (uint32_t i = 0; i < kBlock; ++i) {
            amax = std::max(amax, std::fabs(blk[i]));
        }
        const uint16_t s_fp16 = fp32_to_fp16(amax / 7.0f);
        out_scales[b] = s_fp16;
        const float s_f32 = fp16_to_fp32(s_fp16);
        const float inv   = (s_f32 > 0.0f) ? (1.0f / s_f32) : 0.0f;
        uint8_t* p_blk = out_packed + b * (kBlock / 2);
        for (uint32_t i = 0; i < kBlock; i += 2) {
            const int q0 = static_cast<int>(std::clamp(std::rint(blk[i] * inv), -8.0f, 7.0f)) + 8;
            const int q1 = static_cast<int>(std::clamp(std::rint(blk[i + 1] * inv), -8.0f, 7.0f)) + 8;
            p_blk[i / 2] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
        }
    }
}

void dequantize_q4_b32(const uint8_t* in_packed, const uint16_t* in_scales, uint32_t num_elems, float* out) noexcept {
    constexpr uint32_t kBlock = 32;
    const uint32_t num_blocks = num_elems / kBlock;
    for (uint32_t b = 0; b < num_blocks; ++b) {
        const float s = fp16_to_fp32(in_scales[b]);
        const uint8_t* p_blk = in_packed + b * (kBlock / 2);
        float* dst_blk = out + b * kBlock;
        for (uint32_t i = 0; i < kBlock; i += 2) {
            const uint8_t byte = p_blk[i / 2];
            const int q0 = static_cast<int>(byte & 0xFu) - 8;
            const int q1 = static_cast<int>((byte >> 4) & 0xFu) - 8;
            dst_blk[i]     = static_cast<float>(q0) * s;
            dst_blk[i + 1] = static_cast<float>(q1) * s;
        }
    }
}

// Block size of the row's scales and whether its codes are packed 4-bit.
struct RowCodecKind {
    uint32_t block = 32;
    bool     q4    = false;
    bool     wht   = false;
};

RowCodecKind row_codec_kind(KVDtype dtype, bool is_key) noexcept {
    RowCodecKind k{};
    switch (dtype) {
        case KVDtype::Q8_B32:
            break;
        case KVDtype::WHT_KQ8B16_VQ8B32:
            k.block = is_key ? 16u : 32u;
            k.wht   = is_key;
            break;
        case KVDtype::WHT_KQ8B16_VQ4B32:
            k.block = is_key ? 16u : 32u;
            k.q4    = !is_key;
            k.wht   = is_key;
            break;
        default:
            break;
    }
    return k;
}

} // namespace

uint64_t kv_row_packed_bytes(uint32_t elems, KVDtype dtype, bool is_key) noexcept {
    if (dtype == KVDtype::BF16) return static_cast<uint64_t>(elems) * 2ULL;
    const RowCodecKind k = row_codec_kind(dtype, is_key);
    const uint64_t codes = k.q4 ? (static_cast<uint64_t>(elems) / 2ULL) : elems;
    return codes + (static_cast<uint64_t>(elems) / k.block) * 2ULL;
}

void quantize_kv_row(const float* in_f32, uint32_t elems, KVDtype dtype, bool is_key, uint8_t* out_packed) noexcept {
    if (in_f32 == nullptr || out_packed == nullptr || elems == 0) return;
    if (dtype == KVDtype::BF16) {
        auto* dst = reinterpret_cast<uint16_t*>(out_packed);
        for (uint32_t i = 0; i < elems; ++i) {
            dst[i] = fp32_to_bf16(in_f32[i]);
        }
        return;
    }
    const RowCodecKind k = row_codec_kind(dtype, is_key);
    const uint32_t chunk = ((elems % kChunk) == 0) ? kChunk : 32u;
    if (k.wht && chunk != kChunk) return; // precondition: WHT rows are whole 128-element heads
    const uint64_t codes_bytes = k.q4 ? (elems / 2u) : elems;
    auto* scales = reinterpret_cast<uint16_t*>(out_packed + codes_bytes);
    float work[kChunk];
    for (uint32_t c0 = 0; c0 < elems; c0 += chunk) {
        std::memcpy(work, in_f32 + c0, sizeof(float) * chunk);
        if (k.wht) wht128_inplace(work);
        uint16_t* sc = scales + (c0 / k.block);
        if (k.q4) {
            quantize_q4_b32(work, chunk, out_packed + c0 / 2u, sc);
        } else {
            quantize_q8_blocks(work, chunk, k.block, reinterpret_cast<int8_t*>(out_packed + c0), sc);
        }
    }
}

void dequantize_kv_row(const uint8_t* in_packed, uint32_t elems, KVDtype dtype, bool is_key, float* out_f32) noexcept {
    if (in_packed == nullptr || out_f32 == nullptr || elems == 0) return;
    if (dtype == KVDtype::BF16) {
        const auto* src = reinterpret_cast<const uint16_t*>(in_packed);
        for (uint32_t i = 0; i < elems; ++i) {
            out_f32[i] = bf16_to_fp32(src[i]);
        }
        return;
    }
    const RowCodecKind k = row_codec_kind(dtype, is_key);
    const uint32_t chunk = ((elems % kChunk) == 0) ? kChunk : 32u;
    if (k.wht && chunk != kChunk) return;
    const uint64_t codes_bytes = k.q4 ? (elems / 2u) : elems;
    const auto* scales = reinterpret_cast<const uint16_t*>(in_packed + codes_bytes);
    for (uint32_t c0 = 0; c0 < elems; c0 += chunk) {
        const uint16_t* sc = scales + (c0 / k.block);
        if (k.q4) {
            dequantize_q4_b32(in_packed + c0 / 2u, sc, chunk, out_f32 + c0);
        } else {
            dequantize_q8_blocks(reinterpret_cast<const int8_t*>(in_packed + c0), sc, chunk, k.block, out_f32 + c0);
        }
        if (k.wht) wht128_inplace(out_f32 + c0);
    }
}

} // namespace quant

// ============================================================================
// 3. KVCacheManagerImpl
// ============================================================================
namespace {

struct SlotInternal {
    bool             in_use              = false;
    bool             buffers_allocated   = false;
    uint32_t         slot_index          = 0;
    SequenceKVState  state{};

    // Open-verify non-mutating cursor state
    bool             open_verify_active  = false;
    uint32_t         open_base_len       = 0;
    uint32_t         open_candidate_rows = 0;

    // Backing CudaBuffers owned by this slot
    CudaBuffer       page_table_buf;
    CudaBuffer       hot_bf16_buf;

    // Page hashes currently pinned by this slot
    std::vector<Hash256> pinned_page_hashes;
};

struct PhysicalPage {
    int32_t  page_id   = -1;
    uint32_t ref_count = 0;
    bool     in_radix  = false;
    Hash256  radix_hash{};
};

uint64_t hot_bf16_bytes_for(const KVPoolGeometry& g) noexcept {
    const uint64_t rows = static_cast<uint64_t>(g.spec.sink_anchor_tokens) + g.spec.hot_tail_tokens;
    if (g.kv_dtype == KVDtype::BF16 || rows == 0) return 0;
    const uint64_t elems = static_cast<uint64_t>(g.spec.num_kv_heads) * g.spec.head_dim;
    return static_cast<uint64_t>(g.spec.num_full_layers) * rows * (2ULL * elems * 2ULL);
}

} // namespace

class KVCacheManagerImpl final : public KVCacheManager {
public:
    KVCacheManagerImpl(CudaDevice& device,
                       const EngineConfig& cfg,
                       const KVPoolGeometry& geom,
                       RecurrentStateCodec* codec,
                       const Hash256& build_fp)
        : device_(device),
          cfg_(cfg),
          build_fp_(build_fp),
          geom_(geom),
          layout_(KVPlaneLayout::from(geom)),
          codec_(codec),
          policy_(ResumePolicy::from(codec)),
          hot_bytes_(hot_bf16_bytes_for(geom)),
          max_pages_per_seq_((cfg.max_model_len + geom.page_tokens - 1u) / geom.page_tokens),
          radix_(build_fp, geom.page_tokens,
                 std::min<uint64_t>(cfg.ram_cache_max_bytes > 0 ? (cfg.ram_cache_max_bytes / 2ULL)
                                                                : (512ULL * 1024 * 1024),
                                    512ULL * 1024 * 1024)) {}

    ~KVCacheManagerImpl() override {
        ssd_.shutdown();
    }

    Status init() {
        if (geom_.page_bytes == 0 || geom_.page_tokens == 0 || layout_.layer_page_bytes * layout_.num_layers != geom_.page_bytes) {
            return Status::Err(ErrorCode::InvalidArgument,
                               "KVCacheManager::create: geometry not computed by KVPoolGeometry::compute");
        }
        if (codec_ != nullptr && codec_->family() == ModelFamily::Unknown) {
            return Status::Err(ErrorCode::InvalidArgument, "KVCacheManager::create: codec family is Unknown");
        }

        const uint32_t num_slots = std::max<uint32_t>(1u, cfg_.max_num_seqs);
        slots_.resize(num_slots);
        for (uint32_t i = 0; i < num_slots; ++i) {
            slots_[i].slot_index     = i;
            slots_[i].state.kv_dtype = geom_.kv_dtype;
        }

        uint64_t page_pool_budget = (cfg_.kv_budget_bytes > 0) ? cfg_.kv_budget_bytes : cfg_.ram_cache_max_bytes;
        if (page_pool_budget == 0) {
            page_pool_budget = 2ULL * 1024 * 1024 * 1024;
        }
        const uint64_t dev_cap = device_.kv_budget_bytes(page_pool_budget);
        if (dev_cap > 0 && dev_cap < page_pool_budget) {
            page_pool_budget = dev_cap;
        }
        const uint64_t computed_pages = page_pool_budget / std::max<uint64_t>(1ULL, geom_.page_bytes);
        total_pages_ = static_cast<uint32_t>(std::clamp<uint64_t>(computed_pages, 4ULL, 65536ULL));

        pages_.resize(total_pages_);
        free_pages_.reserve(total_pages_);
        for (uint32_t i = 0; i < total_pages_; ++i) {
            pages_[i].page_id = static_cast<int32_t>(i);
            // Push in reverse so page 0 is popped first (demand-paged friendly).
            free_pages_.push_back(static_cast<int32_t>(total_pages_ - 1u - i));
        }

        // Layer-major KV pool slab: device memory (`cudaMalloc`) by default to avoid managed-memory GPU page faults
        // during prefill/decode attention; STATOR_NO_V15_KV_DEVICE=1 restores `alloc_managed`.
        const uint64_t slab_bytes = static_cast<uint64_t>(total_pages_) * geom_.page_bytes;
        Status st = kv_device_alloc_enabled()
                        ? device_.alloc_device(slab_bytes, kSsdFileAlign, &full_pool_slab_)
                        : device_.alloc_managed(slab_bytes, kSsdFileAlign, &full_pool_slab_);
        if (!st.ok()) return st;

        // Per-slot page tables / hot tails are small: allocate them up front (no admission-time stalls).
        for (auto& s : slots_) {
            st = ensure_slot_buffers_allocated_locked(s);
            if (!st.ok()) return st;
        }

        if (cfg_.enable_prefix_cache && cfg_.enable_ring_snapshots && codec_ != nullptr) {
            const uint32_t est_len = std::min<uint32_t>(cfg_.max_model_len, 16384u);
            const uint64_t tail_est = align_up(codec_->snapshot_bytes(slots_[0].state, est_len), kSsdFileAlign);
            if (tail_est > 0) {
                if (snap_opt_enabled()) {
                    if (page_pool_budget >= (512ULL * 1024 * 1024) &&
                        (cfg_.ram_cache_max_bytes == 0 || cfg_.ram_cache_max_bytes >= (512ULL * 1024 * 1024))) {
                        AlignedBuffer::prewarm(tail_est, 3u);
                        AlignedBuffer::prewarm(64ULL * 1024 * 1024, 4u);
                    } else {
                        AlignedBuffer::prewarm(tail_est, 1u);
                    }
                } else {
                    AlignedBuffer::prewarm(tail_est, 2u);
                }
            }
        }

        if (!cfg_.ssd_cache_dir.empty() && cfg_.enable_prefix_cache) {
            SsdStoreIdentity ident{};
            ident.family         = (codec_ != nullptr) ? codec_->family() : ModelFamily::Unknown;
            ident.layout_version = (codec_ != nullptr) ? codec_->layout_version() : 0;
            ident.spec           = geom_.spec;
            st = ssd_.init(cfg_.ssd_cache_dir, build_fp_, cfg_.ssd_cache_max_bytes, cfg_.ssd_io_threads, ident);
            if (!st.ok()) return st;

            // Pre-warm page staging slabs and pre-fault the first 64 physical pages of every plane.
            AlignedBuffer::prewarm(geom_.page_bytes, 8);
            if (full_pool_slab_.host_ptr != nullptr) {
                auto* base = static_cast<uint8_t*>(full_pool_slab_.host_ptr);
                const uint64_t warm_pages = std::min<uint32_t>(total_pages_, 64u);
                for (uint32_t l = 0; l < layout_.num_layers; ++l) {
                    for (uint32_t p = 0; p < kNumKVPlanes; ++p) {
                        const uint64_t chunk = layout_.plane_page_bytes[p];
                        if (chunk == 0) continue;
                        const uint64_t plane_base = layout_.offset(l, p, 0, total_pages_);
                        for (uint64_t off = 0; off < warm_pages * chunk; off += kSsdFileAlign) {
                            base[plane_base + off] = 0;
                        }
                    }
                }
            }
        }
        return Status::Ok();
    }

    Status acquire_slot(uint32_t seq_id, SequenceKVState** out_slot) override {
        if (out_slot == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "acquire_slot: out_slot is null");
        }
        std::lock_guard<std::mutex> lock(mu_);

        auto it = seq_to_slot_.find(seq_id);
        if (it != seq_to_slot_.end()) {
            *out_slot = &slots_[it->second].state;
            return Status::Ok();
        }

        SlotInternal* chosen = nullptr;
        for (auto& s : slots_) {
            if (!s.in_use) {
                chosen = &s;
                break;
            }
        }
        if (chosen == nullptr) {
            return Status::Err(ErrorCode::Busy, "No free KV sequence slots available");
        }

        Status st = ensure_slot_buffers_allocated_locked(*chosen);
        if (!st.ok()) return st;

        chosen->in_use              = true;
        chosen->open_verify_active  = false;
        chosen->open_base_len       = 0;
        chosen->open_candidate_rows = 0;
        chosen->state.seq_id        = seq_id;
        chosen->state.seq_len       = 0;
        chosen->state.snapshot_len  = 0;
        chosen->state.kv_dtype      = geom_.kv_dtype;
        chosen->state.full_page_ids.clear();
        chosen->pinned_page_hashes.clear();

        if (chosen->state.full_page_table_gpu.host_ptr != nullptr) {
            std::memset(chosen->state.full_page_table_gpu.host_ptr, 0xFF,
                        static_cast<size_t>(chosen->state.full_page_table_gpu.size));
        }

        seq_to_slot_[seq_id] = chosen->slot_index;
        *out_slot = &chosen->state;
        return Status::Ok();
    }

    void release_slot(uint32_t seq_id) override {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return;

        SlotInternal& s = slots_[it->second];
        release_slot_pages_locked(s);
        s.in_use              = false;
        s.open_verify_active  = false;
        s.open_base_len       = 0;
        s.open_candidate_rows = 0;
        s.state.seq_id        = 0;
        s.state.seq_len       = 0;
        s.state.snapshot_len  = 0;
        // `state.family` belongs to the family engine and stays bound to the slot.
        seq_to_slot_.erase(it);
    }

    Status ensure_capacity(SequenceKVState& slot, uint32_t target_len) override {
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "ensure_capacity: target_len exceeds max_model_len");
        }
        std::unique_lock<std::mutex> lock(mu_);
        const uint32_t needed_pages = (target_len + geom_.page_tokens - 1u) / geom_.page_tokens;
        bool mutated = false;

        // Copy-On-Write any shared tail page that will be written at or after slot.seq_len
        if (!slot.full_page_ids.empty()) {
            const uint32_t active_write_page = slot.seq_len / geom_.page_tokens;
            for (size_t idx = active_write_page; idx < slot.full_page_ids.size(); ++idx) {
                int32_t pid = slot.full_page_ids[idx];
                if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() || pages_[pid].ref_count <= 1) {
                    continue;
                }
                int32_t cow_pid = -1;
                Status st = alloc_physical_page_locked(&cow_pid);
                if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                    lock.unlock();
                    ssd_.flush_pending();
                    lock.lock();
                    pid = slot.full_page_ids[idx];
                    if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() || pages_[pid].ref_count <= 1) {
                        continue;
                    }
                    st = alloc_physical_page_locked(&cow_pid);
                }
                if (!st.ok()) return st;

                copy_physical_page_locked(pid, cow_pid);
                decrement_page_ref_locked(pid);
                slot.full_page_ids[idx] = cow_pid;
                mutated = true;
            }
        }

        while (slot.full_page_ids.size() < needed_pages) {
            int32_t pid = -1;
            Status st = alloc_physical_page_locked(&pid);
            if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                lock.unlock();
                ssd_.flush_pending();
                lock.lock();
                st = alloc_physical_page_locked(&pid);
            }
            if (!st.ok()) return st;
            slot.full_page_ids.push_back(pid);
            mutated = true;
        }

        if (mutated) {
            sync_page_table_to_gpu_locked(slot);
        }
        return Status::Ok();
    }

    Status lookup_and_restore(SequenceKVState& slot,
                              CudaStream& stream,
                              const int32_t* token_ids,
                              uint32_t num_tokens,
                              PrefixMatch* out_match) override {
        if (out_match == nullptr) {
            return Status::Err(ErrorCode::InvalidArgument, "lookup_and_restore: out_match is null");
        }
        *out_match = PrefixMatch{};

        if (!cfg_.enable_prefix_cache || token_ids == nullptr ||
            num_tokens <= std::max<uint32_t>(1u, policy_.min_pass_rows)) {
            return Status::Ok();
        }

        const RadixLookupResult r = radix_.lookup(token_ids, num_tokens, ssd_.is_enabled() ? &ssd_ : nullptr,
                                                  require_snapshot(), policy_);
        if (r.effective_resume == 0) {
            return Status::Ok();
        }

        const uint32_t pages_to_restore = std::min<uint32_t>(
            r.matched_full_pages, (r.effective_resume + geom_.page_tokens - 1u) / geom_.page_tokens);

        std::vector<int32_t> restored_page_ids(pages_to_restore, -1);
        std::vector<Hash256> ssd_hashes_to_load;
        std::vector<size_t>  ssd_page_indices;

        {
            std::unique_lock<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            if (s_int != nullptr) {
                release_slot_pages_locked(*s_int);
            }

            for (uint32_t i = 0; i < pages_to_restore; ++i) {
                const int32_t ram_pid = (i < r.ram_page_ids.size()) ? r.ram_page_ids[i] : -1;
                if (ram_pid >= 0 && static_cast<size_t>(ram_pid) < pages_.size() &&
                    pages_[ram_pid].in_radix && pages_[ram_pid].radix_hash == r.page_hashes[i]) {
                    pages_[ram_pid].ref_count += 1;
                    radix_.add_page_ref(r.page_hashes[i]);
                    if (s_int != nullptr) {
                        s_int->pinned_page_hashes.push_back(r.page_hashes[i]);
                    }
                    restored_page_ids[i] = ram_pid;
                    out_match->from_ram  = true;
                } else {
                    int32_t new_pid = -1;
                    Status st = alloc_physical_page_locked(&new_pid);
                    if (!st.ok() && st.code == ErrorCode::OutOfMemory && ssd_.pending_write_bytes() > 0) {
                        lock.unlock();
                        ssd_.flush_pending();
                        lock.lock();
                        st = alloc_physical_page_locked(&new_pid);
                    }
                    if (!st.ok()) {
                        for (int32_t pid : restored_page_ids) decrement_page_ref_locked(pid);
                        if (s_int != nullptr) release_slot_pages_locked(*s_int);
                        return st;
                    }
                    restored_page_ids[i] = new_pid;
                    ssd_hashes_to_load.push_back(r.page_hashes[i]);
                    ssd_page_indices.push_back(i);
                    out_match->from_ssd = true;
                }
            }
        }

        auto abandon_cold = [&]() {
            std::lock_guard<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            if (s_int != nullptr) release_slot_pages_locked(*s_int);
            for (int32_t pid : restored_page_ids) decrement_page_ref_locked(pid);
            restored_page_ids.clear();
            *out_match = PrefixMatch{};
        };

        if (!ssd_hashes_to_load.empty()) {
            const size_t n_ssd       = ssd_page_indices.size();
            const size_t num_runners = std::min<size_t>(8, n_ssd);
            std::vector<AlignedBuffer> runner_bufs(num_runners);
            for (size_t r_idx = 0; r_idx < num_runners; ++r_idx) {
                Status st = AlignedBuffer::allocate(geom_.page_bytes, &runner_bufs[r_idx]);
                if (!st.ok()) {
                    abandon_cold();
                    return st;
                }
            }

            const auto t_batch0 = std::chrono::steady_clock::now();
            std::vector<Status> statuses(n_ssd);
            std::atomic<size_t> next_k{0};
            std::atomic<uint64_t> bytes_acc{0};
            std::mutex sc_mu;
            std::condition_variable sc_cv;

            auto run_read_and_scatter = [&](size_t runner_id) {
                uint8_t* stage_ptr = runner_bufs[runner_id].ptr;
                while (true) {
                    const size_t k = next_k.fetch_add(1, std::memory_order_relaxed);
                    if (k >= n_ssd) break;
                    uint64_t b = 0;
                    Status st = ssd_.read_global_page(ssd_hashes_to_load[k], geom_.page_tokens, geom_.kv_dtype,
                                                      stage_ptr, geom_.page_bytes, &b, nullptr);
                    statuses[k] = st;
                    if (st.ok()) {
                        bytes_acc.fetch_add(b, std::memory_order_relaxed);
                        scatter_contiguous_to_physical_page(stage_ptr, restored_page_ids[ssd_page_indices[k]]);
                    }
                }
            };

            size_t active = num_runners;
            for (size_t h = 1; h < num_runners; ++h) {
                ssd_.enqueue_priority_read([&, h]() {
                    run_read_and_scatter(h);
                    std::lock_guard<std::mutex> lk(sc_mu);
                    if (--active == 0) sc_cv.notify_all();
                });
            }
            run_read_and_scatter(0);
            {
                std::unique_lock<std::mutex> lk(sc_mu);
                --active;
                sc_cv.wait(lk, [&]() { return active == 0; });
            }

            const double load_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t_batch0).count();

            for (size_t k = 0; k < n_ssd; ++k) {
                if (!statuses[k].ok()) {
                    abandon_cold(); // header / checksum / identity mismatch == cache miss
                    return Status::Ok();
                }
            }

            out_match->ssd_read_bytes += bytes_acc.load(std::memory_order_relaxed);
            out_match->ssd_load_ms    += load_ms;

            // Hydrate PageNode entries in RAM across fresh Engine restarts.
            radix_.insert_pages(token_ids, pages_to_restore, restored_page_ids.data(), /*on_ssd=*/true);

            std::lock_guard<std::mutex> lock(mu_);
            SlotInternal* s_int = find_slot_locked(slot.seq_id);
            for (size_t k = 0; k < ssd_page_indices.size(); ++k) {
                const int32_t pid = restored_page_ids[ssd_page_indices[k]];
                pages_[pid].in_radix   = true;
                pages_[pid].radix_hash = ssd_hashes_to_load[k];
                radix_.mark_page_in_ram(ssd_hashes_to_load[k], pid);
                radix_.add_page_ref(ssd_hashes_to_load[k]);
                if (s_int != nullptr) {
                    s_int->pinned_page_hashes.push_back(ssd_hashes_to_load[k]);
                }
            }
        }

        std::shared_ptr<RecurrentStateSnapshot> snap_ptr;
        if (r.has_leaf_snapshot) {
            if (r.leaf_in_ram) {
                snap_ptr = radix_.get_ram_leaf_snapshot(r.leaf_entry_hash);
                if (snap_ptr != nullptr) out_match->from_ram = true;
            }
            if (snap_ptr == nullptr && r.leaf_on_ssd && ssd_.is_enabled()) {
                auto loaded = std::make_shared<RecurrentStateSnapshot>();
                uint64_t tail_bytes = 0;
                double   tail_ms    = 0.0;
                Status st = ssd_.read_leaf_tail(r.leaf_entry_hash, loaded.get(), &tail_bytes, &tail_ms);
                if (st.ok()) {
                    snap_ptr = loaded;
                    out_match->from_ssd        = true;
                    out_match->ssd_read_bytes += tail_bytes;
                    out_match->ssd_load_ms    += tail_ms;
                    radix_.insert_leaf_snapshot(token_ids, r.snapshot_len, snap_ptr, true);
                }
            }
            const bool usable = snap_ptr != nullptr && codec_ != nullptr &&
                                snap_ptr->family == codec_->family() &&
                                snap_ptr->layout_version == codec_->layout_version();
            if (!usable && require_snapshot()) {
                abandon_cold();
                return Status::Ok();
            }
            if (!usable) snap_ptr.reset();
        }

        {
            std::lock_guard<std::mutex> lock(mu_);
            slot.full_page_ids = restored_page_ids;
        }
        slot.seq_len = r.effective_resume;
        // Allocate the (partial) resume page BEFORE the codec restores family partial-page rows into it.
        Status cap_st = ensure_capacity(slot, r.effective_resume);
        if (!cap_st.ok()) return cap_st;

        if (snap_ptr != nullptr) {
            Status st = codec_->restore(slot, stream, *snap_ptr, r.effective_resume);
            if (!st.ok()) return st;
            slot.snapshot_len            = snap_ptr->prompt_len;
            out_match->has_leaf_snapshot = true;
            out_match->snapshot_len      = snap_ptr->prompt_len;
        }

        out_match->matched_tokens        = r.effective_resume;
        out_match->raw_matched           = r.raw_matched_tokens;
        out_match->matched_full_page_ids = slot.full_page_ids;
        return Status::Ok();
    }

    Status capture_prompt_snapshot(SequenceKVState& slot,
                                   CudaStream& stream,
                                   const int32_t* token_ids,
                                   uint32_t prompt_len) override {
        if (token_ids == nullptr || prompt_len == 0) {
            return Status::Err(ErrorCode::InvalidArgument, "capture_prompt_snapshot: empty prompt");
        }
        if (!cfg_.enable_prefix_cache) {
            return Status::Ok();
        }

        uint32_t full_pages = prompt_len / geom_.page_tokens;
        std::vector<Hash256> page_hashes;
        std::vector<int32_t> page_ids_snapshot;
        bool all_already_in_radix = true;
        uint32_t active_slots_now = 1;

        {
            std::lock_guard<std::mutex> lock(mu_);
            active_slots_now = static_cast<uint32_t>(seq_to_slot_.size());
            if (slot.full_page_ids.size() < full_pages) {
                full_pages = static_cast<uint32_t>(slot.full_page_ids.size());
            }
            page_ids_snapshot.assign(slot.full_page_ids.begin(), slot.full_page_ids.begin() + full_pages);
            for (uint32_t i = 0; i < full_pages; ++i) {
                const int32_t pid = page_ids_snapshot[i];
                if (pid < 0 || static_cast<size_t>(pid) >= pages_.size() || !pages_[pid].in_radix) {
                    all_already_in_radix = false;
                    break;
                }
            }
        }

        // During high-concurrency bursts (>= 4 active sequences) skip synchronous snapshot copies and SSD
        // staging that would thrash the L1 snapshot cap and stall TTFT; with snapshots required, also skip
        // page insertion so no unmatchable orphan pages enter the radix tree.
        const bool high_concurrency_burst = (active_slots_now >= 4u);
        if (high_concurrency_burst && require_snapshot()) {
            return Status::Ok();
        }
        const bool skip_redundant_tail =
            (slot.snapshot_len > 0 && prompt_len >= slot.snapshot_len &&
             (prompt_len - slot.snapshot_len) < policy_.min_pass_rows);
        // Grid families (e.g. 64-token DeltaNet chunks) snapshot only on the absolute grid.
        const bool on_grid = policy_.floor_to_grid(prompt_len) == prompt_len;

        std::shared_ptr<RecurrentStateSnapshot> snap;
        if (require_snapshot() && !skip_redundant_tail && on_grid) {
            if (snap_opt_enabled()) {
                // Pre-evict LRU RAM snapshots BEFORE allocating the new payload so evicted pre-faulted
                // buffers immediately return to the free-list pool.
                const uint64_t expected_bytes = codec_->snapshot_bytes(slot, prompt_len);
                radix_.evict_ram_snapshots_for_incoming(AlignedBuffer::bucket_capacity(expected_bytes));
            }
            snap = std::make_shared<RecurrentStateSnapshot>();
            Status st = codec_->capture(slot, stream, prompt_len, snap.get());
            if (!st.ok()) return st;
            if (!snapshot_sections_valid(*snap)) {
                return Status::Err(ErrorCode::FormatError, "capture_prompt_snapshot: codec produced invalid sections");
            }
            snap->entry_hash     = compute_leaf_tail_hash(token_ids, prompt_len, build_fp_);
            snap->build_fp       = build_fp_;
            snap->prompt_len     = prompt_len;
            snap->family         = codec_->family();
            snap->layout_version = codec_->layout_version();

            slot.snapshot_len = prompt_len;
            radix_.insert_leaf_snapshot(token_ids, prompt_len, snap, false);
        }

        if (full_pages > 0 && !all_already_in_radix) {
            radix_.insert_pages(token_ids, full_pages, page_ids_snapshot.data(), false, &page_hashes);
            {
                std::lock_guard<std::mutex> lock(mu_);
                SlotInternal* s_int = find_slot_locked(slot.seq_id);
                for (uint32_t i = 0; i < full_pages; ++i) {
                    const int32_t pid = page_ids_snapshot[i];
                    if (pid >= 0 && static_cast<size_t>(pid) < pages_.size() && !pages_[pid].in_radix) {
                        pages_[pid].in_radix   = true;
                        pages_[pid].radix_hash = page_hashes[i];
                        radix_.add_page_ref(page_hashes[i]);
                        if (s_int != nullptr) {
                            s_int->pinned_page_hashes.push_back(page_hashes[i]);
                        }
                    }
                }
            }

            if (ssd_.is_enabled() && !high_concurrency_burst) {
                write_pages_to_ssd_async(page_hashes, page_ids_snapshot, full_pages);
            }
        }

        if (snap != nullptr && ssd_.is_enabled() && !high_concurrency_burst) {
            const Hash256 eh = snap->entry_hash;
            if (ssd_.has_leaf_tail(eh)) {
                radix_.mark_leaf_on_ssd(eh);
            } else if (ssd_.try_claim_async_write(eh)) {
                const uint64_t snap_bytes = snap->payload.size;
                if (!ssd_.try_enqueue_async_write(snap_bytes, [this, snap, eh]() {
                        if (ssd_.write_leaf_tail(*snap).ok()) {
                            radix_.mark_leaf_on_ssd(eh);
                        } else {
                            ssd_.release_async_write_claim(eh);
                        }
                    })) {
                    ssd_.release_async_write_claim(eh);
                }
            }
        }
        return Status::Ok();
    }

    Status open_verify(SequenceKVState& slot, uint32_t candidate_rows) override {
        if (candidate_rows == 0 || candidate_rows > kRingMargin) {
            return Status::Err(ErrorCode::InvalidArgument, "open_verify: candidate_rows must be in [1, kRingMargin]");
        }
        const uint32_t target_len = slot.seq_len + candidate_rows;
        if (target_len > cfg_.max_model_len) {
            return Status::Err(ErrorCode::ContextOverflow, "open_verify: seq_len + candidate_rows exceeds max_model_len");
        }

        Status st = ensure_capacity(slot, target_len);
        if (!st.ok()) return st;

        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = true;
            s_int->open_base_len       = slot.seq_len;
            s_int->open_candidate_rows = candidate_rows;
        }
        return Status::Ok();
    }

    void commit_open(SequenceKVState& slot, uint32_t accepted_plus_bonus) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr && s_int->open_verify_active) {
            const uint32_t delta = std::min(accepted_plus_bonus, s_int->open_candidate_rows);
            slot.seq_len               = s_int->open_base_len + delta;
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        } else {
            slot.seq_len += accepted_plus_bonus;
        }
    }

    void truncate(SequenceKVState& slot, uint32_t new_len) noexcept override {
        std::lock_guard<std::mutex> lock(mu_);
        SlotInternal* s_int = find_slot_locked(slot.seq_id);
        if (s_int != nullptr) {
            s_int->open_verify_active  = false;
            s_int->open_candidate_rows = 0;
        }
        if (new_len < slot.seq_len) {
            slot.seq_len = new_len;
            const uint32_t keep_pages = (new_len + geom_.page_tokens - 1u) / geom_.page_tokens;
            while (slot.full_page_ids.size() > keep_pages) {
                const int32_t pid = slot.full_page_ids.back();
                slot.full_page_ids.pop_back();
                decrement_page_ref_locked(pid);
            }
            sync_page_table_to_gpu_locked(slot);
        }
    }

    uint32_t pages_used() const noexcept override { return pages_used_.load(std::memory_order_relaxed); }
    uint32_t pages_total() const noexcept override { return total_pages_; }
    uint64_t ssd_hits_total() const noexcept override { return ssd_.hits_total(); }
    uint64_t ssd_read_bytes_total() const noexcept override { return ssd_.read_bytes_total(); }
    double   ssd_read_seconds_total() const noexcept override { return ssd_.read_seconds_total(); }

    SsdStore&             ssd_store() noexcept { return ssd_; }
    RadixPrefixTree&      radix_tree() noexcept { return radix_; }
    const KVPoolGeometry& geometry() const noexcept { return geom_; }
    const KVPlaneLayout&  plane_layout() const noexcept { return layout_; }
    const CudaBuffer&     full_pool_slab() const noexcept { return full_pool_slab_; }

private:
    bool require_snapshot() const noexcept { return codec_ != nullptr && cfg_.enable_ring_snapshots; }

    SlotInternal* find_slot_locked(uint32_t seq_id) noexcept {
        auto it = seq_to_slot_.find(seq_id);
        if (it == seq_to_slot_.end()) return nullptr;
        return &slots_[it->second];
    }

    Status ensure_slot_buffers_allocated_locked(SlotInternal& s) {
        if (s.buffers_allocated) return Status::Ok();

        const uint64_t page_table_bytes = align_up(static_cast<uint64_t>(max_pages_per_seq_) * sizeof(int32_t), 128ULL);
        Status st = device_.alloc_pinned_mapped(page_table_bytes, &s.page_table_buf);
        if (!st.ok()) return st;
        if (s.page_table_buf.host_ptr != nullptr) {
            std::memset(s.page_table_buf.host_ptr, 0xFF, static_cast<size_t>(page_table_bytes));
        }

        if (hot_bytes_ > 0) {
            st = device_.alloc_managed(hot_bytes_, 128ULL, &s.hot_bf16_buf);
            if (!st.ok()) return st;
            // Pre-touch 1 byte per 16 KiB page so codec restores never hit page-fault storms.
            auto* p = static_cast<uint8_t*>(s.hot_bf16_buf.host_ptr);
            if (p != nullptr) {
                for (uint64_t off = 0; off < s.hot_bf16_buf.size; off += kSsdFileAlign) p[off] = 0;
            }
        }

        s.state.full_page_table_gpu = s.page_table_buf.view();
        s.state.full_hot_bf16       = s.hot_bf16_buf.valid() ? s.hot_bf16_buf.view() : BufferView{};
        s.buffers_allocated         = true;
        return Status::Ok();
    }

    Status alloc_physical_page_locked(int32_t* out_pid) {
        int32_t pid = -1;
        if (!free_pages_.empty()) {
            pid = free_pages_.back();
            free_pages_.pop_back();
        } else {
            Hash256 evict_hash{};
            int32_t evict_pid = -1;
            if (radix_.select_evictable_ram_page(&evict_hash, &evict_pid) &&
                evict_pid >= 0 && static_cast<size_t>(evict_pid) < pages_.size() &&
                pages_[evict_pid].ref_count == 0) {
                radix_.mark_page_evicted_from_ram(evict_hash);
                pages_[evict_pid].in_radix = false;
                pid = evict_pid;
            }
        }

        if (pid < 0) {
            return Status::Err(ErrorCode::OutOfMemory, "KV global page pool exhausted");
        }

        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count == 0 && !pg.in_radix) {
            pages_used_.fetch_add(1, std::memory_order_relaxed);
        }
        pg.ref_count = 1;
        pg.in_radix  = false;
        *out_pid     = pid;
        return Status::Ok();
    }

    void decrement_page_ref_locked(int32_t pid) noexcept {
        if (pid < 0 || static_cast<size_t>(pid) >= pages_.size()) return;
        PhysicalPage& pg = pages_[pid];
        if (pg.ref_count > 0) {
            pg.ref_count -= 1;
            if (pg.ref_count == 0 && !pg.in_radix) {
                free_pages_.push_back(pid);
                pages_used_.fetch_sub(1, std::memory_order_relaxed);
            }
        }
    }

    void release_slot_pages_locked(SlotInternal& s) noexcept {
        for (const auto& h : s.pinned_page_hashes) {
            radix_.release_page_ref(h);
        }
        s.pinned_page_hashes.clear();
        for (int32_t pid : s.state.full_page_ids) {
            decrement_page_ref_locked(pid);
        }
        s.state.full_page_ids.clear();
    }

    void sync_page_table_to_gpu_locked(SequenceKVState& slot) noexcept {
        if (slot.full_page_table_gpu.host_ptr == nullptr) return;
        auto* dst = static_cast<int32_t*>(slot.full_page_table_gpu.host_ptr);
        const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(slot.full_page_ids.size()), max_pages_per_seq_);
        if (count > 0) {
            std::memcpy(dst, slot.full_page_ids.data(), count * sizeof(int32_t));
        }
    }

    void write_pages_to_ssd_async(const std::vector<Hash256>& page_hashes,
                                  const std::vector<int32_t>& page_ids,
                                  uint32_t full_pages) {
        const uint32_t ptoks  = geom_.page_tokens;
        const KVDtype  dt     = geom_.kv_dtype;
        const uint64_t pbytes = geom_.page_bytes;
        for (uint32_t i = 0; i < full_pages; ++i) {
            const Hash256 ph = page_hashes[i];
            if (ssd_.has_global_page(ph)) {
                radix_.mark_page_on_ssd(ph);
                continue;
            }
            if (!ssd_.try_claim_async_write(ph)) continue;
            const int32_t pid = page_ids[i];
            bool pinned = false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                if (pid >= 0 && static_cast<size_t>(pid) < pages_.size() &&
                    (full_pool_slab_.host_ptr != nullptr || full_pool_slab_.dev_addr != 0)) {
                    pages_[pid].ref_count += 1;
                    radix_.add_page_ref(ph);
                    pinned = true;
                }
            }
            if (!pinned) {
                ssd_.release_async_write_claim(ph);
                continue;
            }
            const bool queued = ssd_.try_enqueue_async_write(pbytes, [this, ph, pid, ptoks, dt, pbytes]() {
                AlignedBuffer page_copy;
                const Status alloc_st = AlignedBuffer::allocate(pbytes, &page_copy);
                if (alloc_st.ok()) {
                    gather_physical_page_to_contiguous(pid, page_copy.ptr);
                }
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    radix_.release_page_ref(ph);
                    decrement_page_ref_locked(pid);
                }
                if (alloc_st.ok() && ssd_.write_global_page(ph, ptoks, dt, page_copy.ptr, pbytes).ok()) {
                    radix_.mark_page_on_ssd(ph);
                } else {
                    ssd_.release_async_write_claim(ph);
                }
            });
            if (!queued) {
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    radix_.release_page_ref(ph);
                    decrement_page_ref_locked(pid);
                }
                ssd_.release_async_write_claim(ph);
            }
        }
    }

    // Gather physical page `pid` (every layer, every plane) into the contiguous `.ips` payload `dst`.
    void gather_physical_page_to_contiguous(int32_t pid, uint8_t* dst) const noexcept {
        if (dst == nullptr || pid < 0) return;
        const bool has_host = full_pool_slab_.host_ptr != nullptr;
        if (!has_host && full_pool_slab_.dev_addr == 0) return;
        const uint8_t* base = has_host
                                  ? static_cast<const uint8_t*>(full_pool_slab_.host_ptr)
                                  : reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(full_pool_slab_.dev_addr));
#if STATOR_HAS_CUDA
        if (!has_host) (void)cudaSetDevice(device_.caps().device_id);
#endif
        uint64_t dst_off = 0;
        for (uint32_t l = 0; l < layout_.num_layers; ++l) {
            for (uint32_t p = 0; p < kNumKVPlanes; ++p) {
                const uint64_t chunk = layout_.plane_page_bytes[p];
                if (chunk == 0) continue;
                const uint8_t* src_p = base + layout_.offset(l, p, static_cast<uint64_t>(pid), total_pages_);
                if (has_host) {
                    std::memcpy(dst + dst_off, src_p, static_cast<size_t>(chunk));
                } else {
#if STATOR_HAS_CUDA
                    (void)cudaMemcpy(dst + dst_off, src_p, static_cast<size_t>(chunk), cudaMemcpyDeviceToHost);
#endif
                }
                dst_off += chunk;
            }
        }
    }

    // Scatter a contiguous `.ips` payload `src` into physical page `pid` (every layer, every plane).
    void scatter_contiguous_to_physical_page(const uint8_t* src, int32_t pid) noexcept {
        if (src == nullptr || pid < 0) return;
        const bool has_host = full_pool_slab_.host_ptr != nullptr;
        if (!has_host && full_pool_slab_.dev_addr == 0) return;
        uint8_t* base = has_host
                            ? static_cast<uint8_t*>(full_pool_slab_.host_ptr)
                            : reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(full_pool_slab_.dev_addr));
#if STATOR_HAS_CUDA
        if (!has_host) (void)cudaSetDevice(device_.caps().device_id);
#endif
        uint64_t src_off = 0;
        for (uint32_t l = 0; l < layout_.num_layers; ++l) {
            for (uint32_t p = 0; p < kNumKVPlanes; ++p) {
                const uint64_t chunk = layout_.plane_page_bytes[p];
                if (chunk == 0) continue;
                uint8_t* dst_p = base + layout_.offset(l, p, static_cast<uint64_t>(pid), total_pages_);
                if (has_host) {
                    std::memcpy(dst_p, src + src_off, static_cast<size_t>(chunk));
                } else {
#if STATOR_HAS_CUDA
                    (void)cudaMemcpy(dst_p, src + src_off, static_cast<size_t>(chunk), cudaMemcpyHostToDevice);
#endif
                }
                src_off += chunk;
            }
        }
    }

    // Copy physical page `src_pid` to `dst_pid` across every layer and plane (COW).
    void copy_physical_page_locked(int32_t src_pid, int32_t dst_pid) noexcept {
        if (src_pid == dst_pid || src_pid < 0 || dst_pid < 0) return;
        const bool has_host = full_pool_slab_.host_ptr != nullptr;
        if (!has_host && full_pool_slab_.dev_addr == 0) return;
        uint8_t* base = has_host
                            ? static_cast<uint8_t*>(full_pool_slab_.host_ptr)
                            : reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(full_pool_slab_.dev_addr));
#if STATOR_HAS_CUDA
        if (!has_host) (void)cudaSetDevice(device_.caps().device_id);
#endif
        for (uint32_t l = 0; l < layout_.num_layers; ++l) {
            for (uint32_t p = 0; p < kNumKVPlanes; ++p) {
                const uint64_t chunk = layout_.plane_page_bytes[p];
                if (chunk == 0) continue;
                uint8_t* dst_p       = base + layout_.offset(l, p, static_cast<uint64_t>(dst_pid), total_pages_);
                const uint8_t* src_p = base + layout_.offset(l, p, static_cast<uint64_t>(src_pid), total_pages_);
                if (has_host) {
                    std::memcpy(dst_p, src_p, static_cast<size_t>(chunk));
                } else {
#if STATOR_HAS_CUDA
                    (void)cudaMemcpy(dst_p, src_p, static_cast<size_t>(chunk), cudaMemcpyDeviceToDevice);
#endif
                }
            }
        }
    }

    CudaDevice&          device_;
    EngineConfig         cfg_;
    Hash256              build_fp_{};
    KVPoolGeometry       geom_{};
    KVPlaneLayout        layout_{};
    RecurrentStateCodec* codec_ = nullptr;
    ResumePolicy         policy_{};
    uint64_t             hot_bytes_         = 0;
    uint32_t             max_pages_per_seq_ = 0;
    uint32_t             total_pages_       = 0;
    CudaBuffer           full_pool_slab_;

    mutable std::mutex                      mu_;
    std::vector<SlotInternal>               slots_;
    std::unordered_map<uint32_t, uint32_t>  seq_to_slot_;
    std::vector<PhysicalPage>               pages_;
    std::vector<int32_t>                    free_pages_;
    std::atomic<uint32_t>                   pages_used_{0};

    RadixPrefixTree                         radix_;
    SsdStore                                ssd_;
};

void flush_kv_cache_async_writes(KVCacheManager& mgr) {
    static_cast<KVCacheManagerImpl&>(mgr).ssd_store().flush_async_writes();
}

} // namespace stator::cache

namespace stator {

Status KVCacheManager::create(CudaDevice& device,
                              const EngineConfig& cfg,
                              const KVPoolGeometry& geom,
                              RecurrentStateCodec* codec,
                              const Hash256& build_fp,
                              std::unique_ptr<KVCacheManager>* out) {
    if (out == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "KVCacheManager::create: out is null");
    }
    if (geom.page_tokens == 0) {
        return Status::Err(ErrorCode::InvalidArgument, "KVCacheManager::create: page_tokens must be > 0");
    }
    auto mgr = std::make_unique<cache::KVCacheManagerImpl>(device, cfg, geom, codec, build_fp);
    Status st = mgr->init();
    if (!st.ok()) return st;
    *out = std::move(mgr);
    return Status::Ok();
}

const KVPoolGeometry& kv_pool_geometry(const KVCacheManager& mgr) noexcept {
    static const KVPoolGeometry kEmptyGeom{};
    const auto* impl = dynamic_cast<const cache::KVCacheManagerImpl*>(&mgr);
    return impl ? impl->geometry() : kEmptyGeom;
}

FullLayerKVViews get_full_layer_kv_views(const KVCacheManager& mgr, const SequenceKVState& slot, uint32_t layer) {
    FullLayerKVViews v{};
    const auto* impl = dynamic_cast<const cache::KVCacheManagerImpl*>(&mgr);
    if (!impl) {
        v.kv_hot_bf16 = slot.full_hot_bf16;
        v.page_table = slot.full_page_table_gpu;
        return v;
    }
    const KVPoolGeometry& g = impl->geometry();
    if (layer >= g.spec.num_full_layers) return v;

    const cache::KVPlaneLayout& L = impl->plane_layout();
    const CudaBuffer& slab = impl->full_pool_slab();
    const uint64_t npages = impl->pages_total();
    if (slab.valid()) {
        BufferView* planes[cache::kNumKVPlanes] = {&v.kv_cache_k, &v.kv_cache_v, &v.kv_scales_k, &v.kv_scales_v,
                                                   &v.index_keys};
        for (uint32_t p = 0; p < cache::kNumKVPlanes; ++p) {
            const uint64_t bytes = npages * L.plane_page_bytes[p];
            if (bytes == 0) continue;
            *planes[p] = slab.view(L.offset(layer, p, 0, npages), bytes);
        }
    }
    if (slot.full_hot_bf16.valid()) {
        const uint64_t per_layer = slot.full_hot_bf16.size / g.spec.num_full_layers;
        v.kv_hot_bf16 = slot.full_hot_bf16.slice(static_cast<uint64_t>(layer) * per_layer, per_layer);
    }
    v.page_table = slot.full_page_table_gpu;
    return v;
}

} // namespace stator
