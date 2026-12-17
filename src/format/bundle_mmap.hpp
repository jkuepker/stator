#pragma once

// src/format/bundle_mmap.hpp — Generic `.stator` / `.dynamo` v1/v2 bundle loader for Linux/CUDA (and CPU-only
// hosts), the pure-C++ port of dynamo's Metal `BundleMmap`.
//
//   - WIRED slab   [data_offset, +data_bytes): streamed with O_DIRECT (+ POSIX_FADV_DONTNEED) through ONE
//     aligned bounce buffer (default 16 MiB, pinned when a CudaDevice is given) straight into a device
//     allocation (`CudaDevice::alloc_device`) — the page cache never holds a second copy of the weights.
//     Filesystems that reject O_DIRECT (EINVAL on tmpfs / some NFS) and non-Linux hosts transparently fall
//     back to buffered pread + fadvise(DONTNEED). Without a device the slab lands in one 16 KiB-aligned host
//     block instead. `wire_weights_on_start = false` demand-maps the slab (mmap) instead of streaming it.
//   - UNWIRED slab [unwired_data_offset, +unwired_data_bytes) (v2 only): demand-paged
//     mmap(PROT_READ, MAP_PRIVATE) + madvise(MADV_RANDOM) so the kernel can reclaim cold pages under memory
//     pressure (Qwen4's 19.074 GiB PLE table). Never copied to the device, never counted as wired.
//
// Family weight resolution (`src/models/<family>/`) builds its layer structs from `find_tensor` at load.
// This file never includes a family header and never uses a family constant (AGENTS.md §3.3).

#include "stator/cuda_ctx.hpp"
#include "stator/format.hpp"
#include "stator/types.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace stator {

namespace format {

// Overflow-safe `offset + bytes <= limit` (never forms offset + bytes).
constexpr bool range_within(uint64_t offset, uint64_t bytes, uint64_t limit) noexcept {
    return offset <= limit && bytes <= limit - offset;
}

} // namespace format

inline constexpr uint64_t kWiredBounceBytes = 16ULL * 1024 * 1024;  // O_DIRECT bounce buffer (page aligned)
inline constexpr uint64_t kDirectIoAlign    = 4096;                // O_DIRECT offset/length/buffer granule

struct TensorEntry {
    StatorTensorDesc desc    = {};      // v1: desc.tensor_flags forced to 0
    BufferView       data;              // payload view (host_ptr set unless the wired slab is device-resident)
    BufferView       aux;               // companion view (empty when aux_bytes == 0)
    bool             unwired = false;   // lives in the unwired slab (kTensorUnwired)
};

struct BundleLoadOptions {
    bool     verify_xxh64_checksums = false;  // verify every non-zero StatorTensorDesc::checksum_xxh64 at load
    bool     require_nonzero_blake3 = false;  // reject an all-zero model_fp_blake3
    bool     wire_weights_on_start  = true;   // stream the wired slab (true) vs demand-map it (false)
    bool     prefault_unwired       = false;  // pre-fault the unwired slab instead of madvise(MADV_RANDOM)
    bool     allow_direct_io        = true;   // attempt O_DIRECT for the wired slab (Linux)
    uint64_t bounce_bytes           = kWiredBounceBytes;  // wired streaming chunk (rounded down to 4 KiB)
    // Optional EXTERNAL unwired slab (e.g. a local-NVMe table kept beside a wired-only bundle): the whole file is
    // demand-mapped read-only (mmap PROT_READ + MAP_PRIVATE, MADV_RANDOM or prefault_unwired) and never wired.
    // Empty = none. A missing / empty / non-regular file fails the load. Kept LAST so aggregate init stays valid.
    std::string external_unwired_path{};
};

struct BundleLoadStats {
    bool     used_direct_io       = false;  // at least one O_DIRECT read succeeded
    bool     direct_io_rejected   = false;  // O_DIRECT open/read rejected (EINVAL) => buffered fallback
    uint64_t bytes_read           = 0;      // wired payload bytes read from the file
    uint64_t read_calls           = 0;      // pread calls issued for the wired slab
    uint64_t bounce_bytes         = 0;      // chunk size actually used
};

// Structural, overflow-safe bundle validation of a decoded header against the actual file size:
// truncation, JSON range [4096, data_offset), 16 KiB wired size, table size and table range.
Status validate_bundle_layout(const StatorHeader& h, uint64_t file_size);

class BundleMmap {
public:
    ~BundleMmap();

    BundleMmap(const BundleMmap&) = delete;
    BundleMmap& operator=(const BundleMmap&) = delete;
    BundleMmap(BundleMmap&&) = delete;
    BundleMmap& operator=(BundleMmap&&) = delete;

    // Load and validate a bundle. `device` may be nullptr (CPU-only inspection / unit tests): the wired slab
    // is then read into an aligned host block and every view carries host_ptr + dev_addr == host address.
    static Status load(const std::string& path, CudaDevice* device, const BundleLoadOptions& opts,
                       std::unique_ptr<BundleMmap>* out);
    static Status open(const std::string& path, CudaDevice* device, const BundleLoadOptions& opts,
                       std::unique_ptr<BundleMmap>* out) {
        return load(path, device, opts, out);
    }

    const StatorHeader&             header() const noexcept { return header_; }
    const BundleInfo&               info() const noexcept { return info_; }
    std::string_view                json_metadata() const noexcept { return info_.json_meta; }
    const TensorEntry*              find_tensor(std::string_view name) const noexcept;
    const std::vector<TensorEntry>& tensors() const noexcept { return tensors_; }
    const BundleLoadStats&          load_stats() const noexcept { return stats_; }

    uint64_t wired_mapped_bytes() const noexcept { return wired_.len; }
    uint64_t unwired_mapped_bytes() const noexcept { return unwired_.len; }
    // True when the wired slab lives in a CudaDevice allocation (wired_data_ptr() is then null on real CUDA).
    bool     wired_on_device() const noexcept { return wired_.mode == SlabMode::DeviceBuffer; }
    // Host address of the wired slab (null when device-resident on a real GPU).
    const void* wired_data_ptr() const noexcept;
    // Host address of the demand-paged unwired slab (null when the bundle has none).
    const void* unwired_host_ptr() const noexcept { return unwired_.ptr; }
    const void* unwired_data_ptr() const noexcept { return unwired_.ptr; }
    const CudaBuffer& wired_device_buffer() const noexcept { return wired_dev_; }

    // Bounds-checked sub-views of a slab (empty view on zero length or out-of-range).
    BufferView wired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept;
    BufferView unwired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept;

    // External unwired slab (BundleLoadOptions::external_unwired_path). When the bundle has NO internal unwired slab
    // (unwired_data_bytes == 0) the external mapping IS the unwired slab, so unwired_host_ptr() / unwired_data_ptr() /
    // unwired_mapped_bytes() / unwired_slice() serve it too. When the bundle also has an internal unwired slab, the
    // external file is held separately and ONLY the external_unwired_* accessors reach it (the unwired_* accessors keep
    // serving the internal slab). Descriptors never reference the external file (kTensorUnwired still requires an
    // internal slab). release_wired() leaves it untouched.
    bool               has_external_unwired() const noexcept { return has_external_; }
    const std::string& external_unwired_path() const noexcept { return external_path_; }
    const void*        external_unwired_ptr() const noexcept { return external_slab().ptr; }
    uint64_t           external_unwired_bytes() const noexcept { return external_slab().len; }
    BufferView         external_unwired_slice(uint64_t rel_offset, uint64_t byte_len) const noexcept;

    // Frees the WIRED slab (device allocation, host block or mmap) once a consumer has copied everything it still
    // needs out of it (e.g. per-rank TP shards). Every wired TensorEntry keeps its descriptor but its data / aux views
    // are reset to empty, so find_tensor never hands out a dangling view; wired_mapped_bytes() becomes 0 and
    // wired_slice() returns empty views. The UNWIRED slab (and every unwired TensorEntry) is untouched. Idempotent.
    // The caller must ensure no in-flight GPU work still reads the slab (synchronise first).
    void release_wired() noexcept;
    bool wired_released() const noexcept { return wired_released_; }

private:
    BundleMmap() = default;

    enum class SlabMode : uint8_t { None, Mmap, HostBuffer, DeviceBuffer };

    struct Slab {
        SlabMode  mode     = SlabMode::None;
        uint8_t*  ptr      = nullptr;  // first slab byte (host address; null for a device-resident slab)
        uint64_t  len      = 0;        // slab length in bytes
        void*     map_base = nullptr;  // mmap base (page aligned) when mode == Mmap
        uint64_t  map_len  = 0;
    };

    struct NameHash {
        using is_transparent = void;
        size_t operator()(std::string_view s) const noexcept { return std::hash<std::string_view>{}(s); }
    };

    void       release() noexcept;
    static void free_slab(Slab* s) noexcept;
    BufferView slice(const Slab& slab, bool unwired, uint64_t rel_offset, uint64_t byte_len) const noexcept;
    // Slab holding the external file: unwired_ when it doubles as the unwired slab, else ext_unwired_.
    const Slab& external_slab() const noexcept { return external_is_unwired_ ? unwired_ : ext_unwired_; }

    StatorHeader             header_ = {};
    BundleInfo               info_;
    BundleLoadStats          stats_;
    Slab                     wired_;
    Slab                     unwired_;
    Slab                     ext_unwired_;                // external file when an internal unwired slab exists
    std::string              external_path_;
    bool                     has_external_         = false;
    bool                     external_is_unwired_  = false;  // external mapping lives in unwired_ (single owner)
    CudaBuffer               wired_dev_;  // backing allocation when wired_.mode == DeviceBuffer
    bool                     wired_released_ = false;  // release_wired() ran (wired views are empty)
    std::vector<TensorEntry> tensors_;
    std::unordered_map<std::string, size_t, NameHash, std::equal_to<>> index_;
};

// pread() of the 4096 B header + JSON metadata only (no mmap, no CUDA): decode_bundle_header, structural
// validation, then fill `path` and `json_meta` and validate v2 JSON metadata. Used by ModelRegistry::peek_bundle.
Status peek_bundle_info(const std::string& path, BundleInfo* out);

} // namespace stator
