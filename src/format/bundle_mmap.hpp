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

// Overflow-safe `offset + bytes <= limit` (never forms offset + bytes); shared with armature::format.
using armature::format::range_within;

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
    bool     prefault_unwired       = false;  // pre-fault the unwired slab at load (stops below 16 GiB MemAvailable)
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

// -------------------------------------------------------------------------------------------------
// Guarded pre-fault of the unwired slab (pure policy: no I/O, unit-testable with a simulated MemAvailable).
//
// A cold MADV_RANDOM table costs one major fault per row read (Qwen4 PLE: 16 per token). Pre-faulting it once at
// startup removes them, but GB10 swaps and hangs when unified memory runs out, so the pass is bounded twice:
//   1. admission: an automatic pass needs MemAvailable > slab + kPrefaultMinHeadroomBytes;
//   2. abort:     MemAvailable is re-read before EVERY kPrefaultChunkBytes chunk and the pass stops (keeping what is
//                 already resident) once the headroom is below kPrefaultAbortHeadroomBytes.
// Linux counts the clean pages we just touched as still available, so an automatic pass measures headroom NET of them
// (memory left without evicting the table again). An explicit --prefault-unwired skips admission and uses the raw
// MemAvailable value: the operator accepted a tighter box, but never one below the abort floor.
// -------------------------------------------------------------------------------------------------
inline constexpr uint64_t kPrefaultMinHeadroomBytes   = 20ULL << 30;
inline constexpr uint64_t kPrefaultAbortHeadroomBytes = 16ULL << 30;
inline constexpr uint64_t kPrefaultChunkBytes         = 1ULL << 30;

enum class PrefaultOutcome : uint8_t {
    NoSlab,            // nothing to pre-fault
    Completed,         // every page touched
    SkippedOptOut,     // automatic pass disabled by the caller
    SkippedNoMemInfo,  // automatic pass: MemAvailable unknown
    SkippedLowMemory,  // automatic pass: admission failed
    AbortedLowMemory,  // stopped early; touched_bytes are resident
};

struct PrefaultReport {
    PrefaultOutcome outcome             = PrefaultOutcome::NoSlab;
    bool            explicit_request    = false;
    uint64_t        slab_bytes          = 0;
    uint64_t        touched_bytes       = 0;
    uint64_t        mem_available_bytes = 0;  // last MemAvailable reading (0 = never read)
    double          elapsed_ms          = 0.0;
};

// Admission rule of the automatic pass: mem_available > unwired + min_headroom (strict, overflow-safe).
constexpr bool should_auto_prefault_unwired(uint64_t unwired_bytes, uint64_t mem_available_bytes,
                                            uint64_t min_headroom_bytes = kPrefaultMinHeadroomBytes) noexcept {
    return unwired_bytes > 0 && mem_available_bytes > min_headroom_bytes &&
           mem_available_bytes - min_headroom_bytes > unwired_bytes;
}

// May the next chunk be touched, `touched_bytes` into the pass?
constexpr bool prefault_headroom_ok(uint64_t mem_available_bytes, uint64_t touched_bytes, bool explicit_request,
                                    uint64_t abort_headroom_bytes = kPrefaultAbortHeadroomBytes) noexcept {
    const uint64_t pinned = explicit_request ? 0 : touched_bytes;
    return mem_available_bytes >= pinned && mem_available_bytes - pinned >= abort_headroom_bytes;
}

// Drives one pass. read_available: bool(uint64_t* bytes), false = unknown. touch: void(uint64_t offset, uint64_t len).
// An explicit request on a host without meminfo proceeds unguarded; an automatic one never touches a page blind.
template <class ReadAvailable, class Touch>
PrefaultReport run_guarded_prefault(uint64_t slab_bytes, bool explicit_request, bool opt_out,
                                    ReadAvailable&& read_available, Touch&& touch,
                                    uint64_t chunk_bytes = kPrefaultChunkBytes) {
    PrefaultReport r{};
    r.slab_bytes       = slab_bytes;
    r.explicit_request = explicit_request;
    if (slab_bytes == 0) return r;
    if (!explicit_request) {
        if (opt_out) {
            r.outcome = PrefaultOutcome::SkippedOptOut;
            return r;
        }
        if (!read_available(&r.mem_available_bytes)) {
            r.outcome = PrefaultOutcome::SkippedNoMemInfo;
            return r;
        }
        if (!should_auto_prefault_unwired(slab_bytes, r.mem_available_bytes)) {
            r.outcome = PrefaultOutcome::SkippedLowMemory;
            return r;
        }
    }
    const uint64_t chunk = chunk_bytes > 0 ? chunk_bytes : kPrefaultChunkBytes;
    while (r.touched_bytes < slab_bytes) {
        uint64_t avail = 0;
        const bool known = read_available(&avail);
        if (known) r.mem_available_bytes = avail;
        if (known ? !prefault_headroom_ok(avail, r.touched_bytes, explicit_request) : !explicit_request) {
            r.outcome = PrefaultOutcome::AbortedLowMemory;
            return r;
        }
        const uint64_t left = slab_bytes - r.touched_bytes;
        const uint64_t n    = left < chunk ? left : chunk;
        touch(r.touched_bytes, n);
        r.touched_bytes += n;
    }
    r.outcome = PrefaultOutcome::Completed;
    return r;
}

// One-line human-readable summary ("PLE prefaulted 19.07 GiB in 5210 ms ..." / "... skipped: <reason> ...").
std::string describe_prefault(const PrefaultReport& r, std::string_view what);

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

    // Guarded pre-fault of the unwired slab (see run_guarded_prefault): per chunk MADV_WILLNEED + one read per page, then
    // MADV_RANDOM again so a page evicted later is refaulted alone. Best called once every large allocation is done,
    // so MemAvailable describes the steady state. Safe to repeat (resident pages only cost the touch).
    PrefaultReport prefault_unwired(bool explicit_request, bool opt_out = false) const;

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
    static PrefaultReport prefault_slab(const Slab& slab, bool explicit_request, bool opt_out);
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
