// src/cuda/vmm_slab.cpp — Stable-VA Growable GPU Slab Pool (`cuMemAddressReserve` / `cuMemCreate` / `cuMemMap`)
// driven by `armature::cache::ChunkedSlabPlanner`.

#include "cuda/vmm_slab.hpp"

#include "cuda/cuda_internal.hpp"
#include "cuda/oom_guard.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

#if STATOR_HAS_CUDA
#  include <cuda.h>
#  include <cuda_runtime.h>
#  include <dlfcn.h>
#else
#  include <sys/mman.h>
#  include <unistd.h>
#endif

namespace stator::cuda {

namespace {

#if STATOR_HAS_CUDA

struct VmmDriverApi {
    using FnDeviceGet               = decltype(&::cuDeviceGet);
    using FnDeviceGetAttribute      = decltype(&::cuDeviceGetAttribute);
    using FnGetAllocGranularity     = decltype(&::cuMemGetAllocationGranularity);
    using FnAddressReserve          = decltype(&::cuMemAddressReserve);
    using FnAddressFree             = decltype(&::cuMemAddressFree);
    using FnCreate                  = decltype(&::cuMemCreate);
    using FnMap                     = decltype(&::cuMemMap);
    using FnSetAccess               = decltype(&::cuMemSetAccess);
    using FnUnmap                   = decltype(&::cuMemUnmap);
    using FnRelease                 = decltype(&::cuMemRelease);
    using FnGetErrorString          = decltype(&::cuGetErrorString);

    FnDeviceGet           device_get                = nullptr;
    FnDeviceGetAttribute  device_get_attribute      = nullptr;
    FnGetAllocGranularity mem_get_alloc_granularity = nullptr;
    FnAddressReserve      mem_address_reserve       = nullptr;
    FnAddressFree         mem_address_free          = nullptr;
    FnCreate              mem_create                = nullptr;
    FnMap                 mem_map                   = nullptr;
    FnSetAccess           mem_set_access            = nullptr;
    FnUnmap               mem_unmap                 = nullptr;
    FnRelease             mem_release               = nullptr;
    FnGetErrorString      get_error_string          = nullptr;
    bool                  ok                        = false;
};

template <typename Fn>
bool load_driver_sym(void* lib, const char* name, Fn* out) noexcept {
    void* p = (lib != nullptr) ? ::dlsym(lib, name) : nullptr;
    if (p == nullptr) p = ::dlsym(RTLD_DEFAULT, name);
    if (p == nullptr) return false;
    std::memcpy(out, &p, sizeof(Fn));
    return true;
}

const VmmDriverApi& vmm_driver() noexcept {
    static const VmmDriverApi api = []() {
        VmmDriverApi a{};
        void* lib = ::dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (lib == nullptr) lib = ::dlopen("libcuda.so", RTLD_LAZY | RTLD_LOCAL);
        bool all = true;
        all &= load_driver_sym(lib, "cuDeviceGet", &a.device_get);
        all &= load_driver_sym(lib, "cuDeviceGetAttribute", &a.device_get_attribute);
        all &= load_driver_sym(lib, "cuMemGetAllocationGranularity", &a.mem_get_alloc_granularity);
        all &= load_driver_sym(lib, "cuMemAddressReserve", &a.mem_address_reserve);
        all &= load_driver_sym(lib, "cuMemAddressFree", &a.mem_address_free);
        all &= load_driver_sym(lib, "cuMemCreate", &a.mem_create);
        all &= load_driver_sym(lib, "cuMemMap", &a.mem_map);
        all &= load_driver_sym(lib, "cuMemSetAccess", &a.mem_set_access);
        all &= load_driver_sym(lib, "cuMemUnmap", &a.mem_unmap);
        all &= load_driver_sym(lib, "cuMemRelease", &a.mem_release);
        (void)load_driver_sym(lib, "cuGetErrorString", &a.get_error_string);
        a.ok = all;
        return a;
    }();
    return api;
}

Status cu_err(const VmmDriverApi& api, CUresult r, const char* what) {
    const char* msg = nullptr;
    if (api.get_error_string != nullptr) (void)api.get_error_string(r, &msg);
    const ErrorCode code = (r == CUDA_ERROR_OUT_OF_MEMORY) ? ErrorCode::OutOfMemory : ErrorCode::BackendError;
    return Status::Err(code, std::string(what) + ": " +
                                 (msg != nullptr ? msg : ("CUresult " + std::to_string(static_cast<int>(r)))));
}

CUmemAllocationProp make_alloc_prop(int device_id) noexcept {
    CUmemAllocationProp prop{};
    prop.type          = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id   = device_id;
    return prop;
}

CUmemAccessDesc make_access_desc(int device_id) noexcept {
    CUmemAccessDesc desc{};
    desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    desc.location.id   = device_id;
    desc.flags         = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    return desc;
}

bool ensure_cuda_context(int device_id) noexcept {
    if (cudaSetDevice(device_id) != cudaSuccess) return false;
    return cudaFree(nullptr) == cudaSuccess;
}

static_assert(sizeof(CUmemGenericAllocationHandle) <= sizeof(uint64_t),
              "CUmemGenericAllocationHandle must fit in uint64_t");
static_assert(sizeof(CUdeviceptr) <= sizeof(uint64_t), "CUdeviceptr must fit in uint64_t");

#endif // STATOR_HAS_CUDA

} // namespace

// ---------------------------------------------------------------------------------------------------------------------
// Probe & Factory
// ---------------------------------------------------------------------------------------------------------------------
VmmCapabilities VmmSlabPool::probe(int device_id) noexcept {
    VmmCapabilities caps{};
#if STATOR_HAS_CUDA
    caps.host_fallback = false;
    const VmmDriverApi& api = vmm_driver();
    if (!api.ok || device_id < 0 || !ensure_cuda_context(device_id)) return caps;

    CUdevice cu_dev = 0;
    if (api.device_get(&cu_dev, device_id) != CUDA_SUCCESS) return caps;

    int vmm_flag = 0;
    if (api.device_get_attribute(&vmm_flag, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) !=
            CUDA_SUCCESS ||
        vmm_flag == 0) {
        return caps;
    }

    const CUmemAllocationProp prop = make_alloc_prop(device_id);
    size_t min_g = 0;
    size_t rec_g = 0;
    if (api.mem_get_alloc_granularity(&min_g, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        min_g == 0u) {
        return caps;
    }
    if (api.mem_get_alloc_granularity(&rec_g, &prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED) != CUDA_SUCCESS ||
        rec_g == 0u) {
        rec_g = min_g;
    }
    caps.supported             = true;
    caps.min_granularity_bytes = static_cast<uint64_t>(min_g);
    caps.rec_granularity_bytes = static_cast<uint64_t>(rec_g);
    return caps;
#else
    (void)device_id;
    caps.supported             = true;
    caps.host_fallback         = true;
    caps.min_granularity_bytes = kVmmDefaultAlignmentBytes;
    caps.rec_granularity_bytes = kVmmDefaultAlignmentBytes;
    return caps;
#endif
}

Status VmmSlabPool::create(const VmmSlabConfig& cfg, std::unique_ptr<VmmSlabPool>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create: null out");
    out->reset();
    if (cfg.device_id < 0) return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create: negative device_id");
    if (cfg.max_granules == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create: max_granules must be > 0");
    }
    if (!detail::is_pow2(cfg.alignment_bytes) || cfg.granule_bytes == 0u ||
        (cfg.granule_bytes % cfg.alignment_bytes) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "VmmSlabPool::create: granule_bytes must be a positive multiple of pow2 alignment_bytes");
    }

    const VmmCapabilities caps = probe(cfg.device_id);
    if (!caps.supported) {
        return Status::Err(ErrorCode::Unsupported,
                           "VmmSlabPool::create: CUDA virtual memory management is not supported on this device");
    }
    if (caps.min_granularity_bytes == 0u || !detail::is_pow2(caps.min_granularity_bytes)) {
        return Status::Err(ErrorCode::BackendError, "VmmSlabPool::create: invalid driver VMM granularity");
    }
    if ((cfg.granule_bytes % caps.min_granularity_bytes) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "VmmSlabPool::create: granule_bytes (" + std::to_string(cfg.granule_bytes) +
                               ") is not a multiple of driver granularity (" +
                               std::to_string(caps.min_granularity_bytes) + ")");
    }

    const uint64_t eff_align = std::max(cfg.alignment_bytes, caps.min_granularity_bytes);
    if ((cfg.granule_bytes % eff_align) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "VmmSlabPool::create: granule_bytes must be a multiple of effective alignment");
    }

    armature::cache::ChunkedSlabConfig pcfg{};
    pcfg.granule_bytes   = cfg.granule_bytes;
    pcfg.alignment_bytes = eff_align;
    pcfg.max_granules    = cfg.max_granules;

    VmmSlabConfig resolved_cfg = cfg;
    resolved_cfg.alignment_bytes = eff_align;

    std::unique_ptr<VmmSlabPool> pool(new VmmSlabPool(resolved_cfg, caps, pcfg, nullptr));
    *out = std::move(pool);
    return Status::Ok();
}

Status VmmSlabPool::create_with_ops(const VmmSlabConfig& cfg, const VmmBackendOps& ops,
                                    std::unique_ptr<VmmSlabPool>* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create_with_ops: null out");
    out->reset();
    if (ops.reserve_va == nullptr || ops.free_va == nullptr || ops.create_granule == nullptr ||
        ops.destroy_granule == nullptr || ops.map_granule == nullptr || ops.unmap_granule == nullptr) {
        return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create_with_ops: incomplete backend ops");
    }
    if (cfg.device_id < 0) {
        return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create_with_ops: negative device_id");
    }
    if (cfg.max_granules == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "VmmSlabPool::create_with_ops: max_granules must be > 0");
    }
    if (!detail::is_pow2(cfg.alignment_bytes) || cfg.granule_bytes == 0u ||
        (cfg.granule_bytes % cfg.alignment_bytes) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "VmmSlabPool::create_with_ops: granule_bytes must be a positive multiple of pow2 alignment");
    }

    VmmCapabilities caps{};
    caps.supported             = true;
    caps.host_fallback         = true;
    caps.min_granularity_bytes = cfg.alignment_bytes;
    caps.rec_granularity_bytes = cfg.alignment_bytes;

    armature::cache::ChunkedSlabConfig pcfg{};
    pcfg.granule_bytes   = cfg.granule_bytes;
    pcfg.alignment_bytes = cfg.alignment_bytes;
    pcfg.max_granules    = cfg.max_granules;

    std::unique_ptr<VmmSlabPool> pool(new VmmSlabPool(cfg, caps, pcfg, &ops));
    *out = std::move(pool);
    return Status::Ok();
}

VmmSlabPool::VmmSlabPool(const VmmSlabConfig& cfg, const VmmCapabilities& caps,
                         const armature::cache::ChunkedSlabConfig& planner_cfg, const VmmBackendOps* custom_ops)
    : cfg_(cfg),
      caps_(caps),
      ops_(custom_ops != nullptr ? *custom_ops : VmmBackendOps{}),
      has_custom_ops_(custom_ops != nullptr),
      eff_align_(planner_cfg.alignment_bytes),
      planner_(planner_cfg) {}

VmmSlabPool::~VmmSlabPool() {
    std::vector<uint32_t> live_ids;
    live_ids.reserve(regions_.size());
    for (const auto& [id, _] : regions_) live_ids.push_back(id);
    for (uint32_t id : live_ids) (void)release(id);
    (void)trim(0u);
}

// ---------------------------------------------------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------------------------------------------------
uint64_t VmmSlabPool::granules_for(uint64_t bytes) const noexcept {
    return bytes / cfg_.granule_bytes + ((bytes % cfg_.granule_bytes) != 0u ? 1u : 0u);
}

Status VmmSlabPool::check_oom_for_new_granules(uint32_t new_granules, const char* what) const {
    if (!cfg_.enforce_oom_guard || new_granules == 0u) return Status::Ok();
#if defined(__linux__)
    if (uint64_t(new_granules) > UINT64_MAX / cfg_.granule_bytes) {
        return Status::Err(ErrorCode::OutOfMemory, "vmm_slab: byte size overflow");
    }
    const uint64_t bytes = uint64_t(new_granules) * cfg_.granule_bytes;
    return OomGuard::check_budget(bytes, OomGuard::recommended_os_reserve_bytes(), what);
#else
    (void)what;
    return Status::Ok();
#endif
}

Status VmmSlabPool::reserve_va(uint64_t reserved_bytes, VaRegion* out) {
    if (reserved_bytes == 0u || (reserved_bytes % eff_align_) != 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab: misaligned VA reservation size");
    }
    VaRegion reg{};
    reg.reserved_bytes = reserved_bytes;
    if (has_custom_ops_) {
        const Status st =
            ops_.reserve_va(ops_.ctx, reserved_bytes, eff_align_, &reg.base_va, &reg.raw_alloc, &reg.raw_size);
        if (!st.ok()) return st;
        if (reg.base_va == 0u || (reg.base_va % eff_align_) != 0u) {
            (void)ops_.free_va(ops_.ctx, reg.base_va, reserved_bytes, reg.raw_alloc, reg.raw_size);
            return Status::Err(ErrorCode::BackendError, "vmm_slab: backend returned invalid/unaligned VA");
        }
        *out = reg;
        return Status::Ok();
    }
#if STATOR_HAS_CUDA
    const VmmDriverApi& api = vmm_driver();
    if (!api.ok || !ensure_cuda_context(cfg_.device_id)) {
        return Status::Err(ErrorCode::BackendError, "vmm_slab: CUDA context unavailable");
    }
    CUdeviceptr va = 0;
    const CUresult r = api.mem_address_reserve(&va, static_cast<size_t>(reserved_bytes),
                                               static_cast<size_t>(eff_align_), 0, 0);
    if (r != CUDA_SUCCESS) return cu_err(api, r, "cuMemAddressReserve");
    reg.base_va = static_cast<uint64_t>(va);
#else
    if (reserved_bytes > UINT64_MAX - eff_align_) {
        return Status::Err(ErrorCode::OutOfMemory, "vmm_slab: host VA size overflow");
    }
    const uint64_t raw_size = reserved_bytes + eff_align_;
    void* raw = ::mmap(nullptr, static_cast<size_t>(raw_size), PROT_NONE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (raw == MAP_FAILED) {
        return Status::Err(ErrorCode::OutOfMemory, "vmm_slab: host mmap VA reservation failed");
    }
    uint64_t aligned = 0u;
    if (!detail::align_up_checked(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(raw)), eff_align_, &aligned)) {
        (void)::munmap(raw, static_cast<size_t>(raw_size));
        return Status::Err(ErrorCode::OutOfMemory, "vmm_slab: host VA alignment overflow");
    }
    reg.base_va   = aligned;
    reg.raw_alloc = raw;
    reg.raw_size  = raw_size;
#endif
    *out = reg;
    return Status::Ok();
}

Status VmmSlabPool::free_va(const VaRegion& r) noexcept {
    if (r.base_va == 0u || r.reserved_bytes == 0u) return Status::Ok();
    if (has_custom_ops_) {
        return ops_.free_va(ops_.ctx, r.base_va, r.reserved_bytes, r.raw_alloc, r.raw_size);
    }
#if STATOR_HAS_CUDA
    const VmmDriverApi& api = vmm_driver();
    if (!api.ok || !ensure_cuda_context(cfg_.device_id)) {
        return Status::Err(ErrorCode::BackendError, "vmm_slab: CUDA context unavailable");
    }
    const CUresult cr =
        api.mem_address_free(static_cast<CUdeviceptr>(r.base_va), static_cast<size_t>(r.reserved_bytes));
    if (cr != CUDA_SUCCESS) return cu_err(api, cr, "cuMemAddressFree");
#else
    if (r.raw_alloc != nullptr && r.raw_size > 0u) {
        if (::munmap(r.raw_alloc, static_cast<size_t>(r.raw_size)) != 0) {
            return Status::Err(ErrorCode::IoError, "vmm_slab: host munmap failed");
        }
    }
#endif
    return Status::Ok();
}

void VmmSlabPool::rollback_ops(const std::vector<armature::cache::SlabOp>& ops, size_t count) noexcept {
#if STATOR_HAS_CUDA
    const VmmDriverApi& api = vmm_driver();
#endif
    for (size_t i = count; i-- > 0;) {
        const auto& op = ops[i];
        if (op.kind == armature::cache::SlabOpKind::Map) {
            const auto rit = regions_.find(op.region);
            if (rit != regions_.end()) {
                const uint64_t va = rit->second.base_va + op.virtual_offset;
                if (has_custom_ops_) {
                    (void)ops_.unmap_granule(ops_.ctx, va, cfg_.granule_bytes);
                } else {
#if STATOR_HAS_CUDA
                    if (api.ok) (void)api.mem_unmap(static_cast<CUdeviceptr>(va), static_cast<size_t>(cfg_.granule_bytes));
#else
                    (void)::mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(va)),
                                     static_cast<size_t>(cfg_.granule_bytes), PROT_NONE);
#endif
                }
                mapped_slots_.erase(SlotKey{op.region, op.virtual_offset});
            }
        } else if (op.kind == armature::cache::SlabOpKind::Create) {
            const auto hit = handles_.find(op.granule);
            if (hit != handles_.end()) {
                if (has_custom_ops_) {
                    (void)ops_.destroy_granule(ops_.ctx, hit->second);
                } else {
#if STATOR_HAS_CUDA
                    if (api.ok) (void)api.mem_release(static_cast<CUmemGenericAllocationHandle>(hit->second));
#endif
                }
                handles_.erase(hit);
                if (physical_bytes_ >= cfg_.granule_bytes) physical_bytes_ -= cfg_.granule_bytes;
            }
        }
    }
}

Status VmmSlabPool::execute_ops(const std::vector<armature::cache::SlabOp>& ops, bool rollback_on_error,
                                size_t* out_completed) {
    if (out_completed != nullptr) *out_completed = 0u;
    if (ops.empty()) return Status::Ok();
#if STATOR_HAS_CUDA
    const VmmDriverApi& api = vmm_driver();
    if (!has_custom_ops_ && (!api.ok || !ensure_cuda_context(cfg_.device_id))) {
        return Status::Err(ErrorCode::BackendError, "vmm_slab: CUDA driver unavailable");
    }
    const CUmemAllocationProp prop   = make_alloc_prop(cfg_.device_id);
    const CUmemAccessDesc     access = make_access_desc(cfg_.device_id);
#endif

    for (size_t i = 0; i < ops.size(); ++i) {
        const auto& op = ops[i];
        Status st = Status::Ok();
        switch (op.kind) {
            case armature::cache::SlabOpKind::Create: {
                if (has_custom_ops_) {
                    uint64_t handle = 0u;
                    st = ops_.create_granule(ops_.ctx, cfg_.granule_bytes, &handle);
                    if (!st.ok()) break;
                    handles_[op.granule] = handle;
                } else {
#if STATOR_HAS_CUDA
                    CUmemGenericAllocationHandle handle = 0;
                    const CUresult r = api.mem_create(&handle, static_cast<size_t>(cfg_.granule_bytes), &prop, 0);
                    if (r != CUDA_SUCCESS) {
                        st = cu_err(api, r, "cuMemCreate");
                        break;
                    }
                    handles_[op.granule] = static_cast<uint64_t>(handle);
#else
                    handles_[op.granule] = 1u;
#endif
                }
                physical_bytes_ += cfg_.granule_bytes;
                ++total_creates_;
                break;
            }
            case armature::cache::SlabOpKind::Map: {
                const auto rit = regions_.find(op.region);
                const auto hit = handles_.find(op.granule);
                if (rit == regions_.end() || hit == handles_.end()) {
                    st = Status::Err(ErrorCode::BackendError, "vmm_slab: Map references missing region or handle");
                    break;
                }
                const uint64_t va = rit->second.base_va + op.virtual_offset;
                if (has_custom_ops_) {
                    st = ops_.map_granule(ops_.ctx, va, cfg_.granule_bytes, hit->second);
                    if (!st.ok()) break;
                } else {
#if STATOR_HAS_CUDA
                    const CUdeviceptr dptr = static_cast<CUdeviceptr>(va);
                    const CUresult rm = api.mem_map(dptr, static_cast<size_t>(cfg_.granule_bytes), 0,
                                                    static_cast<CUmemGenericAllocationHandle>(hit->second), 0);
                    if (rm != CUDA_SUCCESS) {
                        st = cu_err(api, rm, "cuMemMap");
                        break;
                    }
                    const CUresult ra = api.mem_set_access(dptr, static_cast<size_t>(cfg_.granule_bytes), &access, 1);
                    if (ra != CUDA_SUCCESS) {
                        (void)api.mem_unmap(dptr, static_cast<size_t>(cfg_.granule_bytes));
                        st = cu_err(api, ra, "cuMemSetAccess");
                        break;
                    }
#else
                    if (::mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(va)),
                                   static_cast<size_t>(cfg_.granule_bytes), PROT_READ | PROT_WRITE) != 0) {
                        st = Status::Err(ErrorCode::OutOfMemory, "vmm_slab: host mprotect(RW) failed");
                        break;
                    }
#endif
                }
                mapped_slots_[SlotKey{op.region, op.virtual_offset}] = op.granule;
                ++total_maps_;
                break;
            }
            case armature::cache::SlabOpKind::Unmap: {
                const auto rit = regions_.find(op.region);
                if (rit == regions_.end()) {
                    st = Status::Err(ErrorCode::BackendError, "vmm_slab: Unmap references missing region");
                    break;
                }
                const uint64_t va = rit->second.base_va + op.virtual_offset;
                if (has_custom_ops_) {
                    st = ops_.unmap_granule(ops_.ctx, va, cfg_.granule_bytes);
                    if (!st.ok()) break;
                } else {
#if STATOR_HAS_CUDA
                    const CUresult ru = api.mem_unmap(static_cast<CUdeviceptr>(va),
                                                      static_cast<size_t>(cfg_.granule_bytes));
                    if (ru != CUDA_SUCCESS) {
                        st = cu_err(api, ru, "cuMemUnmap");
                        break;
                    }
#else
                    if (::mprotect(reinterpret_cast<void*>(static_cast<uintptr_t>(va)),
                                   static_cast<size_t>(cfg_.granule_bytes), PROT_NONE) != 0) {
                        st = Status::Err(ErrorCode::IoError, "vmm_slab: host mprotect(NONE) failed");
                        break;
                    }
#endif
                }
                mapped_slots_.erase(SlotKey{op.region, op.virtual_offset});
                ++total_unmaps_;
                break;
            }
            case armature::cache::SlabOpKind::Destroy: {
                const auto hit = handles_.find(op.granule);
                if (hit == handles_.end()) {
                    st = Status::Err(ErrorCode::BackendError, "vmm_slab: Destroy references missing handle");
                    break;
                }
                if (has_custom_ops_) {
                    st = ops_.destroy_granule(ops_.ctx, hit->second);
                    if (!st.ok()) break;
                } else {
#if STATOR_HAS_CUDA
                    const CUresult rd = api.mem_release(static_cast<CUmemGenericAllocationHandle>(hit->second));
                    if (rd != CUDA_SUCCESS) {
                        st = cu_err(api, rd, "cuMemRelease");
                        break;
                    }
#endif
                }
                handles_.erase(hit);
                if (physical_bytes_ >= cfg_.granule_bytes) physical_bytes_ -= cfg_.granule_bytes;
                ++total_destroys_;
                break;
            }
        }
        if (!st.ok()) {
            if (rollback_on_error) {
                rollback_ops(ops, i);
                if (out_completed != nullptr) *out_completed = 0u;
            } else if (out_completed != nullptr) {
                *out_completed = i;
            }
            return st;
        }
    }
    if (out_completed != nullptr) *out_completed = ops.size();
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------------------
// Public Operations
// ---------------------------------------------------------------------------------------------------------------------
Status VmmSlabPool::reserve(uint64_t max_bytes, uint32_t* out_region) {
    if (out_region == nullptr || max_bytes == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab reserve: bad size or null output");
    }
    const uint64_t n_gran = granules_for(max_bytes);
    if (n_gran == 0u || n_gran > UINT64_MAX / cfg_.granule_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab reserve: size overflow");
    }
    const uint64_t reserved_bytes = n_gran * cfg_.granule_bytes;

    uint32_t region_id = 0u;
    const Status ps = planner_.reserve(reserved_bytes, &region_id);
    if (!ps.ok()) return ps;

    VaRegion va_reg{};
    const Status vs = reserve_va(reserved_bytes, &va_reg);
    if (!vs.ok()) {
        std::vector<armature::cache::SlabOp> ignored;
        (void)planner_.release(region_id, &ignored);
        return vs;
    }
    regions_.emplace(region_id, va_reg);
    *out_region = region_id;
    return Status::Ok();
}

Status VmmSlabPool::grow(uint32_t region, uint64_t bytes) {
    const auto rit = regions_.find(region);
    if (rit == regions_.end()) return Status::Err(ErrorCode::InvalidArgument, "vmm_slab grow: unknown region");

    const uint64_t want_g = granules_for(bytes);
    const uint64_t cur_g  = planner_.mapped_bytes(region) / cfg_.granule_bytes;
    if (want_g <= cur_g) return Status::Ok();

    const uint64_t need_g      = want_g - cur_g;
    const uint32_t free_g      = planner_.stats().free_granules;
    const uint32_t new_creates = (need_g > free_g) ? static_cast<uint32_t>(need_g - free_g) : 0u;
    if (Status gs = check_oom_for_new_granules(new_creates, "vmm_slab grow"); !gs.ok()) return gs;

    const armature::cache::ChunkedSlabPlanner saved_planner = planner_;
    std::vector<armature::cache::SlabOp> ops;
    const Status ps = planner_.grow(region, bytes, &ops);
    if (!ps.ok()) return ps;

    const Status es = execute_ops(ops, /*rollback_on_error=*/true);
    if (!es.ok()) {
        planner_ = saved_planner;
        return es;
    }
    return Status::Ok();
}

Status VmmSlabPool::shrink(uint32_t region, uint64_t bytes) {
    if (regions_.find(region) == regions_.end()) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab shrink: unknown region");
    }
    const armature::cache::ChunkedSlabPlanner saved_planner = planner_;
    const uint64_t                            orig_mapped   = saved_planner.mapped_bytes(region);
    std::vector<armature::cache::SlabOp> ops;
    const Status ps = planner_.shrink(region, bytes, &ops);
    if (!ps.ok()) return ps;

    size_t completed = 0u;
    const Status es = execute_ops(ops, /*rollback_on_error=*/false, &completed);
    if (!es.ok()) {
        // Reconcile planner_ to reflect ONLY the `completed` tail granules that actually unmapped (pushed to free_).
        planner_ = saved_planner;
        if (completed > 0u) {
            const uint64_t unmapped_bytes = uint64_t(completed) * cfg_.granule_bytes;
            const uint64_t remain_bytes   = (orig_mapped > unmapped_bytes) ? (orig_mapped - unmapped_bytes) : 0u;
            std::vector<armature::cache::SlabOp> replay_ops;
            (void)planner_.shrink(region, remain_bytes, &replay_ops);
        }
        return es;
    }
    return Status::Ok();
}

Status VmmSlabPool::lease_scratch(uint64_t bytes, uint32_t* out_region) {
    if (out_region == nullptr || bytes == 0u) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab lease_scratch: bad size or null output");
    }
    const uint64_t need_g = granules_for(bytes);
    if (need_g == 0u || need_g > UINT64_MAX / cfg_.granule_bytes) {
        return Status::Err(ErrorCode::InvalidArgument, "vmm_slab lease_scratch: size overflow");
    }
    const uint64_t reserved_bytes = need_g * cfg_.granule_bytes;
    const uint32_t free_g         = planner_.stats().free_granules;
    const uint32_t new_creates    = (need_g > free_g) ? static_cast<uint32_t>(need_g - free_g) : 0u;
    if (Status gs = check_oom_for_new_granules(new_creates, "vmm_slab lease_scratch"); !gs.ok()) return gs;

    const armature::cache::ChunkedSlabPlanner saved_planner = planner_;
    uint32_t region_id = 0u;
    std::vector<armature::cache::SlabOp> ops;
    const Status ps = planner_.lease_scratch(reserved_bytes, &region_id, &ops);
    if (!ps.ok()) return ps;

    VaRegion va_reg{};
    va_reg.scratch = true;
    const Status vs = reserve_va(reserved_bytes, &va_reg);
    if (!vs.ok()) {
        planner_ = saved_planner;
        return vs;
    }
    regions_.emplace(region_id, va_reg);

    const Status es = execute_ops(ops, /*rollback_on_error=*/true);
    if (!es.ok()) {
        (void)free_va(va_reg);
        regions_.erase(region_id);
        planner_ = saved_planner;
        return es;
    }
    *out_region = region_id;
    return Status::Ok();
}

Status VmmSlabPool::release(uint32_t region) {
    const auto rit = regions_.find(region);
    if (rit == regions_.end()) return Status::Err(ErrorCode::InvalidArgument, "vmm_slab release: unknown region");

    const armature::cache::ChunkedSlabPlanner saved_planner = planner_;
    const uint64_t                            orig_mapped   = saved_planner.mapped_bytes(region);
    std::vector<armature::cache::SlabOp> ops;
    const Status ps = planner_.release(region, &ops);
    if (!ps.ok()) return ps;

    size_t completed = 0u;
    const Status es = execute_ops(ops, /*rollback_on_error=*/false, &completed);
    if (!es.ok()) {
        // Keep the region and its VA reservation alive with ONLY the remaining still-mapped granules so neither VA
        // nor physical chunks are leaked; already-unmapped tail granules move cleanly to free_.
        planner_ = saved_planner;
        if (completed > 0u) {
            const uint64_t unmapped_bytes = uint64_t(completed) * cfg_.granule_bytes;
            const uint64_t remain_bytes   = (orig_mapped > unmapped_bytes) ? (orig_mapped - unmapped_bytes) : 0u;
            std::vector<armature::cache::SlabOp> replay_ops;
            (void)planner_.shrink(region, remain_bytes, &replay_ops);
        }
        return es;
    }

    const VaRegion va = rit->second;
    const Status   fs = free_va(va);
    if (!fs.ok()) {
        // All granules were unmapped, but VA free failed: retain the empty region so caller can retry release().
        planner_ = saved_planner;
        if (orig_mapped > 0u) {
            std::vector<armature::cache::SlabOp> replay_ops;
            (void)planner_.shrink(region, 0u, &replay_ops);
        }
        return fs;
    }
    regions_.erase(rit);
    return Status::Ok();
}

Status VmmSlabPool::trim(uint32_t keep_free) {
    const armature::cache::ChunkedSlabPlanner saved_planner = planner_;
    const uint32_t                            orig_free     = saved_planner.stats().free_granules;
    std::vector<armature::cache::SlabOp> ops;
    planner_.trim(keep_free, &ops);
    if (ops.empty()) return Status::Ok();

    size_t completed = 0u;
    const Status es = execute_ops(ops, /*rollback_on_error=*/false, &completed);
    if (!es.ok()) {
        // Only pop granules whose cuMemRelease / destroy_granule actually succeeded (never undercount physical_bytes_).
        planner_ = saved_planner;
        if (completed > 0u) {
            const uint32_t keep_actual =
                (orig_free > static_cast<uint32_t>(completed)) ? (orig_free - static_cast<uint32_t>(completed)) : 0u;
            std::vector<armature::cache::SlabOp> replay_ops;
            planner_.trim(keep_actual, &replay_ops);
        }
        return es;
    }
    return Status::Ok();
}

// ---------------------------------------------------------------------------------------------------------------------
// Introspection & Invariants
// ---------------------------------------------------------------------------------------------------------------------
uint64_t VmmSlabPool::region_dev_addr(uint32_t region) const noexcept {
    const auto it = regions_.find(region);
    return it == regions_.end() ? 0u : it->second.base_va;
}

void* VmmSlabPool::region_host_ptr(uint32_t region) const noexcept {
#if STATOR_HAS_CUDA
    (void)region;
    return nullptr;
#else
    const auto it = regions_.find(region);
    return it == regions_.end() ? nullptr : reinterpret_cast<void*>(static_cast<uintptr_t>(it->second.base_va));
#endif
}

uint64_t VmmSlabPool::region_reserved_bytes(uint32_t region) const noexcept {
    const auto it = regions_.find(region);
    return it == regions_.end() ? 0u : it->second.reserved_bytes;
}

uint64_t VmmSlabPool::region_mapped_bytes(uint32_t region) const noexcept {
    return planner_.mapped_bytes(region);
}

BufferView VmmSlabPool::region_view(uint32_t region) const noexcept {
    const auto it = regions_.find(region);
    if (it == regions_.end()) return BufferView{};
    const uint64_t mapped = planner_.mapped_bytes(region);
    return BufferView{
        nullptr,
        0u,
        mapped,
        region_host_ptr(region),
        it->second.base_va,
    };
}

armature::cache::SlabStats VmmSlabPool::stats() const noexcept {
    return planner_.stats();
}

bool VmmSlabPool::check_invariants(std::string* why) const {
    const auto fail = [&](const std::string& msg) {
        if (why != nullptr) *why = msg;
        return false;
    };
    if (!planner_.check_invariants(why)) return false;
    const armature::cache::SlabStats st = planner_.stats();
    if (regions_.size() != st.regions) {
        return fail("regions_ count (" + std::to_string(regions_.size()) + ") != planner regions (" +
                    std::to_string(st.regions) + ")");
    }
    if (handles_.size() != st.allocated_granules) {
        return fail("handles_ count (" + std::to_string(handles_.size()) + ") != allocated granules (" +
                    std::to_string(st.allocated_granules) + ")");
    }
    if (physical_bytes_ != uint64_t(st.allocated_granules) * cfg_.granule_bytes) {
        return fail("physical_bytes_ (" + std::to_string(physical_bytes_) + ") != allocated_granules * granule_bytes");
    }
    if (mapped_slots_.size() != st.mapped_granules) {
        return fail("mapped_slots_ count (" + std::to_string(mapped_slots_.size()) + ") != mapped granules (" +
                    std::to_string(st.mapped_granules) + ")");
    }
    for (const auto& [id, r] : regions_) {
        if (r.base_va == 0u || (r.base_va % eff_align_) != 0u) {
            return fail("region " + std::to_string(id) + " has unaligned/null base_va");
        }
        if (planner_.mapped_bytes(id) > r.reserved_bytes) {
            return fail("region " + std::to_string(id) + " mapped_bytes > reserved_bytes");
        }
    }
    return true;
}

} // namespace stator::cuda
