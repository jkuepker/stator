// src/cuda/device.cpp — CudaDevice: device selection, capability probe, device/managed/pinned/unwired allocation.
//
// CUDA builds use the real CUDA Runtime API. Host-fallback builds (no <cuda_runtime.h>) back every MemKind
// with aligned posix_memalign memory whose host pointer doubles as the "device" address.

#include "cuda/cuda_internal.hpp"

#include <cstdlib>
#include <stdlib.h>  // posix_memalign
#include <string>
#include <utility>

namespace stator {

// -------------------------------------------------------------------------------------------------
// CudaBufferImpl
// -------------------------------------------------------------------------------------------------
CudaBufferImpl::~CudaBufferImpl() {
    if (alloc_base != nullptr) {
#if STATOR_HAS_CUDA
        switch (kind) {
            case MemKind::Device:
            case MemKind::Managed:     (void)cudaFree(alloc_base); break;
            case MemKind::PinnedHost:  (void)cudaFreeHost(alloc_base); break;
            case MemKind::UnwiredHost: std::free(alloc_base); break;
        }
#else
        std::free(alloc_base);
#endif
    }
    if (accounting) accounting->fetch_sub(alloc_bytes, std::memory_order_relaxed);
}

// -------------------------------------------------------------------------------------------------
// CudaDeviceImpl
// -------------------------------------------------------------------------------------------------
namespace {

[[maybe_unused]] ArchTier arch_tier_from_cc(int major, int minor) noexcept {
    if (major == 12 && minor == 1) return ArchTier::Sm121a;
    if (major == 12 && minor == 0) return ArchTier::Sm120a;
    if (major == 10 && minor == 0) return ArchTier::Sm100a;
    if (major == 9) return ArchTier::Sm90a;
    return ArchTier::Generic;
}

} // namespace

CudaDeviceImpl::~CudaDeviceImpl() {
#if STATOR_HAS_CUDA && STATOR_HAS_CUBLASLT
    if (cublaslt_ != nullptr) (void)cublasLtDestroy(static_cast<cublasLtHandle_t>(cublaslt_));
#endif
}

Status CudaDeviceImpl::init(int device_id) {
    DeviceCapabilities c;
    c.device_id = device_id;
    c.earlyoom_active = OomGuard::is_earlyoom_active();
    c.os_reserve_bytes = OomGuard::recommended_os_reserve_bytes();

#if STATOR_HAS_CUDA
    int count = 0;
    cudaError_t e = cudaGetDeviceCount(&count);
    if (e != cudaSuccess) return detail::cuda_err(e, "cudaGetDeviceCount");
    if (count <= 0) return Status::Err(ErrorCode::BackendError, "no CUDA device found");
    if (device_id < 0 || device_id >= count) {
        return Status::Err(ErrorCode::InvalidArgument,
                           "CUDA device_id " + std::to_string(device_id) + " out of range [0," +
                               std::to_string(count) + ")");
    }
    if ((e = cudaSetDevice(device_id)) != cudaSuccess) return detail::cuda_err(e, "cudaSetDevice");

    cudaDeviceProp prop{};
    if ((e = cudaGetDeviceProperties(&prop, device_id)) != cudaSuccess) {
        return detail::cuda_err(e, "cudaGetDeviceProperties");
    }
    c.name = prop.name;

    // cudaDeviceGetAttribute stays stable across CUDA 12/13 (several cudaDeviceProp fields were removed in 13).
    auto attr = [&](cudaDeviceAttr a) -> int {
        int v = 0;
        return cudaDeviceGetAttribute(&v, a, device_id) == cudaSuccess ? v : 0;
    };
    c.sm_major = attr(cudaDevAttrComputeCapabilityMajor);
    c.sm_minor = attr(cudaDevAttrComputeCapabilityMinor);
    c.arch_tier = arch_tier_from_cc(c.sm_major, c.sm_minor);
    c.sm_count = static_cast<uint32_t>(attr(cudaDevAttrMultiProcessorCount));
    c.l2_cache_bytes = static_cast<uint64_t>(attr(cudaDevAttrL2CacheSize));
    c.shared_mem_per_block_optin = static_cast<uint64_t>(attr(cudaDevAttrMaxSharedMemoryPerBlockOptin));
    c.integrated = attr(cudaDevAttrIntegrated) != 0;
    c.managed_memory = attr(cudaDevAttrManagedMemory) != 0;
    c.pageable_host_page_tables = attr(cudaDevAttrPageableMemoryAccess) != 0;
    c.total_memory_bytes = static_cast<uint64_t>(prop.totalGlobalMem);

    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        c.available_memory_bytes = free_b;
        if (total_b != 0) c.total_memory_bytes = total_b;
    }

    const bool fp8_ok = (c.sm_major == 8 && c.sm_minor >= 9) || c.sm_major >= 9;
    c.supports_fp8_mma = fp8_ok;
    c.supports_fp4_mma = c.sm_major >= 10;                  // SM100a / SM120a / SM121a
    c.supports_tcgen05 = (c.sm_major == 10 && c.sm_minor == 0);  // datacenter Blackwell ONLY (never SM121a)

#  if STATOR_HAS_CUBLASLT
    cublasLtHandle_t lt = nullptr;
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS) {
        return Status::Err(ErrorCode::BackendError, "cublasLtCreate failed");
    }
    cublaslt_ = lt;
#  endif
#else
    if (device_id != 0) {
        return Status::Err(ErrorCode::InvalidArgument, "host-fallback runtime exposes only device 0");
    }
    c.name = "host-fallback (no CUDA runtime)";
    c.arch_tier = ArchTier::Generic;
    MemInfoSnapshot snap{};
    if (OomGuard::read_meminfo(&snap).ok()) {
        c.total_memory_bytes = snap.mem_total_bytes;
        c.available_memory_bytes = snap.mem_available_bytes;
    }
#endif
    caps_ = std::move(c);
    return Status::Ok();
}

uint64_t CudaDeviceImpl::kv_budget_bytes(uint64_t requested_budget) const noexcept {
    MemInfoSnapshot snap{};
    if (!OomGuard::read_meminfo(&snap).ok()) return requested_budget;
    return detail::kv_budget_from_snapshot(snap, requested_budget, caps_.os_reserve_bytes,
                                           OomGuard::hot_mmap_floor_bytes());
}

Status CudaDeviceImpl::alloc_kind(MemKind kind, uint64_t bytes, uint64_t alignment, CudaBuffer* out) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "alloc: null out");
    if (bytes == 0) return Status::Err(ErrorCode::InvalidArgument, "alloc: zero-byte allocation");
    if (alignment == 0) alignment = kCudaMinAlignment;
    if (!detail::is_pow2(alignment)) {
        return Status::Err(ErrorCode::InvalidArgument, "alloc: alignment must be a power of two");
    }
    const uint64_t natural = (kind == MemKind::UnwiredHost) ? kUnwiredHostAlignment : kCudaMinAlignment;

    // Over-allocate by `alignment` when the allocator's natural alignment is not enough.
    uint64_t padded = bytes;
    if (alignment > natural) {
        if (bytes > UINT64_MAX - alignment) {
            return Status::Err(ErrorCode::OutOfMemory, "alloc: size overflow");
        }
        padded = bytes + alignment;
    }
    if (padded > static_cast<uint64_t>(SIZE_MAX)) {
        return Status::Err(ErrorCode::OutOfMemory, "alloc: size exceeds address space");
    }
    const char* what = "device allocation";
    switch (kind) {
        case MemKind::Device:      what = "device allocation"; break;
        case MemKind::Managed:     what = "managed allocation"; break;
        case MemKind::PinnedHost:  what = "pinned host allocation"; break;
        case MemKind::UnwiredHost: what = "unwired host allocation"; break;
    }
    Status g = detail::guard_large_alloc(padded, what);
    if (!g.ok()) return g;

    void* base = nullptr;
#if STATOR_HAS_CUDA
    cudaError_t e = cudaSetDevice(caps_.device_id);
    if (e != cudaSuccess) return detail::cuda_err(e, "cudaSetDevice");
    switch (kind) {
        case MemKind::Device:      e = cudaMalloc(&base, static_cast<size_t>(padded)); break;
        case MemKind::Managed:     e = cudaMallocManaged(&base, static_cast<size_t>(padded), cudaMemAttachGlobal); break;
        case MemKind::PinnedHost:
            e = cudaHostAlloc(&base, static_cast<size_t>(padded), cudaHostAllocMapped | cudaHostAllocPortable);
            break;
        case MemKind::UnwiredHost:
            e = (::posix_memalign(&base, static_cast<size_t>(natural), static_cast<size_t>(padded)) == 0)
                    ? cudaSuccess
                    : cudaErrorMemoryAllocation;
            break;
    }
    if (e != cudaSuccess) return detail::cuda_err(e, what);
#else
    if (::posix_memalign(&base, static_cast<size_t>(natural), static_cast<size_t>(padded)) != 0) {
        return Status::Err(ErrorCode::OutOfMemory, std::string(what) + ": posix_memalign failed");
    }
#endif

    auto impl = std::make_shared<CudaBufferImpl>();
    impl->kind = kind;
    impl->alloc_base = base;
    impl->alloc_bytes = padded;
    impl->accounting = accounting_;
    accounting_->fetch_add(padded, std::memory_order_relaxed);  // impl dtor releases base + accounting

    const uint64_t raw = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(base));
    uint64_t aligned = 0;
    if (!detail::align_up_checked(raw, alignment, &aligned)) {
        return Status::Err(ErrorCode::OutOfMemory, "alloc: aligned address overflow");
    }
    void* host = reinterpret_cast<void*>(static_cast<uintptr_t>(aligned));

    CudaBuffer buf;
    buf.impl = std::move(impl);
    buf.size = bytes;
    buf.kind = kind;
#if STATOR_HAS_CUDA
    switch (kind) {
        case MemKind::Device:
            buf.host_ptr = nullptr;
            buf.dev_addr = aligned;
            break;
        case MemKind::Managed:
        case MemKind::UnwiredHost:
            buf.host_ptr = host;
            buf.dev_addr = aligned;
            break;
        case MemKind::PinnedHost: {
            buf.host_ptr = host;
            void* dptr = nullptr;
            buf.dev_addr = (cudaHostGetDevicePointer(&dptr, host, 0) == cudaSuccess && dptr != nullptr)
                               ? static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dptr))
                               : aligned;  // UVA: host and device addresses coincide
            break;
        }
    }
#else
    buf.host_ptr = host;
    buf.dev_addr = aligned;
#endif
    *out = std::move(buf);
    return Status::Ok();
}

Status CudaDeviceImpl::alloc_device(uint64_t bytes, uint64_t alignment, CudaBuffer* out) {
    return alloc_kind(MemKind::Device, bytes, alignment, out);
}
Status CudaDeviceImpl::alloc_managed(uint64_t bytes, uint64_t alignment, CudaBuffer* out) {
    return alloc_kind(MemKind::Managed, bytes, alignment, out);
}
Status CudaDeviceImpl::alloc_pinned_mapped(uint64_t bytes, CudaBuffer* out) {
    return alloc_kind(MemKind::PinnedHost, bytes, 0, out);
}
Status CudaDeviceImpl::alloc_unwired_host(uint64_t bytes, CudaBuffer* out) {
    return alloc_kind(MemKind::UnwiredHost, bytes, kUnwiredHostAlignment, out);
}

// -------------------------------------------------------------------------------------------------
// CudaDevice (public factory)
// -------------------------------------------------------------------------------------------------
Status CudaDevice::create(std::unique_ptr<CudaDevice>* out, int device_id) {
    if (out == nullptr) return Status::Err(ErrorCode::InvalidArgument, "CudaDevice::create: null out");
    auto impl = std::make_unique<CudaDeviceImpl>();
    Status st = impl->init(device_id);
    if (!st.ok()) return st;
    *out = std::move(impl);
    return Status::Ok();
}

} // namespace stator
