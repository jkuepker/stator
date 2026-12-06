// src/cuda/graph_pool.cpp — CudaGraphPool: GraphKey -> cudaGraphExec_t registry with leak-free lifecycle.
//
// One pool per CudaStream. Decode / verify steps are captured once per (step_kind, R, batch_bucket, spec_mode,
// flags) key and replayed with metadata updated through a tiny H2D copy (AGENTS.md §3.4). Every executable
// graph inserted here is destroyed exactly once: on replacement, on clear(), or when the pool is destroyed.

#include "cuda/cuda_internal.hpp"

#include <utility>

namespace stator {

namespace {

void destroy_entry(GraphEntry& e) noexcept {
#if STATOR_HAS_CUDA
    if (e.exec != nullptr) (void)cudaGraphExecDestroy(static_cast<cudaGraphExec_t>(e.exec));
#endif
    e.exec = nullptr;
    e.replay = nullptr;
}

} // namespace

CudaGraphPoolImpl::~CudaGraphPoolImpl() {
    clear();
}

bool CudaGraphPoolImpl::contains(const GraphKey& key) const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.find(key) != entries_.end();
}

bool CudaGraphPoolImpl::lookup(const GraphKey& key, GraphEntry* out) const {
    std::lock_guard<std::mutex> lk(mu_);
    const auto it = entries_.find(key);
    if (it == entries_.end()) return false;
    if (out != nullptr) *out = it->second;
    return true;
}

void CudaGraphPoolImpl::insert(const GraphKey& key, GraphEntry&& entry) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (it->second.exec != entry.exec) destroy_entry(it->second);  // never double-destroy a re-inserted exec
        it->second = std::move(entry);
        return;
    }
    entries_.emplace(key, std::move(entry));
}

void CudaGraphPoolImpl::clear() noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    for (auto& kv : entries_) destroy_entry(kv.second);
    entries_.clear();
}

size_t CudaGraphPoolImpl::size() const noexcept {
    std::lock_guard<std::mutex> lk(mu_);
    return entries_.size();
}

} // namespace stator
