// src/cache/radix_tree.cpp — Content-Addressed BLAKE3 Radix Prefix Tree with codec-defined snapshot
// boundaries, codec-parameterized resume alignment, Ref-Counting, and Two-Tier RAM/SSD LRU
// Eviction. Leaf entries hold opaque `RecurrentStateSnapshot`s.

#include "cache_internal.hpp"

#include <algorithm>
#include <cstring>

namespace stator::cache {

RadixPrefixTree::RadixPrefixTree(const Hash256& build_fp,
                                 uint32_t page_tokens,
                                 uint64_t max_ram_snapshot_bytes)
    : build_fp_(build_fp),
      page_tokens_(page_tokens > 0 ? page_tokens : kDefaultGlobalPageTokens),
      max_ram_snapshot_bytes_(max_ram_snapshot_bytes) {}

void RadixPrefixTree::insert_pages(const int32_t* token_ids,
                                   uint32_t num_pages,
                                   const int32_t* physical_page_ids,
                                   bool on_ssd,
                                   std::vector<Hash256>* out_page_hashes) {
    if (token_ids == nullptr || num_pages == 0) return;
    std::lock_guard<std::mutex> lock(mu_);

    if (out_page_hashes != nullptr) {
        out_page_hashes->clear();
        out_page_hashes->reserve(num_pages);
    }

    Hash256 parent_hash{};
    for (uint32_t i = 0; i < num_pages; ++i) {
        const int32_t* blk_tokens = token_ids + static_cast<size_t>(i) * page_tokens_;
        Hash256 ph = compute_page_hash(parent_hash, blk_tokens, page_tokens_, build_fp_);

        auto it = page_nodes_.find(ph);
        if (it == page_nodes_.end()) {
            PageNode node{};
            node.page_hash = ph;
            node.parent_hash = parent_hash;
            node.tokens.assign(blk_tokens, blk_tokens + page_tokens_);
            node.ram_page_id = (physical_page_ids != nullptr) ? physical_page_ids[i] : -1;
            node.on_ssd = on_ssd;
            node.ref_count = 0;
            node.last_access_tick = ++tick_;
            page_nodes_.emplace(ph, std::move(node));
        } else {
            if (physical_page_ids != nullptr && physical_page_ids[i] >= 0) {
                it->second.ram_page_id = physical_page_ids[i];
            }
            if (on_ssd) {
                it->second.on_ssd = true;
            }
            it->second.last_access_tick = ++tick_;
        }

        if (i == 0) {
            root_children_[blk_tokens[0]] = ph;
        } else {
            auto pit = page_nodes_.find(parent_hash);
            if (pit != page_nodes_.end()) {
                pit->second.children_by_first_tok[blk_tokens[0]] = ph;
            }
        }

        if (out_page_hashes != nullptr) {
            out_page_hashes->push_back(ph);
        }
        parent_hash = ph;
    }
}

namespace {

inline uint64_t snapshot_ram_charge(const std::shared_ptr<RecurrentStateSnapshot>& snap) noexcept {
    if (snap == nullptr || !snap->payload.valid()) return 0ULL;
    if (snap_opt_enabled() && snap->payload.capacity >= AlignedBuffer::kPoolMinBytes) {
        return std::max(snap->payload.size, snap->payload.capacity);
    }
    return snap->payload.size;
}

} // namespace

void RadixPrefixTree::evict_ram_snapshots_for_incoming(uint64_t incoming_bytes) {
    if (incoming_bytes == 0 || max_ram_snapshot_bytes_ == 0) return;
    std::lock_guard<std::mutex> lock(mu_);
    evict_ram_snapshots_to_budget_locked(incoming_bytes);
}

void RadixPrefixTree::insert_leaf_snapshot(const int32_t* token_ids,
                                           uint32_t prompt_len,
                                           std::shared_ptr<RecurrentStateSnapshot> ram_snap,
                                           bool on_ssd) {
    if (token_ids == nullptr || prompt_len == 0) return;
    std::lock_guard<std::mutex> lock(mu_);

    Hash256 eh = compute_leaf_tail_hash(token_ids, prompt_len, build_fp_);
    uint64_t new_ram_bytes = snapshot_ram_charge(ram_snap);

    auto it = leaf_snapshots_.find(eh);
    if (it != leaf_snapshots_.end()) {
        if (it->second.ram_snap != nullptr && it->second.ram_snap->payload.valid()) {
            uint64_t old_bytes = snapshot_ram_charge(it->second.ram_snap);
            current_ram_snapshot_bytes_ = (current_ram_snapshot_bytes_ >= old_bytes)
                                              ? (current_ram_snapshot_bytes_ - old_bytes)
                                              : 0ULL;
            it->second.ram_snap.reset();
        }
        if (new_ram_bytes > 0) {
            evict_ram_snapshots_to_budget_locked(new_ram_bytes);
            it = leaf_snapshots_.find(eh);
            if (it == leaf_snapshots_.end()) {
                LeafEntry le{};
                le.entry_hash = eh;
                le.prompt_len = prompt_len;
                le.prefix_tokens.assign(token_ids, token_ids + prompt_len);
                le.ram_snap = std::move(ram_snap);
                le.on_ssd = on_ssd;
                le.last_access_tick = ++tick_;
                current_ram_snapshot_bytes_ += new_ram_bytes;
                leaf_snapshots_.emplace(eh, std::move(le));
                leaves_by_len_[prompt_len].push_back(eh);
                return;
            }
            it->second.ram_snap = std::move(ram_snap);
            current_ram_snapshot_bytes_ += new_ram_bytes;
        }
        if (on_ssd) {
            it->second.on_ssd = true;
        }
        it->second.last_access_tick = ++tick_;
        return;
    }

    if (new_ram_bytes > 0) {
        evict_ram_snapshots_to_budget_locked(new_ram_bytes);
    }

    LeafEntry le{};
    le.entry_hash = eh;
    le.prompt_len = prompt_len;
    le.prefix_tokens.assign(token_ids, token_ids + prompt_len);
    le.ram_snap = std::move(ram_snap);
    le.on_ssd = on_ssd;
    le.last_access_tick = ++tick_;

    current_ram_snapshot_bytes_ += new_ram_bytes;
    leaf_snapshots_.emplace(eh, std::move(le));
    leaves_by_len_[prompt_len].push_back(eh);
}

std::shared_ptr<RecurrentStateSnapshot> RadixPrefixTree::get_ram_leaf_snapshot(const Hash256& entry_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = leaf_snapshots_.find(entry_hash);
    if (it == leaf_snapshots_.end()) return nullptr;
    it->second.last_access_tick = ++tick_;
    return it->second.ram_snap;
}

void RadixPrefixTree::mark_page_evicted_from_ram(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = page_nodes_.find(page_hash);
    if (it != page_nodes_.end()) {
        it->second.ram_page_id = -1;
    }
}

void RadixPrefixTree::mark_page_in_ram(const Hash256& page_hash, int32_t physical_page_id) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = page_nodes_.find(page_hash);
    if (it != page_nodes_.end()) {
        it->second.ram_page_id      = physical_page_id;
        it->second.last_access_tick = ++tick_;
    }
}

void RadixPrefixTree::mark_page_on_ssd(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = page_nodes_.find(page_hash);
    if (it != page_nodes_.end()) {
        it->second.on_ssd = true;
    }
}

void RadixPrefixTree::mark_leaf_on_ssd(const Hash256& entry_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = leaf_snapshots_.find(entry_hash);
    if (it != leaf_snapshots_.end()) {
        it->second.on_ssd = true;
    }
}

void RadixPrefixTree::add_page_ref(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = page_nodes_.find(page_hash);
    if (it != page_nodes_.end()) {
        it->second.ref_count += 1;
        it->second.last_access_tick = ++tick_;
    }
}

void RadixPrefixTree::release_page_ref(const Hash256& page_hash) {
    std::lock_guard<std::mutex> lock(mu_);
    auto it = page_nodes_.find(page_hash);
    if (it != page_nodes_.end() && it->second.ref_count > 0) {
        it->second.ref_count -= 1;
    }
}

bool RadixPrefixTree::select_evictable_ram_page(Hash256* out_page_hash, int32_t* out_physical_page_id) {
    std::lock_guard<std::mutex> lock(mu_);
    uint64_t oldest_tick = UINT64_MAX;
    const PageNode* victim = nullptr;

    for (const auto& kv : page_nodes_) {
        const PageNode& n = kv.second;
        if (n.ram_page_id >= 0 && n.ref_count == 0) {
            if (n.last_access_tick < oldest_tick) {
                oldest_tick = n.last_access_tick;
                victim      = &n;
            }
        }
    }

    if (victim == nullptr) return false;
    if (out_page_hash != nullptr) *out_page_hash = victim->page_hash;
    if (out_physical_page_id != nullptr) *out_physical_page_id = victim->ram_page_id;
    return true;
}

std::vector<uint32_t> find_snapshot_boundaries(const int32_t* token_ids, uint32_t num_tokens,
                                               const ResumePolicy& policy) {
    std::vector<uint32_t> boundaries;
    if (token_ids == nullptr || num_tokens == 0 || policy.codec == nullptr) return boundaries;
    for (uint32_t i = 0; i < num_tokens; ++i) {
        if (policy.is_boundary(token_ids[i])) {
            const uint32_t b = policy.floor_to_grid(i + 1u);
            if (b > 0 && (boundaries.empty() || boundaries.back() != b)) {
                boundaries.push_back(b);
            }
        }
    }
    return boundaries;
}

RadixLookupResult RadixPrefixTree::lookup(const int32_t* token_ids,
                                          uint32_t num_tokens,
                                          const SsdStore* ssd,
                                          bool require_snapshot,
                                          const ResumePolicy& policy) const {
    queries_total_.fetch_add(1, std::memory_order_relaxed);
    RadixLookupResult res{};
    if (token_ids == nullptr || num_tokens == 0 || num_tokens <= policy.min_pass_rows) {
        return res;
    }

    std::lock_guard<std::mutex> lock(mu_);

    // 1. Walk chained global full-attention pages (page_tokens_ granularity)
    const uint32_t max_full_pages = num_tokens / page_tokens_;
    Hash256 parent_hash{};
    bool all_in_ram = true;
    bool any_ram    = false;
    bool any_ssd    = false;

    for (uint32_t i = 0; i < max_full_pages; ++i) {
        const int32_t* blk_tokens = token_ids + static_cast<size_t>(i) * page_tokens_;
        Hash256 ph = compute_page_hash(parent_hash, blk_tokens, page_tokens_, build_fp_);

        int32_t ram_pid   = -1;
        bool    avail_ssd = false;

        auto it = page_nodes_.find(ph);
        if (it != page_nodes_.end()) {
            ram_pid   = it->second.ram_page_id;
            avail_ssd = it->second.on_ssd;
            it->second.last_access_tick = ++tick_;
        }
        if (ram_pid < 0 && !avail_ssd && ssd != nullptr && ssd->is_enabled()) {
            avail_ssd = ssd->has_global_page(ph);
        }

        if (ram_pid < 0 && !avail_ssd) {
            break;
        }

        if (ram_pid >= 0) {
            any_ram = true;
        } else {
            all_in_ram = false;
            any_ssd    = true;
        }

        res.page_hashes.push_back(ph);
        res.ram_page_ids.push_back(ram_pid);
        res.matched_full_pages += 1;
        parent_hash = ph;
    }

    // 2. Find longest matching leaf snapshot whose global pages are also available
    const uint32_t max_covered_len = res.matched_full_pages * page_tokens_ + (page_tokens_ - 1u);
    uint32_t best_snap_len   = 0;
    uint32_t best_resume     = 0;
    Hash256  best_leaf_hash{};
    bool     best_leaf_ram   = false;
    bool     best_leaf_ssd   = false;

    // Candidate snapshot lengths <= min(num_tokens, max_covered_len), on the codec resume grid.
    auto usable_len = [&](uint32_t slen) noexcept {
        return slen > 0 && slen <= num_tokens && slen <= max_covered_len &&
               (slen / page_tokens_) <= res.matched_full_pages && policy.floor_to_grid(slen) == slen;
    };
    std::vector<uint32_t> cand_lengths;
    cand_lengths.reserve(leaves_by_len_.size() + 8);
    for (const auto& kv : leaves_by_len_) {
        if (usable_len(kv.first)) cand_lengths.push_back(kv.first);
    }
    // Hydrate candidate snapshot lengths from persisted L2 SSD .idt leaf tails across fresh Engine restarts
    if (ssd != nullptr && ssd->is_enabled()) {
        for (uint32_t slen : ssd->tail_prompt_lengths()) {
            if (usable_len(slen)) cand_lengths.push_back(slen);
        }
    }
    // Also probe the (grid-floored) full prompt and codec snapshot boundaries even if evicted from RAM index
    if (usable_len(policy.floor_to_grid(num_tokens))) {
        cand_lengths.push_back(policy.floor_to_grid(num_tokens));
    }
    for (uint32_t tb : find_snapshot_boundaries(token_ids, num_tokens, policy)) {
        if (usable_len(tb)) cand_lengths.push_back(tb);
    }

    std::sort(cand_lengths.begin(), cand_lengths.end(), std::greater<uint32_t>());
    cand_lengths.erase(std::unique(cand_lengths.begin(), cand_lengths.end()), cand_lengths.end());

    for (uint32_t slen : cand_lengths) {
        if (slen == 0) continue;
        Hash256 eh = compute_leaf_tail_hash(token_ids, slen, build_fp_);
        bool in_ram = false;
        bool on_ssd = false;

        auto lit = leaf_snapshots_.find(eh);
        if (lit != leaf_snapshots_.end()) {
            // Verify token-for-token equality against hash collision
            if (lit->second.prefix_tokens.size() == slen &&
                std::memcmp(lit->second.prefix_tokens.data(), token_ids,
                            static_cast<size_t>(slen) * sizeof(int32_t)) == 0) {
                in_ram = (lit->second.ram_snap != nullptr && lit->second.ram_snap->payload.valid());
                on_ssd = lit->second.on_ssd;
                lit->second.last_access_tick = ++tick_;
            }
        }
        if (!in_ram && !on_ssd && ssd != nullptr && ssd->is_enabled()) {
            on_ssd = ssd->has_leaf_tail(eh);
        }
        if (!in_ram && !on_ssd) continue;

        // Bitwise-safe resume cursor (codec min_pass_rows backoff within codec max_resume_backoff).
        const uint32_t aligned = align_resume_len_bitwise(num_tokens, slen, slen, policy.max_backoff,
                                                          policy.min_pass_rows);
        if (aligned > 0) {
            best_snap_len  = slen;
            best_resume    = aligned;
            best_leaf_hash = eh;
            best_leaf_ram  = in_ram;
            best_leaf_ssd  = on_ssd;
            break;
        }
    }

    if (best_resume > 0) {
        res.raw_matched_tokens = best_snap_len;
        res.effective_resume   = best_resume;
        res.snapshot_len       = best_snap_len;
        res.has_leaf_snapshot  = true;
        res.leaf_in_ram        = best_leaf_ram;
        res.leaf_on_ssd        = best_leaf_ssd;
        res.leaf_entry_hash    = best_leaf_hash;
        res.all_pages_in_ram   = all_in_ram && best_leaf_ram;
        res.any_from_ram       = any_ram || best_leaf_ram;
        res.any_from_ssd       = any_ssd || (!best_leaf_ram && best_leaf_ssd);
        hits_total_.fetch_add(1, std::memory_order_relaxed);
        return res;
    }

    // 3. Fallback when no recurrent/ring snapshot is required (`require_snapshot == false`):
    //    match pure full-attention pages at page_tokens_ granularity (floored to the codec grid).
    if (!require_snapshot && res.matched_full_pages > 0) {
        const uint32_t raw_toks = res.matched_full_pages * page_tokens_;
        const uint32_t aligned  = policy.floor_to_grid(
            align_resume_len_bitwise(num_tokens, raw_toks, 0, policy.max_backoff, policy.min_pass_rows));
        if (aligned > 0) {
            res.raw_matched_tokens = raw_toks;
            res.effective_resume   = aligned;
            res.all_pages_in_ram   = all_in_ram;
            res.any_from_ram       = any_ram;
            res.any_from_ssd       = any_ssd;
            hits_total_.fetch_add(1, std::memory_order_relaxed);
            return res;
        }
    }

    return RadixLookupResult{};
}

uint64_t RadixPrefixTree::ram_snapshot_bytes_used() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    return current_ram_snapshot_bytes_;
}

uint32_t RadixPrefixTree::cached_ram_pages_count() const noexcept {
    std::lock_guard<std::mutex> lock(mu_);
    uint32_t cnt = 0;
    for (const auto& kv : page_nodes_) {
        if (kv.second.ram_page_id >= 0) ++cnt;
    }
    return cnt;
}

void RadixPrefixTree::evict_ram_snapshots_to_budget_locked(uint64_t incoming_bytes) {
    if (max_ram_snapshot_bytes_ == 0) return;
    while ((current_ram_snapshot_bytes_ + incoming_bytes) > max_ram_snapshot_bytes_) {
        uint64_t oldest_tick = UINT64_MAX;
        Hash256  victim_hash{};
        LeafEntry* victim = nullptr;
        for (auto& kv : leaf_snapshots_) {
            if (kv.second.ram_snap != nullptr && kv.second.ram_snap->payload.valid()) {
                if (kv.second.last_access_tick < oldest_tick) {
                    oldest_tick = kv.second.last_access_tick;
                    victim_hash = kv.first;
                    victim      = &kv.second;
                }
            }
        }
        if (victim == nullptr) break;
        uint64_t freed = snapshot_ram_charge(victim->ram_snap);
        victim->ram_snap.reset();
        current_ram_snapshot_bytes_ = (current_ram_snapshot_bytes_ >= freed)
                                          ? (current_ram_snapshot_bytes_ - freed)
                                          : 0ULL;
        if (!victim->on_ssd) {
            uint32_t plen = victim->prompt_len;
            auto lit = leaves_by_len_.find(plen);
            if (lit != leaves_by_len_.end()) {
                auto& vec = lit->second;
                vec.erase(std::remove(vec.begin(), vec.end(), victim_hash), vec.end());
                if (vec.empty()) leaves_by_len_.erase(lit);
            }
            leaf_snapshots_.erase(victim_hash);
        }
    }
}

} // namespace stator::cache
