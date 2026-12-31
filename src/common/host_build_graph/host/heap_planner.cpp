/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include "host_build_graph/host/heap_planner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <utility>
#include <vector>

#include "assert_compat.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/runtime_types.h"

namespace simpler::hbg {

namespace {

struct CompAncGraph {
    int32_t task_count{0};
    size_t words{0};
    bool respect_early_dispatch{false};
    std::vector<uint64_t> bits;

    static uint64_t required_bytes(int32_t count) {
        if (count <= 0) return 0;
        const uint64_t w = (static_cast<uint64_t>(count) + 63u) / 64u;
        return static_cast<uint64_t>(count) * w * sizeof(uint64_t);
    }

    bool init(
        int32_t count, const std::vector<std::vector<int32_t>> &fanins, const std::vector<uint8_t> &ed_flags,
        bool respect_ed
    ) {
        if (count < 0 || static_cast<size_t>(count) != fanins.size() || static_cast<size_t>(count) > ed_flags.size()) {
            return false;
        }
        task_count = count;
        words = (static_cast<size_t>(count) + 63u) / 64u;
        respect_early_dispatch = respect_ed;
        bits.assign(static_cast<size_t>(count) * words, 0ULL);
        for (int32_t v = 0; v < count; ++v) {
            for (int32_t p : fanins[v]) {
                if (p < 0 || p >= v) return false;
            }
        }
        recompute_from(0, fanins, ed_flags);
        return true;
    }

    uint64_t *row(int32_t v) { return bits.data() + static_cast<size_t>(v) * words; }
    const uint64_t *row(int32_t v) const { return bits.data() + static_cast<size_t>(v) * words; }

    void recompute_from(
        int32_t start_task, const std::vector<std::vector<int32_t>> &fanins, const std::vector<uint8_t> &ed_flags
    ) {
        if (words == 0) return;
        for (int32_t v = start_task; v < task_count; ++v) {
            uint64_t *dst = row(v);
            std::fill(dst, dst + words, 0ULL);
            const bool is_ed = respect_early_dispatch && (ed_flags[v] & ED_FLAG_CANDIDATE) != 0;
            for (int32_t p : fanins[v]) {
                const uint64_t *src = row(p);
                for (size_t w = 0; w < (static_cast<size_t>(p) + 63) / 64; ++w)
                    dst[w] |= src[w];
                if (!is_ed) {
                    dst[static_cast<size_t>(p) >> 6] |= (1ULL << (static_cast<unsigned>(p) & 63u));
                }
            }
        }
    }
};

struct BufferLifetime {
    int32_t min_user{-1};
    int32_t max_user{-1};
    std::vector<int32_t> max_users;
    // Points directly into CompAncGraph::row() when a buffer has a single minimal user,
    // or into owned_common_comp_anc when multiple unordered minimal users exist.
    const uint64_t *common_comp_anc{nullptr};
    std::vector<uint64_t> owned_common_comp_anc;
};

// Bind rebuilds the task image even when consecutive calls have the same execution lifetimes.
// Retain a bounded LRU set of address-independent placements per Host runtime library so
// alternating shapes/programs stay cached. The key contains every input to placement, including
// search limits; pass 1 may speculatively rewrite matching prefixes against the MRU header match,
// and SpeculativeRewriteGuard rolls them back unless the full key matches.
static_assert(CHIP_MAX_FANIN >= 0 && CHIP_MAX_FANIN <= 0x007fffff);

constexpr int32_t pack_task_key_meta(int32_t fanin_count, uint8_t ed) noexcept {
    return static_cast<int32_t>((static_cast<uint32_t>(fanin_count) << 8) | static_cast<uint32_t>(ed));
}

// Compact per-buffer snapshot metadata co-locating buffer key attributes, speculative
// rewrite offset, and streaming MRU user-range bounds in one 32-byte half-cache-line.
struct CachedBufferInfo {
    static constexpr uint32_t kLiveBit = 1u << 30;
    static constexpr uint32_t kPinnedBit = 1u << 31;
    static constexpr uint32_t kCountMask = kLiveBit - 1u;

    uint64_t old_vaddr{0};
    uint64_t vsize{0};
    uint64_t new_offset{0};
    // Index of user[0] inside HeapPlacement::key_users.
    uint32_t key_users_offset{0};
    uint32_t meta{0};

    [[nodiscard]] uint32_t expected_users() const noexcept { return meta & kCountMask; }
    [[nodiscard]] bool live() const noexcept { return (meta & kLiveBit) != 0; }
    [[nodiscard]] bool pinned() const noexcept { return (meta & kPinnedBit) != 0; }
};
static_assert(sizeof(CachedBufferInfo) == 32);

struct HeapPlacementHeader {
    uint64_t raw_heap_bytes{0};
    uint64_t respect_early_dispatch{0};
    uint64_t max_host_bytes{0};
    uint64_t max_conflict_checks{0};
    uint64_t ntasks{0};
    HeapPlacementStrategy strategy{HeapPlacementStrategy::GREEDY};

    [[nodiscard]] bool operator==(const HeapPlacementHeader &other) const noexcept {
        return raw_heap_bytes == other.raw_heap_bytes && respect_early_dispatch == other.respect_early_dispatch &&
               max_host_bytes == other.max_host_bytes && max_conflict_checks == other.max_conflict_checks &&
               ntasks == other.ntasks && strategy == other.strategy;
    }
};

struct HeapPlacement {
    HeapPlacementHeader header{};
    // Per task i: pack_task_key_meta(fanin_count, ed_flags) followed by fanin_count int32_t IDs.
    std::vector<int32_t> key_tasks;
    // Flat int32_t user IDs concatenated across all buffers in address order.
    std::vector<int32_t> key_users;
    std::vector<CachedBufferInfo> buf_info;
    uint64_t key_hash{0};
    uint64_t peak{0};
    uint64_t host_bytes{0};
    uint32_t reused{0};
};

bool matches_placement_header(const HeapPlacement &placement, const HeapPlacementHeader &header) noexcept {
    return placement.header == header;
}

bool placement_keys_equal(const HeapPlacement &a, const HeapPlacement &b) noexcept {
    if (!(a.header == b.header) || a.buf_info.size() != b.buf_info.size() || a.key_tasks != b.key_tasks ||
        a.key_users != b.key_users) {
        return false;
    }
    for (size_t i = 0; i < a.buf_info.size(); ++i) {
        const auto &ai = a.buf_info[i];
        const auto &bi = b.buf_info[i];
        if (ai.old_vaddr != bi.old_vaddr || ai.vsize != bi.vsize || ai.meta != bi.meta ||
            ai.key_users_offset != bi.key_users_offset) {
            return false;
        }
    }
    return true;
}

uint64_t hash_placement_key(const HeapPlacement &placement) noexcept {
    uint64_t h = 14695981039346656037ULL;
    const auto mix = [&](uint64_t v) {
        h ^= v;
        h *= 1099511628211ULL;
    };
    mix(placement.header.raw_heap_bytes);
    mix(placement.header.respect_early_dispatch);
    mix(placement.header.max_host_bytes);
    mix(placement.header.max_conflict_checks);
    mix(placement.header.ntasks);
    mix(static_cast<uint64_t>(placement.header.strategy));
    mix(placement.buf_info.size());
    for (int32_t word : placement.key_tasks)
        mix(static_cast<uint64_t>(static_cast<uint32_t>(word)));
    for (const auto &info : placement.buf_info) {
        mix(info.old_vaddr);
        mix(info.vsize);
        mix(info.meta);
    }
    for (int32_t user : placement.key_users)
        mix(static_cast<uint64_t>(static_cast<uint32_t>(user)));
    return h;
}

bool try_placement_snapshot_bytes(
    size_t task_words, size_t user_words, size_t buffer_count, size_t &bytes_out
) noexcept {
    constexpr size_t kMaxSize = std::numeric_limits<size_t>::max();
    if (task_words > (kMaxSize - sizeof(HeapPlacement)) / sizeof(int32_t)) return false;
    const size_t with_tasks = sizeof(HeapPlacement) + task_words * sizeof(int32_t);
    if (user_words > (kMaxSize - with_tasks) / sizeof(int32_t)) return false;
    const size_t with_users = with_tasks + user_words * sizeof(int32_t);
    if (buffer_count > (kMaxSize - with_users) / sizeof(CachedBufferInfo)) return false;
    bytes_out = with_users + buffer_count * sizeof(CachedBufferInfo);
    return true;
}

size_t placement_snapshot_bytes(const HeapPlacement &placement) noexcept {
    return sizeof(HeapPlacement) + placement.key_tasks.size() * sizeof(int32_t) +
           placement.key_users.size() * sizeof(int32_t) + placement.buf_info.size() * sizeof(CachedBufferInfo);
}

// Fixed-capacity LRU keeps lookup, touch, and eviction allocation-free and exception-safe while
// bounding retained snapshot memory across alternating decode/prefill/batch shapes.
class HeapPlacementCache {
public:
    static constexpr size_t kMaxEntries = 16;
    static constexpr size_t kMaxEntryBytes = 4 * 1024 * 1024;
    static constexpr size_t kMaxTotalBytes = 16 * 1024 * 1024;
    static_assert(kMaxEntryBytes <= kMaxTotalBytes);

    std::shared_ptr<const HeapPlacement> find_mru(const HeapPlacementHeader &header, bool &has_other_matches) {
        has_other_matches = false;
        std::lock_guard<std::mutex> lock(mutex_);
        size_t best_idx = kMaxEntries;
        uint64_t best_used = 0;
        size_t matches = 0;
        for (size_t i = 0; i < kMaxEntries; ++i) {
            const auto &slot = slots_[i];
            if (!slot.placement || !matches_placement_header(*slot.placement, header)) continue;
            ++matches;
            if (best_idx == kMaxEntries || slot.last_used > best_used) {
                best_idx = i;
                best_used = slot.last_used;
            }
        }
        has_other_matches = matches > 1;
        return best_idx < kMaxEntries ? slots_[best_idx].placement : nullptr;
    }

    size_t collect_other_matches(
        const HeapPlacementHeader &header, const HeapPlacement *skip,
        std::array<std::shared_ptr<const HeapPlacement>, kMaxEntries> &out
    ) {
        std::array<std::pair<uint64_t, size_t>, kMaxEntries> matched{};
        size_t n = 0;
        std::lock_guard<std::mutex> lock(mutex_);
        for (size_t i = 0; i < kMaxEntries; ++i) {
            const auto &slot = slots_[i];
            if (!slot.placement || slot.placement.get() == skip) continue;
            if (matches_placement_header(*slot.placement, header)) {
                matched[n++] = {slot.last_used, i};
            }
        }
        std::sort(matched.begin(), matched.begin() + static_cast<std::ptrdiff_t>(n), [](const auto &a, const auto &b) {
            return a.first > b.first;
        });
        for (size_t k = 0; k < n; ++k) {
            out[k] = slots_[matched[k].second].placement;
        }
        return n;
    }

    void touch(const HeapPlacement *entry) {
        if (entry == nullptr) return;
        std::lock_guard<std::mutex> lock(mutex_);
        for (auto &slot : slots_) {
            if (slot.placement.get() == entry) {
                slot.last_used = ++access_clock_;
                return;
            }
        }
    }

    void publish(std::shared_ptr<const HeapPlacement> entry) {
        if (!entry) return;
        const size_t entry_bytes = placement_snapshot_bytes(*entry);
        if (entry_bytes > kMaxEntryBytes) return;

        // Destroy replaced or evicted snapshots outside mutex_ so deallocation never runs under lock.
        std::array<std::shared_ptr<const HeapPlacement>, kMaxEntries> evicted{};
        size_t evicted_count = 0;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto &slot : slots_) {
                if (slot.placement && slot.placement->key_hash == entry->key_hash &&
                    placement_keys_equal(*slot.placement, *entry)) {
                    total_bytes_ = total_bytes_ - slot.bytes + entry_bytes;
                    evicted[evicted_count++] = std::move(slot.placement);
                    slot.placement = std::move(entry);
                    slot.bytes = entry_bytes;
                    slot.last_used = ++access_clock_;
                    return;
                }
            }
            while ((count_ >= kMaxEntries || total_bytes_ + entry_bytes > kMaxTotalBytes) && count_ > 0) {
                size_t victim = kMaxEntries;
                uint64_t oldest = 0;
                for (size_t i = 0; i < kMaxEntries; ++i) {
                    if (!slots_[i].placement) continue;
                    if (victim == kMaxEntries || slots_[i].last_used < oldest) {
                        victim = i;
                        oldest = slots_[i].last_used;
                    }
                }
                if (victim == kMaxEntries) break;
                total_bytes_ -= slots_[victim].bytes;
                --count_;
                evicted[evicted_count++] = std::move(slots_[victim].placement);
                slots_[victim].bytes = 0;
                slots_[victim].last_used = 0;
            }
            for (auto &slot : slots_) {
                if (!slot.placement) {
                    slot.placement = std::move(entry);
                    slot.bytes = entry_bytes;
                    slot.last_used = ++access_clock_;
                    total_bytes_ += entry_bytes;
                    ++count_;
                    return;
                }
            }
        }
    }

private:
    struct Slot {
        std::shared_ptr<const HeapPlacement> placement;
        size_t bytes{0};
        uint64_t last_used{0};
    };

    std::mutex mutex_;
    std::array<Slot, kMaxEntries> slots_{};
    size_t count_{0};
    size_t total_bytes_{0};
    uint64_t access_clock_{0};
};

HeapPlacementCache &heap_placement_cache() {
    static HeapPlacementCache cache;
    return cache;
}

struct AfterLookupHookState {
    std::atomic<bool> enabled{false};
    std::mutex mutex;
    void (*fn)(void *){nullptr};
    void *ctx{nullptr};
};

AfterLookupHookState &after_lookup_hook_state() {
    static AfterLookupHookState state;
    return state;
}

struct FlatHeapBuffer {
    uint64_t vaddr{0};
    uint64_t vsize{0};
    int32_t owner_task{-1};
    uint32_t user_count{0};
    uint32_t user_offset{0};
    uint8_t pinned{0};
    uint8_t has_fallback_owner_user{0};
};
static_assert(sizeof(FlatHeapBuffer) == 32);

struct TensorRewrite {
    simpler::hbg::Tensor *tensor;
    uint32_t buf_idx;
};

struct PredRewrite {
    DispatchPredicate *pred;
    uint32_t buf_idx;
};

struct UserPair {
    uint32_t buf_idx;
    int32_t task_id;
};

struct TaskBufSpan {
    uint32_t first;
    uint32_t count;
};

struct GraphOutputRange {
    uint64_t base;
    uint64_t end;
    uint32_t buf_idx;
};

struct GraphShellRef {
    int32_t task_id;
    uint32_t exec_buf;
    uint32_t out_buf;
    uint64_t out_len;
};

struct IndirectSlotView {
    uint64_t *slot;
    uint64_t view_address;
};

uint32_t bsearch_flat_buffers(const std::vector<FlatHeapBuffer> &buffers, uint64_t addr) {
    if (buffers.empty() || addr < buffers.front().vaddr) return UINT32_MAX;
    const auto &last = buffers.back();
    if (addr >= last.vaddr && addr - last.vaddr >= last.vsize) return UINT32_MAX;
    size_t lo = 0;
    size_t hi = buffers.size();
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if (buffers[mid].vaddr <= addr) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if (lo == 0) return UINT32_MAX;
    const uint32_t idx = static_cast<uint32_t>(lo - 1);
    if (addr - buffers[idx].vaddr >= buffers[idx].vsize) return UINT32_MAX;
    return idx;
}

struct HeapPlanScratch {
    std::vector<FlatHeapBuffer> buffers;
    std::vector<FlatHeapBuffer> tail_exec_buffers;
    std::vector<FlatHeapBuffer> tail_out_buffers;
    std::vector<GraphOutputRange> graph_output_ranges;
    std::vector<GraphShellRef> graph_shell_refs;
    std::vector<IndirectSlotView> indirect_views;
    std::vector<uint8_t> ed_flags;
    std::vector<uint8_t> is_completed;
    std::vector<uint64_t> addresses;
    std::vector<uint64_t> vaddrs;
    std::vector<TaskBufSpan> task_buf_span;
    std::vector<TensorRewrite> tensor_rewrites;
    std::vector<TensorRewrite> tail_rewrites;
    std::vector<simpler::hbg::Tensor *> zero_size_tensors;
    std::vector<PredRewrite> pred_rewrites;
    std::vector<UserPair> raw_users;
    std::vector<UserPair> tail_users;
    std::vector<int32_t> flat_users;
    std::vector<uint32_t> user_cursor;
    std::vector<uint64_t> buf_new_offset;
    std::vector<uint64_t> buf_aligned_size;
    std::vector<int32_t> local_out_indices;
};

// Fixed-slot scratch pool: returning a lease never allocates, so destruction is strictly noexcept.
struct HeapPlanScratchPool {
    static constexpr size_t kMaxSlots = 8;
    std::mutex mu;
    std::array<std::unique_ptr<HeapPlanScratch>, kMaxSlots> slots;

    std::unique_ptr<HeapPlanScratch> acquire() {
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto &slot : slots) {
                if (slot) return std::move(slot);
            }
        }
        return std::make_unique<HeapPlanScratch>();
    }

    void release(std::unique_ptr<HeapPlanScratch> item) noexcept {
        if (!item) return;
        {
            std::lock_guard<std::mutex> lock(mu);
            for (auto &slot : slots) {
                if (!slot) {
                    slot = std::move(item);
                    return;
                }
            }
        }
        item.reset();
    }
};

// Lazy RAII scratch lease so early exits with <= 1 indirect input avoid touching the pool.
struct HeapPlanScratchLease {
    HeapPlanScratchPool &pool;
    std::unique_ptr<HeapPlanScratch> item;

    explicit HeapPlanScratchLease(HeapPlanScratchPool &p) noexcept :
        pool(p) {}
    HeapPlanScratch &get() {
        if (!item) item = pool.acquire();
        return *item;
    }
    ~HeapPlanScratchLease() noexcept {
        if (item) pool.release(std::move(item));
    }
    HeapPlanScratchLease(const HeapPlanScratchLease &) = delete;
    HeapPlanScratchLease &operator=(const HeapPlanScratchLease &) = delete;
};

// Restores speculatively rewritten ordinary tensor addresses on any early exit, exception, or cache miss.
struct SpeculativeRewriteGuard {
    const std::vector<TensorRewrite> &rewrites;
    const std::vector<FlatHeapBuffer> &buffers;
    const CachedBufferInfo *prev_info{nullptr};
    size_t &spec_rw_end;
    bool &all_speculative;
    bool committed{false};

    void rollback() noexcept {
        if (spec_rw_end == 0 || prev_info == nullptr) return;
        const auto *rw_p = rewrites.data();
        const auto *buf_p = buffers.data();
        for (size_t k = 0; k < spec_rw_end; ++k) {
            const uint32_t bi = rw_p[k].buf_idx;
            rw_p[k].tensor->buffer.addr =
                buf_p[bi].vaddr + (rw_p[k].tensor->buffer.addr - (HEAP_VIRTUAL_BASE + prev_info[bi].new_offset));
        }
        spec_rw_end = 0;
        all_speculative = false;
    }

    void commit() noexcept { committed = true; }

    ~SpeculativeRewriteGuard() noexcept {
        if (!committed) rollback();
    }
};

// Shared ownership-splitting rule for [base, end): sorts and deduplicates owned addresses and splits
// [base, end) at each address when the smallest owned address starts at base; otherwise emits [base, end)
// as a single fallback buffer and sets *used_fallback = true.
template <typename EmitFn>
bool split_owned_buffer_range(
    uint64_t base, uint64_t end, uint64_t *addr_begin, size_t addr_count, EmitFn &&emit, bool *used_fallback = nullptr
) {
    if (used_fallback != nullptr) *used_fallback = false;
    if (end <= base) return true;
    if (addr_count == 0) {
        if (used_fallback != nullptr) *used_fallback = true;
        return emit(base, end - base, true);
    }
    if (addr_count == 1 && addr_begin[0] == base) {
        return emit(base, end - base, false);
    }
    std::sort(addr_begin, addr_begin + addr_count);
    addr_count = static_cast<size_t>(std::unique(addr_begin, addr_begin + addr_count) - addr_begin);
    if (addr_begin[0] != base) {
        if (used_fallback != nullptr) *used_fallback = true;
        return emit(base, end - base, true);
    }
    for (size_t a = 0; a < addr_count; ++a) {
        const uint64_t start = addr_begin[a];
        const uint64_t next = (a + 1 < addr_count) ? addr_begin[a + 1] : end;
        if (!emit(start, next - start, false)) return false;
    }
    return true;
}

bool build_flat_placement_snapshot(
    const OrchestratorState &orch, int32_t total_tasks, const std::vector<FlatHeapBuffer> &buffers,
    const std::vector<uint8_t> &ed_flags, const std::vector<int32_t> &flat_users, size_t total_user_entries,
    size_t total_fanin_edges, const HeapPlacementHeader &header, const uint64_t *offsets_ptr, HeapPlacement &out
) {
    // Small graphs are cheap to pack. Bound each individual retained placement snapshot using
    // the exact same byte accounting as HeapPlacementCache::publish (kMaxEntryBytes = 4 MiB).
    constexpr size_t min_buffers = 256;
    constexpr size_t max_bytes = HeapPlacementCache::kMaxEntryBytes;
    const size_t ntasks = static_cast<size_t>(total_tasks);
    const size_t nbufs = buffers.size();
    if (nbufs < min_buffers) return false;
    if (ntasks > max_bytes / sizeof(int32_t) || total_fanin_edges > max_bytes / sizeof(int32_t) - ntasks) {
        return false;
    }
    const size_t task_words = ntasks + total_fanin_edges;
    if (total_user_entries > std::numeric_limits<uint32_t>::max()) return false;
    size_t snapshot_bytes = 0;
    if (!try_placement_snapshot_bytes(task_words, total_user_entries, nbufs, snapshot_bytes) ||
        snapshot_bytes > max_bytes) {
        return false;
    }

    std::vector<int32_t> key_tasks(task_words);
    std::vector<int32_t> key_users(total_user_entries);
    std::vector<CachedBufferInfo> buf_info(nbufs);

    int32_t *kt_dst = key_tasks.data();
    const auto *storage_base = orch.sm_header->tasks.task_storage;
    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &payload = storage_base[i].payload;
        const int32_t fc = payload.fanin_count;
        *kt_dst++ = pack_task_key_meta(fc, ed_flags[static_cast<size_t>(i)]);
        if (fc > 0) {
            const int32_t *fanin_ptr = payload.fanin_data();
            std::memcpy(kt_dst, fanin_ptr, static_cast<size_t>(fc) * sizeof(int32_t));
            kt_dst += fc;
        }
    }

    int32_t *ku_dst = key_users.data();
    const int32_t *users_base = flat_users.data();
    uint32_t users_off = 0;
    for (size_t b = 0; b < nbufs; ++b) {
        const auto &buf = buffers[b];
        if (buf.user_count > CachedBufferInfo::kCountMask) return false;
        if (buf.user_count > 0) {
            std::memcpy(
                ku_dst + users_off, users_base + buf.user_offset, static_cast<size_t>(buf.user_count) * sizeof(int32_t)
            );
        }
        CachedBufferInfo info{};
        info.old_vaddr = buf.vaddr;
        info.vsize = buf.vsize;
        info.new_offset = offsets_ptr[b];
        info.key_users_offset = users_off;
        uint32_t meta = buf.user_count;
        if (buf.pinned || buf.user_count > 0) meta |= CachedBufferInfo::kLiveBit;
        if (buf.pinned) meta |= CachedBufferInfo::kPinnedBit;
        info.meta = meta;
        buf_info[b] = info;
        users_off += buf.user_count;
    }

    out.header = header;
    out.key_tasks = std::move(key_tasks);
    out.key_users = std::move(key_users);
    out.buf_info = std::move(buf_info);
    out.key_hash = hash_placement_key(out);
    return true;
}

void scatter_flat_users(
    std::vector<FlatHeapBuffer> &buffers, const UserPair *raw_users_data, size_t raw_users_len,
    size_t total_user_entries, std::vector<int32_t> &flat_users, std::vector<uint32_t> &user_cursor
) {
    const size_t nbufs = buffers.size();
    if (flat_users.size() < total_user_entries) flat_users.resize(total_user_entries);
    if (user_cursor.size() < nbufs) user_cursor.resize(nbufs);
    uint32_t running_offset = 0;
    for (size_t b = 0; b < nbufs; ++b) {
        buffers[b].user_offset = running_offset;
        uint32_t cursor = running_offset;
        if (buffers[b].has_fallback_owner_user) flat_users[cursor++] = buffers[b].owner_task;
        user_cursor[b] = cursor;
        running_offset += buffers[b].user_count;
    }
    int32_t *flat_ptr = flat_users.data();
    uint32_t *cursor_ptr = user_cursor.data();
    for (size_t k = 0; k < raw_users_len; ++k) {
        const auto &u = raw_users_data[k];
        flat_ptr[cursor_ptr[u.buf_idx]++] = u.task_id;
    }
}

bool verify_cached_placement_buffers(
    const HeapPlacement &previous, const std::vector<FlatHeapBuffer> &buffers, const int32_t *users_base,
    size_t total_user_entries
) {
    const size_t nbufs = buffers.size();
    if (previous.buf_info.size() != nbufs || previous.key_users.size() != total_user_entries) return false;
    const auto *info_ptr = previous.buf_info.data();
    const int32_t *ku_base = previous.key_users.data();
    for (size_t b = 0; b < nbufs; ++b) {
        const auto &buf = buffers[b];
        const auto &info = info_ptr[b];
        if (info.old_vaddr != buf.vaddr || info.vsize != buf.vsize || info.pinned() != (buf.pinned != 0) ||
            info.expected_users() != buf.user_count) {
            return false;
        }
        const int32_t *u = users_base + buf.user_offset;
        const int32_t *ku = ku_base + info.key_users_offset;
        for (uint32_t k = 0; k < buf.user_count; ++k) {
            if (ku[k] != u[k]) return false;
        }
    }
    return true;
}

template <typename StorageT>
bool verify_full_placement_key(
    const HeapPlacement &candidate, const StorageT *storage_base, int32_t total_tasks,
    const std::vector<uint8_t> &ed_flags, const std::vector<FlatHeapBuffer> &buffers, const int32_t *users_base,
    size_t total_user_entries
) {
    const size_t ntasks = static_cast<size_t>(total_tasks);
    if (candidate.header.ntasks != ntasks) return false;
    const int32_t *kt = candidate.key_tasks.data();
    const size_t kt_size = candidate.key_tasks.size();
    size_t pos = 0;
    for (int32_t i = 0; i < total_tasks; ++i) {
        const auto &payload = storage_base[i].payload;
        const int32_t fc = payload.fanin_count;
        if (fc < 0 || fc > CHIP_MAX_FANIN || pos + 1 + static_cast<size_t>(fc) > kt_size) return false;
        if (kt[pos] != pack_task_key_meta(fc, ed_flags[static_cast<size_t>(i)])) return false;
        ++pos;
        if (fc > 0) {
            const int32_t *fanin_ptr = payload.fanin_data();
            if (fanin_ptr == nullptr) return false;
            for (int32_t e = 0; e < fc; ++e) {
                if (kt[pos + static_cast<size_t>(e)] != fanin_ptr[e]) return false;
            }
            pos += static_cast<size_t>(fc);
        }
    }
    if (pos != kt_size) return false;
    return verify_cached_placement_buffers(candidate, buffers, users_base, total_user_entries);
}

template <typename StorageT, typename OffsetFn, typename LookupFn>
void rewrite_task_packed_ranges(
    StorageT *storage_base, int32_t total_tasks, bool has_graph_tasks, bool use_graph_shell_refs,
    const std::vector<GraphShellRef> &graph_shell_refs, const std::vector<TaskBufSpan> &task_buf_span,
    const std::vector<FlatHeapBuffer> &buffers, const CachedBufferInfo *hit_info_ptr, OffsetFn &&offset_of,
    const uint64_t *aligned_ptr, LookupFn &&lookup_buffer
) {
    const auto buf_aligned = [&](size_t b) -> uint64_t {
        if (aligned_ptr != nullptr) return aligned_ptr[b];
        if (hit_info_ptr != nullptr) {
            const auto &info = hit_info_ptr[b];
            return info.live() ? CHIP_ALIGN_UP(info.vsize, CHIP_ALIGN_SIZE) : 0;
        }
        const auto &buf = buffers[b];
        return (buf.pinned || buf.user_count > 0) ? CHIP_ALIGN_UP(buf.vsize, CHIP_ALIGN_SIZE) : 0;
    };
    const auto *spans = task_buf_span.data();
    if (!has_graph_tasks || use_graph_shell_refs) {
        if (hit_info_ptr != nullptr) {
            for (int32_t i = 0; i < total_tasks; ++i) {
                auto &desc = storage_base[i].task;
                const auto sp = spans[static_cast<size_t>(i)];
                if (__builtin_expect(sp.count == 1, 1)) {
                    const auto &info = hit_info_ptr[sp.first];
                    if (__builtin_expect(info.live(), 1)) {
                        const uint64_t aligned = CHIP_ALIGN_UP(info.vsize, CHIP_ALIGN_SIZE);
                        if (__builtin_expect(aligned > 0, 1)) {
                            const uint64_t new_base = HEAP_VIRTUAL_BASE + info.new_offset;
                            desc.packed_buffer_base = reinterpret_cast<void *>(new_base);
                            desc.packed_buffer_end = reinterpret_cast<void *>(new_base + aligned);
                            continue;
                        }
                    }
                }
                desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
                desc.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
            }
        } else {
            for (int32_t i = 0; i < total_tasks; ++i) {
                auto &desc = storage_base[i].task;
                const auto sp = spans[static_cast<size_t>(i)];
                if (sp.count == 1) {
                    const uint32_t bi = sp.first;
                    const uint64_t aligned = buf_aligned(bi);
                    if (aligned > 0) {
                        const uint64_t new_base = HEAP_VIRTUAL_BASE + offset_of(bi);
                        desc.packed_buffer_base = reinterpret_cast<void *>(new_base);
                        desc.packed_buffer_end = reinterpret_cast<void *>(new_base + aligned);
                        continue;
                    }
                }
                desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
                desc.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
            }
        }
        if (use_graph_shell_refs) {
            for (const auto &ref : graph_shell_refs) {
                auto &desc = storage_base[ref.task_id].task;
                if (ref.exec_buf != UINT32_MAX) {
                    desc.graph_execution_address = HEAP_VIRTUAL_BASE + offset_of(ref.exec_buf);
                }
                if (ref.out_buf != UINT32_MAX) {
                    const uint64_t new_base = HEAP_VIRTUAL_BASE + offset_of(ref.out_buf);
                    desc.packed_buffer_base = reinterpret_cast<void *>(new_base);
                    desc.packed_buffer_end = reinterpret_cast<void *>(new_base + ref.out_len);
                }
            }
        }
        return;
    }
    for (int32_t i = 0; i < total_tasks; ++i) {
        auto &storage = storage_base[i];
        auto &desc = storage.task;
        if (storage.slot.task_kind == TaskKind::GRAPH) {
            if (desc.graph_execution_bytes != 0) {
                const uint32_t ex = lookup_buffer(desc.graph_execution_address, -1);
                always_assert(ex != UINT32_MAX);
                desc.graph_execution_address = HEAP_VIRTUAL_BASE + offset_of(ex);
            }
            const uint64_t base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
            const uint64_t end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
            if (end > base) {
                const uint32_t out = lookup_buffer(base, i);
                always_assert(out != UINT32_MAX);
                desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + offset_of(out));
                desc.packed_buffer_end = static_cast<char *>(desc.packed_buffer_base) + (end - base);
                continue;
            }
        }
        const auto sp = spans[static_cast<size_t>(i)];
        if (sp.count == 1) {
            const uint32_t bi = sp.first;
            const uint64_t aligned = buf_aligned(bi);
            if (aligned > 0) {
                const uint64_t new_base = HEAP_VIRTUAL_BASE + offset_of(bi);
                desc.packed_buffer_base = reinterpret_cast<void *>(new_base);
                desc.packed_buffer_end = reinterpret_cast<void *>(new_base + aligned);
                continue;
            }
        }
        desc.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
        desc.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
    }
}

uint64_t aligned_live_size(const HeapBuffer &buf) {
    return buf.pinned || !buf.users.empty() ? CHIP_ALIGN_UP(buf.vsize, CHIP_ALIGN_SIZE) : 0;
}

bool refresh_buffer_lifetime(
    const HeapBuffer &buf, const CompAncGraph &graph, BufferLifetime &lt, std::vector<uint64_t> &earlier_users,
    std::vector<uint64_t> &ancestor_union, std::vector<int32_t> &min_users, uint64_t &host_bytes,
    uint64_t max_host_bytes
) {
    lt.max_users.clear();
    lt.common_comp_anc = nullptr;
    lt.owned_common_comp_anc.clear();
    lt.min_user = -1;
    lt.max_user = -1;
    if (buf.pinned || buf.aligned_size == 0 || buf.users.empty()) return true;

    lt.min_user = buf.users.front();
    lt.max_user = buf.users.back();
    if (buf.users.size() == 1) {
        lt.common_comp_anc = graph.row(lt.min_user);
        lt.max_users.push_back(lt.min_user);
        return true;
    }

    std::fill(earlier_users.begin(), earlier_users.end(), 0ULL);
    std::fill(ancestor_union.begin(), ancestor_union.end(), 0ULL);
    min_users.clear();

    for (int32_t user : buf.users) {
        const uint64_t *ancestors = graph.row(user);
        bool has_earlier_user = false;
        for (size_t w = 0; w < graph.words; ++w) {
            ancestor_union[w] |= ancestors[w];
            has_earlier_user |= (ancestors[w] & earlier_users[w]) != 0;
        }
        if (!has_earlier_user) min_users.push_back(user);
        earlier_users[static_cast<size_t>(user) >> 6] |= 1ULL << (static_cast<unsigned>(user) & 63u);
    }
    for (int32_t user : buf.users) {
        if ((ancestor_union[static_cast<size_t>(user) >> 6] & (1ULL << (static_cast<unsigned>(user) & 63u))) == 0)
            lt.max_users.push_back(user);
    }

    // Because completion ancestry is transitive, intersecting over all users equals
    // intersecting over minimal users alone. When there is a single minimal user,
    // its row in CompAncGraph can be borrowed with zero extra allocation.
    if (min_users.size() == 1) {
        lt.common_comp_anc = graph.row(min_users.front());
        return true;
    }

    const uint64_t extra_bytes = static_cast<uint64_t>(graph.words) * sizeof(uint64_t);
    if (max_host_bytes > 0 && (extra_bytes > max_host_bytes || host_bytes > max_host_bytes - extra_bytes)) {
        return false;
    }
    host_bytes += extra_bytes;
    lt.owned_common_comp_anc.assign(graph.words, ~0ULL);
    for (int32_t user : min_users) {
        const uint64_t *ancestors = graph.row(user);
        for (size_t w = 0; w < graph.words; ++w)
            lt.owned_common_comp_anc[w] &= ancestors[w];
    }
    lt.common_comp_anc = lt.owned_common_comp_anc.data();
    return true;
}

bool strictly_before(const BufferLifetime &a, const BufferLifetime &b) {
    if (a.max_user >= b.min_user) return false;
    const uint64_t *b_anc = b.common_comp_anc;
    for (int32_t u : a.max_users) {
        if (((b_anc[static_cast<size_t>(u) >> 6] >> (static_cast<unsigned>(u) & 63u)) & 1ULL) == 0) {
            return false;
        }
    }
    return true;
}

struct SlotMember {
    int32_t max_user{-1};
    size_t idx{0};
};

// All non-pinned buffers sharing the same physical span [begin, end) are pairwise
// strictly ordered in completion ancestry, so keeping them sorted by max_user lets
// conflict queries check only the immediate predecessor and successor in O(log k).
struct PhysicalSlot {
    bool has_pinned{false};
    std::vector<SlotMember> members;
};

using Span = std::pair<uint64_t, uint64_t>;
// Placement scans spans in address order for each buffer. Keep keys contiguous;
// the slot index stays stable when insertion moves the smaller key entries.
struct SlotIndex {
    std::vector<std::pair<Span, size_t>> entries;
    std::vector<PhysicalSlot> slots;

    PhysicalSlot &get(const Span &span) {
        const auto pos = std::lower_bound(entries.begin(), entries.end(), span, [](const auto &entry, const Span &key) {
            return entry.first < key;
        });
        if (pos != entries.end() && pos->first == span) return slots[pos->second];
        entries.emplace(pos, span, slots.size());
        slots.emplace_back();
        return slots.back();
    }
};

bool slot_conflicts(
    const PhysicalSlot &slot, const BufferLifetime &lt_cur, bool cur_pinned,
    const std::vector<BufferLifetime> &lifetimes
) {
    if (cur_pinned || slot.has_pinned) return true;
    const auto it = std::lower_bound(
        slot.members.begin(), slot.members.end(), lt_cur.min_user, [](const SlotMember &m, int32_t min_user) {
            return m.max_user < min_user;
        }
    );
    if (it != slot.members.begin() && !strictly_before(lifetimes[std::prev(it)->idx], lt_cur)) return true;
    if (it != slot.members.end() && !strictly_before(lt_cur, lifetimes[it->idx])) return true;
    return false;
}

bool find_lowest_offset(
    size_t idx, const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes,
    const SlotIndex &slots, uint64_t align, uint64_t &conflict_checks, uint64_t max_conflict_checks,
    uint64_t &offset_out
) {
    const bool cur_pinned = buffers[idx].pinned;
    const auto &lt_cur = lifetimes[idx];
    const uint64_t size = buffers[idx].aligned_size;
    uint64_t candidate = 0;

    // Slots are ordered by (begin, end). Any slot with begin >= candidate + size (and
    // all subsequent slots) cannot overlap [candidate, candidate + size), and any
    // earlier conflicting slot already pushed candidate past its end.
    for (const auto &[span, index] : slots.entries) {
        if (span.first >= candidate && span.first - candidate >= size) break;
        if (span.second <= candidate) continue;
        if (max_conflict_checks > 0 && conflict_checks >= max_conflict_checks) return false;
        ++conflict_checks;
        if (slot_conflicts(slots.slots[index], lt_cur, cur_pinned, lifetimes)) {
            candidate = CHIP_ALIGN_UP(span.second, align);
        }
    }
    offset_out = candidate;
    return true;
}

bool prepare_buffers_and_order(
    std::vector<HeapBuffer> &buffers, const CompAncGraph &graph, std::vector<BufferLifetime> &lifetimes,
    std::vector<size_t> &order, uint64_t &host_bytes, uint64_t max_host_bytes
) {
    lifetimes.resize(buffers.size());
    order.clear();
    order.reserve(buffers.size());
    std::vector<uint64_t> earlier_users(graph.words, 0ULL);
    std::vector<uint64_t> ancestor_union(graph.words, 0ULL);
    std::vector<int32_t> min_users;

    for (size_t i = 0; i < buffers.size(); ++i) {
        auto &buf = buffers[i];
        std::sort(buf.users.begin(), buf.users.end());
        buf.users.erase(std::unique(buf.users.begin(), buf.users.end()), buf.users.end());
        buf.new_offset = 0;
        buf.aligned_size = aligned_live_size(buf);
        if (!refresh_buffer_lifetime(
                buf, graph, lifetimes[i], earlier_users, ancestor_union, min_users, host_bytes, max_host_bytes
            )) {
            return false;
        }
        if (buf.aligned_size > 0) order.push_back(i);
    }

    std::sort(order.begin(), order.end(), [&](size_t lhs, size_t rhs) {
        const auto &a = buffers[lhs];
        const auto &b = buffers[rhs];
        if (a.pinned != b.pinned) return a.pinned > b.pinned;
        if (a.aligned_size != b.aligned_size) return a.aligned_size > b.aligned_size;
        return a.vaddr < b.vaddr;
    });
    return true;
}

// Search depth is bounded by the number of movable buffers. Even without
// pruning, eight buffers have at most 8! complete address orders.
struct ConflictSearch {
    static constexpr size_t kWidth = kHeapConflictSearchWidth;
    static constexpr uint64_t kAlign = PACKED_OUTPUT_ALIGN;

    std::vector<HeapBuffer> &buffers;
    const std::vector<size_t> &order;
    uint64_t &best;
    size_t count;
    std::array<uint64_t, kWidth> floors{};
    std::array<uint64_t, kWidth> conflicts{};
    std::array<uint64_t, kWidth> ends{};
    uint64_t lower_bound{0};

    uint64_t size(size_t i) const { return buffers[order[i]].aligned_size; }

    void solve(const std::vector<BufferLifetime> &lifetimes) {
        uint64_t fixed_peak = 0;
        for (size_t i = count; i < order.size(); ++i)
            fixed_peak = std::max(fixed_peak, buffers[order[i]].new_offset + size(i));
        if (fixed_peak >= best) return;
        lower_bound = fixed_peak;
        for (size_t i = 0; i < count; ++i) {
            const auto a = order[i];
            for (size_t j = i + 1; j < order.size(); ++j) {
                const auto b = order[j];
                if (!buffers[a].pinned && !buffers[b].pinned &&
                    (strictly_before(lifetimes[a], lifetimes[b]) || strictly_before(lifetimes[b], lifetimes[a])))
                    continue;
                // Fixed buffers end no higher than any selected buffer. A conflicting
                // one therefore lies entirely below it in the incumbent layout.
                if (j >= count) {
                    floors[i] = std::max(floors[i], buffers[b].new_offset + size(j));
                } else {
                    conflicts[i] |= uint64_t{1} << j;
                    conflicts[j] |= uint64_t{1} << i;
                }
            }
            floors[i] = CHIP_ALIGN_UP(floors[i], kAlign);
            lower_bound = std::max(lower_bound, floors[i] + size(i));
            if (lower_bound >= best) return;
        }

        // Each seed grows a clique by intersecting its members' neighborhoods.
        // Only the last buffer in a clique can omit its trailing alignment gap.
        for (size_t i = 0; i < count; ++i) {
            uint64_t bytes = CHIP_ALIGN_UP(size(i), kAlign);
            uint64_t gap = bytes - size(i), base = floors[i];
            for (uint64_t rest = conflicts[i]; rest;) {
                const size_t j = __builtin_ctzll(rest);
                const auto stride = CHIP_ALIGN_UP(size(j), kAlign);
                bytes += stride;
                base = std::min(base, floors[j]);
                gap = std::max(gap, stride - size(j));
                rest &= conflicts[j];
            }
            lower_bound = std::max(lower_bound, base + bytes - gap);
            if (lower_bound >= best) return;
        }
        visit((uint64_t{1} << count) - 1, 0, 0, fixed_peak);
    }

    // A compact layout has each start at its floor or just above a conflicting end.
    // Enumerate in (start, index) order, so a tied set has one representation.
    void visit(uint64_t remaining, uint64_t last_start, size_t first_tie, uint64_t peak) {
        if (!remaining) {
            best = peak;
            for (size_t i = 0; i < count; ++i)
                buffers[order[i]].new_offset = ends[i] - size(i);
            return;
        }
        for (auto choices = remaining; choices; choices &= choices - 1) {
            if (best <= lower_bound || peak >= best) return;
            const size_t i = __builtin_ctzll(choices);
            uint64_t end = floors[i];
            for (auto prior = conflicts[i] & ~remaining; prior; prior &= prior - 1)
                end = std::max(end, ends[__builtin_ctzll(prior)]);
            const uint64_t start = CHIP_ALIGN_UP(end, kAlign);
            // Delaying this buffer can only add conflicts below it.
            if (start >= best || size(i) >= best - start) return;
            if (start < last_start || (start == last_start && i < first_tie)) continue;
            ends[i] = start + size(i);
            visit(remaining ^ (uint64_t{1} << i), start, i + 1, std::max(peak, ends[i]));
        }
    }
};

bool pack_pure_dag(
    std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes, std::vector<size_t> &order,
    uint64_t raw_peak, uint64_t max_conflict_checks, uint64_t &peak_out, HeapPlacementStrategy strategy
) {
    constexpr uint64_t align = PACKED_OUTPUT_ALIGN;
    SlotIndex slots;
    slots.entries.reserve(order.size());
    slots.slots.reserve(order.size());
    uint64_t conflict_checks = 0;
    uint64_t peak = 0;
    for (size_t idx : order) {
        uint64_t offset = 0;
        if (!find_lowest_offset(idx, buffers, lifetimes, slots, align, conflict_checks, max_conflict_checks, offset)) {
            return false;
        }
        buffers[idx].new_offset = offset;
        const uint64_t end = offset + buffers[idx].aligned_size;
        peak = std::max(peak, end);
        auto &slot = slots.get({offset, end});
        if (buffers[idx].pinned) {
            slot.has_pinned = true;
        } else {
            const int32_t max_user = lifetimes[idx].max_user;
            const auto pos = std::lower_bound(
                slot.members.begin(), slot.members.end(), max_user, [](const SlotMember &m, int32_t value) {
                    return m.max_user < value;
                }
            );
            slot.members.insert(pos, SlotMember{max_user, idx});
        }
    }
    peak_out = CHIP_ALIGN_UP(peak, CHIP_ALIGN_SIZE);
    if (strategy == HeapPlacementStrategy::GREEDY || order.size() < 2) return true;

    const auto count = std::min(order.size(), ConflictSearch::kWidth);
    const auto pairs = count * (order.size() - count) + count * (count - 1) / 2;
    if (max_conflict_checks && pairs > max_conflict_checks - conflict_checks) return true;
    if (count < order.size()) {
        // Limit branching to the buffers with the highest end addresses.
        std::partial_sort(order.begin(), order.begin() + count, order.end(), [&](size_t a, size_t b) {
            const auto lhs = buffers[a].new_offset + buffers[a].aligned_size;
            const auto rhs = buffers[b].new_offset + buffers[b].aligned_size;
            return lhs != rhs ? lhs > rhs : a < b;
        });
    }
    auto best = std::min(peak_out, raw_peak);
    ConflictSearch{buffers, order, best, count}.solve(lifetimes);
    if (best < raw_peak) peak_out = best;
    return true;
}

uint64_t restore_original_offsets(std::vector<HeapBuffer> &buffers, uint64_t base) {
    uint64_t peak = 0;
    for (auto &buffer : buffers) {
        if (buffer.aligned_size == 0) continue;
        buffer.new_offset = buffer.vaddr - base;
        peak = std::max(peak, buffer.new_offset + buffer.aligned_size);
    }
    return CHIP_ALIGN_UP(peak, CHIP_ALIGN_SIZE);
}

// Placement permits overlapping storage only for strictly ordered lifetimes.
uint32_t count_reused_buffers(const std::vector<HeapBuffer> &buffers, const std::vector<BufferLifetime> &lifetimes) {
    std::vector<size_t> order;
    order.reserve(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        if (!buffers[i].pinned && buffers[i].aligned_size != 0) order.push_back(i);
    }
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return lifetimes[a].min_user < lifetimes[b].min_user;
    });

    // The union of physical intervals previously used, in first-use order.
    std::map<uint64_t, uint64_t> earlier_spans;
    uint32_t reused = 0;
    for (size_t i : order) {
        const auto &buffer = buffers[i];
        uint64_t begin = buffer.new_offset;
        uint64_t end = begin + buffer.aligned_size;
        auto span = earlier_spans.lower_bound(begin);
        if (span != earlier_spans.begin() && std::prev(span)->second > begin) --span;
        if (span != earlier_spans.end() && span->first < end) {
            ++reused;
            begin = std::min(begin, span->first);
            do {
                end = std::max(end, span->second);
                span = earlier_spans.erase(span);
            } while (span != earlier_spans.end() && span->first < end);
        }
        earlier_spans.emplace_hint(span, begin, end);
    }
    return reused;
}

}  // namespace

bool append_heap_buffers(
    std::vector<HeapBuffer> &buffers, uint64_t base, uint64_t end, std::vector<uint64_t> addresses
) {
    bool used_fallback = false;
    split_owned_buffer_range(
        base, end, addresses.data(), addresses.size(),
        [&](uint64_t start, uint64_t size, bool) {
            HeapBuffer buf{};
            buf.vaddr = start;
            buf.vsize = size;
            buffers.push_back(std::move(buf));
            return true;
        },
        &used_fallback
    );
    return used_fallback;
}

HeapBuffer *find_heap_buffer(std::vector<HeapBuffer> &buffers, uint64_t addr) {
    auto it = std::upper_bound(buffers.begin(), buffers.end(), addr, [](uint64_t value, const HeapBuffer &buf) {
        return value < buf.vaddr;
    });
    if (it == buffers.begin()) return nullptr;
    --it;
    if (addr - it->vaddr >= it->vsize) return nullptr;
    return &(*it);
}

const HeapBuffer *find_heap_buffer(const std::vector<HeapBuffer> &buffers, uint64_t addr) {
    auto it = std::upper_bound(buffers.begin(), buffers.end(), addr, [](uint64_t value, const HeapBuffer &buf) {
        return value < buf.vaddr;
    });
    if (it == buffers.begin()) return nullptr;
    --it;
    if (addr - it->vaddr >= it->vsize) return nullptr;
    return &(*it);
}

bool pack_graph_heap(
    std::vector<HeapBuffer> &buffers, const std::vector<std::vector<int32_t>> &fanins,
    const std::vector<uint8_t> &ed_flags, uint64_t &peak_out, uint64_t max_conflict_checks, bool respect_early_dispatch,
    HeapPlacementStrategy strategy
) {
    peak_out = 0;
    if (buffers.empty()) return true;
    if (fanins.size() != ed_flags.size()) return false;

    CompAncGraph graph;
    if (!graph.init(static_cast<int32_t>(fanins.size()), fanins, ed_flags, respect_early_dispatch)) {
        return false;
    }

    std::vector<BufferLifetime> lifetimes;
    std::vector<size_t> order;
    uint64_t host_bytes = CompAncGraph::required_bytes(static_cast<int32_t>(fanins.size()));
    if (!prepare_buffers_and_order(buffers, graph, lifetimes, order, host_bytes, /*max_host_bytes=*/0)) {
        return false;
    }

    const uint64_t original_peak = restore_original_offsets(buffers, 0);
    if (!pack_pure_dag(buffers, lifetimes, order, original_peak, max_conflict_checks, peak_out, strategy) ||
        peak_out > original_peak) {
        peak_out = restore_original_offsets(buffers, 0);
    }
    return true;
}

HeapPlanOptions HeapPlanOptions::for_bind(uint64_t raw_required_bytes, uint64_t device_capacity) {
    HeapPlanOptions options{/*respect_early_dispatch=*/true};
    if (raw_required_bytes > device_capacity) {
        // Falling back to the uncompressed layout would make this graph unlaunchable.
        // Keep the more expensive search bounded on large or uncompressible graphs.
        options.max_host_bytes = 512ULL * 1024 * 1024;
        options.max_conflict_checks = 512ULL * 1000 * 1000;
    }
    return options;
}

bool plan_and_rewrite_host_heap(
    OrchestratorState &orch, int32_t total_tasks, const HeapPlanOptions &options, HeapPlanStats *stats
) {
    const auto plan_start = std::chrono::steady_clock::now();
    const auto finish_timing = [&](HeapPlanStats *out) {
        if (out == nullptr) return;
        const auto elapsed = std::chrono::steady_clock::now() - plan_start;
        out->plan_ns = static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
    };

    if (total_tasks < 0 || orch.sm_header == nullptr) return false;
    if (total_tasks > orch.task_allocator.capacity()) return false;

    static HeapPlanScratchPool scratch_pool;
    HeapPlanScratchLease scratch_lease{scratch_pool};

    const uint64_t raw_heap_bytes = orch.task_allocator.heap_used_bytes();
    if (!orch.indirect_inputs.empty()) {
        // Multiple tasks can read one word, but one word cannot name two views.
        // Validate before any early return or raw-layout fallback using reusable scratch.
        const size_t n_ind = orch.indirect_inputs.size();
        if (n_ind == 1) {
            const auto &input = orch.indirect_inputs[0];
            if (input.task < 0 || input.task >= total_tasks ||
                (input.view_address >= HEAP_VIRTUAL_BASE && input.view_address - HEAP_VIRTUAL_BASE >= raw_heap_bytes)) {
                return false;
            }
        } else {
            auto &views = scratch_lease.get().indirect_views;
            if (views.size() < n_ind) views.resize(n_ind);
            auto *vp = views.data();
            constexpr std::less<uint64_t *> ptr_lt{};
            bool sorted = true;
            uint64_t *prev_slot = nullptr;
            uint64_t prev_addr = 0;
            for (size_t k = 0; k < n_ind; ++k) {
                const auto &input = orch.indirect_inputs[k];
                if (input.task < 0 || input.task >= total_tasks ||
                    (input.view_address >= HEAP_VIRTUAL_BASE &&
                     input.view_address - HEAP_VIRTUAL_BASE >= raw_heap_bytes)) {
                    return false;
                }
                if (k > 0) {
                    if (input.slot == prev_slot) {
                        if (input.view_address != prev_addr) return false;
                    } else if (ptr_lt(input.slot, prev_slot)) {
                        sorted = false;
                    }
                }
                prev_slot = input.slot;
                prev_addr = input.view_address;
                vp[k] = {input.slot, input.view_address};
            }
            if (!sorted) {
                std::sort(vp, vp + n_ind, [](const IndirectSlotView &a, const IndirectSlotView &b) {
                    return std::less<uint64_t *>{}(a.slot, b.slot);
                });
                for (size_t k = 1; k < n_ind; ++k) {
                    if (vp[k].slot == vp[k - 1].slot && vp[k].view_address != vp[k - 1].view_address) {
                        return false;
                    }
                }
            }
        }
    }
    if (stats != nullptr) {
        *stats = HeapPlanStats{};
        stats->raw_heap_bytes = raw_heap_bytes;
    }

    if (total_tasks == 0 || raw_heap_bytes == 0) {
        // Normalize any zero-size task descriptors still carrying HEAP_VIRTUAL_BASE.
        for (int32_t i = 0; i < total_tasks; ++i) {
            auto &storage = orch.sm_header->tasks.storage_at(i);
            const uint64_t base = reinterpret_cast<uint64_t>(storage.task.packed_buffer_base);
            const uint64_t end = reinterpret_cast<uint64_t>(storage.task.packed_buffer_end);
            if (base >= HEAP_VIRTUAL_BASE || end >= HEAP_VIRTUAL_BASE) {
                storage.task.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
                storage.task.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE);
            }
            for (int32_t j = 0; j < storage.payload.tensor_count; ++j) {
                auto &t = storage.payload.tensor_data()[j];
                if (t.buffer.addr >= HEAP_VIRTUAL_BASE && t.buffer.size == 0) {
                    t.buffer.addr = HEAP_VIRTUAL_BASE;
                }
            }
        }
        finish_timing(stats);
        return true;
    }

    const uint64_t graph_bytes = CompAncGraph::required_bytes(total_tasks);
    uint64_t host_bytes = graph_bytes;
    if (options.max_host_bytes > 0 && graph_bytes > options.max_host_bytes) {
        if (stats != nullptr) {
            stats->planned_heap_bytes = raw_heap_bytes;
            stats->estimated_host_bytes = graph_bytes;
            stats->fell_back_to_raw = true;
            finish_timing(stats);
        }
        return true;
    }

    HeapPlanScratch &scratch = scratch_lease.get();

    const size_t ntasks = static_cast<size_t>(total_tasks);
    auto &buffers = scratch.buffers;
    auto &tail_exec_buffers = scratch.tail_exec_buffers;
    auto &tail_out_buffers = scratch.tail_out_buffers;
    auto &graph_output_ranges = scratch.graph_output_ranges;
    auto &graph_shell_refs = scratch.graph_shell_refs;
    auto &ed_flags = scratch.ed_flags;
    auto &is_completed = scratch.is_completed;
    auto &addresses = scratch.addresses;
    auto &task_buf_span = scratch.task_buf_span;
    auto &tensor_rewrites = scratch.tensor_rewrites;
    auto &tail_rewrites = scratch.tail_rewrites;
    auto &zero_size_tensors = scratch.zero_size_tensors;
    auto &pred_rewrites = scratch.pred_rewrites;
    auto &raw_users = scratch.raw_users;
    auto &tail_users = scratch.tail_users;
    auto &local_out_indices = scratch.local_out_indices;

    // Retain high-water sizes on hot scratch vectors to avoid per-bind zero-initialization.
    buffers.clear();
    if (buffers.capacity() < ntasks + 16) buffers.reserve(ntasks + 16);
    tail_exec_buffers.clear();
    tail_out_buffers.clear();
    graph_output_ranges.clear();
    graph_shell_refs.clear();
    if (ed_flags.size() < ntasks) ed_flags.resize(ntasks);
    if (is_completed.size() < ntasks) is_completed.resize(ntasks);
    if (task_buf_span.size() < ntasks) task_buf_span.resize(ntasks);
    addresses.clear();
    if (addresses.capacity() < 8) addresses.reserve(8);
    if (local_out_indices.capacity() < MAX_TENSOR_ARGS) local_out_indices.reserve(MAX_TENSOR_ARGS);
    const size_t max_tensors_est = std::max<size_t>(ntasks * 4, static_cast<size_t>(orch.tensor_pool_cursor) + 16);
    zero_size_tensors.clear();
    pred_rewrites.clear();
    tail_rewrites.clear();
    tail_users.clear();
    if (tensor_rewrites.size() < max_tensors_est) tensor_rewrites.resize(max_tensors_est);
    if (raw_users.size() < max_tensors_est + ntasks) raw_users.resize(max_tensors_est + ntasks);
    size_t rw_len = 0;
    size_t ru_len = 0;

    // Concurrent binds can plan independently; immutable snapshots stay live until their readers finish.
    auto &placement_cache = heap_placement_cache();
    const HeapPlacementHeader cache_header{
        raw_heap_bytes,
        options.respect_early_dispatch ? 1ULL : 0ULL,
        options.max_host_bytes,
        options.max_conflict_checks,
        ntasks,
        options.strategy,
    };
    bool has_other_header_matches = false;
    const auto previous = placement_cache.find_mru(cache_header, has_other_header_matches);
    const int32_t *prev_tasks = nullptr;
    size_t prev_tasks_size = 0;
    const int32_t *prev_users = nullptr;
    const CachedBufferInfo *prev_info = nullptr;
    size_t prev_nbufs = 0;
    size_t prev_pos = 0;
    bool prev_match = false;
    bool stream_mru = false;
    if (previous != nullptr) {
        auto &hook_state = after_lookup_hook_state();
        if (__builtin_expect(hook_state.enabled.load(std::memory_order_acquire), 0)) {
            void (*fn)(void *) = nullptr;
            void *ctx = nullptr;
            {
                std::lock_guard<std::mutex> lock(hook_state.mutex);
                fn = hook_state.fn;
                ctx = hook_state.ctx;
            }
            if (fn != nullptr) fn(ctx);
        }
        prev_tasks = previous->key_tasks.data();
        prev_tasks_size = previous->key_tasks.size();
        prev_users = previous->key_users.data();
        prev_info = previous->buf_info.data();
        prev_nbufs = previous->buf_info.size();
        prev_match = true;
        stream_mru = (prev_nbufs > 0);
    }

    constexpr uint32_t kTailExecBit = 0x40000000u;
    constexpr uint32_t kTailBufBit = 0x80000000u;
    constexpr uint32_t kTagMask = kTailExecBit | kTailBufBit;
    constexpr uint32_t kIdxMask = ~kTagMask;
    size_t total_fanin_edges = 0;
    size_t total_user_entries = 0;

    bool already_sorted = true;
    bool tail_exec_sorted = true;
    bool tail_out_sorted = true;
    bool resolved_all_in_pass1 = true;
    bool has_graph_tasks = false;
    uint64_t prev_vaddr = 0;
    uint64_t prev_end = 0;
    uint64_t prev_tail_exec_vaddr = 0;
    uint64_t prev_tail_exec_end = 0;
    uint64_t prev_tail_out_vaddr = 0;
    uint64_t prev_tail_out_end = 0;

    // Invariant: all_speculative implies stream_mru && prev_match && buffers.size() <= prev_nbufs,
    // so aborting MRU streaming also stops speculative writes that could never commit.
    bool all_speculative = stream_mru;
    size_t spec_rw_end = 0;
    SpeculativeRewriteGuard spec_guard{tensor_rewrites, buffers, prev_info, spec_rw_end, all_speculative};

    // On any MRU streaming mismatch while Pass 1 remains resolved, flush the already-verified
    // user prefix directly from prev_users into raw_users so secondary hits and misses avoid a
    // full Pass-2 rescan over all tasks and tensors.
    const auto abort_stream_mru = [&](size_t limit_bufs) __attribute__((noinline)) {
        all_speculative = false;
        if (!stream_mru) return;
        stream_mru = false;
        size_t needed = ru_len;
        for (size_t b = 0; b < limit_bufs; ++b) {
            const uint32_t start = buffers[b].has_fallback_owner_user ? 1u : 0u;
            needed += buffers[b].user_count - start;
        }
        if (needed > raw_users.size()) raw_users.resize(needed * 2);
        auto *dst = raw_users.data();
        for (size_t b = 0; b < limit_bufs; ++b) {
            const auto &buf = buffers[b];
            const uint32_t start = buf.has_fallback_owner_user ? 1u : 0u;
            const uint32_t end_u = buf.user_count;
            if (start < end_u) {
                const int32_t *pu = prev_users + prev_info[b].key_users_offset;
                const uint32_t bi = static_cast<uint32_t>(b);
                for (uint32_t k = start; k < end_u; ++k) {
                    dst[ru_len++] = {bi, pu[k]};
                }
            }
        }
    };

    const auto grow_raw_users = [&]() __attribute__((noinline)) {
        raw_users.resize((ru_len + 1) * 2);
    };
    const auto append_raw_user = [&](uint32_t buf_idx, int32_t task_id) __attribute__((always_inline)) {
        if (__builtin_expect(ru_len >= raw_users.size(), 0)) grow_raw_users();
        raw_users[ru_len++] = {buf_idx, task_id};
    };
    const auto abort_mru_and_append_raw_user = [&](size_t limit_bufs, uint32_t buf_idx, int32_t task_id)
                                                   __attribute__((noinline)) {
                                                       abort_stream_mru(limit_bufs);
                                                       if (ru_len >= raw_users.size())
                                                           raw_users.resize((ru_len + 1) * 2);
                                                       raw_users[ru_len++] = {buf_idx, task_id};
                                                   };

    const auto push_monotonic = [&](std::vector<FlatHeapBuffer> &vec, bool &vec_sorted, uint64_t &last_vaddr,
                                    uint64_t &last_end, const FlatHeapBuffer &buf)
                                    __attribute__((always_inline)) -> bool {
        if (__builtin_expect(vec.size() >= kTailExecBit, 0)) return false;
        if (__builtin_expect(!vec.empty(), 1)) {
            if (__builtin_expect(buf.vaddr < last_vaddr, 0)) {
                vec_sorted = false;
                already_sorted = false;
                resolved_all_in_pass1 = false;
                all_speculative = false;
                stream_mru = false;
            } else if (__builtin_expect(vec_sorted && buf.vaddr < last_end, 0)) {
                return false;
            }
        }
        last_vaddr = buf.vaddr;
        last_end = buf.vaddr + buf.vsize;
        vec.push_back(buf);
        return true;
    };
    const auto push_buffer = [&](const FlatHeapBuffer &buf) __attribute__((always_inline)) -> bool {
        const size_t bidx = buffers.size();
        if (__builtin_expect(!push_monotonic(buffers, already_sorted, prev_vaddr, prev_end, buf), 0)) return false;
        if (__builtin_expect(stream_mru, 1)) {
            if (__builtin_expect(bidx >= prev_nbufs, 0)) {
                abort_stream_mru(bidx);
            } else {
                const auto &info = prev_info[bidx];
                if (__builtin_expect(
                        info.old_vaddr != buf.vaddr || info.vsize != buf.vsize || info.pinned() != (buf.pinned != 0), 0
                    )) {
                    abort_stream_mru(bidx);
                } else if (__builtin_expect(buf.has_fallback_owner_user != 0, 0)) {
                    if (info.expected_users() < 1 || prev_users[info.key_users_offset] != buf.owner_task) {
                        abort_stream_mru(bidx);
                    }
                }
            }
        }
        return true;
    };
    const auto push_tail_exec = [&](const FlatHeapBuffer &buf) -> bool {
        return push_monotonic(tail_exec_buffers, tail_exec_sorted, prev_tail_exec_vaddr, prev_tail_exec_end, buf);
    };
    const auto push_tail_out = [&](const FlatHeapBuffer &buf) -> bool {
        return push_monotonic(tail_out_buffers, tail_out_sorted, prev_tail_out_vaddr, prev_tail_out_end, buf);
    };
    std::map<uint64_t, std::pair<uint64_t, uint32_t>> graph_output_range_map;
    bool graph_output_ranges_use_map = false;
    const auto record_graph_output_range = [&](uint64_t base, uint64_t end, bool has_execution_storage,
                                               uint32_t candidate_buf_idx, bool &is_new,
                                               uint32_t &resolved_buf_idx) -> bool {
        is_new = false;
        if (graph_output_ranges_use_map) {
            const auto [it, inserted] =
                graph_output_range_map.try_emplace(base, std::make_pair(end, candidate_buf_idx));
            if (!inserted) {
                if (it->second.first != end || !has_execution_storage) return false;
                resolved_buf_idx = it->second.second;
                return true;
            }
            is_new = true;
            resolved_buf_idx = candidate_buf_idx;
            return true;
        }
        if (graph_output_ranges.empty()) {
            graph_output_ranges.push_back({base, end, candidate_buf_idx});
            is_new = true;
            resolved_buf_idx = candidate_buf_idx;
            return true;
        }
        const auto &last = graph_output_ranges.back();
        if (base == last.base) {
            if (last.end != end || !has_execution_storage) return false;
            resolved_buf_idx = last.buf_idx;
            return true;
        }
        if (base > last.base) {
            graph_output_ranges.push_back({base, end, candidate_buf_idx});
            is_new = true;
            resolved_buf_idx = candidate_buf_idx;
            return true;
        }
        // First out-of-order range: migrate the strictly ascending prefix to a map so
        // lower-address ranges stay O(log N) instead of shifting higher vector entries.
        for (const auto &range : graph_output_ranges) {
            graph_output_range_map.emplace_hint(
                graph_output_range_map.end(), range.base, std::make_pair(range.end, range.buf_idx)
            );
        }
        graph_output_ranges_use_map = true;
        const auto [it, inserted] = graph_output_range_map.try_emplace(base, std::make_pair(end, candidate_buf_idx));
        if (!inserted) {
            if (it->second.first != end || !has_execution_storage) return false;
            resolved_buf_idx = it->second.second;
            return true;
        }
        is_new = true;
        resolved_buf_idx = candidate_buf_idx;
        return true;
    };

    const auto emit_owned_buffers = [&](uint64_t base, uint64_t end, int32_t owner_task, bool active,
                                        uint64_t *addr_begin, size_t addr_count) -> bool {
        return split_owned_buffer_range(
            base, end, addr_begin, addr_count, [&](uint64_t start, uint64_t size, bool is_fallback) {
                FlatHeapBuffer buf{};
                buf.vaddr = start;
                buf.vsize = size;
                buf.owner_task = owner_task;
                if (is_fallback && active) {
                    buf.has_fallback_owner_user = 1;
                    buf.user_count = 1;
                    ++total_user_entries;
                }
                return push_buffer(buf);
            }
        );
    };

    const auto match_span = [&](TaskBufSpan span, uint64_t addr) __attribute__((always_inline)) -> uint32_t {
        const uint32_t b0 = span.first;
        const uint32_t bc = span.count;
        if (__builtin_expect(bc == 0, 0)) return UINT32_MAX;
        if (__builtin_expect((b0 & kTailBufBit) != 0, 0)) {
            const auto &b = tail_out_buffers[b0 & kIdxMask];
            return (addr >= b.vaddr && addr - b.vaddr < b.vsize) ? b0 : UINT32_MAX;
        }
        if (__builtin_expect(bc == 1, 1)) {
            const auto &b = buffers[b0];
            return (addr >= b.vaddr && addr - b.vaddr < b.vsize) ? b0 : UINT32_MAX;
        }
        const auto *bp = buffers.data();
        for (uint32_t k = b0; k < b0 + bc; ++k) {
            const auto &b = bp[k];
            if (addr >= b.vaddr && addr - b.vaddr < b.vsize) return k;
        }
        return UINT32_MAX;
    };
    const auto pass1_bsearch = [&](uint64_t addr) -> uint32_t {
        const uint32_t idx = bsearch_flat_buffers(buffers, addr);
        if (idx != UINT32_MAX) return idx;
        if (!tail_out_buffers.empty() && tail_out_sorted) {
            const uint32_t tidx = bsearch_flat_buffers(tail_out_buffers, addr);
            if (tidx != UINT32_MAX) return kTailBufBit | tidx;
        }
        return UINT32_MAX;
    };

    // Separate cold tail-buffer path so the ordinary matched-tensor helper stays small and inlines cleanly.
    const auto record_tail_tensor = [&](simpler::hbg::Tensor &t, uint64_t addr, uint32_t matched, bool active,
                                        int32_t task_id) __attribute__((noinline)) -> bool {
        const uint32_t tidx = matched & kIdxMask;
        auto &tb = tail_out_buffers[tidx];
        if (__builtin_expect(t.buffer.size > tb.vsize - (addr - tb.vaddr), 0)) return false;
        // Keep ordinary speculative rewrites intact; tail tensors stay untouched until tail_out_base is known.
        tail_rewrites.push_back({&t, tidx});
        if (active) {
            ++total_user_entries;
            tail_users.push_back({tidx, task_id});
        }
        return true;
    };

    // Single authority for active ordinary-buffer user accounting: validates in-place against
    // prev_users while streaming MRU matches, or flushes the verified prefix and appends raw_users.
    const auto record_active_ordinary_user_with_info =
        [&](uint32_t b, FlatHeapBuffer &buf, const CachedBufferInfo &info, int32_t task_id)
            __attribute__((always_inline)) {
                const uint32_t u_idx = buf.user_count;
                if (__builtin_expect(
                        u_idx < info.expected_users() && prev_users[info.key_users_offset + u_idx] == task_id, 1
                    )) {
                    buf.user_count = u_idx + 1;
                    ++total_user_entries;
                    return;
                }
                abort_mru_and_append_raw_user(buffers.size(), b, task_id);
                buf.user_count = u_idx + 1;
                ++total_user_entries;
            };

    const auto record_active_ordinary_user = [&](uint32_t b, int32_t task_id) __attribute__((always_inline)) {
        auto &buf = buffers[b];
        if (__builtin_expect(stream_mru, 1)) {
            record_active_ordinary_user_with_info(b, buf, prev_info[b], task_id);
            return;
        }
        ++buf.user_count;
        ++total_user_entries;
        append_raw_user(b, task_id);
    };

    const auto record_ordinary_tensor = [&](simpler::hbg::Tensor &t, uint64_t addr, uint32_t matched,
                                            TensorRewrite *rw_data, bool active, int32_t task_id)
                                            __attribute__((always_inline)) -> bool {
        auto &buf = buffers[matched];
        const uint64_t bv = buf.vaddr;
        if (__builtin_expect(t.buffer.size > buf.vsize - (addr - bv), 0)) return false;
        rw_data[rw_len++] = {&t, matched};
        if (__builtin_expect(all_speculative, 1)) {
            const auto &info = prev_info[matched];
            if (__builtin_expect(bv == info.old_vaddr && info.live(), 1)) {
                t.buffer.addr = HEAP_VIRTUAL_BASE + info.new_offset + (addr - bv);
                spec_rw_end = rw_len;
                if (__builtin_expect(active, 1)) {
                    record_active_ordinary_user_with_info(matched, buf, info, task_id);
                }
                return true;
            }
            all_speculative = false;
        }
        if (active) record_active_ordinary_user(matched, task_id);
        return true;
    };

    const auto record_matched_tensor = [&](simpler::hbg::Tensor &t, uint64_t addr, uint32_t matched,
                                           TensorRewrite *rw_data, bool active, int32_t task_id)
                                           __attribute__((always_inline)) -> bool {
        if (__builtin_expect((matched & kTailBufBit) != 0, 0)) {
            return record_tail_tensor(t, addr, matched, active, task_id);
        }
        return record_ordinary_tensor(t, addr, matched, rw_data, active, task_id);
    };

    const auto record_matched_predicate = [&](DispatchPredicate &pred, uint32_t b, bool active,
                                              int32_t task_id) -> bool {
        const uint64_t width = static_cast<uint64_t>(pred.elem_size);
        if (__builtin_expect((b & kTailBufBit) != 0, 0)) {
            const uint32_t tidx = b & kIdxMask;
            const auto &tb = tail_out_buffers[tidx];
            if (width > tb.vsize - (pred.addr - tb.vaddr)) return false;
            pred_rewrites.push_back({&pred, b});
            if (active) {
                ++total_user_entries;
                tail_users.push_back({tidx, task_id});
            }
            return true;
        }
        const auto &buf = buffers[b];
        if (width > buf.vsize - (pred.addr - buf.vaddr)) return false;
        pred_rewrites.push_back({&pred, b});
        if (active) record_active_ordinary_user(b, task_id);
        return true;
    };

    auto *storage_base = orch.sm_header->tasks.task_storage;
    uint8_t *const ed_ptr = ed_flags.data();
    uint8_t *const comp_ptr = is_completed.data();
    TaskBufSpan *const span_ptr = task_buf_span.data();

    for (int32_t i = 0; i < total_tasks; ++i) {
        auto &storage = storage_base[i];
        const auto &desc = storage.task;
        const auto &slot = storage.slot;
        auto &payload = storage.payload;
        const size_t ui = static_cast<size_t>(i);

        const uint8_t completed = orch.sm_header->tasks.is_completed(i, std::memory_order_relaxed) ? 1u : 0u;
        comp_ptr[ui] = completed;
        const uint8_t ed = slot.ed_flags;
        ed_ptr[ui] = ed;

        const int32_t fc = payload.fanin_count;
        if (__builtin_expect(fc < 0 || fc > CHIP_MAX_FANIN, 0)) return false;
        if (__builtin_expect(prev_match, 1)) {
            if (__builtin_expect(
                    prev_pos + 1 + static_cast<size_t>(fc) > prev_tasks_size ||
                        prev_tasks[prev_pos] != pack_task_key_meta(fc, ed),
                    0
                )) {
                prev_match = false;
                if (stream_mru) abort_stream_mru(buffers.size());
            } else {
                ++prev_pos;
            }
        }
        if (fc > 0) {
            const int32_t *fanin_ptr = payload.fanin_data();
            if (__builtin_expect(fanin_ptr == nullptr, 0)) return false;
            if (__builtin_expect(prev_match, 1)) {
                const int32_t *fk = prev_tasks + prev_pos;
                for (int32_t e = 0; e < fc; ++e) {
                    const int32_t p = fanin_ptr[e];
                    if (__builtin_expect(p < 0 || p >= i, 0)) return false;
                    if (__builtin_expect(fk[e] != p, 0)) {
                        prev_match = false;
                        if (stream_mru) abort_stream_mru(buffers.size());
                    }
                }
                prev_pos += static_cast<size_t>(fc);
            } else {
                for (int32_t e = 0; e < fc; ++e) {
                    const int32_t p = fanin_ptr[e];
                    if (__builtin_expect(p < 0 || p >= i, 0)) return false;
                }
            }
            total_fanin_edges += static_cast<size_t>(fc);
        }

        const bool is_graph = slot.task_kind == TaskKind::GRAPH;
        const uint64_t base = reinterpret_cast<uint64_t>(desc.packed_buffer_base);
        const uint64_t end = reinterpret_cast<uint64_t>(desc.packed_buffer_end);
        if (__builtin_expect(end < base, 0)) return false;
        const uint64_t range_len = end - base;
        auto *tensors = payload.tensor_data();
        const int32_t tcount = payload.tensor_count;
        const bool active = (completed == 0);

        if (__builtin_expect(is_graph, 0)) {
            has_graph_tasks = true;
            // Deferred Graph execution storage and shared Graph outputs are reserved at the virtual
            // heap tail after inline tasks; separating them into monotonic tail streams keeps buffers
            // sorted without a post-pass sort when the streams stay non-overlapping and ordered.
            uint32_t shell_exec_buf = UINT32_MAX;
            uint32_t shell_out_buf = UINT32_MAX;
            const uint64_t inline_frontier = buffers.empty() ? HEAP_VIRTUAL_BASE : prev_end;
            if (desc.graph_execution_bytes != 0) {
                const uint64_t address = desc.graph_execution_address;
                if (address < HEAP_VIRTUAL_BASE || address > HEAP_VIRTUAL_BASE + raw_heap_bytes ||
                    desc.graph_execution_bytes > HEAP_VIRTUAL_BASE + raw_heap_bytes - address) {
                    return false;
                }
                FlatHeapBuffer execution{};
                execution.vaddr = address;
                execution.vsize = desc.graph_execution_bytes;
                execution.pinned = 1;
                if (address > inline_frontier) {
                    const uint32_t eidx = static_cast<uint32_t>(tail_exec_buffers.size());
                    if (!push_tail_exec(execution)) return false;
                    shell_exec_buf = kTailExecBit | eidx;
                } else {
                    const uint32_t bidx = static_cast<uint32_t>(buffers.size());
                    if (!push_buffer(execution)) return false;
                    shell_exec_buf = bidx;
                }
            }
            TaskBufSpan graph_span{0, 0};
            if (range_len > 0) {
                if (base < HEAP_VIRTUAL_BASE || end > HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY) return false;
                const uint64_t out_frontier = buffers.empty() ? HEAP_VIRTUAL_BASE : prev_end;
                const bool goes_to_tail = (desc.graph_execution_bytes != 0 || base > out_frontier);
                const uint32_t cand_idx = goes_to_tail ?
                                              (kTailBufBit | static_cast<uint32_t>(tail_out_buffers.size())) :
                                              static_cast<uint32_t>(buffers.size());
                bool is_new_range = false;
                uint32_t resolved_out_idx = UINT32_MAX;
                if (!record_graph_output_range(
                        base, end, desc.graph_execution_bytes != 0, cand_idx, is_new_range, resolved_out_idx
                    )) {
                    return false;
                }
                shell_out_buf = resolved_out_idx;
                if (is_new_range) {
                    FlatHeapBuffer buf{};
                    buf.vaddr = base;
                    buf.vsize = range_len;
                    buf.owner_task = i;
                    buf.pinned = 1;
                    buf.has_fallback_owner_user = active ? 1u : 0u;
                    if (active) {
                        buf.user_count = 1;
                        ++total_user_entries;
                    }
                    if (goes_to_tail) {
                        if (!push_tail_out(buf)) return false;
                        graph_span = {cand_idx, 1u};
                    } else {
                        if (!push_buffer(buf)) return false;
                        graph_span = {cand_idx, 1u};
                    }
                }
            }
            graph_shell_refs.push_back({i, shell_exec_buf, shell_out_buf, range_len});
            span_ptr[ui] = graph_span;

            if (resolved_all_in_pass1) {
                const size_t need_t = static_cast<size_t>(tcount > 0 ? tcount : 0);
                if (rw_len + need_t > tensor_rewrites.size()) tensor_rewrites.resize((rw_len + need_t) * 2);
                auto *rw_data = tensor_rewrites.data();
                for (int32_t j = 0; j < tcount; ++j) {
                    auto &t = tensors[j];
                    const uint64_t addr = t.buffer.addr;
                    if (addr < HEAP_VIRTUAL_BASE) continue;
                    if (t.buffer.size == 0) {
                        zero_size_tensors.push_back(&t);
                        continue;
                    }
                    uint32_t matched = UINT32_MAX;
                    const int32_t hint = t.owner_task_id.is_global() ? t.owner_task_id.local_id() : -1;
                    if (hint >= 0 && hint <= i) {
                        matched = match_span(span_ptr[static_cast<size_t>(hint)], addr);
                    }
                    if (matched == UINT32_MAX) {
                        matched = pass1_bsearch(addr);
                    }
                    if (matched == UINT32_MAX) {
                        resolved_all_in_pass1 = false;
                        all_speculative = false;
                        stream_mru = false;
                        break;
                    }
                    if (!record_matched_tensor(t, addr, matched, rw_data, active, i)) return false;
                }
                if (resolved_all_in_pass1 && payload.predicate.op != PredicateOp::NONE &&
                    payload.predicate.addr >= HEAP_VIRTUAL_BASE) {
                    const uint32_t b = pass1_bsearch(payload.predicate.addr);
                    if (b == UINT32_MAX) {
                        resolved_all_in_pass1 = false;
                        all_speculative = false;
                        stream_mru = false;
                    } else if (!record_matched_predicate(payload.predicate, b, active, i)) {
                        return false;
                    }
                }
            }
        } else if (__builtin_expect(resolved_all_in_pass1, 1)) {
            const uint32_t buf_begin_idx = static_cast<uint32_t>(buffers.size());
            // Fused single pass over tensors[0..tcount): collect owned output buffer starts in [base, end)
            // AND resolve all earlier-task heap tensors simultaneously without touching tensors twice.
            if (range_len > 0 && (base < HEAP_VIRTUAL_BASE || end > HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY)) {
                return false;
            }
            const size_t need_t = static_cast<size_t>(tcount > 0 ? tcount : 0);
            if (__builtin_expect(rw_len + need_t > tensor_rewrites.size(), 0)) {
                tensor_rewrites.resize((rw_len + need_t) * 2);
            }
            auto *rw_data = tensor_rewrites.data();

            // Scalar single-output fast path: avoid stack_addrs, local_out_indices, split_owned_buffer_range,
            // and a second local lookup when a task has one local nonzero tensor owned at base.
            int32_t first_local_idx = -1;
            bool first_local_owned = false;
            uint64_t first_local_addr = 0;
            bool multi_local = false;
            uint64_t stack_addrs[16];
            int32_t stack_addr_count = 0;
            bool overflow_addrs = false;
            const auto spill_local_owned = [&](uint64_t owned_addr) {
                if (!overflow_addrs) {
                    if (stack_addr_count < 16) {
                        stack_addrs[stack_addr_count++] = owned_addr;
                    } else {
                        addresses.assign(stack_addrs, stack_addrs + 16);
                        addresses.push_back(owned_addr);
                        overflow_addrs = true;
                    }
                } else {
                    addresses.push_back(owned_addr);
                }
            };

            for (int32_t j = 0; j < tcount; ++j) {
                auto &t = tensors[j];
                const uint64_t addr = t.buffer.addr;
                if (addr < HEAP_VIRTUAL_BASE) continue;
                if (__builtin_expect(t.buffer.size == 0, 0)) {
                    zero_size_tensors.push_back(&t);
                    continue;
                }
                if (addr - base < range_len) {
                    const bool is_owned = t.owner_task_id.is_global() && t.owner_task_id.local_id() == i;
                    if (!multi_local) {
                        if (first_local_idx < 0) {
                            first_local_idx = j;
                            first_local_owned = is_owned;
                            first_local_addr = addr;
                            continue;
                        }
                        multi_local = true;
                        local_out_indices.clear();
                        local_out_indices.push_back(first_local_idx);
                        if (first_local_owned) spill_local_owned(first_local_addr);
                    }
                    if (is_owned) spill_local_owned(addr);
                    local_out_indices.push_back(j);
                    continue;
                }
                uint32_t matched = UINT32_MAX;
                const int32_t hint = t.owner_task_id.is_global() ? t.owner_task_id.local_id() : -1;
                if (__builtin_expect(hint >= 0 && hint < i, 1)) {
                    matched = match_span(span_ptr[static_cast<size_t>(hint)], addr);
                }
                if (__builtin_expect(matched == UINT32_MAX, 0)) {
                    matched = pass1_bsearch(addr);
                }
                if (__builtin_expect(matched == UINT32_MAX, 0)) {
                    resolved_all_in_pass1 = false;
                    all_speculative = false;
                    stream_mru = false;
                } else if (__builtin_expect(!record_matched_tensor(t, addr, matched, rw_data, active, i), 0)) {
                    return false;
                }
            }

            if (range_len > 0) {
                if (__builtin_expect(
                        !multi_local && first_local_idx >= 0 && first_local_owned && first_local_addr == base, 1
                    )) {
                    auto &out_t = tensors[first_local_idx];
                    FlatHeapBuffer buf{};
                    buf.vaddr = base;
                    buf.vsize = range_len;
                    buf.owner_task = i;
                    if (__builtin_expect(!push_monotonic(buffers, already_sorted, prev_vaddr, prev_end, buf), 0)) {
                        return false;
                    }
                    span_ptr[ui] = {buf_begin_idx, 1u};
                    if (__builtin_expect(resolved_all_in_pass1, 1)) {
                        if (__builtin_expect(out_t.buffer.size > range_len, 0)) return false;
                        rw_data[rw_len++] = {&out_t, buf_begin_idx};
                        if (__builtin_expect(stream_mru && buf_begin_idx < prev_nbufs, 1)) {
                            const auto &info = prev_info[buf_begin_idx];
                            if (__builtin_expect(
                                    info.old_vaddr == base && info.vsize == range_len && !info.pinned(), 1
                                )) {
                                if (__builtin_expect(all_speculative && info.live(), 1)) {
                                    out_t.buffer.addr = HEAP_VIRTUAL_BASE + info.new_offset;
                                    spec_rw_end = rw_len;
                                } else {
                                    all_speculative = false;
                                }
                                if (__builtin_expect(active, 1)) {
                                    record_active_ordinary_user_with_info(
                                        buf_begin_idx, buffers[buf_begin_idx], info, i
                                    );
                                }
                            } else {
                                abort_stream_mru(buf_begin_idx);
                                if (active) record_active_ordinary_user(buf_begin_idx, i);
                            }
                        } else {
                            if (stream_mru) abort_stream_mru(buf_begin_idx);
                            if (active) record_active_ordinary_user(buf_begin_idx, i);
                        }
                    }
                } else {
                    if (!multi_local && first_local_idx >= 0) {
                        local_out_indices.clear();
                        local_out_indices.push_back(first_local_idx);
                        if (first_local_owned) spill_local_owned(first_local_addr);
                    }
                    uint64_t *a_begin = overflow_addrs ? addresses.data() : stack_addrs;
                    const size_t a_count = overflow_addrs ? addresses.size() : static_cast<size_t>(stack_addr_count);
                    if (!emit_owned_buffers(base, end, i, active, a_begin, a_count)) return false;
                    const uint32_t buf_end_idx = static_cast<uint32_t>(buffers.size());
                    span_ptr[ui] = {buf_begin_idx, buf_end_idx - buf_begin_idx};
                    if (resolved_all_in_pass1 && (multi_local || first_local_idx >= 0)) {
                        const uint32_t bc = buf_end_idx - buf_begin_idx;
                        for (int32_t local_idx : local_out_indices) {
                            auto &t = tensors[local_idx];
                            const uint64_t addr = t.buffer.addr;
                            uint32_t matched = UINT32_MAX;
                            if (bc == 1) {
                                const auto &b = buffers[buf_begin_idx];
                                if (addr >= b.vaddr && addr - b.vaddr < b.vsize) matched = buf_begin_idx;
                            } else {
                                for (uint32_t k = buf_begin_idx; k < buf_end_idx; ++k) {
                                    const auto &b = buffers[k];
                                    if (addr >= b.vaddr && addr - b.vaddr < b.vsize) {
                                        matched = k;
                                        break;
                                    }
                                }
                            }
                            if (matched == UINT32_MAX) {
                                resolved_all_in_pass1 = false;
                                all_speculative = false;
                                stream_mru = false;
                                break;
                            }
                            if (!record_ordinary_tensor(t, addr, matched, rw_data, active, i)) return false;
                        }
                    }
                }
            } else {
                span_ptr[ui] = {buf_begin_idx, 0u};
            }

            if (__builtin_expect(
                    resolved_all_in_pass1 && payload.predicate.op != PredicateOp::NONE &&
                        payload.predicate.addr >= HEAP_VIRTUAL_BASE,
                    0
                )) {
                const uint32_t b = pass1_bsearch(payload.predicate.addr);
                if (b == UINT32_MAX) {
                    resolved_all_in_pass1 = false;
                    all_speculative = false;
                    stream_mru = false;
                } else if (!record_matched_predicate(payload.predicate, b, active, i)) {
                    return false;
                }
            }
        } else {
            const uint32_t buf_begin_idx = static_cast<uint32_t>(buffers.size());
            if (range_len > 0) {
                if (base < HEAP_VIRTUAL_BASE || end > HEAP_VIRTUAL_BASE + MAX_HEAP_CAPACITY) return false;
                addresses.clear();
                for (int32_t j = 0; j < tcount; ++j) {
                    const auto &t = tensors[j];
                    if (t.buffer.size > 0 && t.owner_task_id.is_global() && t.owner_task_id.local_id() == i &&
                        t.buffer.addr >= base && t.buffer.addr < end) {
                        addresses.push_back(t.buffer.addr);
                    }
                }
                if (!emit_owned_buffers(base, end, i, active, addresses.data(), addresses.size())) return false;
            }
            const uint32_t buf_end_idx = static_cast<uint32_t>(buffers.size());
            span_ptr[ui] = {buf_begin_idx, buf_end_idx - buf_begin_idx};
        }
    }

    const uint32_t tail_exec_base = static_cast<uint32_t>(buffers.size());
    uint32_t tail_out_base = tail_exec_base;
    if (!tail_exec_buffers.empty() || !tail_out_buffers.empty()) {
        if (buffers.size() > kTailExecBit - tail_exec_buffers.size() ||
            buffers.size() + tail_exec_buffers.size() > kTailExecBit - tail_out_buffers.size()) {
            return false;
        }
        uint64_t merged_end = buffers.empty() ? 0 : prev_end;
        bool merged_has_any = !buffers.empty();
        bool merged_sorted = already_sorted && tail_exec_sorted && tail_out_sorted;
        if (merged_sorted && !tail_exec_buffers.empty()) {
            if (merged_has_any && tail_exec_buffers.front().vaddr < merged_end) {
                merged_sorted = false;
            } else {
                merged_end = prev_tail_exec_end;
                merged_has_any = true;
            }
        }
        if (merged_sorted && !tail_out_buffers.empty()) {
            if (merged_has_any && tail_out_buffers.front().vaddr < merged_end) {
                merged_sorted = false;
            }
        }
        if (!merged_sorted) {
            already_sorted = false;
            resolved_all_in_pass1 = false;
            all_speculative = false;
            stream_mru = false;
        }
        tail_out_base = static_cast<uint32_t>(buffers.size() + tail_exec_buffers.size());
        if (!tail_exec_buffers.empty()) {
            buffers.insert(buffers.end(), tail_exec_buffers.begin(), tail_exec_buffers.end());
        }
        if (!tail_out_buffers.empty()) {
            buffers.insert(buffers.end(), tail_out_buffers.begin(), tail_out_buffers.end());
            if (resolved_all_in_pass1) {
                const size_t tail_out_nbufs = tail_out_buffers.size();
                for (size_t t = 0; t < tail_out_nbufs; ++t) {
                    const int32_t owner = tail_out_buffers[t].owner_task;
                    if (owner >= 0 && owner < total_tasks) {
                        span_ptr[static_cast<size_t>(owner)] = {tail_out_base + static_cast<uint32_t>(t), 1u};
                    }
                }
            }
        }
        if (resolved_all_in_pass1) {
            for (auto &ref : graph_shell_refs) {
                if (ref.exec_buf != UINT32_MAX && (ref.exec_buf & kTailExecBit) != 0) {
                    ref.exec_buf = tail_exec_base + (ref.exec_buf & kIdxMask);
                }
                if (ref.out_buf != UINT32_MAX && (ref.out_buf & kTailBufBit) != 0) {
                    ref.out_buf = tail_out_base + (ref.out_buf & kIdxMask);
                }
            }
            for (auto &pr : pred_rewrites) {
                if ((pr.buf_idx & kTailBufBit) != 0) pr.buf_idx = tail_out_base + (pr.buf_idx & kIdxMask);
            }
            // Verify tail buffers and tail users against MRU snapshot (or append tail users to raw_users on cold path).
            if (stream_mru) {
                if (!prev_match || buffers.size() != prev_nbufs) {
                    abort_stream_mru(tail_exec_base);
                } else {
                    for (size_t b = tail_exec_base; b < buffers.size(); ++b) {
                        const auto &buf = buffers[b];
                        const auto &info = prev_info[b];
                        if (info.old_vaddr != buf.vaddr || info.vsize != buf.vsize ||
                            info.pinned() != (buf.pinned != 0)) {
                            abort_stream_mru(tail_exec_base);
                            break;
                        }
                        if (buf.has_fallback_owner_user) {
                            if (info.expected_users() < 1 || prev_users[info.key_users_offset] != buf.owner_task) {
                                abort_stream_mru(tail_exec_base);
                                break;
                            }
                        }
                    }
                }
            }
            if (!tail_users.empty()) {
                size_t tu_done = 0;
                if (stream_mru) {
                    for (; tu_done < tail_users.size(); ++tu_done) {
                        const auto &tu = tail_users[tu_done];
                        const uint32_t b = tail_out_base + tu.buf_idx;
                        auto &buf = buffers[b];
                        const uint32_t u_idx = buf.user_count;
                        const auto &info = prev_info[b];
                        if (u_idx >= info.expected_users() || prev_users[info.key_users_offset + u_idx] != tu.task_id) {
                            abort_stream_mru(buffers.size());
                            break;
                        }
                        buf.user_count = u_idx + 1;
                    }
                }
                if (!stream_mru && tu_done < tail_users.size()) {
                    const size_t rem = tail_users.size() - tu_done;
                    if (ru_len + rem > raw_users.size()) raw_users.resize((ru_len + rem) * 2);
                    auto *ru_data = raw_users.data();
                    for (size_t k = tu_done; k < tail_users.size(); ++k) {
                        const auto &tu = tail_users[k];
                        const uint32_t b = tail_out_base + tu.buf_idx;
                        ++buffers[b].user_count;
                        ru_data[ru_len++] = {b, tu.task_id};
                    }
                }
            }
        }
    }

    if (buffers.empty()) {
        finish_timing(stats);
        return true;
    }

    const size_t nbufs = buffers.size();
    host_bytes += static_cast<uint64_t>(nbufs) * (sizeof(HeapBuffer) + sizeof(BufferLifetime));
    if (options.max_host_bytes > 0 && host_bytes > options.max_host_bytes) {
        spec_guard.rollback();
        if (!already_sorted) {
            std::sort(buffers.begin(), buffers.end(), [](const FlatHeapBuffer &a, const FlatHeapBuffer &b) {
                return a.vaddr < b.vaddr;
            });
            for (size_t b = 1; b < nbufs; ++b) {
                if (buffers[b - 1].vaddr + buffers[b - 1].vsize > buffers[b].vaddr) return false;
            }
        }
        if (stats != nullptr) {
            stats->planned_heap_bytes = raw_heap_bytes;
            stats->buffer_count = static_cast<uint32_t>(nbufs);
            stats->estimated_host_bytes = host_bytes;
            stats->fell_back_to_raw = true;
            finish_timing(stats);
        }
        return true;
    }

    const auto resolve_indirect_buffer = [&](uint64_t view_addr, uint32_t &last_b)
                                             __attribute__((always_inline)) -> uint32_t {
        if (last_b != UINT32_MAX) {
            const auto &lb = buffers[last_b];
            if (view_addr >= lb.vaddr && view_addr - lb.vaddr < lb.vsize) return last_b;
        }
        const uint32_t b = bsearch_flat_buffers(buffers, view_addr);
        if (b != UINT32_MAX) last_b = b;
        return b;
    };

    // Attempt streaming exact MRU hit before resorting to fallback resolution or scatter.
    bool mru_stream_hit = false;
    size_t indirect_done = 0;
    if (stream_mru) {
        always_assert(resolved_all_in_pass1);
        if (!prev_match || nbufs != prev_nbufs || prev_pos != prev_tasks_size) {
            abort_stream_mru(nbufs);
        } else {
            if (!orch.indirect_inputs.empty()) {
                uint32_t last_b = UINT32_MAX;
                for (; indirect_done < orch.indirect_inputs.size(); ++indirect_done) {
                    auto &input = orch.indirect_inputs[indirect_done];
                    if (input.view_address < HEAP_VIRTUAL_BASE) continue;
                    const uint32_t b = resolve_indirect_buffer(input.view_address, last_b);
                    if (b == UINT32_MAX) return false;
                    if (total_user_entries >= UINT32_MAX) return false;
                    input.buffer_index = b;
                    auto &buf = buffers[b];
                    const uint32_t u_idx = buf.user_count;
                    const auto &info = prev_info[b];
                    if (u_idx >= info.expected_users() || prev_users[info.key_users_offset + u_idx] != input.task) {
                        abort_stream_mru(nbufs);
                        break;
                    }
                    buf.user_count = u_idx + 1;
                    ++total_user_entries;
                }
            }
            if (stream_mru) {
                if (total_user_entries == previous->key_users.size()) {
                    mru_stream_hit = true;
                } else {
                    abort_stream_mru(nbufs);
                }
            }
        }
    }

    bool use_graph_shell_refs = resolved_all_in_pass1 && has_graph_tasks;
    std::shared_ptr<const HeapPlacement> secondary_hit;
    const HeapPlacement *hit_entry = nullptr;
    uint64_t planned_peak = 0;
    uint32_t reused_buffers = 0;
    bool fell_back_to_raw = false;
    const uint64_t *scratch_offsets_ptr = nullptr;
    const uint64_t *aligned_ptr = nullptr;

    if (__builtin_expect(mru_stream_hit, 1)) {
        hit_entry = previous.get();
        placement_cache.touch(hit_entry);
        if (stats != nullptr) stats->placement_cache_hit = true;
        planned_peak = hit_entry->peak;
        reused_buffers = hit_entry->reused;
        host_bytes = hit_entry->host_bytes;
    } else {
        if (!resolved_all_in_pass1) {
            spec_guard.rollback();
            use_graph_shell_refs = false;
            indirect_done = 0;
            if (!already_sorted) {
                std::sort(buffers.begin(), buffers.end(), [](const FlatHeapBuffer &a, const FlatHeapBuffer &b) {
                    return a.vaddr < b.vaddr;
                });
            }
            auto &vaddrs = scratch.vaddrs;
            if (vaddrs.size() < nbufs) vaddrs.resize(nbufs);
            std::fill(span_ptr, span_ptr + ntasks, TaskBufSpan{0, 0});
            total_user_entries = 0;
            for (size_t b = 0; b < nbufs; ++b) {
                vaddrs[b] = buffers[b].vaddr;
                if (b > 0 && buffers[b - 1].vaddr + buffers[b - 1].vsize > buffers[b].vaddr) return false;
                const int32_t owner = buffers[b].owner_task;
                if (owner >= 0 && owner < total_tasks) {
                    auto &sp = span_ptr[static_cast<size_t>(owner)];
                    if (sp.count == 0) sp.first = static_cast<uint32_t>(b);
                    ++sp.count;
                }
                buffers[b].user_count = buffers[b].has_fallback_owner_user ? 1u : 0u;
                if (buffers[b].has_fallback_owner_user) ++total_user_entries;
            }
            const auto lookup_buffer = [&](uint64_t addr, int32_t owner_hint) -> uint32_t {
                if (owner_hint >= 0 && owner_hint < total_tasks) {
                    const auto span = span_ptr[static_cast<size_t>(owner_hint)];
                    const uint32_t b0 = span.first;
                    const uint32_t bc = span.count;
                    if (bc == 1) {
                        const auto &buf = buffers[b0];
                        if (addr >= buf.vaddr && addr - buf.vaddr < buf.vsize) return b0;
                    }
                }
                const auto it =
                    std::upper_bound(vaddrs.begin(), vaddrs.begin() + static_cast<std::ptrdiff_t>(nbufs), addr);
                if (it == vaddrs.begin()) return UINT32_MAX;
                const uint32_t idx = static_cast<uint32_t>((it - vaddrs.begin()) - 1);
                if (addr - buffers[idx].vaddr >= buffers[idx].vsize) return UINT32_MAX;
                return idx;
            };

            rw_len = 0;
            ru_len = 0;
            tail_rewrites.clear();
            zero_size_tensors.clear();
            pred_rewrites.clear();
            for (int32_t i = 0; i < total_tasks; ++i) {
                auto &payload = storage_base[i].payload;
                const bool active = comp_ptr[static_cast<size_t>(i)] == 0;
                auto *tensors = payload.tensor_data();
                const int32_t tc = payload.tensor_count;
                const size_t need_t = static_cast<size_t>(tc > 0 ? tc : 0);
                if (rw_len + need_t > tensor_rewrites.size()) tensor_rewrites.resize((rw_len + need_t) * 2);
                if (ru_len + need_t + 1 > raw_users.size()) raw_users.resize((ru_len + need_t + 1) * 2);
                auto *rw_data = tensor_rewrites.data();
                auto *ru_data = raw_users.data();
                for (int32_t j = 0; j < tc; ++j) {
                    auto &t = tensors[j];
                    if (t.buffer.addr < HEAP_VIRTUAL_BASE) continue;
                    if (t.buffer.size == 0) {
                        zero_size_tensors.push_back(&t);
                        continue;
                    }
                    const int32_t hint = t.owner_task_id.is_global() ? t.owner_task_id.local_id() : -1;
                    const uint32_t b = lookup_buffer(t.buffer.addr, hint);
                    if (b == UINT32_MAX || t.buffer.size > buffers[b].vsize - (t.buffer.addr - buffers[b].vaddr)) {
                        return false;
                    }
                    rw_data[rw_len++] = {&t, b};
                    if (active) {
                        ++buffers[b].user_count;
                        ++total_user_entries;
                        ru_data[ru_len++] = {b, i};
                    }
                }
                if (payload.predicate.op != PredicateOp::NONE && payload.predicate.addr >= HEAP_VIRTUAL_BASE) {
                    const uint32_t b = lookup_buffer(payload.predicate.addr, -1);
                    const uint64_t width = static_cast<uint64_t>(payload.predicate.elem_size);
                    if (b == UINT32_MAX || width > buffers[b].vsize - (payload.predicate.addr - buffers[b].vaddr)) {
                        return false;
                    }
                    pred_rewrites.push_back({&payload.predicate, b});
                    if (active) {
                        ++buffers[b].user_count;
                        ++total_user_entries;
                        ru_data[ru_len++] = {b, i};
                    }
                }
            }
        }

        // Include remaining indirect table reads in the lifetime and the placement cache key.
        if (indirect_done < orch.indirect_inputs.size()) {
            const size_t rem = orch.indirect_inputs.size() - indirect_done;
            if (ru_len + rem > raw_users.size()) raw_users.resize((ru_len + rem) * 2);
            auto *ru_data = raw_users.data();
            uint32_t last_b = UINT32_MAX;
            for (size_t k = indirect_done; k < orch.indirect_inputs.size(); ++k) {
                auto &input = orch.indirect_inputs[k];
                if (input.view_address < HEAP_VIRTUAL_BASE) continue;
                const uint32_t b = resolve_indirect_buffer(input.view_address, last_b);
                if (b == UINT32_MAX) return false;
                if (total_user_entries >= UINT32_MAX) return false;
                input.buffer_index = b;
                ++buffers[b].user_count;
                ++total_user_entries;
                ru_data[ru_len++] = {b, input.task};
            }
        }

        auto &flat_users = scratch.flat_users;
        scatter_flat_users(buffers, raw_users.data(), ru_len, total_user_entries, flat_users, scratch.user_cursor);

        if (prev_match && prev_pos == prev_tasks_size &&
            verify_cached_placement_buffers(*previous, buffers, flat_users.data(), total_user_entries)) {
            hit_entry = previous.get();
            placement_cache.touch(hit_entry);
        } else if (has_other_header_matches) {
            std::array<std::shared_ptr<const HeapPlacement>, HeapPlacementCache::kMaxEntries> candidates{};
            const size_t candidate_count =
                placement_cache.collect_other_matches(cache_header, previous.get(), candidates);
            for (size_t c = 0; c < candidate_count; ++c) {
                if (verify_full_placement_key(
                        *candidates[c], storage_base, total_tasks, ed_flags, buffers, flat_users.data(),
                        total_user_entries
                    )) {
                    secondary_hit = std::move(candidates[c]);
                    hit_entry = secondary_hit.get();
                    all_speculative = false;
                    placement_cache.touch(hit_entry);
                    break;
                }
            }
        }

        if (hit_entry != nullptr) {
            if (stats != nullptr) stats->placement_cache_hit = true;
            planned_peak = hit_entry->peak;
            reused_buffers = hit_entry->reused;
            host_bytes = hit_entry->host_bytes;
        } else {
            // Materialize per-task fanins and HeapBuffers only on cache miss.
            std::vector<std::vector<int32_t>> fanins(ntasks);
            for (int32_t i = 0; i < total_tasks; ++i) {
                const auto &payload = storage_base[i].payload;
                if (payload.fanin_count > 0) {
                    const int32_t *fanin_ptr = payload.fanin_data();
                    fanins[static_cast<size_t>(i)].assign(fanin_ptr, fanin_ptr + payload.fanin_count);
                }
            }
            std::vector<HeapBuffer> plan_buffers(nbufs);
            for (size_t b = 0; b < nbufs; ++b) {
                auto &dst = plan_buffers[b];
                const auto &src = buffers[b];
                dst.vaddr = src.vaddr;
                dst.vsize = src.vsize;
                dst.owner_task = src.owner_task;
                dst.pinned = src.pinned;
                if (src.user_count > 0) {
                    const int32_t *u = flat_users.data() + src.user_offset;
                    dst.users.assign(u, u + src.user_count);
                }
            }

            CompAncGraph graph;
            if (!graph.init(total_tasks, fanins, ed_flags, options.respect_early_dispatch)) return false;

            std::vector<BufferLifetime> lifetimes;
            std::vector<size_t> order;
            if (!prepare_buffers_and_order(plan_buffers, graph, lifetimes, order, host_bytes, options.max_host_bytes)) {
                spec_guard.rollback();
                if (stats != nullptr) {
                    stats->planned_heap_bytes = raw_heap_bytes;
                    stats->buffer_count = static_cast<uint32_t>(nbufs);
                    stats->estimated_host_bytes = host_bytes;
                    stats->fell_back_to_raw = true;
                    finish_timing(stats);
                }
                return true;
            }

            if (!pack_pure_dag(
                    plan_buffers, lifetimes, order, raw_heap_bytes, options.max_conflict_checks, planned_peak,
                    options.strategy
                )) {
                spec_guard.rollback();
                if (stats != nullptr) {
                    stats->planned_heap_bytes = raw_heap_bytes;
                    stats->buffer_count = static_cast<uint32_t>(nbufs);
                    stats->estimated_host_bytes = host_bytes;
                    stats->fell_back_to_raw = true;
                    finish_timing(stats);
                }
                return true;
            }

            // Monotonicity guard: never exceed the raw bump allocation.
            if (planned_peak > raw_heap_bytes) {
                fell_back_to_raw = true;
                planned_peak = restore_original_offsets(plan_buffers, HEAP_VIRTUAL_BASE);
            }

            if (scratch.buf_aligned_size.size() < nbufs) scratch.buf_aligned_size.resize(nbufs);
            if (scratch.buf_new_offset.size() < nbufs) scratch.buf_new_offset.resize(nbufs);
            for (size_t b = 0; b < nbufs; ++b) {
                scratch.buf_aligned_size[b] = plan_buffers[b].aligned_size;
                scratch.buf_new_offset[b] = plan_buffers[b].new_offset;
            }
            scratch_offsets_ptr = scratch.buf_new_offset.data();
            aligned_ptr = scratch.buf_aligned_size.data();

            if (!fell_back_to_raw && stats != nullptr) reused_buffers = count_reused_buffers(plan_buffers, lifetimes);
            if (!fell_back_to_raw) {
                try {
                    HeapPlacement placement;
                    if (build_flat_placement_snapshot(
                            orch, total_tasks, buffers, ed_flags, flat_users, total_user_entries, total_fanin_edges,
                            cache_header, scratch_offsets_ptr, placement
                        )) {
                        placement.peak = planned_peak;
                        placement.reused =
                            stats != nullptr ? reused_buffers : count_reused_buffers(plan_buffers, lifetimes);
                        placement.host_bytes = host_bytes;
                        placement_cache.publish(std::make_shared<const HeapPlacement>(std::move(placement)));
                    }
                } catch (const std::bad_alloc &) {
                    // Existing cached snapshots stay published. This bind already owns its offsets in scratch.
                }
            }
        }
    }

    const CachedBufferInfo *const hit_info_ptr = hit_entry != nullptr ? hit_entry->buf_info.data() : nullptr;
    const auto offset_of = [&](size_t b) __attribute__((always_inline)) -> uint64_t {
        return hit_info_ptr != nullptr ? hit_info_ptr[b].new_offset : scratch_offsets_ptr[b];
    };

    // Rewrite virtual heap addresses directly via recorded pointers (no rescan of non-heap tensors).
    for (auto *zt : zero_size_tensors)
        zt->buffer.addr = HEAP_VIRTUAL_BASE;
    const auto *rw_ptr = tensor_rewrites.data();
    const auto *buf_ptr = buffers.data();
    if (__builtin_expect(mru_stream_hit && all_speculative && spec_rw_end == rw_len, 1)) {
        spec_guard.commit();
    } else {
        spec_guard.rollback();
        for (size_t k = 0; k < rw_len; ++k) {
            if (k + 6 < rw_len) __builtin_prefetch(rw_ptr[k + 6].tensor, 1, 3);
            const uint32_t bi = rw_ptr[k].buf_idx;
            const auto &buf = buf_ptr[bi];
            auto &t = *rw_ptr[k].tensor;
            if (buf.user_count == 0 && !buf.pinned) {
                t.buffer.addr = HEAP_VIRTUAL_BASE;
                t.buffer.size = 0;
            } else {
                t.buffer.addr = HEAP_VIRTUAL_BASE + offset_of(bi) + (t.buffer.addr - buf.vaddr);
            }
        }
    }
    // Deferred Graph tail tensor rewrites stay untouched during Pass 1 and are applied once tail_out_base is known.
    for (const auto &trw : tail_rewrites) {
        const uint32_t bi = tail_out_base + trw.buf_idx;
        const auto &buf = buf_ptr[bi];
        auto &t = *trw.tensor;
        if (buf.user_count == 0 && !buf.pinned) {
            t.buffer.addr = HEAP_VIRTUAL_BASE;
            t.buffer.size = 0;
        } else {
            t.buffer.addr = HEAP_VIRTUAL_BASE + offset_of(bi) + (t.buffer.addr - buf.vaddr);
        }
    }
    for (const auto &rw : pred_rewrites) {
        const uint32_t bi = rw.buf_idx;
        rw.pred->addr = HEAP_VIRTUAL_BASE + offset_of(bi) + (rw.pred->addr - buf_ptr[bi].vaddr);
    }
    for (auto &input : orch.indirect_inputs) {
        const uint32_t b = input.buffer_index;
        if (b == UINT32_MAX) continue;
        input.view_address = HEAP_VIRTUAL_BASE + offset_of(b) + (input.view_address - buf_ptr[b].vaddr);
    }

    const auto lookup_for_rewrite = [&](uint64_t addr, int32_t owner_hint) -> uint32_t {
        if (owner_hint >= 0 && owner_hint < total_tasks) {
            const auto span = span_ptr[static_cast<size_t>(owner_hint)];
            if (span.count == 1) {
                const auto &buf = buf_ptr[span.first];
                if (addr >= buf.vaddr && addr - buf.vaddr < buf.vsize) return span.first;
            }
        }
        return bsearch_flat_buffers(buffers, addr);
    };
    rewrite_task_packed_ranges(
        storage_base, total_tasks, has_graph_tasks, use_graph_shell_refs, graph_shell_refs, task_buf_span, buffers,
        hit_info_ptr, offset_of, aligned_ptr, lookup_for_rewrite
    );

    if (stats != nullptr) {
        stats->planned_heap_bytes = planned_peak;
        stats->buffer_count = static_cast<uint32_t>(nbufs);
        stats->reused_buffer_count = reused_buffers;
        stats->estimated_host_bytes = host_bytes;
        stats->fell_back_to_raw = fell_back_to_raw;
        finish_timing(stats);
    }
    return true;
}

void set_placement_cache_after_lookup_hook_for_test(void (*fn)(void *), void *ctx) {
    auto &state = after_lookup_hook_state();
    std::lock_guard<std::mutex> lock(state.mutex);
    state.fn = fn;
    state.ctx = ctx;
    state.enabled.store(fn != nullptr, std::memory_order_release);
}

}  // namespace simpler::hbg
