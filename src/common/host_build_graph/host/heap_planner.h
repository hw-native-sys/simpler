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

#pragma once

#include <cstdint>
#include <vector>

struct OrchestratorState;

namespace simpler::hbg {

inline constexpr uint64_t kDefaultHeapPlannerMaxHostBytes = 64ULL * 1024 * 1024;
inline constexpr uint64_t kDefaultHeapPlannerMaxConflictChecks = 16ULL * 1000 * 1000;

struct HeapBuffer {
    uint64_t vaddr{0};
    uint64_t vsize{0};
    uint64_t aligned_size{0};
    uint64_t new_offset{0};
    bool pinned{false};
    int32_t owner_task{-1};
    std::vector<int32_t> users;
};

// Both strategies use the same completion lifetimes and add no dependencies.
// Conflict search tries to reduce the peak by moving up to eight live buffers,
// starting with the highest end addresses. A tight check budget skips the search.
enum class HeapPlacementStrategy : uint8_t { GREEDY, CONFLICT_SEARCH };
inline constexpr uint32_t kHeapConflictSearchWidth = 8;

struct HeapPlanOptions {
    // The raw fallback's required span includes the caller's device alignment.
    static HeapPlanOptions for_bind(uint64_t raw_required_bytes, uint64_t device_capacity);

    bool respect_early_dispatch{false};
    // Bounds on the estimate for the ancestry matrix, owned ancestry rows, buffer records and lifetimes,
    // and on placement conflict checks. The memory estimate excludes auxiliary containers. Zero disables the bound.
    // Exceeding either bound falls back cleanly to the original bump layout.
    uint64_t max_host_bytes{kDefaultHeapPlannerMaxHostBytes};
    uint64_t max_conflict_checks{kDefaultHeapPlannerMaxConflictChecks};
    HeapPlacementStrategy strategy{HeapPlacementStrategy::GREEDY};
};

struct HeapPlanStats {
    uint64_t raw_heap_bytes{0};
    uint64_t planned_heap_bytes{0};
    uint32_t buffer_count{0};
    uint32_t reused_buffer_count{0};
    uint64_t plan_ns{0};
    uint64_t estimated_host_bytes{0};  // Includes estimated space for work refused before allocation.
    bool fell_back_to_raw{false};
    bool placement_cache_hit{false};
};

// Split a contiguous allocation range [base, end) into per-tensor buffers at the
// owned starting addresses. Returns true if it fell back to a single monolithic
// buffer covering [base, end).
bool append_heap_buffers(
    std::vector<HeapBuffer> &buffers, uint64_t base, uint64_t end, std::vector<uint64_t> addresses
);

HeapBuffer *find_heap_buffer(std::vector<HeapBuffer> &buffers, uint64_t addr);
const HeapBuffer *find_heap_buffer(const std::vector<HeapBuffer> &buffers, uint64_t addr);

// Pack recorded Graph internal buffers using exact DAG completion order without
// adding any dependencies. Respects early-dispatch verdicts carried in ed_flags
// when respect_early_dispatch is true. Keep the original live buffer offsets
// when placement exhausts its check budget or would grow the heap.
bool pack_graph_heap(
    std::vector<HeapBuffer> &buffers, const std::vector<std::vector<int32_t>> &fanins,
    const std::vector<uint8_t> &ed_flags, uint64_t &peak_out,
    uint64_t max_conflict_checks = kDefaultHeapPlannerMaxConflictChecks, bool respect_early_dispatch = true,
    HeapPlacementStrategy strategy = HeapPlacementStrategy::GREEDY
);

// Perform exact pure-DAG tensor-heap lifetime analysis and physical offset reuse on a
// finalized host-side HBG graph without adding any task dependencies, rewriting virtual
// heap addresses in place before image packing / compaction. If planner resource bounds
// are exceeded or packing would exceed raw bump usage, keeps the original bump layout.
bool plan_and_rewrite_host_heap(
    OrchestratorState &orch, int32_t total_tasks, const HeapPlanOptions &options = {}, HeapPlanStats *stats = nullptr
);

// Test seam only: invoke `fn(ctx)` once a cache lookup returns a retained placement
// snapshot (outside the cache mutex), before the caller consumes the snapshot.
// Production never installs a hook; pass nullptr to clear. Clearing the hook does
// not wait for already-dispatched callbacks, so callers must join or quiesce all
// threads running plan_and_rewrite_host_heap() before clearing the hook and
// destroying `ctx`.
void set_placement_cache_after_lookup_hook_for_test(void (*fn)(void *), void *ctx);

}  // namespace simpler::hbg
