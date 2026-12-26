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

/**
 * host_build_graph TensorMap interface
 *
 * TensorMap provides producer lookup for dependency discovery:
 * - Maps simpler::hbg::Tensor -> producer task ID
 * - Used by rt_submit_task() to find dependencies
 *
 * host_build_graph runs its orchestrator on the host, so this map is host-only
 * state: it owns its four arrays outright rather than addressing them as offsets
 * into a device-shaped arena. Nothing here is copied to the device.
 *
 * Key design features:
 * 1. Fixed-capacity entry pool (no per-entry malloc/free)
 * 2. Task completion does not retire entries; a producer stays visible until
 *    dependency computation explicitly removes it as semantically covered
 * 3. Per-task entry tracking for explicit removal
 * 4. OVERLAP DETECTION: Detects dependencies for overlapping sub-regions
 *
 * Hash table with chaining:
 * - buckets[] array of head offsets
 * - Entries linked via next_in_bucket
 * - Insert at head (newest first) for sorted chains
 *
 * CRITICAL: Hash only by base_ptr
 * ==============================
 * For overlap detection to work, ALL sub-regions of the same base tensor
 * MUST be in the SAME hash bucket. This allows lookup to compare all
 * potentially overlapping regions.
 *
 * Overlap detection: Two regions create a dependency if:
 *   1. Same base_ptr (raw tensor pointer)
 *   2. Byte ranges [offset, offset+size) intersect
 *
 * Based on: docs/RUNTIME_LOGIC.md
 */

#pragma once

#include <memory>

#include "assert_compat.h"
#include "host_build_graph/task_id.h"
#include "profiling_config.h"
#include "host_build_graph/tensor.h"

// Overlap geometry types. Relocated here from tensor.h: they are used only by
// the runtime's overlap-detection / dependency machinery, not by the
// wire/host-facing simpler::hbg::Tensor definition.
enum class OverlapStatus {
    NO_OVERLAP,
    COVERED,
    OTHER,
};

struct Segment {
    uint64_t begin;
    uint64_t end;

    bool line_segment_intersection(const Segment &other) const { return end > other.begin && other.end > begin; }
    bool contains(const Segment &other) const { return begin <= other.begin && other.end <= end; }
};

// Slot index for `addr` in a power-of-two table of 2^slot_bits entries. Shared by every
// table in this runtime that is keyed by a buffer address: this map's buckets, and the
// boundary alias partition in the host orchestrator.
//
// Multiplicative hash on the golden-ratio constant. The multiply mixes all of the input's
// bits into the *high* bits of the product, and taking the top `slot_bits` is what makes
// aligned keys distribute -- every buffer here is at least PACKED_OUTPUT_ALIGN-aligned, so
// its low bits are constant and masking them would collide every key onto one slot.
//
// Returns the slot and not the hash, so that truncation cannot be done wrong by a caller:
// there is one correct way to narrow this product and it lives here.
inline uint32_t addr_to_slot(uint64_t addr, uint32_t slot_bits) {
    return static_cast<uint32_t>((addr * 0x9E3779B97F4A7C15ULL) >> (64 - slot_bits));
}

// TensorMap Lookup Profiling (must precede inline lookup/insert methods).
#if SIMPLER_TENSORMAP_PROFILING
extern uint64_t g_lookup_chain_total;
extern uint64_t g_lookup_count;
extern int32_t g_lookup_chain_max;
extern uint64_t g_lookup_overlap_checks;
extern uint64_t g_lookup_overlap_hits;
extern uint64_t g_insert_count;
#endif

// =============================================================================
// TensorMap Structure
// =============================================================================

/**
 * TensorMap entry structure — cache-line optimized for lookup
 *
 * Cache line 1 (64B, lookup hot path) mirrors simpler::hbg::Tensor cache line 1 byte-for-byte
 * from byte 16 onward, so that `memcpy(this, &tensor, 64)` populates everything
 * we need for overlap checks. Bytes [0, 16) carry entry-only fields (hash
 * bucket head + chain pointer) that overlap simpler::hbg::Tensor::buffer (addr in [0, 8) is
 * the hash key, size in [8, 16) is unused by the entry — we repurpose it for
 * `next_in_bucket`).
 *
 *   buffer_addr / next_in_bucket / producer_task_id   — chain traversal + match
 *   start_offset                                       — overlap byte range begin
 *   version, ndims, dtype, manual_dep, is_contiguous   — overlap fast path
 *   shapes[5]                                          — overlap comparison (line 1)
 *
 * Cache line 2 (64B, grouped writes / non-contiguous overlap):
 *   prev_in_bucket / next_in_task / prev_in_task       — chain manipulation
 *   bucket_index                                       — bookkeeping
 *   parallel_group / group_tail                        — skip consecutive peer writers
 *   extent_elem_cache                                  — overlap byte range end
 *   strides[5]                                          — reserved for L2 overlap (PR-2)
 *
 * When both entry & probe are `is_contiguous && start_offset == 0`, the overlap
 * check derives `extent_elem = prod(shapes)` from cache line 1 alone.
 *
 * Entry size: 128B (2 cache lines), matches simpler::hbg::Tensor.
 */
struct alignas(64) ChipTensorMapEntry {
    // === Cache line 1 (64B) — lookup hot path; mirrors simpler::hbg::Tensor line 1 from byte 16 ===
    uint64_t buffer_addr;  // 8B [0, 8):   tensor base address (hash key, mirrors simpler::hbg::Tensor::buffer.addr)
    ChipTensorMapEntry
        *next_in_bucket;  // 8B [8, 16):  next entry in hash bucket chain (overlays simpler::hbg::Tensor::buffer.size)
    TaskId producer_task_id;           // 8B [16,24):  mirrors simpler::hbg::Tensor::owner_task_id slot
    uint64_t start_offset;             // 8B [24,32):  mirrors simpler::hbg::Tensor::start_offset (element offset)
    int32_t version;                   // 4B [32,36):  mirrors simpler::hbg::Tensor::version
    uint8_t ndims;                     // 1B [36,37):  mirrors simpler::hbg::Tensor::ndims
    DataType dtype;                    // 1B [37,38):  mirrors simpler::hbg::Tensor::dtype
    bool manual_dep;                   // 1B [38,39):  mirrors simpler::hbg::Tensor::manual_dep
    bool is_contiguous;                // 1B [39,40):  mirrors simpler::hbg::Tensor::is_contiguous
    uint8_t __padding1__[4];           // 4B [40,44):  spans simpler::hbg::Tensor::address_space, which an
                                       //              entry never reads, and the padding after it
    uint32_t shapes[MAX_TENSOR_DIMS];  // 20B [44,64): mirrors simpler::hbg::Tensor::shapes

    // === Cache line 2 (64B) — chain manipulation, grouped writes and non-contiguous overlap ===
    ChipTensorMapEntry *prev_in_bucket;  // 8B [64, 72)
    ChipTensorMapEntry *next_in_task;    // 8B [72, 80)
    ChipTensorMapEntry *prev_in_task;    // 8B [80, 88)
    int32_t bucket_index;                // 4B [88, 92): -1 when unlinked
    uint32_t parallel_group;             // 4B [92, 96): INOUT producer group
    uint64_t extent_elem_cache;          // 8B [96,104): non-contiguous extent (mirrors simpler::hbg::Tensor)
    uint32_t strides[MAX_TENSOR_DIMS];   // 20B [104,124): element strides, mirrors simpler::hbg::Tensor::strides
    int32_t group_tail;                  // 4B [124,128): last peer in the bucket head's run, -1 if invalid

    /**
     * Copy overlap-relevant fields from a simpler::hbg::Tensor into this entry.
     *
     * 64B memcpy of simpler::hbg::Tensor cache line 1 populates buffer_addr (byte [0,8)),
     * producer_task_id, start_offset, version, ndims, dtype, manual_dep,
     * is_contiguous and shapes[]. Byte [8,16) holds simpler::hbg::Tensor::buffer.size in
     * the source and gets written into next_in_bucket; that's harmless
     * because link_entry() overwrites next_in_bucket immediately after.
     *
     * Overlap checks compare the producer's exact view strides.
     */
    void copy_from_tensor(const simpler::hbg::Tensor &tensor) {
        memcpy(this, &tensor, 64);
        static_assert(
            offsetof(ChipTensorMapEntry, strides) == offsetof(ChipTensorMapEntry, extent_elem_cache) + 8 &&
                offsetof(simpler::hbg::TensorData, strides) ==
                    offsetof(simpler::hbg::TensorData, extent_elem_cache) + 8,
            "extent_elem_cache and strides must be contiguous for direct copy"
        );
        memcpy(&extent_elem_cache, &tensor.extent_elem_cache, sizeof(extent_elem_cache) + sizeof(strides));
    }

    /**
     * Effective element extent of this entry.
     * Contiguous-aligned views compute it from shapes alone (line 1 hit only);
     * non-contiguous views read the cached value from line 2.
     */
    uint64_t effective_extent_elem() const {
        if (is_contiguous) {
            uint64_t n = 1;
            for (uint32_t i = 0; i < ndims; i++)
                n *= shapes[i];
            return n;
        }
        return extent_elem_cache;
    }

    /**
     * Check overlap between input tensor and this entry (the producer output).
     *
     * Three-level cascade:
     *   L1 — O(1) byte-range intersection. Disjoint -> NO_OVERLAP.
     *   L2 — O(ndims) hyper-rectangle precise check, eligible only when both
     *        sides share the same canonical row-major axis layout (same
     *        dtype/ndims/strides[], stride descends as integer multiples,
     *        start_offset decomposes cleanly under the reference shape).
     *        Yields NO_OVERLAP / COVERED / OTHER per-dim.
     *   L3 — Non-hyper-rectangle pairs (transpose/permute mismatch, slice
     *        with step, etc): conservative OTHER. Exact enumeration via
     *        contiguous-segment merge is scheduled for a follow-up.
     *
     * COVERED is returned when `input` completely contains `entry` per-dim
     * — dep_compute uses this to retire the now-redundant entry.
     */
    OverlapStatus check_overlap(const simpler::hbg::Tensor &input) const {
        debug_assert(input.buffer.addr == buffer_addr);
        debug_assert(input.version >= version);
        if (input.version > version) {
            return OverlapStatus::OTHER;
        }

        // Fast path: identical non-empty strictly row-major zero-offset full-buffer views
        // (common case in HBG orchestration). Requires every dim > 0, exact standard row-major
        // strides (so length-1 dims with arbitrary strides fall through to L2), and a
        // non-overflowing element product matching buffer.size.
        if (start_offset == 0 && input.start_offset == 0 && is_contiguous && input.is_contiguous &&
            input.dtype == dtype && input.ndims == ndims && ndims > 0 && extent_elem_cache != 0 &&
            input.extent_elem_cache == extent_elem_cache) {
            bool strict_row_major = true;
            uint64_t expected_stride = 1;
            for (int32_t i = static_cast<int32_t>(ndims) - 1; i >= 0; --i) {
                const uint32_t dim = shapes[i];
                if (dim == 0 || input.shapes[i] != dim || strides[i] != expected_stride ||
                    input.strides[i] != expected_stride || expected_stride > UINT64_MAX / dim) {
                    strict_row_major = false;
                    break;
                }
                expected_stride *= dim;
            }
            if (strict_row_major && expected_stride == extent_elem_cache) {
                const uint64_t elem_size = get_element_size(dtype);
                if (elem_size != 0 && expected_stride <= input.buffer.size / elem_size &&
                    expected_stride * elem_size == input.buffer.size) {
                    return OverlapStatus::COVERED;
                }
            }
        }

        // -------- L1: byte-range intersection (O(1) fast reject) --------
        const uint64_t in_begin = input.start_offset;
        const uint64_t in_end = input.start_offset + input.extent_elem();
        const uint64_t ent_begin = start_offset;
        const uint64_t ent_end = start_offset + effective_extent_elem();
        Segment in_range_bytes{in_begin, in_end};
        Segment ent_range_bytes{ent_begin, ent_end};
        if (!in_range_bytes.line_segment_intersection(ent_range_bytes)) {
            return OverlapStatus::NO_OVERLAP;
        }

        // -------- L2 prereqs: same axis layout? --------
        if (input.dtype != dtype || input.ndims != ndims || ndims == 0) {
            return OverlapStatus::OTHER;
        }
        if (strides[ndims - 1] != 1) return OverlapStatus::OTHER;
        for (uint32_t i = 0; i < ndims; i++) {
            if (input.strides[i] != strides[i]) return OverlapStatus::OTHER;
        }

        const uint64_t elem_size = get_element_size(dtype);
        if (elem_size == 0) return OverlapStatus::OTHER;
        const uint64_t numel_storage = (elem_size & (elem_size - 1)) == 0 ?
                                           (input.buffer.size >> __builtin_ctzll(elem_size)) :
                                           (input.buffer.size / elem_size);

        // 1D stride-1 fast path: algebraically identical to L2 below with zero divisions.
        if (ndims == 1) {
            const uint32_t ref0 = static_cast<uint32_t>(numel_storage);
            const uint32_t in_off0 = static_cast<uint32_t>(in_begin);
            const uint32_t ent_off0 = static_cast<uint32_t>(ent_begin);
            if (static_cast<uint64_t>(in_off0) + input.shapes[0] > ref0 ||
                static_cast<uint64_t>(ent_off0) + shapes[0] > ref0) {
                return OverlapStatus::OTHER;
            }
            const Segment in_seg{in_off0, static_cast<uint64_t>(in_off0) + input.shapes[0]};
            const Segment ent_seg{ent_off0, static_cast<uint64_t>(ent_off0) + shapes[0]};
            if (!in_seg.line_segment_intersection(ent_seg)) {
                return OverlapStatus::NO_OVERLAP;
            }
            return in_seg.contains(ent_seg) ? OverlapStatus::COVERED : OverlapStatus::OTHER;
        }

        // Derive reference shape A from stride (strides[i] = prod(A[i+1..ndims-1])).
        // For contiguous views strides[i-1] == shapes[i] * strides[i], so checking
        // the multiply avoids integer division on every inner axis.
        uint32_t ref_shapes[MAX_TENSOR_DIMS] = {};
        for (uint32_t i = 1; i < ndims; i++) {
            const uint32_t prev = strides[i - 1];
            const uint32_t curr = strides[i];
            if (static_cast<uint64_t>(shapes[i]) * curr == prev) {
                ref_shapes[i] = shapes[i];
            } else {
                const uint32_t q = prev / curr;
                if (q * curr != prev) return OverlapStatus::OTHER;
                ref_shapes[i] = q;
            }
        }
        const uint32_t stride0 = strides[0];  // > 0 by simpler::hbg::Tensor invariant
        if (static_cast<uint64_t>(shapes[0]) * stride0 == numel_storage) {
            ref_shapes[0] = shapes[0];
        } else if (stride0 == 1) {
            ref_shapes[0] = static_cast<uint32_t>(numel_storage);
        } else {
            const uint64_t q0 = numel_storage / stride0;
            if (q0 * stride0 != numel_storage) return OverlapStatus::OTHER;
            ref_shapes[0] = static_cast<uint32_t>(q0);
        }

        // Zero-offset fast path: both views start at origin 0 on every axis, so
        // offset decomposition is trivially zero with no divisions.
        if (in_begin == 0 && ent_begin == 0) {
            for (uint32_t i = 0; i < ndims; i++) {
                if (input.shapes[i] > ref_shapes[i] || shapes[i] > ref_shapes[i]) return OverlapStatus::OTHER;
            }
            bool input_contains_entry = true;
            for (uint32_t i = 0; i < ndims; i++) {
                if (input.shapes[i] == 0 || shapes[i] == 0) return OverlapStatus::NO_OVERLAP;
                if (input.shapes[i] < shapes[i]) input_contains_entry = false;
            }
            return input_contains_entry ? OverlapStatus::COVERED : OverlapStatus::OTHER;
        }

        // Decompose start_offset into row-major multi-dim offsets. Skip division
        // when the remaining offset is already zero or the axis stride is 1.
        uint32_t in_offsets[MAX_TENSOR_DIMS] = {};
        uint32_t ent_offsets[MAX_TENSOR_DIMS] = {};
        uint64_t in_remain = in_begin;
        uint64_t ent_remain = ent_begin;
        for (uint32_t i = 0; i < ndims; i++) {
            const uint32_t s = strides[i];
            if (s == 1) {
                in_offsets[i] = static_cast<uint32_t>(in_remain);
                ent_offsets[i] = static_cast<uint32_t>(ent_remain);
                in_remain = 0;
                ent_remain = 0;
            } else {
                if (in_remain != 0) {
                    const uint64_t q = in_remain / s;
                    in_offsets[i] = static_cast<uint32_t>(q);
                    in_remain -= q * s;
                }
                if (ent_remain != 0) {
                    const uint64_t q = ent_remain / s;
                    ent_offsets[i] = static_cast<uint32_t>(q);
                    ent_remain -= q * s;
                }
            }
        }
        if (in_remain != 0 || ent_remain != 0) return OverlapStatus::OTHER;

        // Validate that each side fits within ref_shapes and run per-dim L2 check.
        bool input_contains_entry = true;
        for (uint32_t i = 0; i < ndims; i++) {
            if (static_cast<uint64_t>(in_offsets[i]) + input.shapes[i] > ref_shapes[i]) return OverlapStatus::OTHER;
            if (static_cast<uint64_t>(ent_offsets[i]) + shapes[i] > ref_shapes[i]) return OverlapStatus::OTHER;
        }
        for (uint32_t i = 0; i < ndims; i++) {
            Segment in_seg{in_offsets[i], static_cast<uint64_t>(in_offsets[i]) + input.shapes[i]};
            Segment ent_seg{ent_offsets[i], static_cast<uint64_t>(ent_offsets[i]) + shapes[i]};
            if (!in_seg.line_segment_intersection(ent_seg)) {
                return OverlapStatus::NO_OVERLAP;
            }
            if (!in_seg.contains(ent_seg)) {
                input_contains_entry = false;
            }
        }
        return input_contains_entry ? OverlapStatus::COVERED : OverlapStatus::OTHER;
    }
};

static_assert(sizeof(ChipTensorMapEntry) == 128, "TensorMapEntry must be exactly 2 cache lines (128 bytes)");
static_assert(offsetof(ChipTensorMapEntry, buffer_addr) == offsetof(simpler::hbg::Tensor, buffer.addr));
static_assert(offsetof(ChipTensorMapEntry, producer_task_id) == offsetof(simpler::hbg::Tensor, owner_task_id));
static_assert(offsetof(ChipTensorMapEntry, start_offset) == offsetof(simpler::hbg::Tensor, start_offset));
static_assert(offsetof(ChipTensorMapEntry, version) == offsetof(simpler::hbg::Tensor, version));
static_assert(offsetof(ChipTensorMapEntry, ndims) == offsetof(simpler::hbg::Tensor, ndims));
static_assert(offsetof(ChipTensorMapEntry, dtype) == offsetof(simpler::hbg::Tensor, dtype));
static_assert(offsetof(ChipTensorMapEntry, manual_dep) == offsetof(simpler::hbg::Tensor, manual_dep));
static_assert(offsetof(ChipTensorMapEntry, is_contiguous) == offsetof(simpler::hbg::Tensor, is_contiguous));
static_assert(offsetof(ChipTensorMapEntry, shapes) == offsetof(simpler::hbg::Tensor, shapes));
static_assert(
    offsetof(ChipTensorMapEntry, prev_in_bucket) == 64, "TensorMapEntry must be exactly 2 cache lines (128 bytes)"
);

// =============================================================================
// TensorMap Lookup Chain Length Statistics (compile-time toggle)
// =============================================================================

/**
 * TensorMap structure
 *
 * Hash table with a fixed-capacity entry pool and no watermark invalidation.
 * Owns its four arrays; init() sizes them and leaves the map empty.
 */
struct ChipTensorMap {
    // Hash table buckets (fixed size, power of 2). An empty bucket is nullptr.
    std::unique_ptr<ChipTensorMapEntry *[]> buckets;
    int32_t num_buckets{0};  // Must be power of 2 for fast modulo
    uint32_t bucket_shift{0};

    // Entry pool: bump allocation plus reuse of explicitly removed entries. A
    // linked entry is reached by pointer, so the pool is allocated once at
    // pool_size and never resized.
    std::unique_ptr<ChipTensorMapEntry[]> entry_pool;
    std::unique_ptr<ChipTensorMapEntry *[]> free_entry_list;
    int32_t pool_size{0};       // Total pool capacity
    int32_t next_entry_idx{0};  // id when next entry insert
    int32_t free_num{0};        // free entry number in entry pool

    // Per-task entry tracking for O(1) unlinking of covered producers. A task id
    // is its own slot index, so this is indexed by local_id directly.
    std::unique_ptr<ChipTensorMapEntry *[]> task_entry_heads;
    int32_t max_tasks{0};            // Active task-id domain
    int32_t task_entry_capacity{0};  // Retained task-head allocation, grows only

    // Pool occupancy, read by the tensormap-exhaustion diagnostic and by the
    // Graph recording's capacity precheck.
    int32_t current_used() const { return next_entry_idx - free_num; }
    int32_t pool_capacity() const { return pool_size; }
    int32_t free_entries() const { return pool_size - current_used(); }

    // new_entry allocates a slot and initializes only its linkage (bucket_index
    // and the four link pointers) to the clean unlinked state; insert() assigns
    // the tensor attributes and producer_task_id.
    ChipTensorMapEntry *new_entry() {
        if (free_num > 0) {
            ChipTensorMapEntry *res = free_entry_list[--free_num];
            debug_assert(res->bucket_index == -1);
            return res;
        }
        always_assert(next_entry_idx < pool_size);
        ChipTensorMapEntry *res = &entry_pool[next_entry_idx++];
        // Init-on-write: the pool is not pre-zeroed (init() skips
        // the O(pool_size) memset), so put this fresh slot into the same clean
        // unlinked state free_entry() leaves recycled slots in. The insert path
        // overwrites the remaining fields exactly as it does for a recycled slot,
        // so a fresh slot is indistinguishable from a reused one.
        res->bucket_index = -1;
        res->next_in_bucket = nullptr;
        res->prev_in_bucket = nullptr;
        res->next_in_task = nullptr;
        res->prev_in_task = nullptr;
        return res;
    }

    void free_entry(ChipTensorMapEntry &entry) {
        always_assert(entry.bucket_index != -1);  // must still be in a bucket

        // Update predecessor's next pointer (O(1) via prev_in_bucket)
        if (entry.prev_in_bucket == nullptr) {
            // Entry is the head of its bucket chain, update bucket head
            // Must compute hash BEFORE clearing tensor
            buckets[entry.bucket_index] = entry.next_in_bucket;
        } else {
            entry.prev_in_bucket->next_in_bucket = entry.next_in_bucket;
        }

        // Update successor's prev pointer
        if (entry.next_in_bucket != nullptr) {
            entry.next_in_bucket->prev_in_bucket = entry.prev_in_bucket;
        }

        // A removed slot may be reused immediately. Invalidate the shortcut
        // even when unlinking an interior entry or promoting an old head.
        auto *head = buckets[entry.bucket_index];
        if (head != nullptr) {
            head->group_tail = -1;
        }
        free_entry_list[free_num++] = &entry;
        entry.bucket_index = -1;
        entry.next_in_bucket = nullptr;
        entry.prev_in_bucket = nullptr;
        entry.next_in_task = nullptr;
        entry.prev_in_task = nullptr;
    }

    // =============================================================================
    // TensorMap API
    // =============================================================================

    /**
     * Reuse matching arrays or allocate them, then leave the map empty.
     * num_buckets must be a
     * power of two; `new_max_tasks` is the number of task chains to reserve, one
     * per task id the caller can place.
     *
     * Returns false without changing the map when an allocation fails. Bucket
     * and pool sizes are exact; task-head storage retains its largest capacity.
     * A smaller active task domain never shrinks or reconstructs the entry pool.
     *
     * Clearing retained storage delegates to reset(): O(next_entry_idx) on the
     * sparse path (dense_slots >= 1024 && next_entry_idx < dense_slots / 4) or
     * O(num_buckets + task_entry_capacity) dense memset otherwise. A fresh
     * entry pool also constructs every TaskId; new_entry() puts each slot into
     * the clean unlinked state on first use, and free_entry_list is a stack
     * meaningful only below free_num.
     */
    bool init(int32_t new_num_buckets, int32_t new_pool_size, int32_t new_max_tasks);

    /**
     * Empty an already-initialized map without touching its allocations.
     *
     * Same post-state as init(): every bucket and task-chain head null, both pool
     * cursors at zero, the entry pool left to init-on-write. Uses sparse
     * O(next_entry_idx) clearing when dense_slots >= 1024 and
     * next_entry_idx < dense_slots / 4, falling back to O(num_buckets +
     * task_entry_capacity) dense memset against pages that are already resident
     * where init() pays the allocation and the first touch of each. A caller that
     * records one body after another on the same map uses this.
     *
     * Keeps the bucket count and task-chain count init() reserved. Taking a new
     * count here would have to be checked against the reserved length rather than
     * the current one, and nothing tracks the reserved length once a smaller count
     * has been set -- so the sizes stay init()'s and this takes no argument.
     */
    void reset();

    /**
     * Same as init() with default sizes (CHIP_TENSORMAP_NUM_BUCKETS,
     * CHIP_TENSORMAP_POOL_SIZE).
     */
    bool init_default(int32_t new_max_tasks);

    /**
     * Lookup producer for a tensor region
     *
     * Searches the hash table for matching regions and invokes the callback
     * for each overlapping entry outside the excluded group.
     *
     * The callback receives (ChipTensorMapEntry &, OverlapStatus) and should
     * return true to continue iteration, false to stop early. It is safe for
     * the callback to call remove_entry() on the current entry: next_in_bucket
     * is latched before invocation.
     *
     * @param tensor    simpler::hbg::Tensor to look up
     * @param excluded_group  Nonzero only for an INOUT skipping its peer writers
     * @param on_match  Callback invoked for each overlapping entry
     */
    template <typename Fn>
    void lookup(const simpler::hbg::Tensor &tensor, uint32_t excluded_group, Fn &&on_match) {
        uint32_t bucket_index = hash(tensor.buffer.addr);
        ChipTensorMapEntry *cur_entry = buckets[bucket_index];
        if (excluded_group != 0 && cur_entry != nullptr && cur_entry->parallel_group == excluded_group &&
            cur_entry->group_tail >= 0) {
            cur_entry = entry_pool[cur_entry->group_tail].next_in_bucket;
        }

#if SIMPLER_TENSORMAP_PROFILING
        g_lookup_count++;
        int32_t chain_len = 0;
#endif

        while (cur_entry != nullptr) {
            ChipTensorMapEntry *next_entry = cur_entry->next_in_bucket;
            if (next_entry != nullptr) __builtin_prefetch(next_entry, 0, 1);

#if SIMPLER_TENSORMAP_PROFILING
            chain_len++;
#endif
            // Check if regions OVERLAP (not just exact match)
            // Since we hash only by base_ptr, all entries in this bucket have
            // potential to overlap. We must check actual byte-range overlap.
            if (tensor.buffer.addr == cur_entry->buffer_addr &&
                (excluded_group == 0 || cur_entry->parallel_group != excluded_group)) {
#if SIMPLER_TENSORMAP_PROFILING
                g_lookup_overlap_checks++;
#endif
                auto overlap_status = cur_entry->check_overlap(tensor);
                if (overlap_status != OverlapStatus::NO_OVERLAP) {
#if SIMPLER_TENSORMAP_PROFILING
                    g_lookup_overlap_hits++;
#endif
                    if (!on_match(*cur_entry, overlap_status)) {
#if SIMPLER_TENSORMAP_PROFILING
                        g_lookup_chain_total += chain_len;
                        if (chain_len > g_lookup_chain_max) g_lookup_chain_max = chain_len;
#endif
                        return;
                    }
                }
            }

            // Move to next entry
            cur_entry = next_entry;
        }
#if SIMPLER_TENSORMAP_PROFILING
        g_lookup_chain_total += chain_len;
        if (chain_len > g_lookup_chain_max) g_lookup_chain_max = chain_len;
#endif
    }

    /**
     * Fast-path lookup for unannotated read-only INPUT tensors:
     * - Skips overlap computation when producer_task_id was already recorded for this consumer.
     * - For non-empty same-dtype/ndims contiguous views, L1 byte-range intersection on cache
     *   line 1 is exact (dense contiguous intervals that intersect always overlap in L2),
     *   avoiding cache-line-2 stride reads and multi-dim divisions.
     */
    template <typename AlreadySeenFn, typename Fn>
    void lookup_input_fast(const simpler::hbg::Tensor &tensor, AlreadySeenFn &&already_seen, Fn &&on_match) {
#if SIMPLER_TENSORMAP_PROFILING
        lookup(tensor, 0, [&](ChipTensorMapEntry &entry, OverlapStatus) -> bool {
            if (already_seen(entry.producer_task_id)) return true;
            return on_match(entry);
        });
        return;
#endif
        uint32_t bucket_index = hash(tensor.buffer.addr);
        ChipTensorMapEntry *cur_entry = buckets[bucket_index];
        if (cur_entry == nullptr) return;

        const bool in_contig = tensor.is_contiguous;
        const uint64_t in_begin = tensor.start_offset;
        uint64_t in_end = in_begin;
        bool in_exact = false;
        if (in_contig && tensor.ndims > 0) {
            uint64_t n = 1;
            bool ok = true;
            const uint32_t nd = tensor.ndims;
            for (uint32_t i = 0; i < nd; ++i) {
                const uint32_t dim = tensor.shapes[i];
                if (dim == 0 || n > UINT64_MAX / dim) {
                    ok = false;
                    break;
                }
                n *= dim;
            }
            if (ok && n <= UINT64_MAX - in_begin) {
                in_end = in_begin + n;
                in_exact = true;
            }
        }
        const bool in_l1_exact = in_exact;

        while (cur_entry != nullptr) {
            ChipTensorMapEntry *next_entry = cur_entry->next_in_bucket;
            if (next_entry != nullptr) __builtin_prefetch(next_entry, 0, 1);

            if (tensor.buffer.addr == cur_entry->buffer_addr) {
                debug_assert(tensor.version >= cur_entry->version);
                if (!already_seen(cur_entry->producer_task_id)) {
                    bool overlaps = false;
                    if (in_l1_exact && cur_entry->is_contiguous && tensor.dtype == cur_entry->dtype &&
                        tensor.ndims == cur_entry->ndims) {
                        if (tensor.version > cur_entry->version) {
                            overlaps = true;
                        } else {
                            const uint64_t ent_begin = cur_entry->start_offset;
                            uint64_t ent_n = 1;
                            bool ent_ok = true;
                            const uint32_t nd = cur_entry->ndims;
                            for (uint32_t i = 0; i < nd; ++i) {
                                const uint32_t dim = cur_entry->shapes[i];
                                if (dim == 0 || ent_n > UINT64_MAX / dim) {
                                    ent_ok = false;
                                    break;
                                }
                                ent_n *= dim;
                            }
                            if (ent_ok && ent_n <= UINT64_MAX - ent_begin) {
                                const uint64_t ent_end = ent_begin + ent_n;
                                overlaps = (in_end > ent_begin) && (ent_end > in_begin);
                            } else {
                                overlaps = (cur_entry->check_overlap(tensor) != OverlapStatus::NO_OVERLAP);
                            }
                        }
                    } else {
                        overlaps = (cur_entry->check_overlap(tensor) != OverlapStatus::NO_OVERLAP);
                    }
                    if (overlaps) {
                        if (!on_match(*cur_entry)) return;
                    }
                }
            }
            cur_entry = next_entry;
        }
    }

    /**
     * Insert a new entry (called when task produces output)
     *
     * Allocates from the fixed pool or its explicit-removal free list. A live
     * entry is never overwritten.
     * Inserts at head of hash bucket chain (maintains task_id ordering).
     *
     * @param tensor            simpler::hbg::Tensor produced
     * @param producer_task_id  Task ID of producer
     * @param parallel_group    Nonzero only for grouped INOUT writes
     */
    void insert(const simpler::hbg::Tensor &tensor, TaskId producer_task_id, uint32_t parallel_group = 0) {
        ChipTensorMapEntry *entry = new_entry();
        entry->copy_from_tensor(tensor);
        entry->parallel_group = parallel_group;
        link_entry(entry, tensor.buffer.addr, producer_task_id);
    }

    // =============================================================================
    // Internal Helpers (exposed for testing)
    // =============================================================================

    /**
     * Compute hash for tensor addr
     *
     * addr_to_slot over this table's bucket count, which is a power of two so its
     * trailing-zero count is log2 of it.
     */
    uint32_t hash(uint64_t key) const { return addr_to_slot(key, bucket_shift); }

    /**
     * Link an initialized entry into bucket and task chains.
     */
    void link_entry(ChipTensorMapEntry *entry, uint64_t addr, TaskId producer_task_id) {
#if SIMPLER_TENSORMAP_PROFILING
        g_insert_count++;
#endif
        uint32_t bucket_index = hash(addr);
        const int32_t task_slot = producer_task_id.local_id();
        // A producer's low id field is a task chain index directly, so the id space a
        // caller inserts under has to be the one this map was dimensioned for: a
        // whole-run map takes task capacity, a Graph recording's takes SUB_TASK_MAX_NUM.
        debug_assert(task_slot >= 0 && task_slot < max_tasks);

        entry->producer_task_id = producer_task_id;

        // Insert at head of hash bucket
        entry->bucket_index = bucket_index;
        entry->next_in_bucket = buckets[bucket_index];
        // Only consecutive peers at the bucket head share a tail.
        if (entry->parallel_group != 0) {
            auto *prev = entry->next_in_bucket;
            entry->group_tail =
                prev != nullptr && prev->parallel_group == entry->parallel_group && prev->group_tail >= 0 ?
                    prev->group_tail :
                    static_cast<int32_t>(entry - entry_pool.get());
        }
        if (entry->next_in_bucket != nullptr) {
            entry->next_in_bucket->prev_in_bucket = entry;
        }
        buckets[bucket_index] = entry;
        entry->prev_in_bucket = nullptr;

        // Link to task's entry list
        entry->next_in_task = task_entry_heads[task_slot];
        entry->prev_in_task = nullptr;
        if (entry->next_in_task != nullptr) {
            entry->next_in_task->prev_in_task = entry;
        }
        task_entry_heads[task_slot] = entry;
    }

    void remove_entry(ChipTensorMapEntry &entry) {
        remove_from_task(entry);
        free_entry(entry);
    }

    /**
     * Remove an entry from its task chain (O(1) with prev pointer). Dependency
     * computation calls this before freeing a producer made redundant by a
     * covering input.
     */
    void remove_from_task(ChipTensorMapEntry &entry) {
        always_assert(entry.bucket_index != -1);  // must still be in a bucket
        // Update predecessor's next pointer (O(1) via prev_in_task)
        if (entry.prev_in_task == nullptr) {
            // Entry is the head of its task chain, update task_entry_heads
            int32_t local_id = entry.producer_task_id.local_id();
            const int32_t task_slot = local_id;
            debug_assert(task_slot >= 0 && task_slot < max_tasks);
            task_entry_heads[task_slot] = entry.next_in_task;
        } else {
            entry.prev_in_task->next_in_task = entry.next_in_task;
        }

        // Update successor's prev pointer
        if (entry.next_in_task != nullptr) {
            entry.next_in_task->prev_in_task = entry.prev_in_task;
        }

        entry.next_in_task = nullptr;
        entry.prev_in_task = nullptr;
    }

    // =============================================================================
    // Debug Utilities
    // =============================================================================

    /**
     * Print TensorMap statistics
     */
    void print_stats();

    /**
     * Get count of valid entries
     */
    int32_t valid_count();
};

#if SIMPLER_TENSORMAP_PROFILING
struct ChipTensorMapProfilingData {
    uint64_t lookup_chain_total;
    uint64_t lookup_count;
    int32_t lookup_chain_max;
    uint64_t overlap_checks;
    uint64_t overlap_hits;
    uint64_t insert_count;
};

ChipTensorMapProfilingData chip_tensormap_get_profiling();
#endif
