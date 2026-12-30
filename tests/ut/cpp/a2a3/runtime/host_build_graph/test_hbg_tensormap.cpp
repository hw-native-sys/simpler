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
 * Entry-lifetime tests for the host_build_graph copy of ChipTensorMap.
 *
 * This is a distinct type from the tensormap_and_ringbuffer ChipTensorMap
 * covered by a2a3/test_tensormap.cpp: single-ring, no entry epochs, and — the
 * subject of this file — no completion-watermark retirement. A registered
 * output stays visible until dependency computation explicitly removes it as
 * semantically covered; time and task-slot aliases alone never invalidate it.
 * The hash / overlap surface is shared logic already exercised by that suite.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <new>
#include <vector>

#include "host_build_graph/host/tensormap.h"
#include "host_build_graph/host/dep_compute.h"
#include "host_build_graph/task_id.h"
#include "task_interface/assert_compat.h"

namespace {
// Only nothrow array allocations in this executable participate. The counter
// is disarmed before gtest reports an assertion or allocates its diagnostics.
int fail_array_after = -1;
bool fail_array_allocation() {
    if (fail_array_after < 0) return false;
    return fail_array_after-- == 0;
}
}  // namespace

void *operator new[](std::size_t bytes, const std::nothrow_t &) noexcept {
    if (fail_array_allocation()) return nullptr;
    try {
        return ::operator new[](bytes);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

void *operator new[](std::size_t bytes, std::align_val_t alignment, const std::nothrow_t &) noexcept {
    if (fail_array_allocation()) return nullptr;
    try {
        return ::operator new[](bytes, alignment);
    } catch (const std::bad_alloc &) {
        return nullptr;
    }
}

namespace {

struct TestLookupResult {
    struct Entry {
        ChipTensorMapEntry *entry;
        OverlapStatus overlap_status;
    };
    std::vector<Entry> entries;
    int count = 0;
};

void run_lookup(ChipTensorMap &tmap, const simpler::hbg::Tensor &tensor, TestLookupResult &out) {
    tmap.lookup(tensor, [&](ChipTensorMapEntry &e, OverlapStatus s) -> bool {
        out.entries.push_back({&e, s});
        out.count++;
        return true;
    });
}

simpler::hbg::Tensor make_test_tensor(uint64_t addr, uint32_t shape0) {
    uint32_t shapes[MAX_TENSOR_DIMS] = {shape0};
    return simpler::hbg::make_tensor_external(reinterpret_cast<void *>(addr), shapes, 1, DataType::FLOAT32, false, 0);
}

class HbgTensorMapTest : public ::testing::Test {
protected:
    static constexpr int32_t NUM_BUCKETS = 16;
    static constexpr int32_t POOL_SIZE = 64;
    // Task chains this map is dimensioned for. A local id is its own chain index
    // here, so it is also the exclusive upper bound on a producer id these tests
    // may insert under.
    static constexpr int32_t MAX_TASKS = 64;
    static constexpr int32_t LAST_TASK = MAX_TASKS - 1;

    ChipTensorMap tmap{};

    void SetUp() override { ASSERT_TRUE(tmap.init(NUM_BUCKETS, POOL_SIZE, MAX_TASKS)); }
};

// Completion progress alone cannot make an older producer disappear. Direct
// inserts remain visible until dependency computation explicitly removes one.
TEST_F(HbgTensorMapTest, EveryProducerOfARegionStaysVisible) {
    simpler::hbg::Tensor t = make_test_tensor(0x1000, 256);
    tmap.insert(t, TaskId::make_global(0));
    tmap.insert(t, TaskId::make_global(1));
    tmap.insert(t, TaskId::make_global(2));
    EXPECT_EQ(tmap.valid_count(), 3);

    TestLookupResult result;
    run_lookup(tmap, t, result);
    ASSERT_EQ(result.count, 3);
    std::vector<TaskId> producers;
    for (const auto &e : result.entries) {
        producers.push_back(e.entry->producer_task_id);
    }
    EXPECT_NE(std::find(producers.begin(), producers.end(), TaskId::make_global(0)), producers.end());
    EXPECT_NE(std::find(producers.begin(), producers.end(), TaskId::make_global(1)), producers.end());
    EXPECT_NE(std::find(producers.begin(), producers.end(), TaskId::make_global(2)), producers.end());
}

// A local id is its own task chain index -- nothing masks with the chain count -- so
// two distinct producers never share a chain, and the highest id the map is
// dimensioned for reaches its own chain rather than folding onto a lower one.
TEST_F(HbgTensorMapTest, DistinctLocalIdsGetDistinctTaskChains) {
    simpler::hbg::Tensor t = make_test_tensor(0x1000, 256);
    tmap.insert(t, TaskId::make_global(0));
    tmap.insert(t, TaskId::make_global(LAST_TASK));

    EXPECT_EQ(tmap.valid_count(), 2);
    TestLookupResult result;
    run_lookup(tmap, t, result);
    ASSERT_EQ(result.count, 2);
    std::vector<TaskId> producers;
    for (const auto &e : result.entries) {
        producers.push_back(e.entry->producer_task_id);
    }
    EXPECT_NE(std::find(producers.begin(), producers.end(), TaskId::make_global(0)), producers.end());
    EXPECT_NE(std::find(producers.begin(), producers.end(), TaskId::make_global(LAST_TASK)), producers.end());

    // Each producer's chain head is its own entry, and LAST_TASK reaches the last
    // reserved chain rather than folding onto a lower one. Read the heads directly:
    // an entry count cannot tell one chain per producer from one shared chain.
    ASSERT_NE(tmap.task_entry_heads[0], nullptr);
    ASSERT_NE(tmap.task_entry_heads[LAST_TASK], nullptr);
    EXPECT_EQ(tmap.task_entry_heads[0]->producer_task_id, TaskId::make_global(0));
    EXPECT_EQ(tmap.task_entry_heads[LAST_TASK]->producer_task_id, TaskId::make_global(LAST_TASK));

    // Unlinking a chain's only entry empties that chain and leaves the other intact.
    tmap.remove_entry(*tmap.task_entry_heads[LAST_TASK]);
    EXPECT_EQ(tmap.valid_count(), 1);
    EXPECT_EQ(tmap.task_entry_heads[LAST_TASK], nullptr);
    ASSERT_NE(tmap.task_entry_heads[0], nullptr);
    EXPECT_EQ(tmap.task_entry_heads[0]->producer_task_id, TaskId::make_global(0));
}

// Without an explicit semantic removal, direct inserts consume one pool entry
// each. free_entries() is what the orchestrator's pre-registration capacity
// check reads, so it must track those inserts exactly.
TEST_F(HbgTensorMapTest, PoolOccupancyOnlyGrows) {
    EXPECT_EQ(tmap.current_used(), 0);
    EXPECT_EQ(tmap.pool_capacity(), POOL_SIZE);
    EXPECT_EQ(tmap.free_entries(), POOL_SIZE);

    for (int32_t i = 0; i < 8; i++) {
        tmap.insert(make_test_tensor(0x1000 + 0x100 * i, 64), TaskId::make_global(i));
        EXPECT_EQ(tmap.current_used(), i + 1);
        EXPECT_EQ(tmap.free_entries(), POOL_SIZE - (i + 1));
    }
}

// A recorder thread empties its map between bodies instead of allocating a new one, so
// reset() must leave it indistinguishable from a freshly init'd map: nothing found, the
// whole pool free, and the next body's inserts starting from entry 0. A leftover bucket
// chain here would give the next Graph a producer the body never had.
TEST_F(HbgTensorMapTest, ResetLeavesTheMapAsFreshlyInitialized) {
    simpler::hbg::Tensor t = make_test_tensor(0x1000, 256);
    for (int32_t i = 0; i < 8; i++) {
        tmap.insert(make_test_tensor(0x1000 + 0x100 * i, 64), TaskId::make_global(i));
    }
    tmap.insert(t, TaskId::make_global(9));
    ASSERT_EQ(tmap.current_used(), 9);

    tmap.reset();

    EXPECT_EQ(tmap.current_used(), 0);
    EXPECT_EQ(tmap.valid_count(), 0);
    EXPECT_EQ(tmap.free_entries(), POOL_SIZE);
    EXPECT_EQ(tmap.pool_capacity(), POOL_SIZE);
    TestLookupResult after_reset;
    run_lookup(tmap, t, after_reset);
    EXPECT_EQ(after_reset.count, 0);

    // And it is usable, not merely empty: the second body's producer is the only one a
    // lookup can reach.
    tmap.insert(t, TaskId::make_global(3));
    EXPECT_EQ(tmap.current_used(), 1);
    TestLookupResult second_body;
    run_lookup(tmap, t, second_body);
    ASSERT_EQ(second_body.count, 1);
    EXPECT_EQ(second_body.entries[0].entry->producer_task_id, TaskId::make_global(3));
}

// Reset is reachable any number of times, including on a map that was never inserted
// into, and does not depend on how many task chains it reserved -- it keeps the sizes
// init() reserved.
TEST_F(HbgTensorMapTest, ResetIsIdempotentAndKeepsReservedSizes) {
    tmap.reset();
    tmap.reset();
    EXPECT_EQ(tmap.pool_capacity(), POOL_SIZE);
    EXPECT_EQ(tmap.free_entries(), POOL_SIZE);

    // The last reserved chain is still a working chain after two resets.
    simpler::hbg::Tensor t = make_test_tensor(0x2000, 128);
    tmap.insert(t, TaskId::make_global(LAST_TASK));
    TestLookupResult result;
    run_lookup(tmap, t, result);
    ASSERT_EQ(result.count, 1);
    EXPECT_EQ(result.entries[0].entry->producer_task_id, TaskId::make_global(LAST_TASK));
}

// Filling the pool drives free_entries() to zero. No device-completion watermark
// can free it, so ensure_tensormap_capacity() must fail immediately instead of
// waiting for asynchronous reclaim that HBG does not have.
TEST_F(HbgTensorMapTest, ExhaustedPoolStaysExhausted) {
    for (int32_t i = 0; i < POOL_SIZE; i++) {
        tmap.insert(make_test_tensor(0x10000 + 0x100 * i, 64), TaskId::make_global(i % MAX_TASKS));
    }
    EXPECT_EQ(tmap.current_used(), POOL_SIZE);
    EXPECT_EQ(tmap.free_entries(), 0);
    EXPECT_EQ(tmap.valid_count(), POOL_SIZE);
}

}  // namespace

TEST(HbgTensorMapReuse, ClearsReachabilityWithoutReconstructingEntries) {
    ChipTensorMap map;
    ASSERT_TRUE(map.init(16, 64, 32));
    auto *entries = map.entry_pool.get();
    auto *entry = map.new_entry();
    entry->producer_task_id = TaskId::make_global(7);
    map.buckets[2] = entry;
    map.task_entry_heads[7] = entry;
    ASSERT_TRUE(map.init(16, 64, 32));
    EXPECT_EQ(map.entry_pool.get(), entries);
    EXPECT_EQ(map.current_used(), 0);
    EXPECT_EQ(map.next_entry_idx, 0);
    EXPECT_EQ(map.free_num, 0);
    EXPECT_EQ(map.buckets[2], nullptr);
    EXPECT_EQ(map.task_entry_heads[7], nullptr);
    // Retention, not a default-construction pass over the unused entries.
    EXPECT_EQ(entries[0].producer_task_id, TaskId::make_global(7));
    ASSERT_TRUE(map.init(32, 128, 64));
    EXPECT_EQ(map.pool_capacity(), 128);
    EXPECT_EQ(map.max_tasks, 64);
    EXPECT_EQ(map.current_used(), 0);
}

TEST(HbgTensorMapReuse, TaskCapacityChangesKeepTheEntryPool) {
    ChipTensorMap map;
    ASSERT_TRUE(map.init(16, 64, 32));
    auto *entries = map.entry_pool.get();
    auto *buckets = map.buckets.get();
    auto *free_list = map.free_entry_list.get();
    for (int capacity : {64, 8, 32, 64}) {
        ASSERT_TRUE(map.init(16, 64, capacity));
        EXPECT_EQ(map.entry_pool.get(), entries);
        ASSERT_EQ(map.buckets.get(), buckets);
        EXPECT_EQ(map.free_entry_list.get(), free_list);
        EXPECT_EQ(map.max_tasks, capacity);
        EXPECT_EQ(map.current_used(), 0);
    }
    auto *heads = map.task_entry_heads.get();
    fail_array_after = 0;
    const bool reused = map.init(16, 64, 8);
    fail_array_after = -1;
    ASSERT_TRUE(reused);
    EXPECT_EQ(map.task_entry_heads.get(), heads);
}

TEST(HbgTensorMapReuse, FailedResizePreservesTheMapAndCanBeRetried) {
    for (int failure = 0; failure < 4; ++failure) {
        ChipTensorMap map;
        ASSERT_TRUE(map.init(16, 64, 32));
        auto *entries = map.entry_pool.get();
        auto *buckets = map.buckets.get();
        auto *heads = map.task_entry_heads.get();
        auto *free_list = map.free_entry_list.get();
        auto tensor = make_test_tensor(0x1000, 64);
        map.insert(tensor, TaskId::make_global(7));
        fail_array_after = failure;
        const bool resized = map.init(32, 128, 64);
        fail_array_after = -1;
        ASSERT_FALSE(resized);
        EXPECT_EQ(map.entry_pool.get(), entries);
        ASSERT_EQ(map.buckets.get(), buckets);
        EXPECT_EQ(map.task_entry_heads.get(), heads);
        EXPECT_EQ(map.free_entry_list.get(), free_list);
        EXPECT_EQ(map.num_buckets, 16);
        EXPECT_EQ(map.pool_capacity(), 64);
        EXPECT_EQ(map.max_tasks, 32);
        TestLookupResult result;
        run_lookup(map, tensor, result);
        ASSERT_EQ(result.count, 1);
        EXPECT_EQ(result.entries[0].entry->producer_task_id, TaskId::make_global(7));
        ASSERT_TRUE(map.init(32, 128, 64));
        EXPECT_EQ(map.current_used(), 0);
        result = {};
        run_lookup(map, tensor, result);
        EXPECT_EQ(result.count, 0);
    }
}

TEST(HbgTensorMapReuse, FailedFirstAllocationLeavesAnEmptyOwnerAndCanBeRetried) {
    for (int failure = 0; failure < 4; ++failure) {
        ChipTensorMap map;
        fail_array_after = failure;
        const bool initialized = map.init(16, 64, 32);
        fail_array_after = -1;
        ASSERT_FALSE(initialized);
        EXPECT_EQ(map.buckets, nullptr);
        EXPECT_EQ(map.entry_pool, nullptr);
        EXPECT_EQ(map.free_entry_list, nullptr);
        EXPECT_EQ(map.task_entry_heads, nullptr);
        EXPECT_EQ(map.num_buckets, 0);
        EXPECT_EQ(map.pool_capacity(), 0);
        EXPECT_EQ(map.max_tasks, 0);
        ASSERT_TRUE(map.init(16, 64, 32));
        EXPECT_EQ(map.current_used(), 0);
    }
}

namespace {
OverlapStatus reference_check_overlap(const ChipTensorMapEntry &entry, const simpler::hbg::Tensor &input) {
    if (input.version > entry.version) return OverlapStatus::OTHER;
    const uint64_t in_begin = input.start_offset;
    const uint64_t in_extent = input.extent_elem();
    const uint64_t ent_begin = entry.start_offset;
    const uint64_t ent_extent = entry.effective_extent_elem();
    if (in_extent == 0 || ent_extent == 0) return OverlapStatus::NO_OVERLAP;
    const uint64_t ent_elem = get_element_size(entry.dtype);
    const uint64_t in_elem = get_element_size(input.dtype);
    if (ent_elem == 0 || in_elem == 0) return OverlapStatus::OTHER;
    if (input.dtype == entry.dtype) {
        if (in_extent <= UINT64_MAX - in_begin && ent_extent <= UINT64_MAX - ent_begin) {
            if (!(in_begin + in_extent > ent_begin && ent_begin + ent_extent > in_begin)) {
                return OverlapStatus::NO_OVERLAP;
            }
        }
    } else {
        if (in_begin <= UINT64_MAX / in_elem && ent_begin <= UINT64_MAX / ent_elem &&
            in_extent <= UINT64_MAX / in_elem && ent_extent <= UINT64_MAX / ent_elem) {
            const uint64_t in_b_begin = in_begin * in_elem;
            const uint64_t ent_b_begin = ent_begin * ent_elem;
            const uint64_t in_b_ext = in_extent * in_elem;
            const uint64_t ent_b_ext = ent_extent * ent_elem;
            if (in_b_ext <= UINT64_MAX - in_b_begin && ent_b_ext <= UINT64_MAX - ent_b_begin) {
                if (!(in_b_begin + in_b_ext > ent_b_begin && ent_b_begin + ent_b_ext > in_b_begin)) {
                    return OverlapStatus::NO_OVERLAP;
                }
            }
        }
        return OverlapStatus::OTHER;
    }
    if (input.ndims != entry.ndims || entry.ndims == 0) return OverlapStatus::OTHER;
    for (uint32_t i = 0; i < entry.ndims; ++i)
        if (input.strides[i] != entry.strides[i]) return OverlapStatus::OTHER;
    if (entry.strides[entry.ndims - 1] != 1) return OverlapStatus::OTHER;
    for (uint32_t i = 1; i < entry.ndims; ++i)
        if (entry.strides[i - 1] % entry.strides[i] != 0) return OverlapStatus::OTHER;
    uint32_t ref_shapes[MAX_TENSOR_DIMS] = {};
    for (uint32_t i = 1; i < entry.ndims; ++i)
        ref_shapes[i] = entry.strides[i - 1] / entry.strides[i];
    const uint64_t numel_storage = input.buffer.size / ent_elem;
    if (numel_storage % entry.strides[0] != 0) return OverlapStatus::OTHER;
    const uint64_t ref_shape0 = numel_storage / entry.strides[0];
    if (ref_shape0 > UINT32_MAX) return OverlapStatus::OTHER;
    ref_shapes[0] = static_cast<uint32_t>(ref_shape0);
    uint64_t in_offsets[MAX_TENSOR_DIMS] = {};
    uint64_t ent_offsets[MAX_TENSOR_DIMS] = {};
    uint64_t in_remain = input.start_offset;
    uint64_t ent_remain = entry.start_offset;
    for (uint32_t i = 0; i < entry.ndims; ++i) {
        const uint64_t st = entry.strides[i];
        in_offsets[i] = in_remain / st;
        ent_offsets[i] = ent_remain / st;
        in_remain %= st;
        ent_remain %= st;
    }
    if (in_remain != 0 || ent_remain != 0) return OverlapStatus::OTHER;
    for (uint32_t i = 0; i < entry.ndims; ++i) {
        if (in_offsets[i] > ref_shapes[i] || input.shapes[i] > ref_shapes[i] - in_offsets[i]) {
            return OverlapStatus::OTHER;
        }
        if (ent_offsets[i] > ref_shapes[i] || entry.shapes[i] > ref_shapes[i] - ent_offsets[i]) {
            return OverlapStatus::OTHER;
        }
    }
    bool contains = true;
    for (uint32_t i = 0; i < entry.ndims; ++i) {
        Segment in_seg{in_offsets[i], in_offsets[i] + input.shapes[i]};
        Segment ent_seg{ent_offsets[i], ent_offsets[i] + entry.shapes[i]};
        if (!in_seg.line_segment_intersection(ent_seg)) return OverlapStatus::NO_OVERLAP;
        if (!in_seg.contains(ent_seg)) contains = false;
    }
    return contains ? OverlapStatus::COVERED : OverlapStatus::OTHER;
}
}  // namespace

TEST(HbgTensorMapOverlap, FastPathsMatchReferenceAcross1DAndMultiDimViews) {
    const DataType dtypes[] = {DataType::INT8, DataType::FLOAT16, DataType::FLOAT32, DataType::INT64};
    for (const DataType dtype : dtypes) {
        // 1D contiguous & sliced views with exact and over-allocated buffer sizes
        const uint32_t s1[] = {32};
        auto base1 = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x4000), s1, 1, dtype, false, 0);
        for (const uint64_t pad : {0ULL, 64ULL}) {
            auto b = base1;
            b.buffer.size += pad;
            const uint32_t offs[] = {0, 4, 8, 16};
            const uint32_t lens[] = {4, 8, 16};
            for (uint32_t eo : offs) {
                for (uint32_t el : lens) {
                    if (eo + el > 32) continue;
                    const uint32_t es[] = {el};
                    const uint32_t eoff[] = {eo};
                    auto ent_t = b.view(es, eoff);
                    ChipTensorMapEntry entry{};
                    entry.copy_from_tensor(ent_t);
                    for (uint32_t io : offs) {
                        for (uint32_t il : lens) {
                            if (io + il > 32) continue;
                            const uint32_t is[] = {il};
                            const uint32_t ioff[] = {io};
                            auto in_t = b.view(is, ioff);
                            EXPECT_EQ(entry.check_overlap(in_t), reference_check_overlap(entry, in_t));
                        }
                    }
                }
            }
        }

        // 3D row-major views covering zero-offset, sub-tile, singleton-dim, and padded buffers
        const uint32_t s3[] = {4, 6, 8};
        auto base3 = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0x8000), s3, 3, dtype, false, 0);
        for (const uint64_t pad : {0ULL, 128ULL}) {
            auto b = base3;
            b.buffer.size += pad;
            const std::vector<std::pair<std::array<uint32_t, 3>, std::array<uint32_t, 3>>> views = {
                {{4, 6, 8}, {0, 0, 0}}, {{2, 3, 4}, {0, 0, 0}}, {{4, 3, 4}, {0, 0, 0}}, {{2, 3, 4}, {1, 2, 2}},
                {{2, 3, 4}, {2, 3, 4}}, {{1, 1, 4}, {0, 0, 0}}, {{1, 6, 8}, {3, 0, 0}},
            };
            for (const auto &ev : views) {
                auto ent_t = b.view(ev.first.data(), ev.second.data());
                ChipTensorMapEntry entry{};
                entry.copy_from_tensor(ent_t);
                for (const auto &iv : views) {
                    auto in_t = b.view(iv.first.data(), iv.second.data());
                    EXPECT_EQ(entry.check_overlap(in_t), reference_check_overlap(entry, in_t));
                }
            }
        }
    }
}

TEST(HbgTensorMapFastPath, ZeroDimAndLenOneNonStandardStrideMatchReferenceAndDepCompute) {
    // Empty view (shape=[0,4], stride=[4,1], buffer.size=4) must report NO_OVERLAP.
    // Singleton dim with non-standard stride (shape=[1,4], stride=[8,1], buffer.size=4) must report OTHER.
    const uint32_t s_empty[] = {0, 4};
    const uint32_t st_empty[] = {4, 1};
    auto t_empty = simpler::hbg::make_tensor_strided(
        reinterpret_cast<void *>(0x9000), s_empty, st_empty, 2, DataType::INT8, false, 0
    );
    t_empty.buffer.size = 4;
    ChipTensorMapEntry e_empty{};
    e_empty.copy_from_tensor(t_empty);
    EXPECT_EQ(e_empty.check_overlap(t_empty), OverlapStatus::NO_OVERLAP);
    EXPECT_EQ(e_empty.check_overlap(t_empty), reference_check_overlap(e_empty, t_empty));

    const uint32_t s_len1[] = {1, 4};
    const uint32_t st_len1[] = {8, 1};
    auto t_len1 = simpler::hbg::make_tensor_strided(
        reinterpret_cast<void *>(0xA000), s_len1, st_len1, 2, DataType::INT8, false, 0
    );
    t_len1.buffer.size = 4;
    ChipTensorMapEntry e_len1{};
    e_len1.copy_from_tensor(t_len1);
    EXPECT_EQ(e_len1.check_overlap(t_len1), OverlapStatus::OTHER);
    EXPECT_EQ(e_len1.check_overlap(t_len1), reference_check_overlap(e_len1, t_len1));

    // Verify INPUT fanin via dep_compute (empty view must add 0 fanin edges) and
    // INOUT entry retention (len-1 non-standard stride must NOT retire prior writer entry).
    ChipTensorMap tm;
    ASSERT_TRUE(tm.init(64, 64, 64));
    tm.insert(t_empty, TaskId::make_global(1));
    tm.insert(t_len1, TaskId::make_global(2));
    ASSERT_EQ(tm.current_used(), 2);

    // INPUT on empty [0,4]: lookup_input_fast and compute_task_fanin must produce 0 fanins.
    {
        std::vector<TaskId> deps;
        tm.lookup_input_fast(
            t_empty,
            [](TaskId) {
                return false;
            },
            [&](ChipTensorMapEntry &e) {
                deps.push_back(e.producer_task_id);
                return true;
            }
        );
        EXPECT_TRUE(deps.empty());

        TensorRef refs[1];
        refs[0] = &t_empty;
        TensorArgType tags[1] = {TensorArgType::INPUT};
        DepInputs di{1, refs, tags, 0, nullptr};
        std::vector<TaskId> dep_ids;
        EXPECT_TRUE(compute_task_fanin(di, tm, false, [&](TaskId pid) {
            dep_ids.push_back(pid);
            return true;
        }));
        EXPECT_TRUE(dep_ids.empty());
    }

    // INOUT on [1,4] stride=[8,1]: returns OTHER, emits producer 2, and retains entry in TensorMap.
    {
        TensorRef refs[1];
        refs[0] = &t_len1;
        TensorArgType tags[1] = {TensorArgType::INOUT};
        DepInputs di{1, refs, tags, 0, nullptr};
        std::vector<TaskId> dep_ids;
        EXPECT_TRUE(compute_task_fanin(di, tm, false, [&](TaskId pid) {
            dep_ids.push_back(pid);
            return true;
        }));
        ASSERT_EQ(dep_ids.size(), 1U);
        EXPECT_EQ(dep_ids[0], TaskId::make_global(2));
        EXPECT_EQ(tm.current_used(), 2);
    }

    // Direct lookup_input_fast on non-empty contiguous views + already_seen skip.
    {
        const uint32_t s1[] = {16};
        auto t_ok = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0xB000), s1, 1, DataType::FLOAT32);
        tm.insert(t_ok, TaskId::make_global(3));
        std::vector<TaskId> seen_deps;
        tm.lookup_input_fast(
            t_ok,
            [](TaskId) {
                return false;
            },
            [&](ChipTensorMapEntry &e) {
                seen_deps.push_back(e.producer_task_id);
                return true;
            }
        );
        ASSERT_EQ(seen_deps.size(), 1U);
        EXPECT_EQ(seen_deps[0], TaskId::make_global(3));

        seen_deps.clear();
        tm.lookup_input_fast(
            t_ok,
            [](TaskId pid) {
                return pid == TaskId::make_global(3);
            },
            [&](ChipTensorMapEntry &e) {
                seen_deps.push_back(e.producer_task_id);
                return true;
            }
        );
        EXPECT_TRUE(seen_deps.empty());

        // Version monotonicity must still be enforced even when already_seen skips the producer.
        const TaskId ver_prod = TaskId::make_global(4);
        auto t_v2 = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0xB800), s1, 1, DataType::FLOAT32);
        t_v2.version = 2;
        tm.insert(t_v2, ver_prod);

        auto t_v3 = t_v2;
        t_v3.version = 3;
        seen_deps.clear();
        tm.lookup_input_fast(
            t_v2,
            [](TaskId) {
                return false;
            },
            [&](ChipTensorMapEntry &e) {
                seen_deps.push_back(e.producer_task_id);
                return true;
            }
        );
        ASSERT_EQ(seen_deps.size(), 1U);
        EXPECT_EQ(seen_deps[0], ver_prod);

        seen_deps.clear();
        tm.lookup_input_fast(
            t_v2,
            [&](TaskId pid) {
                return pid == ver_prod;
            },
            [&](ChipTensorMapEntry &e) {
                seen_deps.push_back(e.producer_task_id);
                return true;
            }
        );
        EXPECT_TRUE(seen_deps.empty());

        seen_deps.clear();
        tm.lookup_input_fast(
            t_v3,
            [&](TaskId pid) {
                return pid == ver_prod;
            },
            [&](ChipTensorMapEntry &e) {
                seen_deps.push_back(e.producer_task_id);
                return true;
            }
        );
        EXPECT_TRUE(seen_deps.empty());

#ifndef NDEBUG
        auto t_v1 = t_v2;
        t_v1.version = 1;
        EXPECT_THROW(
            tm.lookup_input_fast(
                t_v1,
                [&](TaskId pid) {
                    return pid == ver_prod;
                },
                [](ChipTensorMapEntry &) {
                    return true;
                }
            ),
            AssertionError
        );
#endif
    }

#if SIMPLER_TENSORMAP_PROFILING
    // Verify Level-4 TensorMap profiling counts match with dep-graph recording off vs on.
    {
        const uint32_t s1[] = {8};
        auto t_prof = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0xC000), s1, 1, DataType::FLOAT32);
        tm.insert(t_prof, TaskId::make_global(5));
        TensorRef refs[1];
        refs[0] = &t_prof;
        TensorArgType tags[1] = {TensorArgType::INPUT};
        DepInputs di{1, refs, tags, 0, nullptr};

        // chip_tensormap_get_profiling() reads and resets the global counters.
        (void)chip_tensormap_get_profiling();
        EXPECT_TRUE(compute_task_fanin(di, tm, false, [](TaskId) {
            return true;
        }));
        const auto prof_plain = chip_tensormap_get_profiling();
        EXPECT_EQ(prof_plain.lookup_count, 1ULL);
        EXPECT_EQ(prof_plain.overlap_hits, 1ULL);
        EXPECT_GE(prof_plain.lookup_chain_total, 1ULL);

        struct DummyAnnotate {
            void creator(int32_t, const simpler::hbg::Tensor &, TaskId) const {}
            void tensormap(int32_t, const simpler::hbg::Tensor &, const ChipTensorMapEntry &, OverlapStatus) const {}
        };
        EXPECT_TRUE(compute_task_fanin(
            di, tm, false,
            [](TaskId) {
                return true;
            },
            DummyAnnotate{}
        ));
        const auto prof_annotated = chip_tensormap_get_profiling();
        EXPECT_EQ(prof_plain.lookup_count, prof_annotated.lookup_count);
        EXPECT_EQ(prof_plain.overlap_hits, prof_annotated.overlap_hits);
        EXPECT_EQ(prof_plain.lookup_chain_total, prof_annotated.lookup_chain_total);
    }
#endif
}

TEST(HbgTensorMapReuse, SparseResetClearsAllBucketsAndHighTaskHeadsAfterFreeListReuse) {
    ChipTensorMap map;
    // dense_slots = 1024 + 256 = 1280 >= 1024; sparse threshold = 1280 / 4 = 320.
    ASSERT_TRUE(map.init(1024, 256, 256));

    // Populate multiple buckets and task IDs above 64, including multi-entry task
    // chains and bucket collisions.
    const int32_t task_ids[] = {0, 17, 63, 64, 65, 128, 199, 255};
    for (int32_t i = 0; i < 8; ++i) {
        const uint64_t addr = 0x100000ULL + static_cast<uint64_t>(i) * 0x1000ULL;
        map.insert(make_test_tensor(addr, 64), TaskId::make_global(task_ids[i]));
        // Second entry in the same bucket and on a high task chain.
        map.insert(make_test_tensor(addr, 32), TaskId::make_global(200 + i));
    }
    ASSERT_EQ(map.current_used(), 16);
    ASSERT_EQ(map.next_entry_idx, 16);
    ASSERT_EQ(map.free_num, 0);

    // Remove a subset (including a sole high-task entry and bucket heads) to populate free_entry_list.
    ASSERT_NE(map.task_entry_heads[255], nullptr);
    map.remove_entry(*map.task_entry_heads[255]);
    ASSERT_NE(map.task_entry_heads[199], nullptr);
    map.remove_entry(*map.task_entry_heads[199]);
    ASSERT_NE(map.task_entry_heads[203], nullptr);
    map.remove_entry(*map.task_entry_heads[203]);
    ASSERT_NE(map.task_entry_heads[65], nullptr);
    map.remove_entry(*map.task_entry_heads[65]);
    ASSERT_EQ(map.free_num, 4);
    ASSERT_EQ(map.current_used(), 12);

    // Re-insert from the free list into fresh buckets and high task IDs (>64).
    map.insert(make_test_tensor(0x300000ULL, 64), TaskId::make_global(70));
    map.insert(make_test_tensor(0x305000ULL, 64), TaskId::make_global(250));
    ASSERT_EQ(map.free_num, 2);
    ASSERT_EQ(map.next_entry_idx, 16);
    ASSERT_LT(map.next_entry_idx, (map.num_buckets + map.task_entry_capacity) / 4);

    // Re-init with smaller max_tasks=64 keeps storage and triggers sparse reset().
    ASSERT_TRUE(map.init(1024, 256, 64));
    EXPECT_EQ(map.max_tasks, 64);
    EXPECT_EQ(map.task_entry_capacity, 256);
    EXPECT_EQ(map.current_used(), 0);
    EXPECT_EQ(map.next_entry_idx, 0);
    EXPECT_EQ(map.free_num, 0);
    for (int32_t b = 0; b < 1024; ++b) {
        EXPECT_EQ(map.buckets[b], nullptr) << "bucket " << b;
    }
    for (int32_t t = 0; t < 256; ++t) {
        EXPECT_EQ(map.task_entry_heads[t], nullptr) << "task head " << t;
    }

    // Map remains cleanly usable after sparse reset.
    auto fresh = make_test_tensor(0x100000ULL, 64);
    TestLookupResult empty_lookup;
    run_lookup(map, fresh, empty_lookup);
    EXPECT_EQ(empty_lookup.count, 0);

    map.insert(fresh, TaskId::make_global(12));
    TestLookupResult after_insert;
    run_lookup(map, fresh, after_insert);
    ASSERT_EQ(after_insert.count, 1);
    EXPECT_EQ(after_insert.entries[0].entry->producer_task_id, TaskId::make_global(12));
}

TEST(HbgTensorMapOverlap, MixedDtypeByteRangeOverlapAndDisjoint) {
    const uint32_t fp32_base_shape[] = {8};
    const uint32_t int8_base_shape[] = {32};
    auto fp32_base = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(0xD000), fp32_base_shape, 1, DataType::FLOAT32, false, 0
    );
    auto int8_base = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(0xD000), int8_base_shape, 1, DataType::INT8, false, 0
    );

    // FP32 [0, 4) elems -> bytes [0, 16).
    const uint32_t fp32_s[] = {4};
    const uint32_t fp32_o[] = {0};
    auto fp32_view = fp32_base.view(fp32_s, fp32_o);

    // INT8 [4, 8) elems -> bytes [4, 8): disjoint in element index space, overlaps in bytes!
    const uint32_t int8_overlap_s[] = {4};
    const uint32_t int8_overlap_o[] = {4};
    auto int8_overlap = int8_base.view(int8_overlap_s, int8_overlap_o);

    // INT8 [16, 20) elems -> bytes [16, 20): disjoint in bytes.
    const uint32_t int8_disjoint_s[] = {4};
    const uint32_t int8_disjoint_o[] = {16};
    auto int8_disjoint = int8_base.view(int8_disjoint_s, int8_disjoint_o);

    ChipTensorMapEntry fp32_entry{};
    fp32_entry.copy_from_tensor(fp32_view);
    EXPECT_EQ(fp32_entry.check_overlap(int8_overlap), OverlapStatus::OTHER);
    EXPECT_EQ(fp32_entry.check_overlap(int8_overlap), reference_check_overlap(fp32_entry, int8_overlap));
    EXPECT_EQ(fp32_entry.check_overlap(int8_disjoint), OverlapStatus::NO_OVERLAP);
    EXPECT_EQ(fp32_entry.check_overlap(int8_disjoint), reference_check_overlap(fp32_entry, int8_disjoint));

    // Symmetric direction: INT8 producer vs FP32 consumer.
    ChipTensorMapEntry int8_entry{};
    int8_entry.copy_from_tensor(int8_overlap);
    EXPECT_EQ(int8_entry.check_overlap(fp32_view), OverlapStatus::OTHER);
    EXPECT_EQ(int8_entry.check_overlap(fp32_view), reference_check_overlap(int8_entry, fp32_view));

    ChipTensorMapEntry int8_disjoint_entry{};
    int8_disjoint_entry.copy_from_tensor(int8_disjoint);
    EXPECT_EQ(int8_disjoint_entry.check_overlap(fp32_view), OverlapStatus::NO_OVERLAP);
    EXPECT_EQ(int8_disjoint_entry.check_overlap(fp32_view), reference_check_overlap(int8_disjoint_entry, fp32_view));

    // Unknown dtype fails safe to OTHER instead of falsely reporting NO_OVERLAP.
    auto unknown_view = int8_disjoint;
    unknown_view.dtype = DataType::DATA_TYPE_NUM;
    EXPECT_EQ(fp32_entry.check_overlap(unknown_view), OverlapStatus::OTHER);
    EXPECT_EQ(fp32_entry.check_overlap(unknown_view), reference_check_overlap(fp32_entry, unknown_view));

    // Byte-end overflow at 2^64 must fail safe to OTHER rather than saturating to a false NO_OVERLAP.
    const uint32_t single_s[] = {1};
    const uint32_t pair_s[] = {2};
    auto fp32_end = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(0xD100), pair_s, 1, DataType::FLOAT32, false, 0
    );
    fp32_end.start_offset = UINT64_MAX / 4ULL;  // bytes [2^64 - 4, 2^64 + 4)
    auto int8_end = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(0xD100), single_s, 1, DataType::INT8, false, 0
    );
    int8_end.start_offset = UINT64_MAX;  // bytes [2^64 - 1, 2^64)
    ChipTensorMapEntry fp32_end_entry{};
    fp32_end_entry.copy_from_tensor(fp32_end);
    EXPECT_EQ(fp32_end_entry.check_overlap(int8_end), OverlapStatus::OTHER);
    EXPECT_EQ(fp32_end_entry.check_overlap(int8_end), reference_check_overlap(fp32_end_entry, int8_end));
    ChipTensorMapEntry int8_end_entry{};
    int8_end_entry.copy_from_tensor(int8_end);
    EXPECT_EQ(int8_end_entry.check_overlap(fp32_end), OverlapStatus::OTHER);
    EXPECT_EQ(int8_end_entry.check_overlap(fp32_end), reference_check_overlap(int8_end_entry, fp32_end));
}

TEST(HbgTensorMapOverlap, EmptyStridedViewHasZeroExtentAndNoOverlap) {
    // Non-standard stride on an empty view must still produce extent_elem_cache == 0 and is_contiguous == true.
    const uint32_t s_empty[] = {0, 4};
    const uint32_t st_empty[] = {8, 1};
    auto t_empty = simpler::hbg::make_tensor_strided(
        reinterpret_cast<void *>(0xE000), s_empty, st_empty, 2, DataType::FLOAT32, false, 0
    );
    EXPECT_TRUE(t_empty.is_contiguous);
    EXPECT_EQ(t_empty.extent_elem_cache, 0ULL);
    EXPECT_EQ(t_empty.extent_elem(), 0ULL);

    auto t_transposed = t_empty.transpose(0, 1);
    EXPECT_TRUE(t_transposed.is_contiguous);
    EXPECT_EQ(t_transposed.extent_elem_cache, 0ULL);

    const uint32_t s_live[] = {2, 4};
    auto t_live = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(0xE000), s_live, 2, DataType::FLOAT32, false, 0
    );
    ChipTensorMapEntry e_empty{};
    e_empty.copy_from_tensor(t_empty);
    EXPECT_EQ(e_empty.check_overlap(t_live), OverlapStatus::NO_OVERLAP);
    EXPECT_EQ(e_empty.check_overlap(t_empty), OverlapStatus::NO_OVERLAP);

    ChipTensorMapEntry e_live{};
    e_live.copy_from_tensor(t_live);
    EXPECT_EQ(e_live.check_overlap(t_empty), OverlapStatus::NO_OVERLAP);
}

TEST(HbgTensorMapOverlap, LargeStorageAndOffsetDoNotTruncateUint32) {
    // 1D storage > UINT32_MAX elements must fall back conservatively to OTHER rather than truncating ref0.
    const uint32_t s1[] = {4};
    auto t1 = simpler::hbg::make_tensor_external(reinterpret_cast<void *>(0xF000), s1, 1, DataType::INT8, false, 0);
    t1.buffer.size = (static_cast<uint64_t>(UINT32_MAX) + 16ULL);
    t1.start_offset = static_cast<uint64_t>(UINT32_MAX) + 2ULL;
    auto t1_in = t1;
    t1_in.start_offset = static_cast<uint64_t>(UINT32_MAX) + 2ULL;
    ChipTensorMapEntry e1{};
    e1.copy_from_tensor(t1);
    EXPECT_EQ(e1.check_overlap(t1_in), OverlapStatus::OTHER);
    EXPECT_EQ(e1.check_overlap(t1_in), reference_check_overlap(e1, t1_in));

    // 2D storage with ref_shape0 > UINT32_MAX must also return OTHER rather than truncating ref_shapes[0].
    const uint32_t s2[] = {2, 4};
    const uint32_t st2[] = {4, 1};
    auto t2 = simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(0xF100), s2, st2, 2, DataType::INT8, false, 0);
    t2.buffer.size = (static_cast<uint64_t>(UINT32_MAX) + 4ULL) * 4ULL;
    t2.start_offset = 4ULL;
    ChipTensorMapEntry e2{};
    e2.copy_from_tensor(t2);
    EXPECT_EQ(e2.check_overlap(t2), OverlapStatus::OTHER);
    EXPECT_EQ(e2.check_overlap(t2), reference_check_overlap(e2, t2));
}
