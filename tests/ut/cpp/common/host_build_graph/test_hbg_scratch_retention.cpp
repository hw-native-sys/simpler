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
 * Host scratch retention across binds, on both architectures.
 *
 * A bind hands the orchestrator the storage a previous bind left behind and
 * reconstructs every per-run field. These cases pin the pieces of that
 * contract a poisoned or repeated bind depends on: reinitialization reuses the
 * map and epoch arrays without carrying run state, the packed-output layout
 * writes only OUTPUT positions, a failed submission leaves nothing a successor
 * graph can resolve against, and the storage itself outlives the run that
 * owned it.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <vector>

#include "graph_execution.h"
#include "graph_host_state.h"
#include "graph_recording.h"
#include "graph_submit.h"
#include "utils/device_arena.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/orchestrator_internal.h"
#include "host_build_graph/shared_memory.h"
#include "host_build_graph/task_id.h"
#include "support/shared_memory_fixture.h"

namespace {
// Only nothrow array allocations in this executable participate. The counter
// is disarmed immediately after the targeted call so gtest never trips on it.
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

class HbgScratchRetentionTest : public ::testing::Test {
protected:
    DeviceArena sm_arena;
    SharedMemoryHandle *sm_handle = nullptr;
    OrchestratorState orch{};
    std::vector<char> gm_heap;

    void SetUp() override {
        sm_handle = simpler::ut::make_shared_memory(sm_arena, CHIP_DEFAULT_GRAPH_TASKS);
        ASSERT_NE(sm_handle, nullptr);
        gm_heap.resize(4096);

        ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), 4096, CHIP_DEFAULT_GRAPH_TASKS));
    }

    void TearDown() override { sm_arena.release(); }
};

TEST_F(HbgScratchRetentionTest, ReinitializationRetainsStorageButDropsRunState) {
    auto *entries = orch.tensor_map.entry_pool.get();
    auto *seen = orch.fanin_seen_epoch.get();
    orch.fatal_code.store(SIMPLER_ERROR_INVALID_ARGS);
    orch.tensor_pool_cursor = 17;
    orch.fanin_seen_epoch[7] = 99;
    orch.fanin_seen_current_epoch = 99;
    orch.inline_completed_tasks = 12;
    orch.scope_stack_top = 3;
    ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), 4096, CHIP_DEFAULT_GRAPH_TASKS));
    EXPECT_EQ(orch.tensor_map.entry_pool.get(), entries);
    EXPECT_EQ(orch.fanin_seen_epoch.get(), seen);
    EXPECT_FALSE(orch.is_fatal());
    EXPECT_EQ(orch.tensor_pool_cursor, 0);
    EXPECT_EQ(orch.fanin_seen_current_epoch, 100u);
    EXPECT_NE(orch.fanin_seen_epoch[7], orch.fanin_seen_current_epoch);
    // Epoch wraparound clears the entire retained table and restarts from 1.
    orch.fanin_seen_current_epoch = UINT32_MAX;
    ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), 4096, CHIP_DEFAULT_GRAPH_TASKS));
    EXPECT_EQ(orch.fanin_seen_epoch[7], 0u);
    EXPECT_EQ(orch.fanin_seen_current_epoch, 1u);
    EXPECT_EQ(orch.inline_completed_tasks, 0);
    EXPECT_EQ(orch.scope_stack_top, -1);
    ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), 4096, 128));
    EXPECT_EQ(orch.tensor_map.max_tasks, 128);
    EXPECT_EQ(orch.fanin_seen_epoch.get(), seen);
    ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), 4096, CHIP_DEFAULT_GRAPH_TASKS));
    EXPECT_EQ(orch.tensor_map.max_tasks, CHIP_DEFAULT_GRAPH_TASKS);
    EXPECT_EQ(orch.tensor_map.current_used(), 0);
}

TEST_F(HbgScratchRetentionTest, OutputLayoutInitializesOnlyCreatedOutputPositions) {
    uint32_t shape[] = {16};
    auto input = simpler::hbg::make_tensor_external(gm_heap.data(), shape, 1, DataType::FLOAT32);
    TensorCreateInfo created(shape, 1, DataType::FLOAT32);
    CoreTaskArgs args;
    args.add_input(input);
    args.add_output(created);
    args.add_input(input);
    args.add_output(created);
    OutputLayout layout;
    constexpr uint64_t poison = 0xA5A5A5A5A5A5A5A5ULL;
    std::fill_n(layout.offsets.data(), MAX_TENSOR_ARGS, poison);
    std::fill_n(layout.buffer_sizes.data(), MAX_TENSOR_ARGS, poison);
    layout.total_output_size = poison;
    ASSERT_TRUE(calculate_output_layout(args, layout));
    const uint64_t bytes = CHIP_ALIGN_UP(created.buffer_size_bytes(), PACKED_OUTPUT_ALIGN);
    EXPECT_EQ(layout.offsets[1], 0u);
    EXPECT_EQ(layout.offsets[3], bytes);
    EXPECT_EQ(layout.buffer_sizes[1], bytes);
    EXPECT_EQ(layout.buffer_sizes[3], bytes);
    EXPECT_EQ(layout.total_output_size, 2 * bytes);
    EXPECT_EQ(layout.offsets[0], poison);
    EXPECT_EQ(layout.buffer_sizes[2], poison);
    CoreTaskArgs no_outputs;
    no_outputs.add_input(input);
    ASSERT_TRUE(calculate_output_layout(no_outputs, layout));
    EXPECT_EQ(layout.total_output_size, 0);
}

TEST_F(HbgScratchRetentionTest, FailedSubmissionDoesNotContaminateTheNextGraph) {
    auto *entries = orch.tensor_map.entry_pool.get();
    auto *seen = orch.fanin_seen_epoch.get();
    uint32_t shape[] = {16};
    auto tensor = simpler::hbg::make_tensor_external(gm_heap.data(), shape, 1, DataType::FLOAT32);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    CoreTaskArgs output_args;
    output_args.add_inout(tensor);

    // Repeat real failures after a producer has populated the map. Each new
    // graph reuses the same heap addresses and task ids, exposing stale edges.
    for (int round = 0; round < 8; ++round) {
        orch.begin_scope();
        const auto root = orch.submit_task(kernels, output_args);
        ASSERT_TRUE(root.task_id().is_valid());
        EXPECT_EQ(root.task_id().local_id(), 0);
        EXPECT_GT(orch.tensor_map.current_used(), 0);
        const auto &payload = sm_handle->header->tasks.storage_at(0).payload;
        EXPECT_EQ(payload.fanin_count, 0);

        TaskId invalid_dep{};
        CoreTaskArgs bad_args;
        bad_args.set_dependencies(&invalid_dep, 1);
        orch.submit_dummy_task(bad_args);
        ASSERT_TRUE(orch.is_fatal());
        EXPECT_EQ(orch.fatal_code.load(), SIMPLER_ERROR_INVALID_ARGS);

        ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), gm_heap.size(), CHIP_DEFAULT_GRAPH_TASKS));
        EXPECT_EQ(orch.tensor_map.entry_pool.get(), entries);
        EXPECT_EQ(orch.fanin_seen_epoch.get(), seen);
        EXPECT_FALSE(orch.is_fatal());
        EXPECT_EQ(orch.task_allocator.active_count(), 0);
        EXPECT_EQ(orch.tensor_map.current_used(), 0);
        EXPECT_EQ(orch.ready_queue_populations.dummy, 0u);
        for (int i = 0; i < NUM_RESOURCE_SHAPES; ++i) {
            EXPECT_EQ(orch.ready_queue_populations.ready[i], 0u);
            EXPECT_EQ(orch.ready_queue_populations.ready_sync[i], 0u);
        }
    }
    orch.begin_scope();
    ASSERT_TRUE(orch.submit_task(kernels, output_args).task_id().is_valid());
    orch.end_scope();
    EXPECT_FALSE(orch.is_fatal());
    EXPECT_EQ(orch.task_allocator.active_count(), 1);
}

TEST_F(HbgScratchRetentionTest, StorageOutlivesTheRunWithoutRetainingItsState) {
    OrchestrationScratch storage;
    auto *entries = orch.tensor_map.entry_pool.get();
    auto *seen = orch.fanin_seen_epoch.get();
    orch.fatal_code.store(SIMPLER_ERROR_INVALID_ARGS);
    orch.tensor_pool_cursor = 17;
    orch.scope_stack_top = 2;
    storage.swap_storage(orch);
    EXPECT_EQ(orch.tensor_map.entry_pool, nullptr);
    EXPECT_EQ(orch.fanin_seen_epoch, nullptr);
    OrchestratorState next{};
    storage.swap_storage(next);
    ASSERT_TRUE(next.init(sm_handle->sm_base, gm_heap.data(), gm_heap.size(), CHIP_DEFAULT_GRAPH_TASKS));
    EXPECT_EQ(next.tensor_map.entry_pool.get(), entries);
    EXPECT_EQ(next.fanin_seen_epoch.get(), seen);
    EXPECT_FALSE(next.is_fatal());
    EXPECT_EQ(next.tensor_pool_cursor, 0);
    EXPECT_EQ(next.scope_stack_top, -1);
    EXPECT_EQ(next.graph_host_state, nullptr);
    storage.swap_storage(next);
    EXPECT_EQ(next.tensor_map.entry_pool, nullptr);
}

TEST_F(HbgScratchRetentionTest, LowDimAnd2Pow32ReshapeMetadataPreservedOnSubmit) {
    // Low-dim uninitialized-tail TensorData copy contract (valid dims only) + 2^32 reshape extent.
    simpler::hbg::Tensor low_dim;
    std::memset(&low_dim, 0xA5, sizeof(low_dim));
    const uint32_t s1[] = {8};
    low_dim.init_external(gm_heap.data(), 32, s1, 1, DataType::FLOAT32, 0);

    // Empty view with a non-zero leading dim before the zero dim must not dereference
    // view_offsets even when passed nullptr.
    simpler::hbg::Tensor two_d;
    const uint32_t s2[] = {4, 2};
    two_d.init_external(gm_heap.data(), 32, s2, 2, DataType::FLOAT32, 0);
    const uint32_t empty_shape[] = {4, 0};
    const auto empty_view = two_d.view(empty_shape, nullptr);
    EXPECT_EQ(empty_view.extent_elem_cache, 0ULL);
    EXPECT_TRUE(empty_view.is_contiguous);

    const uint32_t big_init[] = {16, 16, 16, 1024, 1024};
    simpler::hbg::Tensor big_base;
    big_base.init_external(reinterpret_cast<void *>(0x100000000ULL), uint64_t{1} << 32, big_init, 5, DataType::INT8, 0);
    const uint32_t big_reshaped_shape[] = {32, 8, 16, 1024, 1024};
    auto big_reshaped = big_base.reshape(big_reshaped_shape, 5);
    EXPECT_EQ(big_reshaped.extent_elem_cache, uint64_t{1} << 32);
    EXPECT_EQ(big_reshaped.numel(), uint64_t{1} << 32);

    orch.begin_scope();
    CoreTaskArgs args;
    args.add_input(low_dim);
    args.add_input(big_reshaped);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    const auto submitted = orch.submit_task(kernels, args);
    ASSERT_TRUE(submitted.task_id().is_valid());
    orch.end_scope();

    const auto &payload = sm_handle->header->tasks.storage_at(submitted.task_id().local_id()).payload;
    ASSERT_EQ(payload.tensor_count, 2);
    EXPECT_EQ(payload.tensor_data()[0].ndims, 1U);
    EXPECT_EQ(payload.tensor_data()[0].shapes[0], 8U);
    EXPECT_EQ(payload.tensor_data()[0].extent_elem_cache, 8ULL);
    EXPECT_EQ(payload.tensor_data()[1].ndims, 5U);
    EXPECT_EQ(payload.tensor_data()[1].shapes[0], 32U);
    EXPECT_EQ(payload.tensor_data()[1].shapes[1], 8U);
    EXPECT_EQ(payload.tensor_data()[1].extent_elem_cache, uint64_t{1} << 32);
    EXPECT_EQ(payload.tensor_data()[1].numel(), uint64_t{1} << 32);
}

TEST_F(HbgScratchRetentionTest, LowDimAnd2Pow32ReshapeMetadataPreservedInGraphRecording) {
    // Verify Graph recording and image packing preserve low-dim metadata
    // (with clean packed tail) and 2^32 reshaped extent identically to direct submit.
    std::vector<std::byte> graph_staging(256 * 1024, std::byte{0});
    GraphImageArena arena{};
    arena.base = graph_staging.data();
    arena.capacity = graph_staging.size();
    arena.object_prefix_bytes = sizeof(GraphImageHeader);
    arena.object_align = GRAPH_IMAGE_OBJECT_ALIGN;
    GraphHostStatePtr graph_state = make_graph_host_state(arena);
    ASSERT_NE(graph_state, nullptr);
    orch.graph_host_state = graph_state.get();

    simpler::hbg::Tensor low_dim;
    std::memset(&low_dim, 0xA5, sizeof(low_dim));
    const uint32_t s1[] = {8};
    low_dim.init_external(gm_heap.data(), 32, s1, 1, DataType::FLOAT32, 0);

    const uint32_t big_init[] = {16, 16, 16, 1024, 1024};
    simpler::hbg::Tensor big_base;
    big_base.init_external(reinterpret_cast<void *>(0x100000000ULL), uint64_t{1} << 32, big_init, 5, DataType::INT8, 0);

    orch.begin_scope();
    GraphTaskArgs boundary_args;
    boundary_args.add_input(low_dim);
    boundary_args.add_input(big_base);
    const auto graph = orch.graph_begin(0x52455348ULL, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_NE(graph.recording_handle, nullptr);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));

    const simpler::hbg::Tensor &rec_low_dim = graph.params->tensor(0).ref();
    const uint32_t big_reshaped_shape[] = {32, 8, 16, 1024, 1024};
    const auto rec_big_reshaped = graph.params->tensor(1).ref().reshape(big_reshaped_shape, 5);
    EXPECT_EQ(rec_big_reshaped.extent_elem_cache, uint64_t{1} << 32);

    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    CoreTaskArgs task_args;
    task_args.add_input(rec_low_dim);
    task_args.add_input(rec_big_reshaped);
    const auto sub_res = orch.submit_task(kernels, task_args);
    ASSERT_TRUE(sub_res.task_id().is_valid());
    EXPECT_EQ(sub_res.task_id().space(), TaskId::Space::SUB_TASK);

    const auto *recording = active_graph_recording(&orch);
    ASSERT_NE(recording, nullptr);
    const auto layout = graph_layout_image(*recording);
    ASSERT_TRUE(layout.has_value());
    ASSERT_EQ(layout->tensor_arg_count, 2U);

    std::vector<std::byte> packed_storage(layout->total_bytes + GRAPH_IMAGE_OBJECT_ALIGN, std::byte{0x5A});
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(packed_storage.data());
    const uintptr_t aligned_addr =
        (raw_addr + GRAPH_IMAGE_OBJECT_ALIGN - 1) & ~static_cast<uintptr_t>(GRAPH_IMAGE_OBJECT_ALIGN - 1);
    auto *packed = reinterpret_cast<std::byte *>(aligned_addr);
    ASSERT_TRUE(graph_pack_image(*recording, *layout, packed));
    ASSERT_TRUE(orch.graph_end());
    orch.end_scope();
    orch.graph_host_state = nullptr;

    const auto *packed_tensors = reinterpret_cast<const simpler::hbg::TensorData *>(packed + layout->off_tensors);
    EXPECT_EQ(packed_tensors[0].ndims, 1U);
    EXPECT_EQ(packed_tensors[0].shapes[0], 8U);
    EXPECT_EQ(packed_tensors[0].strides[0], 1U);
    EXPECT_EQ(packed_tensors[0].extent_elem_cache, 8ULL);
    for (uint32_t d = 1; d < MAX_TENSOR_DIMS; ++d) {
        EXPECT_EQ(packed_tensors[0].shapes[d], 0U);
        EXPECT_EQ(packed_tensors[0].strides[d], 0U);
    }

    EXPECT_EQ(packed_tensors[1].ndims, 5U);
    EXPECT_EQ(packed_tensors[1].shapes[0], 32U);
    EXPECT_EQ(packed_tensors[1].shapes[1], 8U);
    EXPECT_EQ(packed_tensors[1].shapes[2], 16U);
    EXPECT_EQ(packed_tensors[1].shapes[3], 1024U);
    EXPECT_EQ(packed_tensors[1].shapes[4], 1024U);
    EXPECT_EQ(packed_tensors[1].extent_elem_cache, uint64_t{1} << 32);
}

TEST_F(HbgScratchRetentionTest, FailedFaninSeenGrowthPreservesRetainedEpoch) {
    // If growing fanin_seen_epoch fails during init(), the previously retained
    // table and epoch must survive so a subsequent smaller init() advances past
    // existing marks rather than resetting the epoch and dropping dependencies.
    // Keep the growth target strictly within the fixture mirror's capacity so
    // mirror pool offset calculation stays in bounds.
    constexpr uint64_t kSmallCap = 1024;
    constexpr uint64_t kGrowCap = kSmallCap * 2;
    static_assert(kGrowCap <= CHIP_DEFAULT_GRAPH_TASKS, "growth target must fit in allocated mirror");

    OrchestratorState local_orch{};
    ASSERT_TRUE(local_orch.init(sm_handle->sm_base, gm_heap.data(), gm_heap.size(), kSmallCap));
    auto *orig_seen = local_orch.fanin_seen_epoch.get();
    const size_t orig_cap = local_orch.fanin_seen_capacity;
    ASSERT_NE(orig_seen, nullptr);
    ASSERT_EQ(orig_cap, static_cast<size_t>(kSmallCap));

    // Seed an epoch mark at slot 0 matching the epoch a consumer would hit if a
    // failed growth mistakenly reset fanin_seen_current_epoch back to 1 (init->2,
    // producer->3, consumer->4).
    local_orch.fanin_seen_current_epoch = 4u;
    local_orch.fanin_seen_epoch[0] = 4u;
    local_orch.fanin_seen_epoch[7] = 4u;

    fail_array_after = 0;
    const bool grown = local_orch.init(sm_handle->sm_base, gm_heap.data(), gm_heap.size(), kGrowCap);
    fail_array_after = -1;
    ASSERT_FALSE(grown);
    EXPECT_EQ(local_orch.fanin_seen_epoch.get(), orig_seen);
    EXPECT_EQ(local_orch.fanin_seen_capacity, orig_cap);
    EXPECT_EQ(local_orch.fanin_seen_current_epoch, 4u);

    // Subsequent init() at small capacity reuses the retained table and advances epoch past 4.
    ASSERT_TRUE(local_orch.init(sm_handle->sm_base, gm_heap.data(), gm_heap.size(), kSmallCap));
    EXPECT_EQ(local_orch.fanin_seen_epoch.get(), orig_seen);
    EXPECT_EQ(local_orch.fanin_seen_capacity, orig_cap);
    EXPECT_EQ(local_orch.fanin_seen_current_epoch, 5u);
    EXPECT_NE(local_orch.fanin_seen_epoch[0], local_orch.fanin_seen_current_epoch);
    EXPECT_NE(local_orch.fanin_seen_epoch[7], local_orch.fanin_seen_current_epoch);

    // End-to-end check: producer 0 -> consumer must NOT treat the stale mark in
    // fanin_seen_epoch[0] == 4 as already seen.
    uint32_t shape[] = {16};
    auto tensor = simpler::hbg::make_tensor_external(gm_heap.data(), shape, 1, DataType::FLOAT32);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    local_orch.begin_scope();
    CoreTaskArgs prod_args;
    prod_args.add_inout(tensor);
    const auto prod = local_orch.submit_task(kernels, prod_args);
    ASSERT_TRUE(prod.task_id().is_valid());
    ASSERT_EQ(prod.task_id().local_id(), 0);

    CoreTaskArgs cons_args;
    cons_args.add_input(tensor);
    const auto cons = local_orch.submit_task(kernels, cons_args);
    ASSERT_TRUE(cons.task_id().is_valid());
    local_orch.end_scope();

    const auto &payload = sm_handle->header->tasks.storage_at(cons.task_id().local_id()).payload;
    ASSERT_EQ(payload.fanin_count, 1);
    EXPECT_EQ(payload.fanin_data()[0], 0);
}

TEST_F(HbgScratchRetentionTest, FullFaninRowAcceptsDuplicateProducerAndRejects129thDistinct) {
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    uint32_t shape[] = {16};
    auto t_prod0 = simpler::hbg::make_tensor_external(gm_heap.data(), shape, 1, DataType::FLOAT32);
    auto t_prod128 = simpler::hbg::make_tensor_external(gm_heap.data() + 256, shape, 1, DataType::FLOAT32);
    TensorCreateInfo created0(shape, 1, DataType::FLOAT32);

    orch.begin_scope();
    std::vector<TaskId> producers;
    producers.reserve(CHIP_MAX_FANIN + 1);
    TaskOutputTensors prod0_outputs;
    for (int i = 0; i < CHIP_MAX_FANIN + 1; ++i) {
        CoreTaskArgs p_args;
        if (i == 0) {
            p_args.add_inout(t_prod0);
            p_args.add_output(created0);
            prod0_outputs = orch.submit_task(kernels, p_args);
            ASSERT_TRUE(prod0_outputs.task_id().is_valid());
            producers.push_back(prod0_outputs.task_id());
        } else if (i == CHIP_MAX_FANIN) {
            p_args.add_inout(t_prod128);
            const auto res = orch.submit_task(kernels, p_args);
            ASSERT_TRUE(res.task_id().is_valid());
            producers.push_back(res.task_id());
        } else {
            const auto res = orch.submit_task(kernels, p_args);
            ASSERT_TRUE(res.task_id().is_valid());
            producers.push_back(res.task_id());
        }
    }

    // 128 distinct explicit producers + duplicate producer[0] arriving through BOTH
    // TensorMap lookup_input_fast (already_seen) and creator retention (runtime_emit)
    // must succeed with fanin_count == 128.
    {
        CoreTaskArgs ok_args;
        ok_args.set_dependencies(producers.data(), CHIP_MAX_FANIN);
        ok_args.add_input(t_prod0);
        ok_args.add_input(prod0_outputs.get_ref(0));
        const auto res = orch.submit_task(kernels, ok_args);
        ASSERT_TRUE(res.task_id().is_valid());
        EXPECT_FALSE(orch.is_fatal());
        EXPECT_EQ(sm_handle->header->tasks.storage_at(res.task_id().local_id()).payload.fanin_count, CHIP_MAX_FANIN);
    }

    // 128 distinct explicit producers + 129th distinct producer arriving through
    // compute_task_fanin (lookup_input_fast -> runtime_emit -> append_fanin_or_fail)
    // must fail with SIMPLER_ERROR_FANIN_CAPACITY_EXCEEDED without marking fanin_seen.
    {
        CoreTaskArgs bad_args;
        bad_args.set_dependencies(producers.data(), CHIP_MAX_FANIN);
        bad_args.add_input(t_prod128);
        (void)orch.submit_task(kernels, bad_args);
        EXPECT_TRUE(orch.is_fatal());
        EXPECT_EQ(orch.fatal_code.load(), SIMPLER_ERROR_FANIN_CAPACITY_EXCEEDED);
        EXPECT_NE(orch.fanin_seen_epoch[producers[CHIP_MAX_FANIN].local_id()], orch.fanin_seen_current_epoch);
    }
}
