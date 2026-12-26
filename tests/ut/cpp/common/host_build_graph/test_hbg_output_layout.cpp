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
 * Packed-output layout totals: the sum of a task's 1024B-aligned outputs is the
 * size of its packed region, so it must keep its full value past 2 GiB. A
 * wrapped total (negative, or wrapped back to a small positive value)
 * under-allocates the region and silently aliases later tasks' outputs.
 */

#include <gtest/gtest.h>

#include <cstdint>
#include <sys/mman.h>

#include "host_build_graph/host/orchestrator_internal.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"
#include "support/shared_memory_fixture.h"

namespace {

TEST(HbgOutputLayout, WideArgumentsKeepDirectionsOffsetsAndScalarOrigins) {
    uint32_t shape[]{4};
    TensorCreateInfo output(shape, 1, DataType::FLOAT32);
    uint32_t values[4]{};
    auto input = simpler::hbg::make_tensor_external(values, shape, 1);
    GraphTaskArgs boundary;
    boundary.add_scalar(42ull);

    CoreTaskArgs args;
    for (int i = 0; i < 63; ++i)
        args.add_input(input);
    args.add_inout(input);
    args.add_output(output, output);
    args.add_scalar(boundary.scalar(0));
    for (int i = 1; i < 32; ++i)
        args.add_scalar(i);
    args.add_scalar(boundary.scalar(0), 3.25f);
    ASSERT_FALSE(args.has_error()) << args.error_msg();
    ASSERT_EQ(args.tensor_count(), 66);
    ASSERT_EQ(args.scalar_count(), 34);
    EXPECT_EQ(&args.tensor(61).ref(), &input);
    EXPECT_EQ(args.tag(63), TensorArgType::INOUT);
    EXPECT_EQ(args.tag(64), TensorArgType::OUTPUT);
    EXPECT_EQ(&args.tensor(65).create_info(), &output);
    EXPECT_EQ(args.scalar_origin(0), boundary.scalar_slot_base());
    EXPECT_EQ(args.scalar_origin(32), boundary.scalar_slot_base());
    EXPECT_FALSE(args.scalar_dynamic(33));
    uint64_t packed[34];
    args.pack_scalars(packed);
    EXPECT_EQ(packed[0], 42);
    EXPECT_EQ(packed[31], 31);
    EXPECT_EQ(packed[32], 42);
    EXPECT_FLOAT_EQ(from_u64<float>(packed[33]), 3.25f);
    OutputLayout layout;
    calculate_output_layout(args, layout);
    EXPECT_EQ(layout.offsets[64], 0u);
    EXPECT_EQ(layout.offsets[65], 1024u);
    EXPECT_EQ(layout.total_output_size, 2048u);

    args.reset();
    args.add_input(input);
    args.add_scalar(9);
    ASSERT_FALSE(args.has_error());
    EXPECT_EQ(args.tensor_count(), 1);
    EXPECT_FALSE(args.scalar_dynamic(0));
    args.pack_scalars(packed);
    EXPECT_EQ(packed[0], 9);
}

TEST(HbgOutputLayout, FixedBackendRejectsWideTaskBeforeClaim) {
    DeviceArena arena;
    auto *sm = simpler::ut::make_shared_memory(arena, 8);
    ASSERT_NE(sm, nullptr);
    OrchestratorState orch{};
    std::vector<char> heap(1 << 20);
    ASSERT_TRUE(orch.init(sm->sm_base, heap.data(), heap.size(), 8));
    uint32_t shape[]{4};
    uint32_t values[4]{};
    auto input = simpler::hbg::make_tensor_external(values, shape, 1);
    CoreTaskArgs args;
    for (int i = 0; i < 33; ++i)
        args.add_input(input);
    orch.begin_scope();
    EXPECT_FALSE(orch.submit_dummy_task(args).task_id().is_valid());
    EXPECT_EQ(orch.task_allocator.active_count(), 0);
    EXPECT_EQ(orch.fatal_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    orch.end_scope();
    arena.release();
}

TEST(HbgOutputLayout, RejectsInvalidBatchWithoutPartialAppend) {
    CoreTaskArgs args;
    uint64_t slots[2]{};
    for (int i = 0; i < 8183; ++i)
        args.add_scalar(i);
    ASSERT_FALSE(args.has_error());
    args.add_scalars(slots, 2);
    EXPECT_TRUE(args.has_error());
    EXPECT_EQ(args.scalar_count(), 8183);
    EXPECT_NE(std::string(args.error_msg()).find("8185"), std::string::npos);
    args.reset();
    args.add_scalars(slots, -1);
    EXPECT_TRUE(args.has_error());
    EXPECT_EQ(args.scalar_count(), 0);
}

TEST(HbgOutputLayout, ExpandedMirrorKeepsHighIndexDependenciesAndSurvivesProducerTeardown) {
    constexpr uint64_t capacity = 4;
    constexpr int32_t outputs = capacity * MAX_TENSOR_ARGS + 1;
    const uint32_t shape[]{4};
    uint32_t storage[4]{};
    auto updated = simpler::hbg::make_tensor_external(storage, shape, 1);
    TensorCreateInfo create(shape, 1, DataType::FLOAT32);
    sm_layout::ExpandedMirror mirror;
    void *base = nullptr;
    uint64_t size = 0;
    std::vector<char> heap(1 << 20);
    {
        DeviceArena arena;
        auto *sm = simpler::ut::make_shared_memory(arena, capacity);
        ASSERT_NE(sm, nullptr);
        OrchestratorState orch{};
        ASSERT_TRUE(orch.init(sm->sm_base, heap.data(), heap.size(), capacity));
        orch.wide_arguments = true;
        orch.begin_scope();
        CoreTaskArgs alloc;
        for (int i = 0; i < outputs; ++i)
            alloc.add_output(create);
        const auto fresh = orch.alloc_tensors(alloc);
        ASSERT_EQ(fresh.size(), outputs);
        const auto *last = &fresh.get_ref(outputs - 1);
        EXPECT_EQ(last->buffer.addr, reinterpret_cast<uintptr_t>(heap.data()) + 128 * PACKED_OUTPUT_ALIGN);

        CoreTaskArgs wide;
        for (int i = 0; i < 64; ++i)
            wide.add_input(*last);
        wide.add_inout(updated);
        for (int i = 0; i < 8184 - 65; ++i)
            wide.add_scalar(i);
        MixedKernels kernels{};
        kernels.aiv0_kernel_id = 0;
        ASSERT_EQ(orch.submit_task(kernels, wide).task_id(), TaskId::make_global(1));
        CoreTaskArgs read;
        read.add_input(updated);
        ASSERT_EQ(orch.submit_task(kernels, read).task_id(), TaskId::make_global(2));
        EXPECT_EQ(&fresh.get_ref(outputs - 1), last);
        EXPECT_EQ(last->owner_task_id, fresh.task_id());
        orch.end_scope();

        base = sm->sm_base;
        size = sm->sm_size;
        sm->header->tasks.total_tasks = 3;
        ASSERT_TRUE(orch.finalize_argument_mirror(mirror, base, size));
        ASSERT_EQ(base, mirror.get());
        EXPECT_GT(size, sm->sm_size);
        arena.release();
    }
    SharedMemoryHandle reattached;
    ASSERT_TRUE(reattached.attach_populated(base, size, capacity, capacity, size));
    const auto &producer = reattached.header->tasks.storage_at(1).payload;
    ASSERT_EQ(producer.image_arguments, nullptr);
    ASSERT_EQ(producer.tensor_count, 65);
    ASSERT_EQ(producer.scalar_count, 8119);
    EXPECT_EQ(producer.tensor_data()[64].buffer.addr, updated.buffer.addr);
    EXPECT_EQ(producer.scalar_data()[8118], 8118u);
    const auto &consumer = reattached.header->tasks.storage_at(2).payload;
    ASSERT_EQ(consumer.image_arguments, nullptr);
    ASSERT_EQ(consumer.fanin_count, 1);
    EXPECT_EQ(consumer.fanin_data()[0], 1);
}

TEST(HbgOutputLayout, TwoOneGiBOutputsKeepFullTotal) {
    uint32_t shape[] = {1u << 28};  // FLOAT32 → 1 GiB per output, 1024-aligned
    TensorCreateInfo first(shape, 1, DataType::FLOAT32);
    TensorCreateInfo second(shape, 1, DataType::FLOAT32);
    CoreTaskArgs args;
    args.add_output(first, second);

    OutputLayout layout;
    calculate_output_layout(args, layout);

    EXPECT_EQ(layout.buffer_sizes[0], 1ull << 30);
    EXPECT_EQ(layout.buffer_sizes[1], 1ull << 30);
    EXPECT_EQ(layout.offsets[0], 0ull);
    EXPECT_EQ(layout.offsets[1], 1ull << 30);
    EXPECT_EQ(static_cast<uint64_t>(layout.total_output_size), 2ull << 30);
}

TEST(HbgOutputLayout, TotalsPastFourGiBDoNotWrapToASmallPositiveValue) {
    uint32_t shape_4g[] = {1u << 30};  // FLOAT32 → 4 GiB
    uint32_t shape_1g[] = {1u << 28};  // FLOAT32 → 1 GiB
    TensorCreateInfo big(shape_4g, 1, DataType::FLOAT32);
    TensorCreateInfo small(shape_1g, 1, DataType::FLOAT32);
    CoreTaskArgs args;
    args.add_output(big, small);

    OutputLayout layout;
    calculate_output_layout(args, layout);

    EXPECT_EQ(layout.offsets[1], 4ull << 30);
    EXPECT_EQ(static_cast<uint64_t>(layout.total_output_size), 5ull << 30);
}

class HbgLargeOutputSubmission : public ::testing::TestWithParam<uint32_t> {
protected:
    static constexpr uint64_t HEAP_BYTES = 6ull << 30;
    DeviceArena sm_arena;
    SharedMemoryHandle *sm_handle = nullptr;
    OrchestratorState orch{};
    void *heap = MAP_FAILED;

    void SetUp() override {
        // Submission only materializes tensor metadata; output storage is never touched.
        heap = mmap(nullptr, HEAP_BYTES, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        ASSERT_NE(heap, MAP_FAILED);
        sm_handle = simpler::ut::make_shared_memory(sm_arena, CHIP_DEFAULT_GRAPH_TASKS);
        ASSERT_NE(sm_handle, nullptr);
        ASSERT_TRUE(orch.init(sm_handle->sm_base, heap, HEAP_BYTES, CHIP_DEFAULT_GRAPH_TASKS));
        orch.begin_scope();
    }

    void TearDown() override {
        sm_arena.release();
        if (heap != MAP_FAILED) munmap(heap, HEAP_BYTES);
    }
};

TEST_P(HbgLargeOutputSubmission, ReservesFullPackedRegionBeforeTheNextTask) {
    uint32_t first_shape[] = {GetParam()};
    uint32_t second_shape[] = {1u << 28};
    TensorCreateInfo first(first_shape, 1, DataType::FLOAT32);
    TensorCreateInfo second(second_shape, 1, DataType::FLOAT32);
    CoreTaskArgs args;
    args.add_output(first, second);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;

    const auto outputs = orch.submit_task(kernels, args);

    ASSERT_TRUE(outputs.task_id().is_valid());
    ASSERT_EQ(outputs.size(), 2u);
    const uint64_t first_bytes = static_cast<uint64_t>(GetParam()) * sizeof(float);
    const uint64_t second_bytes = 1ull << 30;
    const uint64_t total_bytes = first_bytes + second_bytes;
    const uint64_t base = reinterpret_cast<uintptr_t>(heap);
    EXPECT_EQ(outputs.get_ref(0).buffer.addr, base);
    EXPECT_EQ(outputs.get_ref(0).buffer.size, first_bytes);
    EXPECT_EQ(outputs.get_ref(1).buffer.addr, base + first_bytes);
    EXPECT_EQ(outputs.get_ref(1).buffer.size, second_bytes);
    EXPECT_EQ(orch.task_allocator.heap_top(), total_bytes);
    const auto &task = sm_handle->header->tasks.get_task_by_task_id(outputs.task_id().local_id());
    EXPECT_EQ(reinterpret_cast<uintptr_t>(task.packed_buffer_end), base + total_bytes);

    uint32_t next_shape[] = {256};
    TensorCreateInfo next(next_shape, 1, DataType::FLOAT32);
    CoreTaskArgs next_args;
    next_args.add_output(next);
    const auto next_outputs = orch.submit_task(kernels, next_args);

    ASSERT_TRUE(next_outputs.task_id().is_valid());
    ASSERT_EQ(next_outputs.size(), 1u);
    EXPECT_EQ(next_outputs.get_ref(0).buffer.addr, base + total_bytes);
    EXPECT_EQ(orch.task_allocator.heap_top(), total_bytes + 1024);
    EXPECT_EQ(orch.fatal_code.load(), SIMPLER_ERROR_NONE);
    orch.end_scope();
}

INSTANTIATE_TEST_SUITE_P(TwoAndFiveGiB, HbgLargeOutputSubmission, ::testing::Values(1u << 28, 1u << 30));

}  // namespace
