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

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "aicpu/hbg_execution_image.h"
#include "image_pack.h"
#include "scheduler/argument_metadata.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/launch_arguments.h"
#include "task_image_status.h"

namespace {
class TaskImageTest : public ::testing::Test {
protected:
    static constexpr uint64_t kTasks = 3;
    using Memory = std::unique_ptr<void, decltype(&std::free)>;
    Memory mirror{nullptr, std::free};
    SharedMemoryHandle handle{};

    void SetUp() override {
        const uint64_t bytes = SharedMemoryHandle::calculate_size(kTasks);
        mirror.reset(std::aligned_alloc(CHIP_ALIGN_SIZE, bytes));
        ASSERT_NE(mirror, nullptr);
        ASSERT_TRUE(handle.init(mirror.get(), bytes, kTasks));
    }
    Memory image(uint64_t bytes) { return {std::aligned_alloc(CHIP_ALIGN_SIZE, bytes), std::free}; }
};

TEST_F(TaskImageTest, PublishesArgumentsAndPredicatesWithoutAicpuSchedulingState) {
    const auto from = sm_layout::segment_offsets(kTasks);
    auto *source = static_cast<char *>(mirror.get());
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source + from.scalar_pool);
    auto *fanins = reinterpret_cast<int32_t *>(source + from.fanin_pool);
    for (uint64_t i = 0; i < kTasks; ++i) {
        auto &entry = *new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
        entry.task.task_id = TaskId::make_global(static_cast<int32_t>(i));
        entry.task.kernel_id[0] = 7;
        entry.task.kernel_id[1] = entry.task.kernel_id[2] = INVALID_KERNEL_ID;
        std::memset(&entry.slot, 0xa5, sizeof(entry.slot));
        entry.payload.tensor_count = 1;
        entry.payload.scalar_count = 1;
        entry.payload.fanin_count = i == 0 ? 0 : 1;
        entry.payload.bind_regions(tensors + i, scalars + i * 8, fanins + i * 16);
        fanins[i * 16] = 0;
        scalars[i * 8] = HEAP_VIRTUAL_BASE + 11;
        uint32_t shape[] = {4};
        new (&tensors[i]) simpler::hbg::Tensor{};
        tensors[i].init_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + i * 64), 16, shape, 1, DataType::UINT32, 0, false,
            AddressSpace::DEVICE
        );
        tensors[i].owner_task_id = TaskId::make_global(static_cast<int32_t>(i));
        entry.payload.predicate.addr = HEAP_VIRTUAL_BASE + i * 64;
        entry.payload.predicate.elem_size = 4;
        entry.payload.predicate.op = PredicateOp::EQ;
        entry.payload.predicate.target = static_cast<int64_t>(i);
    }
    const sm_layout::BindUsage usage{kTasks, kTasks * 16, kTasks, kTasks * 8};
    const auto layout = task_image::layout(source, kTasks, usage);
    auto packed = image(layout.end);
    auto relocated = image(layout.end);
    ASSERT_NE(packed, nullptr);
    ASSERT_NE(relocated, nullptr);
    std::memset(packed.get(), 0xa5, layout.end);
    std::memset(relocated.get(), 0x5a, layout.end);
    EXPECT_EQ(
        task_image::pack(source, kTasks, usage, layout, {0x10000, 256}, static_cast<char *>(packed.get())), layout.end
    );
    EXPECT_EQ(task_image_error_code(packed.get())->load(), SIMPLER_ERROR_NONE);
    std::memcpy(relocated.get(), packed.get(), layout.end);
    for (uint64_t i = 0; i < kTasks; ++i) {
        const auto &payload = task_image::payload(relocated.get(), layout, i);
        ASSERT_NE(payload.tensor_data(), nullptr);
        EXPECT_EQ(payload.tensor_data()->buffer.addr, 0x10000 + i * 64);
        EXPECT_EQ(payload.scalar_data()[0], HEAP_VIRTUAL_BASE + 11);
        EXPECT_EQ(payload.fanin_count, i == 0 ? 0 : 1);
        if (i != 0) EXPECT_EQ(payload.fanin_data()[0], 0);
        const auto *predicate = &payload.predicate;
        EXPECT_EQ(predicate->addr, 0x10000 + i * 64);
        EXPECT_EQ(predicate->target, static_cast<int64_t>(i));
    }
}

TEST_F(TaskImageTest, HostProgressStaysInTheMirror) {
    auto &tasks = handle.header->tasks;
    for (int32_t i = 0; i < static_cast<int32_t>(kTasks); ++i) {
        new (&tasks.task_storage[i]) ChipTaskStorage{};
        tasks.reset_task_state(i);
    }
    const auto *source = static_cast<const char *>(mirror.get());
    const sm_layout::BindUsage usage{kTasks, 0, 0, 0};
    const auto layout = task_image::layout(source, kTasks, usage);
    auto packed = image(layout.end);
    auto repeated = image(layout.end);
    ASSERT_NE(packed, nullptr);
    ASSERT_NE(repeated, nullptr);
    auto pack = [&](void *dest) {
        std::memset(dest, 0xa5, layout.end);
        return task_image::pack(source, kTasks, usage, layout, {0, 0}, static_cast<char *>(dest));
    };
    ASSERT_EQ(pack(packed.get()), layout.end);
    tasks.store_published(0);
    tasks.store_completed(1);
    ASSERT_EQ(pack(repeated.get()), layout.end);
    EXPECT_TRUE(tasks.is_published(0));
    EXPECT_TRUE(tasks.is_completed(1));
    EXPECT_EQ(static_cast<const SharedMemoryHeader *>(repeated.get())->tasks.task_states, nullptr);
    EXPECT_EQ(std::memcmp(packed.get(), repeated.get(), layout.end), 0);
}

TEST_F(TaskImageTest, SingleTaskPadsOnlyToTheSnapshotBoundary) {
    new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    const auto *source = static_cast<const char *>(mirror.get());
    const sm_layout::BindUsage usage{1, 0, 0, 0};
    const auto layout = task_image::layout(source, kTasks, usage);
    const auto payload_end = layout.scalar_pool;
    ASSERT_EQ(layout.scalar_pool, layout.storage + sizeof(ChipTaskStorage));
    ASSERT_EQ(layout.end, CHIP_ALIGN_UP(payload_end, HBG_SNAPSHOT_HEADER_BYTES));

    auto packed = image(layout.end + CHIP_ALIGN_SIZE);
    ASSERT_NE(packed, nullptr);
    auto *out = static_cast<char *>(packed.get());
    std::memset(out, 0x5a, layout.end + CHIP_ALIGN_SIZE);
    ASSERT_EQ(task_image::pack(source, kTasks, usage, layout, {0, 0}, out), layout.end);
    EXPECT_TRUE(std::all_of(out + payload_end, out + layout.end, [](char byte) {
        return byte == 0;
    }));
    EXPECT_TRUE(std::all_of(out + layout.end, out + layout.end + CHIP_ALIGN_SIZE, [](char byte) {
        return byte == 0x5a;
    }));
}

TEST_F(TaskImageTest, LayoutRejectsAReferenceOutsideTheUsedArgumentPool) {
    const auto from = sm_layout::segment_offsets(kTasks);
    auto *source = static_cast<char *>(mirror.get());
    auto *fanins = reinterpret_cast<int32_t *>(source + from.fanin_pool);
    auto &entry = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    entry.payload.fanin_count = 1;
    entry.payload.bind_regions(nullptr, nullptr, fanins + 1);
    const sm_layout::BindUsage used{1, 1, 0, 0};
    EXPECT_THROW(task_image::layout(source, kTasks, used), AssertionError);
    entry.payload.bind_regions(nullptr, nullptr, fanins);
    EXPECT_NO_THROW(task_image::layout(source, kTasks, used));
}

TEST_F(TaskImageTest, EmptyReusedImageResetsOnlyItsCurrentErrorContract) {
    const sm_layout::BindUsage usage{0, 0, 0, 0};
    task_image::ArgumentPlan plan;
    const auto layout = task_image::layout(static_cast<const char *>(mirror.get()), kTasks, usage, &plan);
    EXPECT_EQ(plan.bytes, 0u);
    EXPECT_EQ(layout.scalar_pool, layout.storage + CHIP_ALIGN_UP(sizeof(ChipTaskStorage), CHIP_ALIGN_SIZE));
    auto packed = image(layout.end);
    ASSERT_NE(packed, nullptr);
    std::memset(packed.get(), 0xa5, layout.end);
    EXPECT_EQ(
        task_image::pack(
            static_cast<const char *>(mirror.get()), kTasks, usage, layout, {0x10000, 0},
            static_cast<char *>(packed.get())
        ),
        layout.end
    );
    EXPECT_EQ(task_image_error_code(packed.get())->load(), SIMPLER_ERROR_NONE);
    EXPECT_EQ(layout.end, CHIP_ALIGN_UP(layout.scalar_pool, HBG_SNAPSHOT_HEADER_BYTES));
}
}  // namespace

namespace {
class CalendarTaskImage : public ::testing::Test {
protected:
    static constexpr uint64_t capacity = GRAPH_MAX_SCALAR_ARGS / MAX_SCALAR_ARGS + 4;
    using Memory = std::unique_ptr<void, decltype(&std::free)>;
    Memory mirror{nullptr, std::free};
    SharedMemoryHandle handle;
    void SetUp() override {
        const uint64_t bytes = SharedMemoryHandle::calculate_size(capacity);
        mirror.reset(std::aligned_alloc(CHIP_ALIGN_SIZE, bytes));
        ASSERT_NE(mirror, nullptr);
        ASSERT_TRUE(handle.init(mirror.get(), bytes, capacity));
    }
    char *source() { return static_cast<char *>(mirror.get()); }
    Memory image(uint64_t bytes) { return {std::aligned_alloc(CHIP_ALIGN_SIZE, bytes), std::free}; }
};

TEST_F(CalendarTaskImage, SizesMainPoolByInvocationAndSkipsControlRows) {
    using namespace simpler::percounter;
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    for (int i = 0; i < 3; ++i)
        new (&tensors[i]) simpler::hbg::Tensor{};
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    scalars[0] = 43;
    scalars[1] = 97;
    auto *tasks = handle.header->tasks.task_storage;
    for (int i = 0; i < 4; ++i)
        new (&tasks[i]) ChipTaskStorage{};
    tasks[0].slot.active_mask = LaneMask::all();
    tasks[0].slot.total_required_subtasks = 96;
    tasks[0].payload.tensor_count = 3;
    tasks[0].payload.scalar_count = 2;
    tasks[0].payload.bind_regions(tensors, scalars, nullptr);
    tasks[2].slot.task_kind = TaskKind::DUMMY;
    for (int i : {1, 3}) {
        tasks[i].slot.task_kind = TaskKind::GRAPH;
        tasks[i].task.kernel_args_bytes = 896;  // 33 + 5 and 48 + 17 occupy 320 and 576 bytes.
        tasks[i].payload.tensor_count = 1;
        tasks[i].payload.scalar_count = 1;
        tasks[i].payload.bind_regions(tensors, scalars + i / 2, nullptr);
    }
    const sm_layout::BindUsage usage{4, 0, 3, 2};
    task_image::ArgumentPlan plan;
    const auto layout = task_image::layout(source(), capacity, usage, &plan);
    ASSERT_TRUE(plan.has_graph);
    ASSERT_EQ(plan.bytes, 1856u);
    auto packed = image(layout.end);
    auto *out = static_cast<char *>(packed.get());
    ASSERT_EQ(task_image::pack(source(), capacity, usage, layout, {0, 0}, out), layout.end);
    const auto *entries = reinterpret_cast<const ChipTaskStorage *>(out + layout.storage);
    EXPECT_EQ(entries[0].task.kernel_args_line, 0u);
    EXPECT_EQ(entries[0].task.kernel_args_bytes, 64u);
    EXPECT_EQ(entries[1].task.kernel_args_line, 1u);
    EXPECT_EQ(entries[1].task.kernel_args_bytes, 896u);
    EXPECT_EQ(entries[2].task.kernel_args_bytes, 0u);
    EXPECT_EQ(entries[3].task.kernel_args_line, 15u);
    EXPECT_EQ(entries[3].task.kernel_args_bytes, 896u);
    EXPECT_EQ(entries[1].payload.scalar_data()[0], 43u);
    EXPECT_EQ(entries[3].payload.scalar_data()[0], 97u);

    auto final_pool = image(plan.bytes);
    ASSERT_NE(final_pool, nullptr);
    std::memset(final_pool.get(), 0xa5, plan.bytes);
    const CalendarArgumentPool pool{reinterpret_cast<uint64_t>(final_pool.get()), plan.bytes};
    EXPECT_EQ(pool.address(15, 896), pool.base + 960);
    EXPECT_EQ(pool.address(15, 897), 0u);
    ASSERT_TRUE(bind_calendar_launch_arguments(pool, entries[0]));
    const auto *args = static_cast<uint64_t *>(final_pool.get());
    EXPECT_EQ(args[2], reinterpret_cast<uint64_t>(entries[0].payload.tensor_data() + 2));
    EXPECT_EQ(args[3], 43u);
    EXPECT_EQ(args[4], 97u);
    const auto *untouched = static_cast<const uint8_t *>(final_pool.get()) + 64;
    EXPECT_TRUE(std::all_of(untouched, untouched + 1792, [](uint8_t b) {
        return b == 0xa5;
    }));
    EXPECT_EQ(calendar_argument_copy_bytes(33, 5), 4608u);
    EXPECT_EQ(calendar_argument_copy_bytes(48, 17), 6784u);
    EXPECT_EQ(calendar_argument_copy_bytes(0, 0), 0u);
}

TEST_F(CalendarTaskImage, BindsAcrossSixteenBitTensorCountAndRebindsAfterReplay) {
    using simpler::hbg::Tensor;
    using namespace simpler::percounter;
    constexpr uint64_t limit = UINT16_MAX;
    constexpr uint64_t rows = limit / MAX_TENSOR_ARGS + 1;
    constexpr uint64_t scalar_stride = CHIP_ALIGN_SIZE / sizeof(uint64_t);
    const auto bytes = SharedMemoryHandle::calculate_size(rows);
    mirror = image(bytes);
    ASSERT_TRUE(handle.init(source(), bytes, rows));
    handle.header->tasks.total_tasks = rows;
    const auto from = sm_layout::segment_offsets(rows);
    auto *tasks = handle.header->tasks.task_storage;
    auto *tensors = reinterpret_cast<Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    const uint32_t shape[]{1};
    for (uint64_t i = 0; i < limit + 1; ++i) {
        auto &tensor = *new (&tensors[i]) Tensor{};
        tensor.init_external(
            reinterpret_cast<void *>(0x40000000 + i * 64), 4, shape, 1, DataType::UINT32, 0, false, AddressSpace::DEVICE
        );
    }
    for (uint64_t i = 0; i < rows; ++i) {
        auto &payload = (new (&tasks[i]) ChipTaskStorage{})->payload;
        tasks[i].slot.active_mask = LaneMask::aic();
        payload.tensor_count = MAX_TENSOR_ARGS;
        payload.scalar_count = 1;
        scalars[i * scalar_stride] = UINT64_MAX - i;
        payload.bind_regions(tensors + i * MAX_TENSOR_ARGS, scalars + i * scalar_stride, nullptr);
    }

    for (const uint64_t count : {limit, limit + 1}) {
        SCOPED_TRACE(count);
        tasks[rows - 1].payload.tensor_count = count - (rows - 1) * MAX_TENSOR_ARGS;
        const sm_layout::BindUsage usage{rows, 0, count, rows * scalar_stride};
        task_image::ArgumentPlan plan;
        const auto layout = task_image::layout(source(), rows, usage, &plan);
        ASSERT_FALSE(plan.has_graph);
        const uint64_t last_bytes = count == limit ? 256u : 320u;
        ASSERT_EQ(plan.bytes, (rows - 1) * 320 + last_bytes);
        auto packed = image(layout.end);
        ASSERT_NE(packed, nullptr);
        ASSERT_EQ(
            task_image::pack(source(), rows, usage, layout, {0, 0}, static_cast<char *>(packed.get())), layout.end
        );
        EXPECT_EQ(
            layout.end,
            CHIP_ALIGN_UP(layout.scalar_pool + usage.scalar_elems * sizeof(uint64_t), HBG_SNAPSHOT_HEADER_BYTES)
        );

        const auto working_bytes = calendar_working_bytes(0);
        auto working = image(working_bytes);
        ASSERT_NE(working, nullptr);
        auto *header = static_cast<SharedMemoryHeader *>(working.get());
        auto backing = image(plan.bytes);
        ASSERT_NE(backing, nullptr);
        const CalendarArgumentPool pool{reinterpret_cast<uint64_t>(backing.get()), plan.bytes};
        const auto packet_bytes = sizeof(HbgExecutionImage) + layout.end + sizeof(HbgImageReference);
        const auto delivery_bytes = CHIP_ALIGN_UP(hbg_execution_image_offset(0) + packet_bytes, CHIP_ALIGN_SIZE);
        // Keep both deliveries alive so a stale descriptor cannot match the next packet by address reuse.
        for (const auto &delivery : {image(delivery_bytes), image(delivery_bytes)}) {
            ASSERT_NE(delivery, nullptr);
            auto *launch = static_cast<char *>(delivery.get()) + hbg_execution_image_offset(0);
            auto *data = launch + sizeof(HbgExecutionImage);
            new (launch) HbgExecutionImage{reinterpret_cast<uint64_t>(header), layout.end, sizeof(*header), 1};
            std::memcpy(data, packed.get(), layout.end);
            new (data + layout.end)
                HbgImageReference{reinterpret_cast<uint64_t>(&header->tasks.initial_storage), layout.storage};
            std::memset(working.get(), 0xcc, working_bytes);
            const auto maintain = [](const void *, size_t) {};
            ASSERT_EQ(restore_calendar_execution_image(launch, packet_bytes, maintain, maintain), 0);
            const auto *initial = header->tasks.initial_storage;
            ASSERT_EQ(initial, reinterpret_cast<const ChipTaskStorage *>(data + layout.storage));
            const auto *descriptors = reinterpret_cast<const Tensor *>(data + layout.tensor_pool);
            for (uint64_t i = 0; i < rows; ++i) {
                const auto &task = initial[i];
                const auto n = tasks[i].payload.tensor_count;
                ASSERT_EQ(task.payload.tensor_count, n);
                ASSERT_EQ(task.payload.scalar_count, 1);
                ASSERT_TRUE(bind_calendar_launch_arguments(pool, task));
                const auto *args = reinterpret_cast<const uint64_t *>(pool.base + i * 320);
                for (int32_t j = 0; j < n; ++j) {
                    const auto index = i * MAX_TENSOR_ARGS + j;
                    ASSERT_EQ(args[j], reinterpret_cast<uint64_t>(&descriptors[index])) << index;
                    ASSERT_EQ(descriptors[index].buffer.addr, tensors[index].buffer.addr) << index;
                }
                ASSERT_EQ(args[n], UINT64_MAX - i) << i;
            }
        }
    }
}

TEST_F(CalendarTaskImage, KernelArgumentsAreBoundDirectlyInTheFinalPool) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &first = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    auto &scalar_only = *new (&handle.header->tasks.task_storage[1]) ChipTaskStorage{};
    first.slot.active_mask = LaneMask::aic();
    scalar_only.slot.active_mask = LaneMask::aiv0();
    first.payload.tensor_count = 2;
    first.payload.scalar_count = 3;
    first.payload.bind_regions(tensors, scalars, nullptr);
    scalar_only.payload.scalar_count = 1;
    scalar_only.payload.bind_regions(nullptr, scalars + 8, nullptr);
    scalars[8] = 93;
    scalars[0] = 17;
    scalars[1] = UINT64_MAX;
    scalars[2] = 0x123456789abcdef0ULL;
    const uint32_t shape[]{4};
    for (int i = 0; i < 2; ++i) {
        new (&tensors[i]) simpler::hbg::Tensor{};
        tensors[i].init_external(
            reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + i * 16), 16, shape, 1, DataType::UINT32, 0, false,
            AddressSpace::DEVICE
        );
    }
    const sm_layout::BindUsage usage{2, 0, 2, 16};
    task_image::ArgumentPlan plan;
    const auto layout = task_image::layout(source(), capacity, usage, &plan);
    auto packed = image(layout.end);
    ASSERT_EQ(
        task_image::pack(source(), capacity, usage, layout, {0x40000, 128}, static_cast<char *>(packed.get())),
        layout.end
    );
    ASSERT_EQ(plan.bytes, 128u);
    const auto &payload = task_image::payload(packed.get(), layout, 0);
    EXPECT_EQ(payload.tensor_data()[0].buffer.addr, 0x40000U);
    EXPECT_EQ(payload.tensor_data()[1].buffer.addr, 0x40010U);

    using namespace simpler::percounter;
    alignas(64) std::array<uint64_t, 16> args{};
    const CalendarArgumentPool pool{reinterpret_cast<uint64_t>(args.data()), sizeof(args)};
    constexpr uint64_t kernels[PLATFORM_CORES_PER_BLOCKDIM]{7, 0, 0};
    for (uint32_t i = 0; i != 2; ++i) {
        const auto &task = task_image::task_at(packed.get(), layout, i);
        ASSERT_TRUE(bind_calendar_launch_arguments(pool, task));
        const uint64_t address = pool.address(task.task.kernel_args_line, task.task.kernel_args_bytes);
        PercounterCounter counter{};
        ASSERT_EQ(
            percounter_prepare_argument_metadata(
                counter, kernels, 1, address, task.payload.tensor_count, task.payload.scalar_count
            ),
            SchedulerGraphResult::OK
        );
        EXPECT_EQ(counter.arguments_address, pool.base + i * 64);
        EXPECT_EQ(counter.prefetch.argument_bytes, 64U);
        EXPECT_EQ(counter.prefetch.tensor_distance, 0U);
        EXPECT_EQ(counter.prefetch.tensor_bytes, i == 0 ? 256u : 0u);
    }
    EXPECT_EQ(args[0], reinterpret_cast<uint64_t>(payload.tensor_data()));
    EXPECT_EQ(args[1], reinterpret_cast<uint64_t>(payload.tensor_data() + 1));
    EXPECT_EQ(args[2], 17U);
    EXPECT_EQ(args[3], UINT64_MAX);
    EXPECT_EQ(args[4], 0x123456789abcdef0ULL);
    EXPECT_EQ(args[8], 93u);
    EXPECT_FALSE(
        bind_calendar_launch_arguments({pool.base, pool.bytes - 1}, task_image::task_at(packed.get(), layout, 1))
    );
    EXPECT_FALSE(
        bind_calendar_launch_arguments({pool.base + 8, pool.bytes}, task_image::task_at(packed.get(), layout, 0))
    );
    EXPECT_FALSE(bind_calendar_launch_arguments({pool.base, UINT64_MAX}, task_image::task_at(packed.get(), layout, 0)));
}

TEST_F(CalendarTaskImage, WideGraphBoundaryDoesNotConsumeAKernelVector) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &graph = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    graph.slot.task_kind = TaskKind::GRAPH;
    graph.payload.scalar_count = GRAPH_MAX_SCALAR_ARGS;
    graph.payload.bind_regions(nullptr, scalars, nullptr);
    auto &ordinary = *new (&handle.header->tasks.task_storage[1]) ChipTaskStorage{};
    ordinary.slot.active_mask = LaneMask::aiv0();
    ordinary.payload.scalar_count = 1;
    ordinary.payload.bind_regions(nullptr, scalars + GRAPH_MAX_SCALAR_ARGS, nullptr);
    for (uint32_t i = 0; i < GRAPH_MAX_SCALAR_ARGS + 1; ++i)
        scalars[i] = 100 + i;
    const sm_layout::BindUsage usage{2, 0, 0, GRAPH_MAX_SCALAR_ARGS + 8};
    const auto layout = task_image::layout(source(), capacity, usage);
    auto packed = image(layout.end);
    ASSERT_EQ(
        task_image::pack(source(), capacity, usage, layout, {HEAP_VIRTUAL_BASE, 0}, static_cast<char *>(packed.get())),
        layout.end
    );
    const auto &boundary = task_image::task_at(packed.get(), layout, 0);
    EXPECT_EQ(boundary.task.kernel_args_bytes, 0u);
    for (uint32_t i = 0; i < GRAPH_MAX_SCALAR_ARGS; ++i)
        EXPECT_EQ(boundary.payload.scalar_data()[i], 100 + i);
    const auto &task = task_image::task_at(packed.get(), layout, 1);
    EXPECT_EQ(task.task.kernel_args_line, 0u);
    EXPECT_EQ(task.task.kernel_args_bytes, 64u);
    EXPECT_EQ(task.payload.scalar_data()[0], 100 + GRAPH_MAX_SCALAR_ARGS);
}

TEST_F(CalendarTaskImage, GraphOutputAddressesAndPrivateExecutionAddressesRebaseIndependently) {
    constexpr uint64_t heap_base = 0x40000;
    for (uint64_t i = 0; i < 2; ++i) {
        auto &entry = *new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
        entry.slot.task_kind = TaskKind::GRAPH;
        entry.task.packed_buffer_base = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + 4096);
        entry.task.packed_buffer_end = reinterpret_cast<void *>(HEAP_VIRTUAL_BASE + 8192);
        entry.task.graph_execution_address = HEAP_VIRTUAL_BASE + i * 1024;
        entry.task.graph_execution_bytes = 1024;
    }
    const sm_layout::BindUsage usage{2, 0, 0, 0};
    const auto layout = task_image::layout(source(), capacity, usage);
    auto packed = image(layout.end);
    ASSERT_EQ(
        task_image::pack(source(), capacity, usage, layout, {heap_base, 8192}, static_cast<char *>(packed.get())),
        layout.end
    );
    for (uint64_t i = 0; i < 2; ++i) {
        const auto &task = task_image::task_at(packed.get(), layout, i).task;
        EXPECT_EQ(task.packed_buffer_base, reinterpret_cast<void *>(heap_base + 4096));
        EXPECT_EQ(task.packed_buffer_end, reinterpret_cast<void *>(heap_base + 8192));
        EXPECT_EQ(task.graph_execution_address, heap_base + i * 1024);
        EXPECT_EQ(task.graph_execution_bytes, 1024U);
    }
}

TEST_F(CalendarTaskImage, AcceptsWideSignaturesAndRejectsOutOfRangeScalar) {
    using namespace simpler::percounter;
    const auto from = sm_layout::segment_offsets(capacity);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    auto &entry = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    entry.slot.active_mask = LaneMask::aic();
    for (size_t i = 0; i < 65; ++i)
        new (&tensors[i]) simpler::hbg::Tensor{};
    for (size_t i = 0; i < 17; ++i)
        scalars[i] = UINT64_MAX - i;
    struct Case {
        int32_t tensors;
        int32_t scalars;
        uint64_t bytes;
    };
    constexpr Case cases[] = {{0, 0, 64},   {0, 17, 192}, {32, 16, 384}, {33, 16, 448}, {32, 17, 448}, {33, 5, 320},
                              {1, 17, 192}, {41, 5, 384}, {48, 17, 576}, {65, 5, 576},  {65, 0, 576}};
    for (auto c : cases) {
        SCOPED_TRACE(c.tensors);
        SCOPED_TRACE(c.scalars);
        entry.payload.tensor_count = c.tensors;
        entry.payload.scalar_count = c.scalars;
        entry.payload.bind_regions(c.tensors ? tensors : nullptr, c.scalars ? scalars : nullptr, nullptr);
        const sm_layout::BindUsage used{1, 0, static_cast<uint64_t>(c.tensors), static_cast<uint64_t>(c.scalars)};
        task_image::ArgumentPlan plan;
        const auto layout = task_image::layout(source(), capacity, used, &plan);
        ASSERT_EQ(plan.bytes, c.bytes);
        auto packed = image(layout.end);
        ASSERT_NE(packed, nullptr);
        ASSERT_EQ(
            task_image::pack(source(), capacity, used, layout, {0, 0}, static_cast<char *>(packed.get())), layout.end
        );
        auto &task = task_image::task_at(packed.get(), layout, 0);
        auto pool = image(plan.bytes + 64);
        ASSERT_NE(pool, nullptr);
        std::memset(pool.get(), 0xCD, plan.bytes + 64);
        ASSERT_TRUE(bind_calendar_launch_arguments({reinterpret_cast<uint64_t>(pool.get()), plan.bytes}, task));
        const auto *args = static_cast<const uint64_t *>(pool.get());
        for (int32_t i = 0; i < c.tensors; ++i)
            EXPECT_EQ(args[i], reinterpret_cast<uint64_t>(task.payload.tensor_data() + i));
        for (int32_t j = 0; j < c.scalars; ++j)
            EXPECT_EQ(args[c.tensors + j], UINT64_MAX - j);
        EXPECT_EQ(args[plan.bytes / sizeof(uint64_t)], UINT64_C(0xcdcdcdcdcdcdcdcd));
    }

    entry.payload.tensor_count = 0;
    entry.payload.scalar_count = 1;
    entry.payload.bind_regions(nullptr, scalars + 1, nullptr);
    const sm_layout::BindUsage tight_usage{1, 0, 0, 1};
    EXPECT_THROW(task_image::layout(source(), capacity, tight_usage), AssertionError);
}

TEST(CalendarTaskImageMetadata, ValidatesBothPrefetchByteLimitsBeforeNarrowing) {
    using namespace simpler::percounter;
    constexpr uint64_t kernels[PLATFORM_CORES_PER_BLOCKDIM]{7, 0, 0};
    PercounterCounter counter{};
    auto prepare = [&](int32_t t, int32_t s) {
        return percounter_prepare_argument_metadata(counter, kernels, 1, 0x10000, t, s);
    };
    ASSERT_EQ(prepare(511, 7673), SchedulerGraphResult::OK);
    EXPECT_EQ(counter.prefetch.tensor_bytes, 65408u);
    EXPECT_EQ(counter.prefetch.argument_bytes, 65472u);
    EXPECT_EQ(calendar_argument_copy_bytes(counter.prefetch), 130944u);
    EXPECT_EQ(prepare(512, 0), SchedulerGraphResult::INVALID_ARGUMENTS);
    EXPECT_EQ(prepare(0, 8185), SchedulerGraphResult::INVALID_ARGUMENTS);
    EXPECT_EQ(prepare(-1, 0), SchedulerGraphResult::INVALID_ARGUMENTS);
    EXPECT_EQ(prepare(0, -1), SchedulerGraphResult::INVALID_ARGUMENTS);
}

TEST(CalendarTaskImageChunked, PackOver64TasksAndTensorsWithCanaryAndGraphScalars) {
    // 70 tasks (> 64-item chunk boundary), 68 ordinary tasks with 1 tensor + 1 scalar each (68 > 64 tensors)
    // and 2 Graph tasks carrying boundary scalars, packed into an 0xAA canary-filled buffer.
    constexpr uint64_t kCap = 72;
    constexpr uint64_t kTasks = 70;
    const uint64_t sm_bytes = SharedMemoryHandle::calculate_size(kCap);
    using Memory = std::unique_ptr<void, decltype(&std::free)>;
    Memory mirror(std::aligned_alloc(CHIP_ALIGN_SIZE, sm_bytes), std::free);
    ASSERT_NE(mirror, nullptr);
    SharedMemoryHandle handle{};
    ASSERT_TRUE(handle.init(mirror.get(), sm_bytes, kCap));

    auto *src = static_cast<char *>(mirror.get());
    const auto from = sm_layout::segment_offsets(kCap);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(src + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(src + from.scalar_pool);
    const uint32_t shape[]{4};
    uint64_t t_cursor = 0;
    uint64_t s_cursor = 0;

    for (uint64_t i = 0; i < kTasks; ++i) {
        auto &entry = *new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
        entry.task.task_id = TaskId::make_global(static_cast<int32_t>(i));
        if (i == 5 || i == 67) {
            entry.slot.task_kind = TaskKind::GRAPH;
            entry.payload.scalar_count = 3;
            entry.payload.bind_regions(nullptr, scalars + s_cursor, nullptr);
            scalars[s_cursor + 0] = 0x1000ULL + i * 10 + 0;
            scalars[s_cursor + 1] = 0x1000ULL + i * 10 + 1;
            scalars[s_cursor + 2] = 0x1000ULL + i * 10 + 2;
            s_cursor += 3;
        } else {
            entry.slot.active_mask = LaneMask::aiv0();
            entry.payload.tensor_count = 1;
            entry.payload.scalar_count = 1;
            entry.payload.bind_regions(tensors + t_cursor, scalars + s_cursor, nullptr);
            new (&tensors[t_cursor]) simpler::hbg::Tensor{};
            const uint64_t addr = (i % 2 == 0) ? (HEAP_VIRTUAL_BASE + t_cursor * 64) : (0x80000000ULL + t_cursor * 64);
            tensors[t_cursor].init_external(
                reinterpret_cast<void *>(addr), 32, shape, 1, DataType::UINT32, 0, false, AddressSpace::DEVICE
            );
            scalars[s_cursor] = 0x20000ULL + i;
            ++t_cursor;
            ++s_cursor;
        }
    }
    ASSERT_GT(t_cursor, 64U);

    const sm_layout::BindUsage usage{kTasks, 0, t_cursor, s_cursor};
    task_image::ArgumentPlan plan;
    const auto layout = task_image::layout(src, kCap, usage, &plan);
    ASSERT_EQ(plan.bytes, 68 * 64u);
    EXPECT_EQ(layout.tensor_pool, layout.storage + CHIP_ALIGN_UP(kTasks * sizeof(ChipTaskStorage), CHIP_ALIGN_SIZE));
    EXPECT_EQ(layout.end % HBG_SNAPSHOT_HEADER_BYTES, 0u);
    Memory packed(std::aligned_alloc(CHIP_ALIGN_SIZE, layout.end), std::free);
    ASSERT_NE(packed, nullptr);
    std::memset(packed.get(), 0xAA, layout.end);

    constexpr uint64_t kHeapBase = 0x500000ULL;
    ASSERT_EQ(
        task_image::pack(src, kCap, usage, layout, {kHeapBase, t_cursor * 64 + 64}, static_cast<char *>(packed.get())),
        layout.end
    );

    Memory pool(std::aligned_alloc(CHIP_ALIGN_SIZE, plan.bytes + 64), std::free);
    ASSERT_NE(pool, nullptr);
    std::memset(pool.get(), 0xAA, plan.bytes + 64);
    const simpler::percounter::CalendarArgumentPool binding{reinterpret_cast<uint64_t>(pool.get()), plan.bytes};
    uint64_t expected_t = 0;
    for (uint64_t i = 0; i < kTasks; ++i) {
        const auto &task = task_image::task_at(packed.get(), layout, i);
        const auto &p = task.payload;
        EXPECT_EQ(task.task.kernel_args_line, expected_t);
        if (i == 5 || i == 67) {
            EXPECT_EQ(task.task.kernel_args_bytes, 0u);
            ASSERT_EQ(p.scalar_count, 3);
            EXPECT_EQ(p.scalar_data()[0], 0x1000ULL + i * 10 + 0);
            EXPECT_EQ(p.scalar_data()[1], 0x1000ULL + i * 10 + 1);
            EXPECT_EQ(p.scalar_data()[2], 0x1000ULL + i * 10 + 2);
        } else {
            ASSERT_TRUE(bind_calendar_launch_arguments(binding, task));
            const auto *args = reinterpret_cast<const uint64_t *>(binding.base + expected_t * 64);
            EXPECT_EQ(args[0], reinterpret_cast<uint64_t>(p.tensor_data()));
            EXPECT_EQ(args[1], 0x20000ULL + i);
            const uint64_t expected_addr =
                (i % 2 == 0) ? (kHeapBase + expected_t * 64) : (0x80000000ULL + expected_t * 64);
            EXPECT_EQ(p.tensor_data()[0].buffer.addr, expected_addr);
            ++expected_t;
        }
    }
    // Trailing alignment padding after Graph boundary scalars must also be zeroed.
    EXPECT_EQ(*reinterpret_cast<uint64_t *>(binding.base + plan.bytes), UINT64_C(0xaaaaaaaaaaaaaaaa));
    const uint64_t scalar_used = usage.scalar_elems * sizeof(uint64_t);
    const auto *raw = static_cast<const uint8_t *>(packed.get());
    for (uint64_t off = layout.scalar_pool + scalar_used; off < layout.end; ++off) {
        EXPECT_EQ(raw[off], 0U);
    }
}
}  // namespace
