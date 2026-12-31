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
TEST(KernelArgumentPoolTest, MeasurementAndWritingUseTheSameCheckedWordOffsets) {
    alignas(64) uint64_t buffer[48]{};
    KernelArgumentPool measure{48};
    KernelArgumentPool writer{48};
    KernelArgumentVector args{};
    for (const auto &row :
         {std::array<uint32_t, 5>{0, 0, 0, 0, 8}, {1, 7, 0, 8, 16}, {1, 8, 0, 16, 32}, {1, 5, 3, 32, 48}}) {
        const auto [tensors, scalars, tail, start, end] = row;
        ASSERT_EQ(measure.used, start);
        ASSERT_TRUE(measure.reserve(tensors, scalars, tail));
        ASSERT_TRUE(writer.reserve(buffer, args, tensors, scalars, tail));
        EXPECT_EQ(measure.used, end);
        EXPECT_EQ(writer.used, end);
        EXPECT_EQ(args.tensor_addresses, buffer + start);
        EXPECT_EQ(args.scalars, buffer + start + tensors);
        EXPECT_EQ(args.next, buffer + end);
    }
    ASSERT_TRUE(measure.full());
    ASSERT_TRUE(writer.full());
    args = KernelArgumentVector(buffer, 0, 0);
    KernelArgumentPool short_pool{47, 32};
    ASSERT_FALSE(short_pool.reserve(1, 5, 3));
    ASSERT_FALSE(short_pool.reserve(buffer, args, 1, 5, 3));
    EXPECT_EQ(short_pool.used, 32U);
    EXPECT_EQ(args.next, buffer + 8);
    EXPECT_FALSE(short_pool.reserve(buffer + 1, args, 0, 0));
    EXPECT_EQ(short_pool.used, 32U);
    KernelArgumentPool unaligned{48, 1};
    EXPECT_FALSE(unaligned.reserve(0, 0));
    EXPECT_FALSE(unaligned.reserve(buffer, args, 0, 0));
    EXPECT_EQ(unaligned.used, 1U);
    EXPECT_EQ(args.next, buffer + 8);
}

TEST(KernelArgumentPoolTest, PrefetchHintsNeverBoundTheAllocatedSpan) {
    using namespace simpler::percounter;
    const auto hint = calendar_argument_prefetch(65536, 1, (uint64_t{1} << 32) + 64);
    EXPECT_EQ(hint.argument_count, UINT16_MAX);
    EXPECT_EQ(hint.tensor_count, UINT16_MAX);
    EXPECT_EQ(hint.tensor_distance, 0U);
    EXPECT_EQ(calendar_argument_copy_bytes(65536, 1), 65536 * 128 + 524352U);
    EXPECT_EQ(calendar_working_bytes(UINT64_MAX), 0U);
    EXPECT_EQ(calendar_working_bytes(1, UINT64_MAX), 0U);
    constexpr uint64_t kernels[PLATFORM_CORES_PER_BLOCKDIM]{7, 0, 0};
    PercounterCounter counter{};
    const uint64_t tensor = 0x1000;
    ASSERT_EQ(
        percounter_prepare_argument_metadata(counter, kernels, 1, 0x100002000ULL, &tensor, 1, 7),
        SchedulerGraphResult::OK
    );
    EXPECT_EQ(counter.prefetch.tensor_distance, 0U);
    EXPECT_EQ(
        percounter_prepare_argument_metadata(counter, kernels, 1, UINT64_MAX - 63, nullptr, 0, 8),
        SchedulerGraphResult::INVALID_ARGUMENTS
    );
    EXPECT_EQ(
        percounter_prepare_argument_metadata(counter, kernels, 1, 0x1000, nullptr, -1, 8),
        SchedulerGraphResult::INVALID_ARGUMENTS
    );
}

TEST(KernelArgumentPoolTest, GraphUpperBoundIncludesTheLastPartialLine) {
    Graph graph{};
    graph.task_count = 1;
    graph.tensor_arg_count = 33;
    graph.scalar_arg_count = 16;
    graph.kernel_argument_words = 56;
    GraphExecutionStorageLayout layout{};
    ASSERT_TRUE(graph_kernel_execution_layout(graph, &layout));
    EXPECT_EQ(layout.fanin_offsets_offset - layout.arguments_offset, 56U * sizeof(uint64_t));
    graph.kernel_argument_words = 64;
    EXPECT_FALSE(graph_kernel_execution_layout(graph, &layout));

    graph.tensor_arg_count = MAX_TENSOR_ARGS;
    graph.scalar_arg_count = MAX_SCALAR_ARGS;
    graph.kernel_argument_words = ((MAX_TENSOR_ARGS + MAX_SCALAR_ARGS + 7) / 8) * 8;
    ASSERT_TRUE(graph_kernel_execution_layout(graph, &layout));
    EXPECT_EQ(layout.fanin_offsets_offset - layout.arguments_offset, graph.kernel_argument_words * sizeof(uint64_t));
    graph.kernel_argument_words += 8;
    EXPECT_FALSE(graph_kernel_execution_layout(graph, &layout));
}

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
    Memory image(uint64_t bytes) { return Memory(std::aligned_alloc(CHIP_ALIGN_SIZE, bytes), std::free); }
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
        task_image::pack(source, kTasks, usage, layout, {0x10000, 256}, static_cast<char *>(packed.get()), 0),
        layout.end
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
        return task_image::pack(source, kTasks, usage, layout, {0, 0}, static_cast<char *>(dest), 0);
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
    const auto payload_end = layout.scalar_pool + ARG_POOL_ALIGN;
    ASSERT_EQ(layout.scalar_pool, layout.storage + sizeof(ChipTaskStorage));
    ASSERT_EQ(layout.end, CHIP_ALIGN_UP(payload_end, HBG_SNAPSHOT_HEADER_BYTES));

    auto packed = image(layout.end + CHIP_ALIGN_SIZE);
    ASSERT_NE(packed, nullptr);
    auto *out = static_cast<char *>(packed.get());
    std::memset(out, 0x5a, layout.end + CHIP_ALIGN_SIZE);
    ASSERT_EQ(task_image::pack(source, kTasks, usage, layout, {0, 0}, out, 0), layout.end);
    EXPECT_TRUE(std::all_of(out + layout.scalar_pool, out + layout.end, [](char byte) {
        return byte == 0;
    }));
    EXPECT_TRUE(std::all_of(out + layout.end, out + layout.end + CHIP_ALIGN_SIZE, [](char byte) {
        return byte == 0x5a;
    }));
}

TEST_F(TaskImageTest, SnapshotPaddingCannotCoverAnIncorrectArgumentBudget) {
    for (int i = 0; i < 2; ++i)
        new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
    const auto *source = static_cast<const char *>(mirror.get());
    const sm_layout::BindUsage usage{2, 0, 0, 0};
    auto layout = task_image::layout(source, kTasks, usage);
    ASSERT_EQ(layout.argument_words, 16U);
    auto packed = image(layout.end);
    auto *out = static_cast<char *>(packed.get());
    ASSERT_NE(out, nullptr);
    std::memset(out, 0x5a, layout.end);
    --layout.argument_words;
    EXPECT_THROW(task_image::pack(source, kTasks, usage, layout, {0, 0}, out, 0), AssertionError);
    EXPECT_EQ(out[layout.scalar_pool + 64], 0x5a);

    // An unconsumed row is an error even when extra snapshot bytes are available.
    auto oversized = image(layout.end + HBG_SNAPSHOT_HEADER_BYTES);
    ASSERT_NE(oversized, nullptr);
    layout.argument_words = 24;
    layout.end += HBG_SNAPSHOT_HEADER_BYTES;
    EXPECT_THROW(
        task_image::pack(source, kTasks, usage, layout, {0, 0}, static_cast<char *>(oversized.get()), 0), AssertionError
    );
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
    const auto layout = task_image::layout(static_cast<const char *>(mirror.get()), kTasks, usage);
    EXPECT_EQ(layout.scalar_pool, layout.storage + CHIP_ALIGN_UP(sizeof(ChipTaskStorage), CHIP_ALIGN_SIZE));
    auto packed = image(layout.end);
    ASSERT_NE(packed, nullptr);
    std::memset(packed.get(), 0xa5, layout.end);
    EXPECT_EQ(
        task_image::pack(
            static_cast<const char *>(mirror.get()), kTasks, usage, layout, {0x10000, 0},
            static_cast<char *>(packed.get()), 0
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
    Memory image(uint64_t bytes) { return Memory(std::aligned_alloc(CHIP_ALIGN_SIZE, bytes), std::free); }
};

TEST_F(CalendarTaskImage, PacketKeepsShortVectorsAlignedAcrossGraphAndEmptyTasks) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensor = new (source() + from.tensor_pool) simpler::hbg::Tensor{};
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    scalars[0] = 43;
    scalars[8] = 97;
    auto *tasks = handle.header->tasks.task_storage;
    for (int i = 0; i < 4; ++i)
        new (&tasks[i]) ChipTaskStorage{};
    tasks[0].slot.active_mask = LaneMask::aic();
    tasks[0].payload.tensor_count = 1;
    tasks[0].payload.bind_regions(tensor, nullptr, nullptr);
    tasks[1].slot.task_kind = TaskKind::GRAPH;
    tasks[1].payload.tensor_count = 1;
    tasks[1].payload.scalar_count = 1;
    tasks[1].payload.bind_regions(tensor, scalars, nullptr);
    tasks[2].slot.active_mask = LaneMask::aic();
    tasks[3].slot.active_mask = LaneMask::aic();
    tasks[3].payload.scalar_count = 1;
    tasks[3].payload.bind_regions(nullptr, scalars + 8, nullptr);
    const sm_layout::BindUsage usage{4, 0, 1, 16};
    const auto layout = task_image::layout(source(), capacity, usage, true);
    ASSERT_EQ(layout.graph_count, 1U);
    ASSERT_EQ(layout.tensor_slots, 1U);
    auto packed = image(layout.end);
    auto *out = static_cast<char *>(packed.get());
    std::memset(out, 0xa5, layout.end);
    std::vector<HbgImageRelocation> entries;
    ASSERT_EQ(task_image::pack(source(), capacity, usage, layout, {0, 0}, out, 0, true, &entries), layout.end);
    ASSERT_EQ(entries.size(), 1U);
    EXPECT_EQ(entries[0].addr_offset, layout.scalar_pool);
    EXPECT_EQ(entries[0].data_offset, layout.tensor_pool);
    const auto *args = reinterpret_cast<const uint64_t *>(out + layout.scalar_pool);
    EXPECT_EQ(args[0], 0U);
    EXPECT_EQ(task_image::payload(out, layout, 0).scalar_data(), args + 1);
    EXPECT_EQ(task_image::payload(out, layout, 1).scalar_data(), args + 8);
    EXPECT_EQ(args[8], 43U);
    EXPECT_EQ(task_image::payload(out, layout, 2).scalar_data(), args + 16);
    EXPECT_EQ(task_image::payload(out, layout, 3).scalar_data(), args + 24);
    EXPECT_EQ(args[24], 97U);
    for (size_t i = 0; i < (layout.end - layout.scalar_pool) / sizeof(uint64_t); ++i) {
        if (i != 8 && i != 24) EXPECT_EQ(args[i], 0U) << i;
    }
}

TEST_F(CalendarTaskImage, TensorPrefixMovesTheNinthArgumentToASecondLine) {
    constexpr uint32_t line = ARG_POOL_ALIGN / sizeof(uint64_t);
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    for (int i = 0; i < 2; ++i) {
        new (&tensors[i]) simpler::hbg::Tensor{};
        auto &task = *new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
        task.slot.active_mask = LaneMask::aic();
        task.payload.tensor_count = 1;
        task.payload.scalar_count = 7 + i;
        task.payload.bind_regions(tensors + i, scalars + line * i, nullptr);
        std::fill_n(scalars + line * i, 7 + i, 17 + i);
    }
    auto &empty = *new (&handle.header->tasks.task_storage[2]) ChipTaskStorage{};
    empty.slot.active_mask = LaneMask::aic();

    const sm_layout::BindUsage usage{3, 0, 2, 2 * line};
    const auto layout = task_image::layout(source(), capacity, usage, true);
    auto packed = image(layout.end);
    ASSERT_NE(packed, nullptr);
    auto *out = static_cast<char *>(packed.get());
    std::vector<HbgImageRelocation> entries;
    ASSERT_EQ(task_image::pack(source(), capacity, usage, layout, {0, 0}, out, 0, true, &entries), layout.end);
    ASSERT_EQ(entries.size(), 2U);
    alignas(ARG_POOL_ALIGN) uint64_t working[3 * line]{};
    KernelArgumentPool writable{3 * line};
    const auto *pool = reinterpret_cast<const uint64_t *>(out + layout.scalar_pool);
    for (int i = 0; i < 2; ++i) {
        const auto &task = task_image::task_at(out, layout, i);
        const auto tensor_offset = layout.tensor_pool + i * sizeof(*tensors);
        EXPECT_EQ(entries[i].addr_offset, layout.scalar_pool + i * ARG_POOL_ALIGN);
        EXPECT_EQ(entries[i].data_offset, tensor_offset);
        const auto *args = pool + i * line;
        EXPECT_EQ(args[0], 0U);
        EXPECT_EQ(task.payload.scalar_data(), args + 1);
        ASSERT_TRUE(simpler::percounter::bind_calendar_launch_arguments(writable, working, task));
        EXPECT_EQ(working[i * line], reinterpret_cast<uint64_t>(out + tensor_offset));
        for (int j = 1; j <= 7 + i; ++j) {
            EXPECT_EQ(args[j], 17U + i);
            EXPECT_EQ(working[i * line + j], 17U + i);
        }
    }
    EXPECT_TRUE(writable.full());
    EXPECT_EQ(task_image::payload(out, layout, 2).scalar_data(), pool + 3 * line);
}

TEST_F(CalendarTaskImage, WideVectorsAndReplicasKeepEveryAddressAndScalar) {
    using simpler::hbg::Tensor;
    using namespace simpler::percounter;
    constexpr uint64_t slots = 65537 / MAX_SCALAR_ARGS + 1;
    const auto bytes = SharedMemoryHandle::calculate_size(slots);
    mirror = image(bytes);
    ASSERT_TRUE(handle.init(source(), bytes, slots));
    const auto from = sm_layout::segment_offsets(slots);
    auto *tensors = reinterpret_cast<Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &task = *new (source() + from.storage) ChipTaskStorage{};
    task.slot.active_mask = LaneMask::aic();
    task.payload.bind_regions(tensors, scalars, nullptr);
    for (uint32_t i = 0; i < 512; ++i) {
        auto &tensor = *new (&tensors[i]) Tensor{};
        tensor.buffer.addr = 0x400000 + i * 64;
    }
    for (uint32_t i = 0; i < 65537; ++i)
        scalars[i] = UINT64_MAX - i;
    for (const auto &row :
         {std::array<uint32_t, 3>{33, 5, 320},
          {1, 17, 192},
          {41, 5, 384},
          {48, 17, 576},
          {511, 7673, 65472},
          {512, 7673, 65536},
          {0, 65536, 524288},
          {0, 65537, 524352}}) {
        const auto [t, s, vector_bytes] = row;
        SCOPED_TRACE(t);
        SCOPED_TRACE(s);
        task.payload.tensor_count = t;
        task.payload.scalar_count = s;
        const sm_layout::BindUsage used{1, 0, t, s};
        const auto layout = task_image::layout(source(), slots, used);
        ASSERT_EQ(layout.argument_words * sizeof(uint64_t), vector_bytes);
        auto packed = image(layout.end);
        auto *out = static_cast<char *>(packed.get());
        constexpr uint64_t device = 0x800000;
        ASSERT_EQ(task_image::pack(source(), slots, used, layout, {0, 0}, out, device), layout.end);
        const auto &payload = task_image::payload(out, layout, 0);
        const auto check = [&](const uint64_t *args, uint64_t descriptors) {
            for (uint32_t i = 0; i < t; ++i)
                ASSERT_EQ(args[i], descriptors + i * sizeof(Tensor)) << i;
            for (uint32_t i = 0; i < s; ++i)
                ASSERT_EQ(args[t + i], scalars[i]) << i;
            for (uint32_t i = t + s; i < layout.argument_words; ++i)
                EXPECT_EQ(args[i], 0U) << i;
        };
        const auto *args = reinterpret_cast<const uint64_t *>(out + layout.scalar_pool);
        ASSERT_EQ(payload.scalar_data(), args + t);
        check(args, device + layout.tensor_pool);
        const auto stride = t * sizeof(Tensor) + vector_bytes;
        const auto required = 3 * stride;
        auto copies = image(required);
        auto *dest = static_cast<uint8_t *>(copies.get());
        std::memset(dest, 0xa5, required);
        uint64_t first = UINT64_MAX;
        uint64_t cursor = 0;
        constexpr uint64_t copy_base = 0x1000000;
        EXPECT_FALSE(calendar_copy_arguments(dest, copy_base, required - 1, cursor, payload, first));
        EXPECT_EQ(cursor, 0U);
        EXPECT_EQ(first, UINT64_MAX);
        EXPECT_TRUE(std::all_of(dest, dest + required, [](uint8_t byte) {
            return byte == 0xa5;
        }));
        ASSERT_TRUE(calendar_copy_arguments(dest, copy_base, required, cursor, payload, first));
        ASSERT_EQ(cursor, required);
        ASSERT_EQ(first, copy_base + t * sizeof(Tensor));
        for (uint32_t i = 0; i < 3; ++i) {
            const auto *copy = dest + i * stride;
            if (t) ASSERT_EQ(std::memcmp(copy, payload.tensor_data(), t * sizeof(Tensor)), 0);
            check(reinterpret_cast<const uint64_t *>(copy + t * sizeof(Tensor)), copy_base + i * stride);
        }
    }
}

TEST_F(CalendarTaskImage, FullRelocationTableFallsBackWithoutTruncation) {
    using simpler::hbg::Tensor;
    using namespace simpler::percounter;
    constexpr uint64_t limit = UINT16_MAX;
    constexpr uint64_t rows = limit / MAX_TENSOR_ARGS + 1;
    constexpr uint64_t scalar_stride = CHIP_ALIGN_SIZE / sizeof(uint64_t);
    constexpr uint64_t slots = rows + 2;
    constexpr uint64_t vector_words = CHIP_ALIGN_UP(MAX_TENSOR_ARGS + 1, scalar_stride);
    const auto bytes = SharedMemoryHandle::calculate_size(slots);
    mirror = image(bytes);
    ASSERT_TRUE(handle.init(source(), bytes, slots));
    handle.header->tasks.total_tasks = rows;
    const auto from = sm_layout::segment_offsets(slots);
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
        const auto layout = task_image::layout(source(), slots, usage, true);
        ASSERT_EQ(layout.tensor_slots, count);
        ASSERT_EQ(layout.relocatable(), count == limit);
        ASSERT_EQ(layout.fallback_argument_words, count == limit ? 0 : rows * vector_words);
        auto packed = image(layout.end);
        ASSERT_NE(packed, nullptr);
        std::vector<HbgImageRelocation> entries;
        ASSERT_EQ(
            task_image::pack(
                source(), slots, usage, layout, {0, 0}, static_cast<char *>(packed.get()), 0, true,
                layout.relocatable() ? &entries : nullptr
            ),
            layout.end
        );
        ASSERT_EQ(entries.size(), count == limit ? count : 0);
        if (!layout.relocatable()) {
            EXPECT_EQ(
                layout.end,
                CHIP_ALIGN_UP(layout.scalar_pool + usage.scalar_elems * sizeof(uint64_t), HBG_SNAPSHOT_HEADER_BYTES)
            );
        }

        const auto working_bytes = calendar_working_bytes(0, layout.fallback_argument_words);
        ASSERT_EQ(working_bytes, sizeof(SharedMemoryHeader) + layout.fallback_argument_words * sizeof(uint64_t));
        auto working = image(working_bytes);
        ASSERT_NE(working, nullptr);
        auto *header = static_cast<SharedMemoryHeader *>(working.get());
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
            // RTS applies these offsets at the final packet address.
            for (const auto &entry : entries) {
                ASSERT_GE(entry.addr_offset, layout.scalar_pool);
                ASSERT_LE(entry.addr_offset + sizeof(uint64_t), layout.end);
                ASSERT_GE(entry.data_offset, layout.tensor_pool);
                ASSERT_LE(entry.data_offset + sizeof(Tensor), layout.scalar_pool);
                const auto address = reinterpret_cast<uint64_t>(data + entry.data_offset);
                std::memcpy(data + entry.addr_offset, &address, sizeof(address));
            }
            std::memset(working.get(), 0xcc, working_bytes);
            const auto maintain = [](const void *, size_t) {};
            ASSERT_EQ(restore_calendar_execution_image(launch, packet_bytes, maintain, maintain), 0);
            const auto *initial = header->tasks.initial_storage;
            ASSERT_EQ(initial, reinterpret_cast<const ChipTaskStorage *>(data + layout.storage));
            const auto *descriptors = reinterpret_cast<const Tensor *>(data + layout.tensor_pool);
            auto *storage = reinterpret_cast<uint64_t *>(header + 1);
            KernelArgumentPool pool{layout.fallback_argument_words};
            for (uint64_t i = 0; i < rows; ++i) {
                const auto &task = initial[i];
                const auto n = tasks[i].payload.tensor_count;
                ASSERT_EQ(task.payload.tensor_count, n);
                ASSERT_EQ(task.payload.scalar_count, 1);
                const uint64_t *args;
                if (layout.relocatable()) {
                    args = task.payload.scalar_data() - n;
                } else {
                    args = storage + i * vector_words;
                    ASSERT_TRUE(bind_calendar_launch_arguments(pool, storage, task));
                }
                ASSERT_EQ(reinterpret_cast<uintptr_t>(args) % ARG_POOL_ALIGN, 0U);
                for (int32_t j = 0; j < n; ++j) {
                    const auto index = i * MAX_TENSOR_ARGS + j;
                    ASSERT_EQ(args[j], reinterpret_cast<uint64_t>(&descriptors[index])) << index;
                    ASSERT_EQ(descriptors[index].buffer.addr, tensors[index].buffer.addr) << index;
                }
                ASSERT_EQ(args[n], UINT64_MAX - i) << i;
            }
            EXPECT_TRUE(pool.full());
        }
    }

    // Graph shells and dependency-only rows do not consume writable kernel vectors.
    auto &shell = *new (&tasks[rows]) ChipTaskStorage{};
    shell.slot.task_kind = TaskKind::GRAPH;
    new (&tasks[rows + 1]) ChipTaskStorage{};
    handle.header->tasks.total_tasks = slots;
    const auto mixed = task_image::layout(source(), slots, {slots, 0, limit + 1, rows * scalar_stride}, true);
    ASSERT_EQ(mixed.graph_count, 1U);
    ASSERT_EQ(mixed.fallback_argument_words, rows * vector_words);
    EXPECT_EQ(
        calendar_working_bytes(mixed.graph_count, mixed.fallback_argument_words),
        sizeof(SharedMemoryHeader) + sizeof(ChipTaskStorage) + rows * vector_words * sizeof(uint64_t)
    );

    // One wide task can fill the table even when the entire launch has only one task.
    handle.header->tasks.total_tasks = 1;
    for (const uint64_t count : {limit, limit + 1}) {
        tasks[0].payload.tensor_count = count;
        const sm_layout::BindUsage usage{1, 0, count, 1};
        const auto layout = task_image::layout(source(), slots, usage, true);
        ASSERT_EQ(layout.tensor_slots, count);
        ASSERT_EQ(layout.relocatable(), count == limit);
        auto packed = image(layout.end);
        auto *out = static_cast<char *>(packed.get());
        std::vector<HbgImageRelocation> entries;
        ASSERT_EQ(
            task_image::pack(
                source(), slots, usage, layout, {0, 0}, out, 0, true, layout.relocatable() ? &entries : nullptr
            ),
            layout.end
        );
        const auto &task = task_image::task_at(out, layout, 0);
        if (layout.relocatable()) {
            ASSERT_EQ(entries.size(), count);
            EXPECT_EQ(entries.back().data_offset, layout.tensor_pool + (count - 1) * sizeof(Tensor));
            EXPECT_EQ(entries.back().addr_offset, layout.scalar_pool + (count - 1) * sizeof(uint64_t));
        } else {
            ASSERT_EQ(layout.fallback_argument_words, 65544U);
            auto working = image(65544 * sizeof(uint64_t));
            auto *args = static_cast<uint64_t *>(working.get());
            KernelArgumentPool pool{layout.fallback_argument_words};
            ASSERT_TRUE(bind_calendar_launch_arguments(pool, args, task));
            ASSERT_TRUE(pool.full());
            EXPECT_EQ(args[count - 1], reinterpret_cast<uint64_t>(task.payload.tensor_data() + count - 1));
            EXPECT_EQ(args[count], UINT64_MAX);
        }
    }
}

TEST_F(CalendarTaskImage, WorkingVectorsReserveThePredicateBeforeAdvancingToTheNextLine) {
    using namespace simpler::percounter;
    constexpr size_t line = ARG_POOL_ALIGN / sizeof(uint64_t);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + sm_layout::segment_offsets(capacity).scalar_pool);
    auto *tasks = handle.header->tasks.task_storage;
    auto &first = *new (&tasks[0]) ChipTaskStorage{};
    first.slot.active_mask = LaneMask::aic();
    first.slot.task_attrs.set_predicate();
    first.payload.predicate = {0x10000, 17, 4, PredicateOp::EQ};
    first.payload.scalar_count = line - 1;
    first.payload.bind_regions(nullptr, scalars, nullptr);
    std::fill_n(scalars, line - 1, 43);
    auto &empty = *new (&tasks[1]) ChipTaskStorage{};
    empty.slot.active_mask = LaneMask::aic();

    alignas(ARG_POOL_ALIGN) uint64_t words[3 * line]{};
    KernelArgumentPool short_pool{2 * line - 1};
    ASSERT_FALSE(bind_calendar_launch_arguments(short_pool, words, first));
    ASSERT_EQ(short_pool.used, 0U);
    EXPECT_EQ(words[0], 0U);
    KernelArgumentPool pool{3 * line};
    ASSERT_TRUE(bind_calendar_launch_arguments(pool, words, first));
    ASSERT_EQ(pool.used, 2 * line);
    EXPECT_EQ(words[line - 2], 43U);
    DispatchPredicate predicate{};
    std::memcpy(&predicate, static_cast<const void *>(words + 2 * line - CALENDAR_PREDICATE_WORDS), sizeof(predicate));
    EXPECT_EQ(predicate.addr, first.payload.predicate.addr);
    EXPECT_EQ(predicate.target, 17);
    EXPECT_EQ(predicate.elem_size, 4U);
    EXPECT_EQ(predicate.op, PredicateOp::EQ);
    ASSERT_TRUE(bind_calendar_launch_arguments(pool, words, empty));
    EXPECT_TRUE(pool.full());
}

TEST_F(CalendarTaskImage, ScalarsAndKernelArgumentsUseTheSameStorage) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &first = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    auto &scalar_only = *new (&handle.header->tasks.task_storage[1]) ChipTaskStorage{};
    first.slot.active_mask = LaneMask::aic();
    scalar_only.slot.active_mask = LaneMask::aic();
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
    const auto layout = task_image::layout(source(), capacity, usage);
    auto packed = image(layout.end);
    constexpr uint64_t device_base = 0x10000000;
    ASSERT_EQ(
        task_image::pack(
            source(), capacity, usage, layout, {0x40000, 128}, static_cast<char *>(packed.get()), device_base
        ),
        layout.end
    );
    auto *args = reinterpret_cast<uint64_t *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    const auto &payload = task_image::payload(packed.get(), layout, 0);
    EXPECT_EQ(payload.scalar_data(), args + 2);
    EXPECT_EQ(args[0], device_base + layout.tensor_pool);
    EXPECT_EQ(args[1], device_base + layout.tensor_pool + sizeof(simpler::hbg::Tensor));
    EXPECT_EQ(args[2], 17U);
    EXPECT_EQ(args[3], UINT64_MAX);
    EXPECT_EQ(args[4], 0x123456789abcdef0ULL);
    EXPECT_EQ(payload.tensor_data()[0].buffer.addr, 0x40000U);
    EXPECT_EQ(payload.tensor_data()[1].buffer.addr, 0x40010U);
    args[2] = 93;
    EXPECT_EQ(payload.scalar_data()[0], 93U);
    EXPECT_EQ(task_image::payload(packed.get(), layout, 1).scalar_data(), args + ARG_POOL_ALIGN / sizeof(uint64_t));
    EXPECT_EQ(layout.end, layout.scalar_pool + 2 * ARG_POOL_ALIGN);

    constexpr uint64_t kernels[PLATFORM_CORES_PER_BLOCKDIM]{7, 0, 0};
    for (uint32_t i = 0; i != 2; ++i) {
        const auto &packed_payload = task_image::payload(packed.get(), layout, i);
        const auto *words = packed_payload.scalar_data() - packed_payload.tensor_count;
        const uint64_t argument_address = device_base + layout.scalar_pool + i * ARG_POOL_ALIGN;
        simpler::percounter::PercounterCounter counter{};
        ASSERT_EQ(
            simpler::percounter::percounter_prepare_argument_metadata(
                counter, kernels, 1, argument_address, words, packed_payload.tensor_count, packed_payload.scalar_count
            ),
            SchedulerGraphResult::OK
        );
        EXPECT_EQ(counter.prefetch.argument_count, i == 0 ? 5U : 1U);
        if (i == 0) {
            const auto descriptor_offset =
                reinterpret_cast<uintptr_t>(packed_payload.tensor_data()) - reinterpret_cast<uintptr_t>(packed.get());
            EXPECT_EQ(counter.arguments_address - counter.prefetch.tensor_distance, device_base + descriptor_offset);
            EXPECT_EQ(counter.prefetch.tensor_count, 2U);
        } else {
            EXPECT_EQ(words[0], 93U);
            EXPECT_EQ(counter.prefetch.tensor_distance, 0U);
            EXPECT_EQ(counter.prefetch.tensor_count, 0U);
        }
    }
}

TEST_F(CalendarTaskImage, WideGraphBoundaryDoesNotConsumeAKernelVector) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &graph = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    graph.slot.task_kind = TaskKind::GRAPH;
    graph.payload.scalar_count = GRAPH_MAX_SCALAR_ARGS;
    graph.payload.bind_regions(nullptr, scalars, nullptr);
    auto &ordinary = *new (&handle.header->tasks.task_storage[1]) ChipTaskStorage{};
    ordinary.slot.active_mask = LaneMask::aic();
    ordinary.payload.scalar_count = 1;
    ordinary.payload.bind_regions(nullptr, scalars + GRAPH_MAX_SCALAR_ARGS, nullptr);
    for (uint32_t i = 0; i < GRAPH_MAX_SCALAR_ARGS + 1; ++i)
        scalars[i] = 100 + i;
    const sm_layout::BindUsage usage{2, 0, 0, GRAPH_MAX_SCALAR_ARGS + 8};
    const auto layout = task_image::layout(source(), capacity, usage);
    auto packed = image(layout.end);
    ASSERT_EQ(
        task_image::pack(
            source(), capacity, usage, layout, {HEAP_VIRTUAL_BASE, 0}, static_cast<char *>(packed.get()), 0x10000000
        ),
        layout.end
    );
    const auto *args = reinterpret_cast<const uint64_t *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    const auto &boundary = task_image::payload(packed.get(), layout, 0);
    EXPECT_EQ(boundary.scalar_data(), args);
    for (uint32_t i = 0; i < GRAPH_MAX_SCALAR_ARGS; ++i)
        EXPECT_EQ(boundary.scalar_data()[i], 100 + i);
    EXPECT_EQ(task_image::payload(packed.get(), layout, 1).scalar_data(), args + GRAPH_MAX_SCALAR_ARGS);
    EXPECT_EQ(args[GRAPH_MAX_SCALAR_ARGS], 100 + GRAPH_MAX_SCALAR_ARGS);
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
        task_image::pack(
            source(), capacity, usage, layout, {heap_base, 8192}, static_cast<char *>(packed.get()), 0x10000000
        ),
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

TEST_F(CalendarTaskImage, LayoutRejectsNegativeCountsAndOutOfRangeSources) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &entry = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    entry.slot.active_mask = LaneMask::aic();
    entry.payload.tensor_count = MAX_TENSOR_ARGS;
    entry.payload.scalar_count = MAX_SCALAR_ARGS;
    entry.payload.bind_regions(tensors, scalars, nullptr);
    const sm_layout::BindUsage ok_usage{1, 0, MAX_TENSOR_ARGS, MAX_SCALAR_ARGS};
    EXPECT_NO_THROW(task_image::layout(source(), capacity, ok_usage));

    // Scalar pointer landing at the exact used-prefix end (still inside reserved pool) must fail.
    entry.payload.tensor_count = 0;
    entry.payload.scalar_count = 1;
    entry.payload.bind_regions(nullptr, scalars + 1, nullptr);
    const sm_layout::BindUsage tight_usage{1, 0, 0, 1};
    EXPECT_THROW(task_image::layout(source(), capacity, tight_usage), AssertionError);

    // The used source prefix bounds each column independently.
    entry.payload.tensor_count = MAX_TENSOR_ARGS + 1;
    entry.payload.scalar_count = MAX_SCALAR_ARGS;
    entry.payload.bind_regions(tensors, scalars, nullptr);
    const sm_layout::BindUsage over_tensors{1, 0, MAX_TENSOR_ARGS + 1, MAX_SCALAR_ARGS};
    EXPECT_NO_THROW(task_image::layout(source(), capacity, over_tensors));
    EXPECT_THROW(task_image::layout(source(), capacity, ok_usage), AssertionError);

    entry.payload.tensor_count = MAX_TENSOR_ARGS;
    entry.payload.scalar_count = MAX_SCALAR_ARGS + 1;
    entry.payload.bind_regions(tensors, scalars, nullptr);
    const sm_layout::BindUsage over_scalars{1, 0, MAX_TENSOR_ARGS, MAX_SCALAR_ARGS + 1};
    EXPECT_NO_THROW(task_image::layout(source(), capacity, over_scalars));
    EXPECT_THROW(task_image::layout(source(), capacity, ok_usage), AssertionError);
    entry.payload.scalar_count = -1;
    EXPECT_THROW(task_image::layout(source(), capacity, ok_usage), AssertionError);
    entry.payload.scalar_count = 0;
    entry.payload.tensor_count = -1;
    EXPECT_THROW(task_image::layout(source(), capacity, ok_usage), AssertionError);
}

TEST_F(CalendarTaskImage, LayoutRejectsUnrepresentableAddressesBeforePacking) {
    auto &entry = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    entry.slot.active_mask = LaneMask::aic();
    const sm_layout::BindUsage used{1, 0, 0, 0};
    const auto layout = task_image::layout(source(), capacity, used);
    auto packed = image(layout.end);
    EXPECT_THROW(
        task_image::pack(source(), capacity, used, layout, {0, 0}, static_cast<char *>(packed.get()), UINT64_MAX - 63),
        AssertionError
    );
    EXPECT_THROW(task_image::layout(source(), UINT64_MAX, used), AssertionError);
}

TEST(CalendarTaskImageChunked, PackOver64TasksAndTensorsWithCanaryAndGraphScalars) {
    // The last vector in the first tile spans two lines. The next tile continues after both.
    constexpr uint64_t kCap = 72;
    constexpr uint64_t kTasks = 70;
    constexpr int32_t kLineWords = ARG_POOL_ALIGN / sizeof(uint64_t);
    constexpr uint64_t kWideTask = 63;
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
            entry.slot.active_mask = LaneMask::aic();
            entry.payload.tensor_count = 1;
            entry.payload.scalar_count = i == kWideTask ? kLineWords : 1;
            entry.payload.bind_regions(tensors + t_cursor, scalars + s_cursor, nullptr);
            new (&tensors[t_cursor]) simpler::hbg::Tensor{};
            const uint64_t addr = (i % 2 == 0) ? (HEAP_VIRTUAL_BASE + t_cursor * 64) : (0x80000000ULL + t_cursor * 64);
            tensors[t_cursor].init_external(
                reinterpret_cast<void *>(addr), 32, shape, 1, DataType::UINT32, 0, false, AddressSpace::DEVICE
            );
            for (int32_t j = 0; j < entry.payload.scalar_count; ++j)
                scalars[s_cursor++] = 0x20000ULL + i + j;
            ++t_cursor;
        }
    }
    ASSERT_GT(t_cursor, 64U);

    const sm_layout::BindUsage usage{kTasks, 0, t_cursor, s_cursor};
    const auto layout = task_image::layout(src, kCap, usage);
    EXPECT_EQ(layout.tensor_pool, layout.storage + CHIP_ALIGN_UP(kTasks * sizeof(ChipTaskStorage), CHIP_ALIGN_SIZE));
    EXPECT_EQ(layout.end % HBG_SNAPSHOT_HEADER_BYTES, 0u);
    Memory packed(std::aligned_alloc(CHIP_ALIGN_SIZE, layout.end), std::free);
    ASSERT_NE(packed, nullptr);
    std::memset(packed.get(), 0xAA, layout.end);

    constexpr uint64_t kHeapBase = 0x500000ULL;
    constexpr uint64_t kDeviceBase = 0x20000000ULL;
    ASSERT_EQ(
        task_image::pack(
            src, kCap, usage, layout, {kHeapBase, t_cursor * 64 + 64}, static_cast<char *>(packed.get()), kDeviceBase
        ),
        layout.end
    );

    const auto *words = reinterpret_cast<const uint64_t *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    constexpr uint64_t argument_bytes = (kTasks + 1) * ARG_POOL_ALIGN;
    ASSERT_EQ(layout.end, CHIP_ALIGN_UP(layout.scalar_pool + argument_bytes, HBG_SNAPSHOT_HEADER_BYTES));
    uint64_t expected_t = 0;
    for (uint64_t i = 0; i < kTasks; ++i) {
        const auto &p = task_image::payload(packed.get(), layout, i);
        ASSERT_EQ(p.scalar_data(), words + p.tensor_count);
        if (i == 5 || i == 67) {
            ASSERT_EQ(p.scalar_count, 3);
            EXPECT_EQ(p.scalar_data()[0], 0x1000ULL + i * 10 + 0);
            EXPECT_EQ(p.scalar_data()[1], 0x1000ULL + i * 10 + 1);
            EXPECT_EQ(p.scalar_data()[2], 0x1000ULL + i * 10 + 2);
        } else {
            EXPECT_EQ(words[0], kDeviceBase + layout.tensor_pool + expected_t * sizeof(simpler::hbg::Tensor));
            ASSERT_EQ(p.scalar_count, i == kWideTask ? kLineWords : 1);
            for (int32_t j = 0; j < p.scalar_count; ++j)
                EXPECT_EQ(words[1 + j], 0x20000ULL + i + j);
            const uint64_t expected_addr =
                (i % 2 == 0) ? (kHeapBase + expected_t * 64) : (0x80000000ULL + expected_t * 64);
            EXPECT_EQ(p.tensor_data()[0].buffer.addr, expected_addr);
            ++expected_t;
        }
        const size_t span = i == kWideTask ? 2 * kLineWords : kLineWords;
        for (size_t w = p.tensor_count + p.scalar_count; w < span; ++w)
            EXPECT_EQ(words[w], 0ULL);
        words += span;
    }
    // The snapshot may need additional padding after the final vector.
    const auto *raw = static_cast<const uint8_t *>(packed.get());
    for (uint64_t off = layout.scalar_pool + argument_bytes; off < layout.end; ++off) {
        EXPECT_EQ(raw[off], 0U);
    }
}
}  // namespace
