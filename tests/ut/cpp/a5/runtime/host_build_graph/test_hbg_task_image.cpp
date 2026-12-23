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
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>

#include "aicpu/hbg_execution_image.h"
#include "image_pack.h"
#include "scheduler/argument_metadata.h"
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
    const auto payload_end = layout.scalar_pool + sizeof(DispatchPayload);
    ASSERT_EQ(layout.scalar_pool, layout.storage + sizeof(ChipTaskStorage));
    ASSERT_EQ(layout.end, CHIP_ALIGN_UP(payload_end, HBG_SNAPSHOT_HEADER_BYTES));

    auto packed = image(layout.end + CHIP_ALIGN_SIZE);
    ASSERT_NE(packed, nullptr);
    auto *out = static_cast<char *>(packed.get());
    std::memset(out, 0x5a, layout.end + CHIP_ALIGN_SIZE);
    ASSERT_EQ(task_image::pack(source, kTasks, usage, layout, {0, 0}, out, 0), layout.end);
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
    tasks[0].payload.tensor_count = 1;
    tasks[0].payload.bind_regions(tensor, nullptr, nullptr);
    tasks[1].slot.task_kind = TaskKind::GRAPH;
    tasks[1].payload.tensor_count = 1;
    tasks[1].payload.scalar_count = 1;
    tasks[1].payload.bind_regions(tensor, scalars, nullptr);
    tasks[3].payload.scalar_count = 1;
    tasks[3].payload.bind_regions(nullptr, scalars + 8, nullptr);
    const sm_layout::BindUsage usage{4, 0, 1, 16};
    task_image::PacketLayout packet;
    const auto layout = task_image::layout(source(), capacity, usage, &packet);
    ASSERT_TRUE(packet.has_graph);
    ASSERT_EQ(packet.tensor_slots, 1U);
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

TEST_F(CalendarTaskImage, FullRelocationTableFallsBackWithoutTruncation) {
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
        payload.tensor_count = MAX_TENSOR_ARGS;
        payload.scalar_count = 1;
        scalars[i * scalar_stride] = UINT64_MAX - i;
        payload.bind_regions(tensors + i * MAX_TENSOR_ARGS, scalars + i * scalar_stride, nullptr);
    }

    for (const uint64_t count : {limit, limit + 1}) {
        SCOPED_TRACE(count);
        tasks[rows - 1].payload.tensor_count = count - (rows - 1) * MAX_TENSOR_ARGS;
        const sm_layout::BindUsage usage{rows, 0, count, rows * scalar_stride};
        task_image::PacketLayout packet;
        const auto layout = task_image::layout(source(), rows, usage, &packet);
        ASSERT_EQ(packet.tensor_slots, count);
        ASSERT_EQ(packet.relocatable(), count == limit);
        auto packed = image(layout.end);
        ASSERT_NE(packed, nullptr);
        std::vector<HbgImageRelocation> entries;
        ASSERT_EQ(
            task_image::pack(
                source(), rows, usage, layout, {0, 0}, static_cast<char *>(packed.get()), 0, true,
                packet.relocatable() ? &entries : nullptr
            ),
            layout.end
        );
        ASSERT_EQ(entries.size(), count == limit ? count : 0);
        if (!packet.relocatable()) {
            EXPECT_EQ(
                layout.end,
                CHIP_ALIGN_UP(layout.scalar_pool + usage.scalar_elems * sizeof(uint64_t), HBG_SNAPSHOT_HEADER_BYTES)
            );
        }

        const auto working_bytes = calendar_working_bytes(packet.relocatable() ? 0 : rows);
        auto working = image(working_bytes);
        ASSERT_NE(working, nullptr);
        auto *header = static_cast<SharedMemoryHeader *>(working.get());
        auto *bindings = reinterpret_cast<CalendarTaskBinding *>(header + 1);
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
            for (uint64_t i = 0; i < rows; ++i) {
                const auto &task = initial[i];
                const auto n = tasks[i].payload.tensor_count;
                ASSERT_EQ(task.payload.tensor_count, n);
                ASSERT_EQ(task.payload.scalar_count, 1);
                const uint64_t *args;
                if (packet.relocatable()) {
                    args = task.payload.scalar_data() - n;
                } else {
                    ASSERT_TRUE(bind_calendar_launch_arguments(bindings[i], task));
                    args = bindings[i].ordinary.arguments.args;
                }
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

TEST_F(CalendarTaskImage, ScalarsAndKernelArgumentsUseTheSameStorage) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &first = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    auto &scalar_only = *new (&handle.header->tasks.task_storage[1]) ChipTaskStorage{};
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
    auto *args = reinterpret_cast<DispatchPayload *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    const auto &payload = task_image::payload(packed.get(), layout, 0);
    EXPECT_EQ(payload.scalar_data(), args[0].args + 2);
    EXPECT_EQ(args[0].args[0], device_base + layout.tensor_pool);
    EXPECT_EQ(args[0].args[1], device_base + layout.tensor_pool + 128);
    EXPECT_EQ(args[0].args[2], 17U);
    EXPECT_EQ(args[0].args[3], UINT64_MAX);
    EXPECT_EQ(args[0].args[4], 0x123456789abcdef0ULL);
    EXPECT_EQ(payload.tensor_data()[0].buffer.addr, 0x40000U);
    EXPECT_EQ(payload.tensor_data()[1].buffer.addr, 0x40010U);
    args[0].args[2] = 93;
    EXPECT_EQ(payload.scalar_data()[0], 93U);
    EXPECT_EQ(task_image::payload(packed.get(), layout, 1).scalar_data(), args[1].args);
    EXPECT_EQ(layout.end, layout.scalar_pool + 2 * sizeof(DispatchPayload));

    constexpr uint64_t kernels[PLATFORM_CORES_PER_BLOCKDIM]{7, 0, 0};
    for (uint32_t i = 0; i != 2; ++i) {
        const auto &packed_payload = task_image::payload(packed.get(), layout, i);
        const uint64_t argument_address = device_base + layout.scalar_pool + i * sizeof(DispatchPayload);
        simpler::percounter::PercounterCounter counter{};
        ASSERT_EQ(
            simpler::percounter::percounter_prepare_argument_metadata(
                counter, kernels, 1, argument_address, &args[i], packed_payload.tensor_count,
                packed_payload.scalar_count
            ),
            SchedulerGraphResult::OK
        );
        EXPECT_EQ(counter.prefetch.argument_bytes, 64U);
        if (i == 0) {
            const auto descriptor_offset =
                reinterpret_cast<uintptr_t>(packed_payload.tensor_data()) - reinterpret_cast<uintptr_t>(packed.get());
            EXPECT_EQ(counter.arguments_address - counter.prefetch.tensor_distance, device_base + descriptor_offset);
            EXPECT_EQ(counter.prefetch.tensor_bytes, 256U);
        } else {
            EXPECT_EQ(args[i].args[0], 93U);
            EXPECT_EQ(counter.prefetch.tensor_distance, 0U);
            EXPECT_EQ(counter.prefetch.tensor_bytes, 0U);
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
    auto *args = reinterpret_cast<DispatchPayload *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    const auto &boundary = task_image::payload(packed.get(), layout, 0);
    EXPECT_EQ(boundary.scalar_data(), reinterpret_cast<uint64_t *>(args + 2));
    for (uint32_t i = 0; i < GRAPH_MAX_SCALAR_ARGS; ++i)
        EXPECT_EQ(boundary.scalar_data()[i], 100 + i);
    EXPECT_EQ(task_image::payload(packed.get(), layout, 1).scalar_data(), args[1].args);
    EXPECT_EQ(args[1].args[0], 100 + GRAPH_MAX_SCALAR_ARGS);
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

TEST_F(CalendarTaskImage, LayoutRejectsPlainTaskExceedingDispatchPayloadLimitAndOutOfRangeScalar) {
    const auto from = sm_layout::segment_offsets(capacity);
    auto *scalars = reinterpret_cast<uint64_t *>(source() + from.scalar_pool);
    auto &entry = *new (&handle.header->tasks.task_storage[0]) ChipTaskStorage{};
    auto *tensors = reinterpret_cast<simpler::hbg::Tensor *>(source() + from.tensor_pool);
    // 48 total args (MAX_TENSOR_ARGS=32 + MAX_SCALAR_ARGS=16) fits exactly in DispatchPayload.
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

    // 49 total args on a plain task (33 tensors + 16 scalars, or 32 tensors + 17 scalars) overflows DispatchPayload.
    entry.payload.tensor_count = MAX_TENSOR_ARGS + 1;
    entry.payload.scalar_count = MAX_SCALAR_ARGS;
    entry.payload.bind_regions(tensors, scalars, nullptr);
    const sm_layout::BindUsage over_tensors{1, 0, MAX_TENSOR_ARGS + 1, MAX_SCALAR_ARGS};
    EXPECT_THROW(task_image::layout(source(), capacity, over_tensors), AssertionError);

    entry.payload.tensor_count = MAX_TENSOR_ARGS;
    entry.payload.scalar_count = MAX_SCALAR_ARGS + 1;
    entry.payload.bind_regions(tensors, scalars, nullptr);
    const sm_layout::BindUsage over_scalars{1, 0, MAX_TENSOR_ARGS, MAX_SCALAR_ARGS + 1};
    EXPECT_THROW(task_image::layout(source(), capacity, over_scalars), AssertionError);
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

    auto *args = reinterpret_cast<DispatchPayload *>(static_cast<char *>(packed.get()) + layout.scalar_pool);
    uint64_t expected_t = 0;
    for (uint64_t i = 0; i < kTasks; ++i) {
        const auto &p = task_image::payload(packed.get(), layout, i);
        if (i == 5 || i == 67) {
            // Graph task's DispatchPayload slot must be completely zeroed (no 0xAA residue).
            for (size_t w = 0; w < 48; ++w)
                EXPECT_EQ(args[i].args[w], 0ULL);
            ASSERT_EQ(p.scalar_count, 3);
            EXPECT_EQ(p.scalar_data()[0], 0x1000ULL + i * 10 + 0);
            EXPECT_EQ(p.scalar_data()[1], 0x1000ULL + i * 10 + 1);
            EXPECT_EQ(p.scalar_data()[2], 0x1000ULL + i * 10 + 2);
        } else {
            EXPECT_EQ(args[i].args[0], kDeviceBase + layout.tensor_pool + expected_t * sizeof(simpler::hbg::Tensor));
            EXPECT_EQ(args[i].args[1], 0x20000ULL + i);
            // Trailing words of DispatchPayload must be zeroed (no 0xAA canary left).
            for (size_t w = 2; w < 48; ++w)
                EXPECT_EQ(args[i].args[w], 0ULL);
            const uint64_t expected_addr =
                (i % 2 == 0) ? (kHeapBase + expected_t * 64) : (0x80000000ULL + expected_t * 64);
            EXPECT_EQ(p.tensor_data()[0].buffer.addr, expected_addr);
            ++expected_t;
        }
    }
    // Trailing alignment padding after Graph boundary scalars must also be zeroed.
    const uint64_t scalar_used = kTasks * sizeof(DispatchPayload) + 6 * sizeof(uint64_t);
    const auto *raw = static_cast<const uint8_t *>(packed.get());
    for (uint64_t off = layout.scalar_pool + scalar_used; off < layout.end; ++off) {
        EXPECT_EQ(raw[off], 0U);
    }
}
}  // namespace
