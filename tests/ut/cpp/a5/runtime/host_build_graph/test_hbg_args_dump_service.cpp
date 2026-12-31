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

#include <array>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <vector>

#include "host_build_graph/aicpu/args_dump_service.h"
#include "host_build_graph/host/calendar_args_dump.h"
#include "aicpu/dfx_execution_aicpu.h"
#include "task_image_types.h"
#include "host_build_graph/tensor.h"

namespace {
std::function<void(const void *, size_t)> observe_invalidation;
}  // namespace

namespace aicpu_cache_maintenance {
void invalidate_range_impl(const void *address, size_t bytes) {
    if (observe_invalidation) observe_invalidation(address, bytes);
}
void flush_range_impl(const void *, size_t) {}
}  // namespace aicpu_cache_maintenance

namespace {
class ResidentDumpServiceTest : public ::testing::Test {
protected:
    void SetUp() override {
        const size_t bytes = calc_dump_data_size(2);
        shared.reset(static_cast<uint8_t *>(std::aligned_alloc(64, (bytes + 63) / 64 * 64)));
        ASSERT_NE(shared, nullptr);
        std::memset(shared.get(), 0, bytes);
        header = get_dump_header(shared.get());
        header->magic = ARGS_DUMP_MAGIC;
        header->num_dump_threads = 2;
        for (int lane = 0; lane < 2; ++lane) {
            metadata[lane] = std::make_unique<DumpMetaBuffer>();
            states[lane] = get_dump_buffer_state(shared.get(), lane);
            states[lane]->free_queue.buffer_ptrs[0] = reinterpret_cast<uint64_t>(metadata[lane].get());
            states[lane]->free_queue.tail = 1;
            arenas[lane].resize(256 * 1024);
            states[lane]->arena_base = reinterpret_cast<uint64_t>(arenas[lane].data());
            states[lane]->arena_size = arenas[lane].size();
        }
        input.resize(40000);
        for (uint32_t index = 0; index < input.size(); ++index)
            input[index] = index + 100;
        output.resize(input.size(), 7);
        for (uint32_t id = 0; id < storage.size(); ++id) {
            auto &entry = storage[id];
            entry.task.task_id = TaskId::make_global(id);
            entry.task.kernel_id[0] = -1;
            entry.task.kernel_id[1] = 0;
            entry.task.kernel_id[2] = -1;
            entry.payload.tensor_count = 2;
            entry.payload.scalar_count = 0;
            entry.payload.bind_regions(tensors[id].data(), nullptr, nullptr);
            for (uint32_t slot = 0; slot < 2; ++slot) {
                auto &tensor = tensors[id][slot];
                tensor.buffer.addr = reinterpret_cast<uint64_t>(slot == 0 ? input.data() : output.data());
                tensor.buffer.size = input.size() * sizeof(uint32_t);
                tensor.dtype = DataType::UINT32;
                tensor.ndims = 1;
                tensor.shapes[0] = input.size();
                tensor.strides[0] = 1;
                tensor.is_contiguous = true;
            }
        }
        ASSERT_TRUE(scheduler_args_dump_plan_layout(2, 2, 2, true, &layout));
        ASSERT_TRUE(scheduler_args_dump_init_image(image.data(), image.size(), layout, DumpArgsLevel::FULL));
        for (uint64_t id = 0; id < 2; ++id) {
            SchedulerArgsDumpTask task{};
            task.task_ref = id;
            task.task_id = id == 0 ? TaskId::make_global(0) : TaskId::make_sub_task(4, 7);
            task.active_mask = 2;
            task.expected_participants = 1;
            task.kernel_id[0] = task.kernel_id[2] = -1;
            task.kernel_id[1] = 0;
            task.tensor_count = 2;
            // The two tensors have IN and OUT direction respectively.
            task.signature = {{1 | (2 << 2)}, 2};
            task.output_tensor_mask = 2;
            task.tensors_address = reinterpret_cast<uint64_t>(tensors[id].data());
            task.argument_region_base = reinterpret_cast<uint64_t>(&graph_image);
            task.argument_region_bytes = sizeof(graph_image);
            ASSERT_TRUE(scheduler_args_dump_select_task(image.data(), task));
        }
        ASSERT_EQ(reinterpret_cast<SchedulerArgsDumpHeader *>(image.data())->recording_key, 0u);
        set_dump_args_enabled(true);
        set_platform_dump_base(reinterpret_cast<uint64_t>(shared.get()));
        simpler::dfx::device_execution::current.recording_key = recording_key;
        dump_args_init(2, DumpArgsLevel::FULL);
        ASSERT_TRUE(bind_args_dump_recording(image.data()));
        requests = reinterpret_cast<SchedulerArgsDumpRequest *>(image.data() + layout.requests_offset);
        acknowledgements = reinterpret_cast<SchedulerArgsDumpAck *>(image.data() + layout.acknowledgements_offset);
    }
    void TearDown() override {
        observe_invalidation = {};
        set_platform_dump_args_run_terminal(0);
        set_platform_dump_base(0);
        simpler::dfx::device_execution::current.recording_key = 0;
        set_dump_args_enabled(false);
    }
    void request(uint32_t worker, uint32_t task_id, uint64_t cursor = 0, uint64_t byte_cursor = 0) {
        auto *task = scheduler_args_dump_task(image.data(), task_id);
        if (task->before_state == 0) ASSERT_EQ(scheduler_args_dump_enter(task), SchedulerArgsDumpArrival::Publisher);
        task->publisher_before = scheduler_args_dump_publisher(worker);
        auto &request = requests[worker];
        request.recording_key = recording_key;
        request.task_id = task_id;
        request.stage = static_cast<uint64_t>(ArgsDumpStage::BEFORE_DISPATCH);
        request.publisher = scheduler_args_dump_publisher(worker);
        request.arg_index = cursor;
        request.byte_cursor = byte_cursor;
        ++request.tick;
    }
    struct Free {
        void operator()(uint8_t *p) const { std::free(p); }
    };
    static constexpr uint64_t recording_key = UINT64_C(0x1234567800000011);
    std::unique_ptr<uint8_t, Free> shared;
    DumpDataHeader *header{};
    std::array<DumpBufferState *, 2> states{};
    std::array<std::unique_ptr<DumpMetaBuffer>, 2> metadata;
    std::array<std::vector<uint8_t>, 2> arenas;
    struct GraphImage {
        std::array<TaskImageStorage, 2> storage{};
        std::array<std::array<simpler::hbg::Tensor, 2>, 2> tensors{};
        std::array<std::array<uint64_t, 1>, 2> scalars{};
    } graph_image;
    std::array<TaskImageStorage, 2> &storage = graph_image.storage;
    std::array<std::array<simpler::hbg::Tensor, 2>, 2> &tensors = graph_image.tensors;
    std::vector<uint32_t> input, output;
    SchedulerArgsDumpLayout layout{};
    alignas(64) std::array<uint8_t, 4096> image{};
    SchedulerArgsDumpRequest *requests{};
    SchedulerArgsDumpAck *acknowledgements{};
};

TEST_F(ResidentDumpServiceTest, OutputInitializationBindsTheDeviceRecording) {
    const auto *header = reinterpret_cast<const SchedulerArgsDumpHeader *>(image.data());
    EXPECT_EQ(header->recording_key, recording_key);
    simpler::dfx::device_execution::current.recording_key = 0;
    EXPECT_FALSE(bind_args_dump_recording(image.data()));
    simpler::dfx::device_execution::current.recording_key = recording_key + 1;
    ASSERT_TRUE(bind_args_dump_recording(image.data()));
    EXPECT_EQ(header->recording_key, recording_key + 1);
}

TEST_F(ResidentDumpServiceTest, InitializationDoesNotReadUnboundNativeArguments) {
    auto *task = scheduler_args_dump_task(image.data(), 1);
    task->tensors_address = 1;
    bool observed_tensor = false;
    observe_invalidation = [&](const void *address, size_t) {
        if (address == reinterpret_cast<const void *>(UINT64_C(1))) observed_tensor = true;
    };
    ASSERT_TRUE(bind_args_dump_recording(image.data()));
    EXPECT_FALSE(observed_tensor);
    EXPECT_EQ(task->output_tensor_mask, 2u);
}

TEST_F(ResidentDumpServiceTest, ServiceObservesNativeArgumentPoolBeforeCopying) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    bool observed_tensor = false;
    observe_invalidation = [&](const void *address, size_t bytes) {
        if (address == tensors[1].data() && bytes == sizeof(tensors[1][0])) {
            observed_tensor = true;
            input[0] = 777;
        }
    };
    request(0, 1);
    ASSERT_TRUE(service.step());
    EXPECT_TRUE(observed_tensor);
    EXPECT_EQ(*reinterpret_cast<const uint32_t *>(arenas[0].data()), 777u);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, InvalidWholePoolRefusesBeforeAnySourceObservation) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    auto *task = scheduler_args_dump_task(image.data(), 1);
    task->tensors_address = 1;
    bool observed_bad_source = false;
    observe_invalidation = [&](const void *address, size_t) {
        if (address == reinterpret_cast<const void *>(UINT64_C(1))) observed_bad_source = true;
    };
    request(0, 1);
    EXPECT_FALSE(service.step());
    EXPECT_FALSE(observed_bad_source);
    EXPECT_FALSE(service.has_open_record());
    EXPECT_EQ(metadata[0]->count, 0u);
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Aborted);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, LargeInputYieldsAfterOneChunkAndCommitsOnlyAfterAllBytes) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 0);
    ASSERT_TRUE(service.step());
    EXPECT_TRUE(service.has_open_record());
    EXPECT_EQ(acknowledgements[0].byte_cursor, 65536);
    EXPECT_EQ(metadata[0]->count, 0);
    request(0, 0, 0, acknowledgements[0].byte_cursor);
    ASSERT_TRUE(service.step());
    EXPECT_EQ(acknowledgements[0].byte_cursor, 131072);
    EXPECT_EQ(metadata[0]->count, 0);
    request(0, 0, 0, acknowledgements[0].byte_cursor);
    ASSERT_TRUE(service.step());
    EXPECT_FALSE(service.has_open_record());
    EXPECT_EQ(metadata[0]->count, 1);
    EXPECT_EQ(acknowledgements[0].arg_index, 1);
    EXPECT_EQ(std::memcmp(arenas[0].data(), input.data(), input.size() * sizeof(uint32_t)), 0);
    request(0, 0, 1);
    ASSERT_TRUE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Sealed);
    EXPECT_EQ(header->queue_tails[0], 1);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, AnotherWorkerRetriesWithoutLossWhileTheLaneOwnsALargeRecord) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 0);
    ASSERT_TRUE(service.step());
    request(1, 1);
    EXPECT_FALSE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[1]), SchedulerArgsDumpStatus::WouldBlock);
    EXPECT_EQ(states[0]->run_dropped_record_count, 0);
    EXPECT_EQ(metadata[0]->count, 0);
    service.stop();
    EXPECT_FALSE(service.has_open_record());
    EXPECT_EQ(states[0]->arena_write_offset, 0);
    EXPECT_EQ(states[0]->run_dropped_record_count, 1);
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Aborted);
    EXPECT_EQ(metadata[0]->count, 0);
    EXPECT_EQ(header->queue_tails[0], 0);
}

TEST_F(ResidentDumpServiceTest, AnOpenCopyCannotBeReboundOrDetachedFromItsOwner) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 0);
    ASSERT_TRUE(service.step());
    ASSERT_TRUE(service.has_open_record());
    EXPECT_FALSE(service.initialize(nullptr, 0, 1));
    EXPECT_FALSE(service.initialize(image.data(), 0, 1));
    EXPECT_TRUE(service.has_open_record());
    EXPECT_EQ(metadata[0]->count, 0);
    service.stop();
    EXPECT_FALSE(service.has_open_record());
    EXPECT_FALSE(dump_arg_has_open_record(0));
    EXPECT_EQ(states[0]->arena_write_offset, 0);
    EXPECT_EQ(states[0]->run_dropped_record_count, 1);
}

TEST_F(ResidentDumpServiceTest, RefusesStaleRecordingKeyAndWrongPublisherWithoutOpeningARecord) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 0);
    requests[0].recording_key ^= UINT64_C(1) << 40;
    EXPECT_FALSE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Aborted);
    EXPECT_FALSE(service.has_open_record());
    request(0, 0);
    ++requests[0].publisher;
    EXPECT_FALSE(service.step());
    EXPECT_FALSE(service.has_open_record());
    EXPECT_EQ(metadata[0]->count, 0);
    EXPECT_EQ(states[0]->run_dropped_record_count, 0);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, AnotherParticipantPublishesWhileTheLargeCopyRemainsOpen) {
    ResidentArgsDumpService first;
    ResidentArgsDumpService second;
    ASSERT_TRUE(first.initialize(image.data(), 0, 2));
    ASSERT_TRUE(second.initialize(image.data(), 1, 2));
    tensors[1][0].shapes[0] = 1;
    request(0, 0);
    ASSERT_TRUE(first.step());
    ASSERT_TRUE(first.has_open_record());
    request(1, 1);
    ASSERT_TRUE(second.step());
    EXPECT_EQ(metadata[0]->count, 0);
    EXPECT_EQ(metadata[1]->count, 1);
    EXPECT_EQ(metadata[1]->records[0].payload_size, sizeof(uint32_t));
    EXPECT_EQ(std::memcmp(arenas[1].data(), input.data(), sizeof(uint32_t)), 0);
    request(1, 1, 1);
    ASSERT_TRUE(second.step());
    EXPECT_EQ(header->queue_tails[1], 1);
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[1]), SchedulerArgsDumpStatus::Sealed);
    EXPECT_TRUE(first.has_open_record());
    EXPECT_EQ(metadata[0]->count, 0);
    first.stop();
    second.stop();
}

TEST_F(ResidentDumpServiceTest, DiscontinuousAcknowledgedCursorAbortsWithoutPublishingAPartialRecord) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 0);
    ASSERT_TRUE(service.step());
    ASSERT_TRUE(service.has_open_record());
    request(0, 0, 0, acknowledgements[0].byte_cursor + 1);
    EXPECT_FALSE(service.step());
    EXPECT_FALSE(service.has_open_record());
    EXPECT_EQ(metadata[0]->count, 0);
    EXPECT_EQ(states[0]->arena_write_offset, 0);
    EXPECT_EQ(states[0]->run_dropped_record_count, 1);
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Aborted);
    EXPECT_EQ(header->queue_tails[0], 0);
    service.stop();
    EXPECT_EQ(states[0]->run_dropped_record_count, 1);
}

TEST_F(ResidentDumpServiceTest, MixedTaskCapturesItsBoundSignatureWithoutLookingUpKernelIds) {
    auto *task = scheduler_args_dump_task(image.data(), 1);
    task->active_mask = 7;
    task->kernel_id[0] = 1;
    task->kernel_id[1] = 19;
    task->kernel_id[2] = 2031;
    tensors[1][0].shapes[0] = 1;
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 1);
    ASSERT_TRUE(service.step());
    ASSERT_EQ(metadata[0]->count, 1u);
    const auto &record = metadata[0]->records[0];
    EXPECT_EQ(record.arg_index, 0u);
    EXPECT_EQ(record.role, static_cast<uint8_t>(ArgsDumpRole::INPUT));
    ASSERT_EQ(record.func_count, 3u);
    EXPECT_EQ(record.func_ids[0], 1);
    EXPECT_EQ(record.func_ids[1], 19);
    EXPECT_EQ(record.func_ids[2], 2031);
    EXPECT_EQ(*reinterpret_cast<const uint32_t *>(arenas[0].data()), input[0]);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, InvalidBoundSignatureIsRejectedBeforeReadingArguments) {
    scheduler_args_dump_task(image.data(), 1)->signature.count = CORE_MAX_TENSOR_ARGS + 1;
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), 0, 1));
    request(0, 1);
    EXPECT_FALSE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Aborted);
    EXPECT_EQ(metadata[0]->count, 0);
    service.stop();
}

TEST_F(ResidentDumpServiceTest, PackedOrdinaryTaskAndRepeatedGraphBindHighSelectionsFromTheirOwnImages) {
    using namespace simpler::percounter;
    constexpr uint32_t nt = 65, ns = 17;
    constexpr uint32_t slots = 3;
    const auto segments = sm_layout::segment_offsets(slots);
    const uint64_t bytes = segments.end;
    std::unique_ptr<uint8_t, Free> mirror(static_cast<uint8_t *>(std::aligned_alloc(64, bytes)));
    SharedMemoryHandle handle{};
    ASSERT_TRUE(handle.init(mirror.get(), bytes, slots));
    auto *task_tensors = reinterpret_cast<simpler::hbg::Tensor *>(mirror.get() + segments.tensor_pool);
    auto *task_scalars = reinterpret_cast<uint64_t *>(mirror.get() + segments.scalar_pool);
    for (uint32_t i = 0; i < nt; ++i) {
        auto *tensor = new (&task_tensors[i]) simpler::hbg::Tensor{};
        uint32_t shape[]{i == 64 ? static_cast<uint32_t>(input.size()) : 1u};
        tensor->init_external(
            input.data(), shape[0] * sizeof(uint32_t), shape, 1, DataType::UINT32, 0, false, AddressSpace::DEVICE
        );
        tensor->owner_task_id = TaskId::make_global(0);
    }
    std::fill_n(task_scalars, ns, UINT64_C(0));
    task_scalars[16] = UINT64_C(0xf123456789abcdef);
    for (uint32_t i = 0; i < slots; ++i) {
        auto &entry = *new (&handle.header->tasks.task_storage[i]) ChipTaskStorage{};
        entry.task.task_id = TaskId::make_global(i);
        if (i != 0) {
            entry.slot.task_kind = TaskKind::GRAPH;
            entry.task.graph_image_offset = sizeof(GraphImageHeader);
        }
    }
    auto &ordinary = handle.header->tasks.task_storage[0].payload;
    ordinary.bind_regions(task_tensors, task_scalars, nullptr);
    ordinary.tensor_count = nt;
    ordinary.scalar_count = ns;
    const uint64_t selection[] = {0, 1 | (UINT64_C(1) << 17)};
    const uint64_t ambiguity[] = {0, UINT64_C(1) << 17};
    std::array<uint8_t, ns> types{};
    types.fill(static_cast<uint8_t>(DataType::UINT64));
    types[16] = static_cast<uint8_t>(DataType::INT64);
    ArgsDumpSourceView source{selection, ambiguity, types.data(), 2, ns};
    const sm_layout::BindUsage usage{slots, 0, nt, 24};
    const sm_layout::BindUsage full{slots, 0, nt, slots * MAX_SCALAR_ARGS};
    const std::vector<ArgsDumpSourceView> views{source, {}, {}};
    ASSERT_FALSE(sm_layout::pack_dump_sources(handle, slots, full, views));
    ASSERT_FALSE(sm_layout::pack_dump_sources(handle, slots, usage, {source}));
    ASSERT_EQ(ordinary.dump_source_offset, 0u);
    ASSERT_TRUE(sm_layout::pack_dump_sources(handle, slots, usage, views));
    EXPECT_EQ(ordinary.dump_source_offset, segments.scalar_pool + usage.scalar_elems * sizeof(uint64_t));
    EXPECT_EQ(task_scalars[16], UINT64_C(0xf123456789abcdef));
    auto *raw = reinterpret_cast<char *>(mirror.get());
    const auto packed = task_image::layout(raw, slots, usage);
    std::unique_ptr<uint8_t, Free> packet(static_cast<uint8_t *>(std::aligned_alloc(64, packed.end)));
    ASSERT_NE(packet, nullptr);
    ASSERT_EQ(
        task_image::pack(
            raw, slots, usage, packed, {}, reinterpret_cast<char *>(packet.get()),
            reinterpret_cast<uint64_t>(packet.get())
        ),
        packed.end
    );
    EXPECT_EQ(task_image::task_at(packet.get(), packed, 0).payload.dump_source_offset, 0u);
    EXPECT_NE(ordinary.dump_source_offset, 0u);

    Graph graph{};
    graph.task_count = 1;
    graph.off_fanout_offsets = sizeof(Graph) + args_dump_source_bytes(nt, ns);
    graph.off_sub_tasks = graph.off_fanout_offsets;
    graph.total_bytes = graph.off_sub_tasks + sizeof(GraphSubTask);
    const GraphImageHeader frame{GRAPH_IMAGE_OBJECT_MAGIC, graph.graph_key, graph.total_bytes};
    std::vector<std::byte> section(1 + sizeof(frame) + graph.total_bytes);
    const GraphImageView view{section.data() + 1, static_cast<uint32_t>(section.size() - 1)};
    auto *body = section.data() + 1 + sizeof(frame);
    std::memcpy(section.data() + 1, &frame, sizeof(frame));
    std::memcpy(body, &graph, sizeof(graph));
    GraphSubTask child{};
    child.active_mask = LaneMask::aic();
    child.total_required_subtasks = 1;
    child.tensor_count = nt;
    child.scalar_count = ns;
    const uint64_t child_selection[]{UINT64_C(1) << 32, 0};
    source.selection = child_selection;
    ASSERT_TRUE(
        write_args_dump_source(body, graph.off_fanout_offsets, sizeof(Graph), nt, ns, source, child.dump_source_offset)
    );
    std::memcpy(body + graph.off_sub_tasks, &child, sizeof(child));
    const GraphInvocationInput instances[]{{1, 0}, {2, 0}};
    const GraphPlanInput graphs{nullptr, 0, instances, 2};
    std::vector<SchedulerTaskMetadata> shapes(slots);
    shapes[0].active_mask = LaneMask::aic();
    shapes[0].logical_block_num = 1;
    std::array<ArgDirection, nt + ns> directions{};
    std::fill_n(directions.begin(), nt, ArgDirection::IN);
    directions[32] = ArgDirection::OUT;
    directions[64] = ArgDirection::INOUT;
    const auto callable = make_core_callable(directions.data(), directions.size(), nullptr, 0);
    const uint64_t objects[]{reinterpret_cast<uint64_t>(callable.data())};
    Runtime runtime;
    runtime.set_worker_count(2);
    runtime.set_gm_sm_ptr(packet.get());
    runtime.dev.sm_image_bytes = packed.end;
    runtime.set_host_callable_table(objects, 1, nullptr);
    const auto plan = [&](DumpArgsLevel level, CalendarArgsDumpPlan &out) {
        runtime.dev.dump_args_level = static_cast<uint32_t>(level);
        return plan_calendar_args_dump<true>(
            &runtime, handle, packet.get(), packed, shapes, graphs, view, SchedulerCallableAddressSpace::HOST, &out,
            slots + 2
        );
    };
    for (auto level :
         {DumpArgsLevel::OFF, DumpArgsLevel::FULL, DumpArgsLevel::OFF, DumpArgsLevel::HYBRID, DumpArgsLevel::PARTIAL}) {
        CalendarArgsDumpPlan capture{};
        ASSERT_TRUE(plan(level, capture));
        if (level == DumpArgsLevel::OFF) {
            EXPECT_EQ(capture.layout.total_size, 0u);
            EXPECT_EQ(capture.tasks.capacity(), 0u);
            EXPECT_EQ(capture.rows.capacity(), 0u);
            continue;
        }
        ASSERT_EQ(capture.tasks.size(), 3u);
        ASSERT_LE(capture.layout.total_size, image.size());
        ASSERT_TRUE(initialize_calendar_args_dump_image(image.data(), capture, level));
        auto *header = reinterpret_cast<SchedulerArgsDumpHeader *>(image.data());
        for (auto ref : {0u, 3u, 4u}) {
            auto *task = scheduler_args_dump_task(header, ref);
            ASSERT_NE(task, nullptr);
            EXPECT_EQ(task->task_id, ref == 0 ? TaskId::make_global(0) : TaskId::make_sub_task(ref - 2, 0));
            const auto *outputs = scheduler_args_dump_outputs(header, task);
            ASSERT_NE(outputs, nullptr);
            EXPECT_EQ(outputs[0], ref || level == DumpArgsLevel::FULL ? UINT64_C(1) << 32 : 0);
            EXPECT_EQ(outputs[1], !ref || level == DumpArgsLevel::FULL ? 1u : 0u);
        }
        layout = capture.layout;
    }

    dump_args_init(2, DumpArgsLevel::PARTIAL);
    ASSERT_TRUE(bind_args_dump_recording(image.data()));
    requests = reinterpret_cast<SchedulerArgsDumpRequest *>(image.data() + layout.requests_offset);
    acknowledgements = reinterpret_cast<SchedulerArgsDumpAck *>(image.data() + layout.acknowledgements_offset);
    ResidentArgsDumpService service, completion;
    ASSERT_TRUE(service.initialize(image.data(), 0, 2));
    ASSERT_TRUE(completion.initialize(image.data(), 1, 2));
    for (uint64_t offset : {0u, 65536u, 131072u}) {
        request(0, 0, 0, offset);
        ASSERT_TRUE(service.step());
        EXPECT_EQ(acknowledgements[0].arg_index, offset == 131072u ? 65u : 0u);
    }
    ASSERT_EQ(metadata[0]->count, 1u);
    EXPECT_EQ(metadata[0]->records[0].arg_index, 64u);
    EXPECT_EQ(metadata[0]->records[0].role, static_cast<uint8_t>(ArgsDumpRole::INOUT));
    request(0, 0, 65);
    ASSERT_TRUE(service.step());
    ASSERT_EQ(metadata[0]->count, 2u);
    EXPECT_EQ(acknowledgements[0].arg_index, 82u);
    const auto &scalar = metadata[0]->records[1];
    EXPECT_EQ(scalar.arg_index, 81u);
    EXPECT_EQ(scalar.scalar_value, task_scalars[16]);
    EXPECT_EQ(scalar.flags, ARGS_DUMP_RECORD_FLAG_ARG_INDEX_AMBIGUOUS);
    EXPECT_EQ(scalar.dtype, static_cast<uint8_t>(DataType::INT64));
    request(0, 0, 82);
    ASSERT_TRUE(service.step());
    auto *selected = scheduler_args_dump_task(image.data(), 0);
    ASSERT_TRUE(scheduler_args_dump_seal(
        selected, ArgsDumpStage::BEFORE_DISPATCH, acknowledgements[0], recording_key, requests[0].tick
    ));
    input[0] = 987;
    ASSERT_EQ(
        scheduler_args_dump_return(
            selected,
            [] {
                return true;
            }
        ),
        SchedulerArgsDumpArrival::Publisher
    );
    selected->publisher_after = scheduler_args_dump_publisher(1);
    auto &after = requests[1];
    after.recording_key = recording_key;
    after.stage = static_cast<uint64_t>(ArgsDumpStage::AFTER_COMPLETION);
    after.publisher = selected->publisher_after;
    for (uint64_t offset : {0u, 65536u, 131072u}) {
        after.byte_cursor = offset;
        ++after.tick;
        ASSERT_TRUE(completion.step());
    }
    ASSERT_EQ(metadata[1]->count, 1u);
    EXPECT_EQ(metadata[1]->records[0].arg_index, 64u);
    EXPECT_EQ(metadata[1]->records[0].stage, after.stage);
    EXPECT_EQ(*reinterpret_cast<const uint32_t *>(arenas[0].data()), 100u);
    EXPECT_EQ(*reinterpret_cast<const uint32_t *>(arenas[1].data()), 987u);
    after.arg_index = acknowledgements[1].arg_index;
    after.byte_cursor = 0;
    ++after.tick;
    ASSERT_TRUE(completion.step());
    ASSERT_TRUE(scheduler_args_dump_seal(
        selected, ArgsDumpStage::AFTER_COMPLETION, acknowledgements[1], recording_key, after.tick
    ));
    EXPECT_TRUE(scheduler_args_dump_can_complete(selected));
    service.stop();
    completion.stop();

    // FULL needs neither a selection nor scalar metadata for a tensor-only kernel.
    CalendarArgsDumpPlan tensor_only{};
    tensor_only.reserve(1);
    SchedulerArgsDumpTask task{};
    task.active_mask = 1;
    task.expected_participants = 1;
    ASSERT_TRUE(
        append_calendar_args_dump_task<true>(
            tensor_only, runtime, SchedulerCallableAddressSpace::HOST, DumpArgsLevel::FULL, task, nt, 0
        )
    );
    ASSERT_EQ(tensor_only.tasks.size(), 1u);
    ASSERT_TRUE(scheduler_args_dump_plan_layout(1, 1, 1, true, &tensor_only.layout, tensor_only.metadata_bytes));
    ASSERT_LE(tensor_only.layout.total_size, image.size());
    ASSERT_TRUE(initialize_calendar_args_dump_image(image.data(), tensor_only, DumpArgsLevel::FULL));
    auto *tensor_row = scheduler_args_dump_task(image.data(), 0);
    ASSERT_NE(tensor_row, nullptr);
    const auto *output_words =
        scheduler_args_dump_outputs(reinterpret_cast<SchedulerArgsDumpHeader *>(image.data()), tensor_row);
    ASSERT_NE(output_words, nullptr);
    EXPECT_EQ(output_words[1], 1u);
    CalendarArgsDumpPlan rejected{};
    child.dump_source_offset += 8;
    std::memcpy(body + graph.off_sub_tasks, &child, sizeof(child));
    EXPECT_FALSE(plan(DumpArgsLevel::FULL, rejected));
    child.dump_source_offset -= 8;
    std::memcpy(body + graph.off_sub_tasks, &child, sizeof(child));
    ordinary.dump_source_offset = 0;
    rejected = {};
    EXPECT_FALSE(plan(DumpArgsLevel::HYBRID, rejected));
    EXPECT_TRUE(rejected.tasks.empty());
    rejected = {};
    ASSERT_TRUE(plan(DumpArgsLevel::PARTIAL, rejected));
    ASSERT_EQ(rejected.tasks.size(), 2u);
    EXPECT_EQ(rejected.tasks[0].task_id, TaskId::make_sub_task(1, 0));
    EXPECT_EQ(rejected.tasks[1].task_id, TaskId::make_sub_task(2, 0));
}

TEST_F(ResidentDumpServiceTest, SparseScalarAboveUint16UsesItsActualSlotAndRejectsTruncatedMetadata) {
    using namespace simpler::percounter;
    constexpr uint32_t count = 65537;
    constexpr auto words = args_dump_mask_words(count);
    std::vector<uint64_t> scalars(count, 9), bits(words);
    std::vector<uint8_t> types(count, static_cast<uint8_t>(DataType::UINT64));
    std::vector<uint8_t> source(8 + args_dump_source_bytes(0, count));
    auto callable = make_core_callable(nullptr, 0, nullptr, 0);
    const uint64_t objects[]{reinterpret_cast<uint64_t>(callable.data())};
    Runtime runtime;
    runtime.set_host_callable_table(objects, 1, nullptr);
    SchedulerArgsDumpTask task{};
    task.task_id = TaskId::make_global(0);
    task.active_mask = 1;
    task.expected_participants = 1;
    task.argument_region_base = task.scalars_address = reinterpret_cast<uint64_t>(scalars.data());
    task.argument_region_bytes = scalars.size() * sizeof(uint64_t);
    CalendarArgsDumpPlan plan{};
    plan.reserve(1);
    constexpr auto level = DumpArgsLevel::PARTIAL;
    const auto append = [&] {
        uint32_t offset = 0;
        if (!write_args_dump_source(
                source.data(), source.size(), 8, 0, count, {bits.data(), bits.data(), types.data(), words, count},
                offset
            ))
            return false;
        return append_calendar_args_dump_task<true>(
            plan, runtime, SchedulerCallableAddressSpace::HOST, level, task, 0, count, source.data(), source.size(),
            offset
        );
    };
    ASSERT_TRUE(append());
    EXPECT_TRUE(plan.tasks.empty());
    EXPECT_EQ(plan.metadata_bytes, 0u);
    bits.back() = 1;
    scalars.back() = 12345;
    ASSERT_TRUE(append());
    ASSERT_EQ(plan.tasks.size(), 1u);
    const auto metadata_bytes = plan.metadata_bytes;
    const auto *tasks = plan.tasks.data();
    const auto *rows = plan.rows.data();
    EXPECT_FALSE(append());
    EXPECT_EQ(plan.tasks.size(), 1u);
    EXPECT_EQ(plan.rows.size(), 1u);
    EXPECT_EQ(plan.tasks.data(), tasks);
    EXPECT_EQ(plan.rows.data(), rows);
    EXPECT_EQ(plan.metadata_bytes, metadata_bytes);
    ASSERT_TRUE(scheduler_args_dump_plan_layout(1, 1, 1, true, &plan.layout, plan.metadata_bytes));
    std::unique_ptr<uint8_t, Free> run(static_cast<uint8_t *>(std::aligned_alloc(64, plan.layout.total_size)));
    ASSERT_NE(run, nullptr);
    ASSERT_TRUE(initialize_calendar_args_dump_image(run.get(), plan, level));
    dump_args_init(2, level);
    ASSERT_TRUE(bind_args_dump_recording(run.get()));
    auto *header = reinterpret_cast<SchedulerArgsDumpHeader *>(run.get());
    auto *selected = scheduler_args_dump_task(run.get(), 0);
    ASSERT_NE(selected, nullptr);
    EXPECT_EQ(selected->scalar_count, count);
    auto &request = *reinterpret_cast<SchedulerArgsDumpRequest *>(run.get() + header->requests_offset);
    auto &ack = *reinterpret_cast<SchedulerArgsDumpAck *>(run.get() + header->acknowledgements_offset);
    ASSERT_EQ(scheduler_args_dump_enter(selected), SchedulerArgsDumpArrival::Publisher);
    selected->publisher_before = scheduler_args_dump_publisher(0);
    request.recording_key = recording_key;
    request.publisher = selected->publisher_before;
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(run.get(), 0, 1));
    --header->metadata_bytes;
    ++request.tick;
    EXPECT_FALSE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(ack), SchedulerArgsDumpStatus::Aborted);
    EXPECT_EQ(metadata[0]->count, 0u);
    ++header->metadata_bytes;
    ++request.tick;
    ASSERT_TRUE(service.step());
    ASSERT_EQ(metadata[0]->count, 1u);
    EXPECT_EQ(ack.arg_index, count);
    EXPECT_EQ(metadata[0]->records[0].arg_index, count - 1);
    EXPECT_EQ(metadata[0]->records[0].scalar_value, scalars.back());
    request.arg_index = count + 1;
    ++request.tick;
    EXPECT_FALSE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(ack), SchedulerArgsDumpStatus::Aborted);
    service.stop();
}
}  // namespace
