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

#include "args_dump_service.h"
#include "calendar_args_dump.h"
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
        const ArgDirection signature[] = {ArgDirection::IN, ArgDirection::OUT};
        const uint8_t binary = 0;
        callable_storage = make_core_callable(signature, 2, &binary, 1);
        callables[0] = reinterpret_cast<uint64_t>(callable_storage.data());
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
        ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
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
    uint64_t table_address() const { return reinterpret_cast<uint64_t>(callables.data()); }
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
    std::vector<uint8_t> callable_storage;
    std::array<uint64_t, 1> callables{};
    SchedulerArgsDumpLayout layout{};
    alignas(64) std::array<uint8_t, 4096> image{};
    SchedulerArgsDumpRequest *requests{};
    SchedulerArgsDumpAck *acknowledgements{};
};

TEST_F(ResidentDumpServiceTest, OutputInitializationBindsTheDeviceRecording) {
    const auto *header = reinterpret_cast<const SchedulerArgsDumpHeader *>(image.data());
    EXPECT_EQ(header->recording_key, recording_key);
    simpler::dfx::device_execution::current.recording_key = 0;
    EXPECT_FALSE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    simpler::dfx::device_execution::current.recording_key = recording_key + 1;
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    EXPECT_EQ(header->recording_key, recording_key + 1);
}

TEST_F(ResidentDumpServiceTest, InitializationDoesNotReadUnboundNativeArguments) {
    auto *task = scheduler_args_dump_task(image.data(), 1);
    task->tensors_address = 1;
    bool observed_tensor = false;
    observe_invalidation = [&](const void *address, size_t) {
        if (address == reinterpret_cast<const void *>(UINT64_C(1))) observed_tensor = true;
    };
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    EXPECT_FALSE(observed_tensor);
    EXPECT_EQ(task->output_tensor_mask, 2u);
}

TEST_F(ResidentDumpServiceTest, ServiceObservesNativeArgumentPoolBeforeCopying) {
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
    bool observed_tensor = false;
    observe_invalidation = [&](const void *address, size_t bytes) {
        if (address == tensors[1].data() && bytes == sizeof(tensors[1])) {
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
    request(0, 0);
    ASSERT_TRUE(service.step());
    ASSERT_TRUE(service.has_open_record());
    EXPECT_FALSE(service.initialize(nullptr, table_address(), callables.size(), 0, 1));
    EXPECT_FALSE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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
    ASSERT_TRUE(first.initialize(image.data(), table_address(), callables.size(), 0, 2));
    ASSERT_TRUE(second.initialize(image.data(), table_address(), callables.size(), 1, 2));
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
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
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

TEST_F(ResidentDumpServiceTest, OutputVisibilityIncludesTensorAfterFirstThirtyTwo) {
    std::vector<ArgDirection> signature(33, ArgDirection::IN);
    signature[32] = ArgDirection::OUT;
    const uint8_t binary = 0;
    callable_storage = make_core_callable(signature.data(), 33, &binary, 1);
    callables[0] = reinterpret_cast<uint64_t>(callable_storage.data());
    auto *task = scheduler_args_dump_task(image.data(), 0);
    task->tensor_count = 33;
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    EXPECT_EQ(task->output_tensor_mask, UINT64_C(1) << 32);
}

TEST_F(ResidentDumpServiceTest, SelectsTypedScalarBeyondInlineBulkStorage) {
    CoreTaskArgs args;
    std::array<int32_t, 17> values{};
    values[16] = -123;
    args.add_scalars(values.data(), values.size());
    args.dump(values[16]);
    ASSERT_FALSE(args.has_error()) << args.error_msg();
    std::vector<uint64_t> words;
    ArgsDumpTaskMetadata selection{};
    args.dump_selection().snapshot(selection, 0, args.scalar_count(), &words);
    ASSERT_FALSE(words.empty());
    std::array<uint64_t, 17> slots{};
    args.pack_scalars(slots.data());
    ChipTaskStorage child{};
    child.task.task_id = TaskId::make_global(2);
    child.task.kernel_id[0] = 0;
    child.payload.scalar_count = 17;
    child.payload.bind_regions(nullptr, slots.data(), nullptr);
    auto function = [&](int32_t) {
        return callables[0];
    };
    dump_args_init(2, DumpArgsLevel::PARTIAL);
    ArgsDumpInfo info{};
    uint32_t cursor = 0;
    ASSERT_TRUE(
        next_dump_arg_for_task<3>(
            0, child.task, child.payload, LaneMask::aic(), ArgsDumpStage::BEFORE_DISPATCH, function, &cursor, &info,
            &selection, words.data()
        )
    );
    EXPECT_EQ(info.arg_index, 16u);
    EXPECT_EQ(info.dtype, static_cast<uint8_t>(DataType::INT32));
    EXPECT_EQ(info.scalar_value, to_u64(values[16]));
    EXPECT_FALSE(
        next_dump_arg_for_task<3>(
            0, child.task, child.payload, LaneMask::aic(), ArgsDumpStage::BEFORE_DISPATCH, function, &cursor, &info,
            &selection, words.data()
        )
    );
}

TEST_F(ResidentDumpServiceTest, WideChildUsesSeparateArgumentPoolAndHighSelectionWords) {
    using namespace simpler::percounter;
    constexpr int t = 65, s = 18;
    std::vector<ArgDirection> signature(t, ArgDirection::IN);
    signature[64] = ArgDirection::INOUT;
    const uint8_t binary = 0;
    callable_storage = make_core_callable(signature.data(), t, &binary, 1);
    callables[0] = reinterpret_cast<uint64_t>(callable_storage.data());

    struct ChildImage {
        ChipTaskStorage child{};
        std::array<simpler::hbg::Tensor, t> descriptors{};
    } region;
    auto &child = region.child;
    child.task.task_id = TaskId::make_sub_task(4, 7);
    child.payload.tensor_count = t;
    child.payload.scalar_count = s;
    child.payload.bind_regions(region.descriptors.data(), nullptr, nullptr);
    CoreTaskArgs args;
    for (auto &descriptor : region.descriptors) {
        descriptor = tensors[1][0];
        descriptor.shapes[0] = 1;
        descriptor.buffer.size = sizeof(uint32_t);
        args.add_inout(descriptor);
    }
    const uint64_t values[16]{};
    args.add_scalars(values, 16);
    int32_t marker = 101;
    args.add_scalar(marker, marker);
    args.dump(region.descriptors[64], marker);
    ASSERT_FALSE(args.has_error());
    SchedulerArgsDumpTask task{};
    task.task_ref = 1;
    task.task_id = child.task.task_id;
    task.active_mask = 2;
    task.expected_participants = 1;
    task.kernel_id[1] = 0;
    std::vector<uint64_t> words;
    args.dump_selection().snapshot(task.dump_metadata, t, s, &words);
    CalendarArgsDumpPlan plan{};
    ASSERT_TRUE(append_calendar_args_dump_task(plan, DumpArgsLevel::PARTIAL, task, t, s, words, {}));
    ASSERT_EQ(plan.tasks.size(), 1u);
    ASSERT_TRUE(scheduler_args_dump_plan_layout(2, 1, 2, true, &plan.layout, plan.extensions.size()));
    ASSERT_LE(plan.layout.total_size, image.size());
    ASSERT_TRUE(initialize_calendar_args_dump_image(image.data(), plan, DumpArgsLevel::PARTIAL));
    requests = reinterpret_cast<SchedulerArgsDumpRequest *>(image.data() + plan.layout.requests_offset);
    acknowledgements = reinterpret_cast<SchedulerArgsDumpAck *>(image.data() + plan.layout.acknowledgements_offset);
    dump_args_init(2, DumpArgsLevel::PARTIAL);
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    auto *selected = scheduler_args_dump_task(image.data(), 1);
    ASSERT_NE(selected, nullptr);
    const auto *outputs = reinterpret_cast<const uint64_t *>(image.data() + selected->dump_metadata.extension_offset);
    EXPECT_EQ(outputs[0], 0u);
    EXPECT_EQ(outputs[1], 1u);

    alignas(64) std::array<uint64_t, t + s> pool{};
    pool[t + 16] = 234;
    EXPECT_FALSE(bind_calendar_args_dump_child(
        image.data(), 1, child, &region, sizeof(region), pool.data(), pool.data(), sizeof(pool) - 1
    ));
    ASSERT_TRUE(bind_calendar_args_dump_child(
        image.data(), 1, child, &region, sizeof(region), pool.data(), pool.data(), sizeof(pool)
    ));
    ResidentArgsDumpService service;
    ASSERT_TRUE(service.initialize(image.data(), table_address(), callables.size(), 0, 1));
    request(0, 1);
    ASSERT_TRUE(service.step());
    request(0, 1, 1);
    ASSERT_TRUE(service.step());
    request(0, 1, 2);
    ASSERT_TRUE(service.step());
    EXPECT_EQ(scheduler_args_dump_ack_status(acknowledgements[0]), SchedulerArgsDumpStatus::Sealed);
    ASSERT_EQ(metadata[0]->count, 2u);
    EXPECT_EQ(metadata[0]->records[0].arg_index, 64u);
    EXPECT_EQ(metadata[0]->records[0].role, static_cast<uint8_t>(ArgsDumpRole::INOUT));
    EXPECT_EQ(metadata[0]->records[1].arg_index, t + 16);
    EXPECT_EQ(metadata[0]->records[1].scalar_value, 234u);
    EXPECT_EQ(metadata[0]->records[1].dtype, static_cast<uint8_t>(DataType::INT32));
    EXPECT_EQ(metadata[0]->records[1].flags, ARGS_DUMP_RECORD_FLAG_ARG_INDEX_AMBIGUOUS);
    service.stop();
    selected->dump_metadata.extension_offset = plan.layout.total_size;
    EXPECT_FALSE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
}

TEST_F(ResidentDumpServiceTest, OutputVisibilityMaskUsesTheRealSignatureAndHybridPayloadSelection) {
    EXPECT_EQ(scheduler_args_dump_task(image.data(), 0)->output_tensor_mask, 2);
    auto *task = scheduler_args_dump_task(image.data(), 0);
    auto *config = reinterpret_cast<SchedulerArgsDumpHeader *>(image.data());
    config->dump_level = static_cast<uint64_t>(DumpArgsLevel::HYBRID);
    dump_args_init(2, DumpArgsLevel::HYBRID);
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    EXPECT_EQ(task->output_tensor_mask, 0);
    task->dump_metadata.dump_arg_mask = 2;
    ASSERT_TRUE(initialize_resident_args_dump_outputs(image.data(), table_address(), callables.size()));
    EXPECT_EQ(task->output_tensor_mask, 2);
}
}  // namespace
