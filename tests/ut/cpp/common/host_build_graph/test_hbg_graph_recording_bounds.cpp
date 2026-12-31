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
 * A recorded task's id is what its entry in the recording's hazard map is keyed on,
 * and that map holds SUB_TASK_MAX_NUM task chains. A SUB_TASK id's low field is the
 * task's index within its body, so the key is in range however far into a run the
 * Graph begins — which a GLOBAL id carrying the allocator's own local id would not
 * be.
 *
 * These tests place the Graph past that many ordinary tasks, where an id drawn from
 * the run's numbering would key the map outside its chains.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "graph_execution.h"
#include "graph_host_state.h"
#include "graph_recording.h"
#include "graph_submit.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"
#include "host_build_graph/task_id.h"
#include "support/shared_memory_fixture.h"

class HbgGraphRecordingBoundsTest : public ::testing::Test {
protected:
    DeviceArena sm_arena;
    SharedMemoryHandle *sm_handle = nullptr;
    OrchestratorState orch{};
    GraphHostStatePtr graph_state;
    std::vector<char> gm_heap;
    std::vector<std::byte> graph_staging;

    static constexpr size_t HEAP_BYTES = 8 * 1024 * 1024;
    static constexpr size_t STAGING_BYTES = 256 * 1024;

    void SetUp() override {
        sm_handle = simpler::ut::make_shared_memory(sm_arena, CHIP_DEFAULT_GRAPH_TASKS);
        ASSERT_NE(sm_handle, nullptr);
        gm_heap.resize(HEAP_BYTES);

        ASSERT_TRUE(orch.init(sm_handle->sm_base, gm_heap.data(), HEAP_BYTES, CHIP_DEFAULT_GRAPH_TASKS));

        graph_staging.assign(STAGING_BYTES, std::byte{0});
        GraphImageArena arena{};
        arena.base = graph_staging.data();
        arena.capacity = graph_staging.size();
        arena.object_prefix_bytes = sizeof(GraphImageHeader);
        arena.object_align = GRAPH_IMAGE_OBJECT_ALIGN;
        graph_state = make_graph_host_state(arena);
        ASSERT_NE(graph_state, nullptr);
        orch.graph_host_state = graph_state.get();
    }

    void TearDown() override {
        orch.graph_host_state = nullptr;
        graph_state.reset();
        sm_arena.release();
    }
};

TEST_F(HbgGraphRecordingBoundsTest, KernelVectorsRoundEachTaskIndependently) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    auto boundary = simpler::hbg::make_tensor_external(storage.data(), shape, 1);
    orch.begin_scope();
    GraphTaskArgs boundary_args;
    boundary_args.add_input(boundary);
    const auto graph = orch.graph_begin(0x6B0D5A23, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));

    for (int words : {0, 8, 9, 48}) {
        CoreTaskArgs args;
        const int tensors = std::min(words, MAX_TENSOR_ARGS);
        for (int i = 0; i < tensors; ++i)
            args.add_input(graph.params->tensor(0).ref());
        for (int i = tensors; i < words; ++i)
            args.add_scalar(uint64_t{17});
        ASSERT_TRUE(orch.submit_dummy_task(args).task_id().is_valid());
    }
    ASSERT_TRUE(orch.graph_end());
    const auto images = graph_host_images(*graph_state);
    ASSERT_EQ(images.size(), 1U);
    const auto *recorded =
        reinterpret_cast<const Graph *>(graph_staging.data() + images.front().object_offset + sizeof(GraphImageHeader));
    EXPECT_EQ(recorded->kernel_argument_words, 8 + 8 + 16 + 48);
    GraphExecutionStorageLayout layout{};
    ASSERT_TRUE(graph_kernel_execution_layout(*recorded, &layout));
    EXPECT_EQ(layout.fanin_offsets_offset - layout.arguments_offset, 64 + 64 + 128 + 384);
}

TEST_F(HbgGraphRecordingBoundsTest, WideBodyUsesItsActualSpansAndCarriesTheSelectedHighSlots) {
    uint32_t data[16]{};
    const uint32_t shape[]{16};
    const auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    orch.begin_scope();
    GraphTaskArgs boundary;
    boundary.add_input(input);
    const auto call = orch.graph_begin(0xBEA2, boundary);
    ASSERT_TRUE(call.recording);
    ASSERT_TRUE(orch.graph_prepare(call.recording_handle, boundary));
    CoreTaskArgs args;
    args.add_input(call.params->tensor(0).ref());
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(kernels, args).task_id().is_valid());

    // Exercise the image boundary independently of the orchestration builder.
    auto *recording = active_graph_recording(&orch);
    ASSERT_NE(recording, nullptr);
    auto &source = recording->tasks[0];
    for (int i = 1; i < 65; ++i)
        recording->task_tensor_pool[i].copy(recording->task_tensor_pool[0]);
    source.tensor_count = recording->task_tensor_cursor = 65;
    source.scalar_count = 17;
    recording->scalars.assign(17, 99);
    recording->scalar_inheritance.assign(17, GraphScalarInheritance::self_value());

    const uint64_t selected[]{1, 1 | (UINT64_C(1) << 17)};
    const uint64_t ambiguous[]{0, UINT64_C(1) << 17};
    uint8_t types[17]{};
    types[16] = static_cast<uint8_t>(DataType::UINT32);
    const std::vector<ArgsDumpSourceView> sources{{selected, ambiguous, types, 2, 17}};
    recording->dump_sources = sources;
    recording->dump_sources[0].mask_words = 1;
    EXPECT_FALSE(graph_layout_image(*recording));
    recording->dump_sources = sources;
    auto graph = graph_layout_image(*recording);
    ASSERT_TRUE(graph.has_value());
    EXPECT_EQ(graph->kernel_argument_words, 88);
    GraphExecutionStorageLayout layout{};
    ASSERT_TRUE(graph_kernel_execution_layout(*graph, &layout));
    EXPECT_EQ(layout.fanin_offsets_offset - layout.arguments_offset, 704U);
    std::vector<std::byte> bytes(graph->total_bytes);
    ASSERT_TRUE(graph_pack_image(*recording, *graph, bytes.data()));
    const auto *task = reinterpret_cast<const GraphSubTask *>(bytes.data() + graph->off_sub_tasks);
    ASSERT_EQ(task->dump_source_offset, sizeof(Graph));
    const auto *words = reinterpret_cast<const uint64_t *>(bytes.data() + task->dump_source_offset);
    EXPECT_EQ(words[1], selected[1]);
    EXPECT_EQ(words[3], ambiguous[1]);
    EXPECT_EQ(reinterpret_cast<const uint8_t *>(words + 4)[16], types[16]);
    EXPECT_EQ(graph->off_fanout_offsets, sizeof(Graph) + 56U);

    recording->dump_sources.clear();
    const auto plain = graph_layout_image(*recording);
    ASSERT_TRUE(plain.has_value());
    recording->dump_sources = sources;
    EXPECT_FALSE(graph_pack_image(*recording, *plain, bytes.data()));
    recording->dump_sources.clear();
    source.tensor_offset = 1;
    EXPECT_FALSE(graph_layout_image(*recording));
    source.tensor_offset = 0;
    source.scalar_count = 16;
    EXPECT_FALSE(graph_layout_image(*recording));
    orch.graph_abort(call.recording_handle);
}

TEST_F(HbgGraphRecordingBoundsTest, PackedImageIsIndependentOfPreviousBufferContents) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    auto boundary = simpler::hbg::make_tensor_external(storage.data(), shape, 1);

    orch.begin_scope();
    GraphTaskArgs boundary_args;
    boundary_args.add_input(boundary);
    const auto graph = orch.graph_begin(0x6B0D5A22, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));

    CoreTaskArgs task_args;
    task_args.add_input(graph.params->tensor(0).ref());
    ASSERT_TRUE(orch.submit_dummy_task(task_args).task_id().is_valid());

    const auto *recording = active_graph_recording(&orch);
    ASSERT_NE(recording, nullptr);
    const auto layout = graph_layout_image(*recording);
    ASSERT_TRUE(layout.has_value());
    std::vector<std::byte> first(layout->total_bytes, std::byte{0x2A});
    std::vector<std::byte> second(layout->total_bytes, std::byte{0x7F});
    ASSERT_TRUE(graph_pack_image(*recording, *layout, first.data()));
    ASSERT_TRUE(graph_pack_image(*recording, *layout, second.data()));
    ASSERT_TRUE(orch.graph_end());

    EXPECT_TRUE(std::equal(first.begin(), first.end(), second.begin()));
}

// A Graph recorded after SUB_TASK_MAX_NUM ordinary tasks. Its recorded task registers
// its outputs in the recording hazard map keyed on its own id, so that id decides
// whether the key lands inside the map's task chains.
TEST_F(HbgGraphRecordingBoundsTest, RecordedTaskIsKeyedByItsIndexNotByTheRunsNumbering) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage.data(), shape, 1);

    orch.begin_scope();
    // Move the allocator's local-id counter past the recording map's task-chain
    // count, the way any run that submits a while before its first Graph does.
    for (uint32_t i = 0; i < SUB_TASK_MAX_NUM; ++i) {
        CoreTaskArgs filler;
        filler.add_input(boundary);
        ASSERT_TRUE(orch.submit_dummy_task(filler).task_id().is_valid()) << "filler task " << i;
    }
    ASSERT_EQ(orch.task_allocator.active_count(), SUB_TASK_MAX_NUM);

    GraphTaskArgs boundary_args;
    boundary_args.add_input(boundary);
    const GraphScopeResult graph = orch.graph_begin(0x6B0D5A1E, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_NE(graph.recording_handle, nullptr);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));
    // What a body actually receives: the entry's own parameter list, whose tensors carry
    // recording-space addresses and PARAM provenance. Passing the caller's tensor instead
    // is the case the classifier rejects.
    const simpler::hbg::Tensor &param = graph.params->tensor(0).ref();

    // An INOUT operand is what makes the recorded task register an output: the
    // recording's hazard map exists for exactly the write-in-place shape.
    CoreTaskArgs task_args;
    task_args.add_inout(param);
    const TaskId sub_task_id = orch.submit_dummy_task(task_args).task_id();
    ASSERT_TRUE(sub_task_id.is_valid());
    EXPECT_EQ(sub_task_id.space(), TaskId::Space::SUB_TASK)
        << "a recorded task must not take a GLOBAL id: nothing resolves it against the task table, and its low "
           "field is what keys the recording's hazard map";
    EXPECT_EQ(
        sub_task_id.local_id(), 0
    ) << "the first recorded task's low field is task index 0, independent of how many tasks the run has "
         "already allocated";
    EXPECT_LT(sub_task_id.local_id(), SUB_TASK_MAX_NUM);

    ASSERT_TRUE(orch.graph_end());
}

// Channel the outer shell owns: a boundary tensor allocated before the Graph makes
// compute_task_fanin emit that pre-Graph producer for every task reading it. No edge
// in the Graph may name it — the shell was submitted through the ordinary path
// against the same boundary, so its own fanin orders the whole body behind it.
TEST_F(HbgGraphRecordingBoundsTest, PreGraphProducerOfABoundaryTensorContributesNoEdge) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    simpler::hbg::Tensor external = simpler::hbg::make_tensor_external(storage.data(), shape, 1);

    orch.begin_scope();
    // The tensor the Graph takes as its boundary is this task's write target, so it
    // carries that task's id as its owner.
    CoreTaskArgs producer_args;
    producer_args.add_inout(external);
    const TaskId producer_id = orch.submit_dummy_task(producer_args).task_id();
    ASSERT_TRUE(producer_id.is_valid());
    simpler::hbg::Tensor boundary = external;
    boundary.owner_task_id = producer_id;

    GraphTaskArgs boundary_args;
    boundary_args.add_input(boundary);
    const GraphScopeResult graph = orch.graph_begin(0x6B0D5A1F, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));
    const simpler::hbg::Tensor &param = graph.params->tensor(0).ref();

    CoreTaskArgs task_args;
    task_args.add_inout(param);
    ASSERT_TRUE(orch.submit_dummy_task(task_args).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());

    const std::vector<GraphHostImage> published = graph_host_images(*graph_state);
    ASSERT_EQ(published.size(), 1u);
    const GraphHostImage &entry = published.front();
    ASSERT_NE(entry.object_offset, GRAPH_NO_OBJECT_OFFSET) << "the staging arena is sized to hold this image";
    const auto *recorded_graph =
        reinterpret_cast<const Graph *>(graph_staging.data() + entry.object_offset + sizeof(GraphImageHeader));
    EXPECT_EQ(recorded_graph->task_count, 1u);
    EXPECT_EQ(recorded_graph->edge_count, 0u) << "the pre-Graph producer is reached through the shell, not through an "
                                                 "edge the Graph carries";
    EXPECT_EQ(recorded_graph->root_count, 1u);
}

// Two parameters over one buffer are one alias partition and must land in one
// parameter window. The shadow tensor map infers WAR/WAW edges by buffer address, so
// giving them separate windows would tell the recorder they are unrelated memory and
// the edge between a write through one and a read through the other would vanish --
// silently, into a Graph that replays a DAG the body never had.
TEST_F(HbgGraphRecordingBoundsTest, TwoViewsOfOneBufferShareAWindowAndKeepTheEdgeBetweenThem) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    simpler::hbg::Tensor written = simpler::hbg::make_tensor_external(storage.data(), shape, 1);
    simpler::hbg::Tensor read = simpler::hbg::make_tensor_external(storage.data(), shape, 1);

    orch.begin_scope();
    GraphTaskArgs boundary_args;
    boundary_args.add_inout(written);
    boundary_args.add_input(read);
    const GraphScopeResult graph = orch.graph_begin(0x6B0D5A20, boundary_args);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));

    const simpler::hbg::Tensor &write_param = graph.params->tensor(0).ref();
    const simpler::hbg::Tensor &read_param = graph.params->tensor(1).ref();
    EXPECT_EQ(write_param.buffer.addr, read_param.buffer.addr) << "parameters over one buffer must share a window base";
    EXPECT_NE(write_param.buffer.addr, written.buffer.addr)
        << "a parameter is addressed in the recording's space, not the caller's";

    CoreTaskArgs writer_args;
    writer_args.add_inout(write_param);
    ASSERT_TRUE(orch.submit_dummy_task(writer_args).task_id().is_valid());

    CoreTaskArgs reader_args;
    reader_args.add_input(read_param);
    ASSERT_TRUE(orch.submit_dummy_task(reader_args).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());

    const std::vector<GraphHostImage> published = graph_host_images(*graph_state);
    ASSERT_EQ(published.size(), 1u);
    const GraphHostImage &entry = published.front();
    ASSERT_NE(entry.object_offset, GRAPH_NO_OBJECT_OFFSET);
    const auto *recorded_graph =
        reinterpret_cast<const Graph *>(graph_staging.data() + entry.object_offset + sizeof(GraphImageHeader));
    EXPECT_EQ(recorded_graph->task_count, 2u);
    EXPECT_EQ(recorded_graph->edge_count, 1u) << "the reader depends on the writer through the buffer they share";
}

// A boundary of no tensors records and publishes. This is the shape a Config-driven Graph has:
// the body reaches its buffers through handles its Config carries, so nothing crosses the
// boundary as a tensor and the boundary holds scalars alone.
//
// The whole path, through the real recorder rather than a hand-built image: the admission
// `rt_graph_args_cacheable` decides, then graph_prepare, a recorded sub-task, graph_end, and the
// published Graph. Entering at replay would prove nothing here — the two ends disagreeing
// about a zero-tensor boundary is exactly the defect this pins, and a submission admitted at one
// end and refused at the other records a whole body before failing at graph_end.
TEST_F(HbgGraphRecordingBoundsTest, ABoundaryOfNoTensorsRecordsAndPublishes) {
    GraphTaskArgs boundary_args;
    boundary_args.add_scalar(uint64_t{17});
    ASSERT_EQ(boundary_args.tensor_count(), 0);
    ASSERT_TRUE(rt_graph_args_cacheable(boundary_args)) << "the submission end admits a boundary of no tensors";

    orch.begin_scope();
    const GraphScopeResult graph = orch.graph_begin(0x20E50A11, boundary_args);
    ASSERT_FALSE(graph.has_error) << "a boundary of no tensors opens a Graph";
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary_args));

    // The body's own tensor, allocated inside the Graph. With no boundary tensor there is
    // nothing for it to inherit, which is the case a Config-driven body is in: every tensor it
    // touches it produces itself, and the buffers its Config names reach the kernel as scalars
    // rather than as boundary parameters.
    uint32_t shape[] = {16};
    TensorCreateInfo recorded_output(shape, 1, DataType::UINT32);
    CoreTaskArgs task_args;
    task_args.add_output(recorded_output);
    task_args.add_scalar(graph.params->scalar(0));
    ASSERT_TRUE(orch.submit_dummy_task(task_args).task_id().is_valid());

    ASSERT_TRUE(orch.graph_end()) << "the recording end must publish what the submission end admitted";

    const std::vector<GraphHostImage> published = graph_host_images(*graph_state);
    ASSERT_EQ(published.size(), 1u) << "a zero-tensor boundary yields a Graph like any other";
    const GraphHostImage &entry = published.front();
    ASSERT_NE(entry.object_offset, GRAPH_NO_OBJECT_OFFSET);
    const auto *recorded_graph =
        reinterpret_cast<const Graph *>(graph_staging.data() + entry.object_offset + sizeof(GraphImageHeader));
    EXPECT_EQ(recorded_graph->boundary_tensor_count, 0);
    EXPECT_EQ(recorded_graph->boundary_scalar_count, 1);
    EXPECT_EQ(recorded_graph->task_count, 1u);
}

TEST_F(HbgGraphRecordingBoundsTest, PublishesReusedHeapOffsetsInTheGraph) {
    orch.begin_scope();
    GraphTaskArgs boundary;
    const auto graph = orch.graph_begin(0x20E50A12, boundary);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));

    uint32_t shape[] = {16};
    const TensorCreateInfo output(shape, 1, DataType::UINT32);
    MixedKernels kernel{};
    kernel.aiv0_kernel_id = 0;
    CoreTaskArgs first_args;
    first_args.add_output(output);
    const auto first = orch.submit_task(kernel, first_args);
    ASSERT_TRUE(first.task_id().is_valid());

    CoreTaskArgs middle_args;
    middle_args.add_input(first.get_ref(0));
    middle_args.add_output(output);
    const auto middle = orch.submit_task(kernel, middle_args);
    ASSERT_TRUE(middle.task_id().is_valid());

    CoreTaskArgs last_args;
    last_args.add_input(middle.get_ref(0));
    last_args.add_output(output);
    last_args.add_output(output);
    ASSERT_TRUE(orch.submit_task(kernel, last_args).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());

    const auto images = graph_host_images(*graph_state);
    ASSERT_EQ(images.size(), 1U);
    const auto *base = graph_staging.data() + images.front().object_offset + sizeof(GraphImageHeader);
    const auto &recorded_graph = *reinterpret_cast<const Graph *>(base);
    ASSERT_EQ(recorded_graph.task_count, 3U);
    const auto *offsets = reinterpret_cast<const uint64_t *>(base + recorded_graph.off_sub_task_offsets);
    EXPECT_EQ(offsets[0], offsets[2]);
    EXPECT_NE(offsets[0], offsets[1]);
}

// A manual-scope producer has no tensor-map output edge. The Graph shell must
// preserve its explicit predecessor on the first recording, an in-flight reuse,
// and a published cache hit. Those invocation edges never enter the Graph.
TEST_F(HbgGraphRecordingBoundsTest, ExplicitPredecessorsBelongToEachOuterShell) {
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    auto boundary = simpler::hbg::make_tensor_external(storage.data(), shape, 1);
    orch.begin_scope(ScopeMode::MANUAL);
    std::array<TaskId, 3> producers{};
    for (auto &producer : producers) {
        CoreTaskArgs args;
        producer = orch.submit_dummy_task(args).task_id();
        ASSERT_TRUE(producer.is_valid());
    }
    const uint64_t key = 0x20E50A13;
    const std::array<TaskId, 2> repeated_dep{producers[0], producers[0]};
    GraphTaskArgs first;
    first.add_input(boundary);
    first.set_dependencies(repeated_dep.data(), repeated_dep.size());
    const auto cold = orch.graph_begin(key, first);
    ASSERT_FALSE(cold.has_error);
    ASSERT_TRUE(cold.recording);
    ASSERT_TRUE(cold.task_id.is_valid()) << "cold recording already owns an outer shell";
    ASSERT_NE(cold.params, nullptr);
    EXPECT_EQ(cold.params->explicit_dep_count(), 0U)
        << "the recording body must not retain this invocation's GLOBAL dependencies";

    GraphTaskArgs second;
    second.add_input(boundary);
    second.set_dependencies(&producers[1], 1);
    const auto inflight = orch.graph_begin(key, second);
    ASSERT_FALSE(inflight.has_error);
    EXPECT_FALSE(inflight.recording);
    ASSERT_TRUE(inflight.task_id.is_valid());

    ASSERT_TRUE(orch.graph_prepare(cold.recording_handle, first));
    CoreTaskArgs inner;
    inner.add_input(cold.params->tensor(0).ref());
    ASSERT_TRUE(orch.submit_dummy_task(inner).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());

    GraphTaskArgs third;
    third.add_input(boundary);
    third.set_dependencies(producers.data() + 1, 2);
    const auto cached = orch.graph_begin(key, third);
    ASSERT_FALSE(cached.has_error);
    EXPECT_FALSE(cached.recording);
    ASSERT_TRUE(cached.task_id.is_valid());

    const std::array<TaskId, 3> shells{cold.task_id, inflight.task_id, cached.task_id};
    const std::array<std::vector<int32_t>, 3> want{
        std::vector<int32_t>{static_cast<int32_t>(producers[0].local_id())},
        std::vector<int32_t>{static_cast<int32_t>(producers[1].local_id())},
        std::vector<int32_t>{
            static_cast<int32_t>(producers[1].local_id()), static_cast<int32_t>(producers[2].local_id())
        }
    };
    for (size_t i = 0; i < shells.size(); ++i) {
        const auto &payload = orch.sm_header->tasks.storage_at(shells[i].local_id()).payload;
        std::vector<int32_t> actual(payload.fanin_data(), payload.fanin_data() + payload.fanin_count);
        std::sort(actual.begin(), actual.end());
        EXPECT_EQ(actual, want[i]) << "shell " << i;
    }
    const auto published = graph_host_images(*graph_state);
    ASSERT_EQ(published.size(), 1U);
    const auto &entry = published.front();
    const auto *recorded_graph =
        reinterpret_cast<const Graph *>(graph_staging.data() + entry.object_offset + sizeof(GraphImageHeader));
    EXPECT_EQ(recorded_graph->task_count, 1U);
    EXPECT_EQ(recorded_graph->edge_count, 0U);
}

TEST_F(HbgGraphRecordingBoundsTest, CalendarHintsBelongToIndividualInvocationsOfOneGraph) {
    const uint64_t graph_key = 0x2010;
    const uint64_t graph_id = 0xA62010;
    orch.begin_scope();
    const GraphTaskArgs boundary{};

    const auto first = orch.graph_begin(graph_key, boundary, simpler::hbg::GraphCalendarHint{graph_id, 0});
    ASSERT_FALSE(first.has_error);
    ASSERT_TRUE(first.recording);
    const auto inflight = orch.graph_begin(graph_key, boundary, simpler::hbg::GraphCalendarHint{graph_id, 11});
    ASSERT_FALSE(inflight.has_error);
    EXPECT_FALSE(inflight.recording);

    ASSERT_TRUE(orch.graph_prepare(first.recording_handle, boundary));
    ASSERT_TRUE(orch.submit_dummy_task(CoreTaskArgs{}).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());

    const auto cached = orch.graph_begin(graph_key, boundary, simpler::hbg::GraphCalendarHint{graph_id, 22});
    ASSERT_FALSE(cached.has_error);
    EXPECT_FALSE(cached.recording);
    const auto default_options = orch.graph_begin(graph_key, boundary);
    ASSERT_FALSE(default_options.has_error);
    EXPECT_FALSE(default_options.recording);
    orch.end_scope();
    orch.graph_commit();
    ASSERT_FALSE(orch.is_fatal());

    ASSERT_EQ(graph_host_images(*graph_state).size(), 1u);
    const std::array<TaskId, 4> shells{first.task_id, inflight.task_id, cached.task_id, default_options.task_id};
    const std::array<uint64_t, 3> hashes{0, 11, 22};
    ASSERT_EQ(graph_host_upload_count(*graph_state), shells.size());
    for (size_t i = 0; i < shells.size(); ++i) {
        ASSERT_TRUE(shells[i].is_valid());
        const auto upload = graph_host_upload(*graph_state, i);
        ASSERT_TRUE(upload.has_value());
        EXPECT_EQ(upload->graph_key, graph_key);
        EXPECT_EQ(upload->outer_slot, &orch.sm_header->tasks.storage_at(shells[i].local_id()).slot);
        if (i < hashes.size()) {
            ASSERT_TRUE(upload->calendar_hint.has_value());
            EXPECT_EQ(upload->calendar_hint->graph_id, graph_id);
            EXPECT_EQ(upload->calendar_hint->calendar_hash, hashes[i]);
        } else {
            EXPECT_FALSE(upload->calendar_hint.has_value());
        }
    }
}

class HbgGraphExplicitDependencyRejectionTest : public HbgGraphRecordingBoundsTest,
                                                public ::testing::WithParamInterface<int> {};

TEST_P(HbgGraphExplicitDependencyRejectionTest, RejectsSelfAndFuturePredecessors) {
    const int phase = GetParam() / 2;  // cold, in-flight, cached
    const int future_offset = GetParam() % 2;
    std::array<uint32_t, 16> storage{};
    uint32_t shape[] = {static_cast<uint32_t>(storage.size())};
    auto boundary = simpler::hbg::make_tensor_external(storage.data(), shape, 1);
    GraphTaskArgs initial;
    initial.add_input(boundary);
    orch.begin_scope();
    constexpr uint64_t key = 0x20E50A14;
    if (phase != 0) {
        const auto cold = orch.graph_begin(key, initial);
        ASSERT_TRUE(cold.recording);
        ASSERT_FALSE(cold.has_error);
        if (phase == 2) {
            ASSERT_TRUE(orch.graph_prepare(cold.recording_handle, initial));
            CoreTaskArgs inner;
            inner.add_input(cold.params->tensor(0).ref());
            ASSERT_TRUE(orch.submit_dummy_task(inner).task_id().is_valid());
            ASSERT_TRUE(orch.graph_end());
        }
    }
    // The next shell is claimed before explicit fanins are appended. That must
    // not turn its predicted id into a valid predecessor of itself.
    const auto invalid_predecessor = TaskId::make_global(orch.task_allocator.active_count() + future_offset);
    GraphTaskArgs invocation;
    invocation.add_input(boundary);
    invocation.set_dependencies(&invalid_predecessor, 1);
    const auto result = orch.graph_begin(key, invocation);
    EXPECT_TRUE(result.has_error);
    EXPECT_FALSE(result.task_id.is_valid());
    EXPECT_TRUE(orch.is_fatal());
    EXPECT_EQ(orch.fatal_code.load(), SIMPLER_ERROR_INVALID_ARGS);
}

INSTANTIATE_TEST_SUITE_P(ColdInflightCached, HbgGraphExplicitDependencyRejectionTest, ::testing::Range(0, 6));
TEST_F(HbgGraphRecordingBoundsTest, FallbackScratchIsReusedAndDuplicateAbortIsHarmless) {
    GraphTaskArgs args;
    orch.begin_scope();
    orch.calendar_supported = true;
    const auto first = orch.graph_begin(0xFA110001, args);
    ASSERT_TRUE(first.recording);
    ASSERT_TRUE(orch.graph_prepare(first.recording_handle, args));
    auto *scratch = static_cast<GraphInflightRecording *>(first.recording_handle)->fallback_scratch.get();
    ASSERT_NE(scratch, nullptr);
    const auto *tensors = scratch->task_tensor_pool.get();
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    CoreTaskArgs task;
    const auto producer = orch.submit_task(kernels, task).task_id();
    ASSERT_TRUE(orch.submit_task_with_resource_deps(kernels, task, &producer, 1).task_id().is_valid());
    ASSERT_EQ(scratch->calendar.resources.size(), 1u);
    orch.graph_abort(first.recording_handle);
    EXPECT_EQ(scratch->boundary, nullptr);
    orch.graph_abort(first.recording_handle);
    EXPECT_EQ(active_graph_recording(&orch), nullptr);
    const auto second = orch.graph_begin(0xFA110002, args);
    ASSERT_TRUE(second.recording);
    ASSERT_TRUE(orch.graph_prepare(second.recording_handle, args));
    EXPECT_EQ(static_cast<GraphInflightRecording *>(second.recording_handle)->fallback_scratch.get(), scratch);
    EXPECT_EQ(scratch->task_tensor_pool.get(), tensors);
    EXPECT_TRUE(scratch->calendar.resources.empty());
    const auto next = orch.submit_task(kernels, task).task_id();
    ASSERT_TRUE(orch.submit_task_with_resource_deps(kernels, task, &next, 1).task_id().is_valid());
    EXPECT_EQ(scratch->calendar.resources, (std::vector<simpler::hbg::CalendarResources>{{1, {0}}}));
    // Retiring an old handle must not clear the new recording's identity.
    orch.graph_abort(first.recording_handle);
    EXPECT_EQ(active_graph_recording(&orch), scratch);
    orch.graph_abort(second.recording_handle);
    orch.end_scope();
}

#if defined(__linux__)
#include <cerrno>
#include <pthread.h>
namespace {
int fail_recording_bind_at = 0;
}
extern "C" int __real_pthread_setspecific(pthread_key_t, const void *);
extern "C" int __wrap_pthread_setspecific(pthread_key_t key, const void *value) {
    if (fail_recording_bind_at != 0 && --fail_recording_bind_at == 0) return ENOMEM;
    return __real_pthread_setspecific(key, value);
}
TEST_F(HbgGraphRecordingBoundsTest, FailedIdentityBindingClearsBorrowedBoundary) {
    GraphRecording scratch;
    ScopedRecorderScratchBinding storage(scratch);
    GraphTaskArgs args;
    orch.begin_scope();
    for (int word : {1, 2, 3}) {
        const auto graph = orch.graph_begin(0xFA120000 + word, args);
        ASSERT_TRUE(graph.recording);
        fail_recording_bind_at = word;
        EXPECT_FALSE(orch.graph_prepare(graph.recording_handle, args));
        EXPECT_EQ(fail_recording_bind_at, 0);
        EXPECT_EQ(scratch.boundary, nullptr);
        EXPECT_EQ(active_graph_recording(&orch), nullptr);
        orch.graph_abort(graph.recording_handle);
    }
    orch.end_scope();
}
#endif
