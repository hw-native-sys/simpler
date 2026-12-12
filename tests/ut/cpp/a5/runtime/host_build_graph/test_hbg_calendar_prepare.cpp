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

#include "../../../common/host_build_graph/hbg_graph_image_test_support.h"
#include "aicpu_executor.h"
#include "calendar_plan.h"
#include "host/calendar_image.h"
#include "host/graph_template.h"
#include "supervisor.h"
#include "task_image_status.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

// Sparse physical clusters on both dies exercise all four dispatch replicas.
class AicoreLifecycleTestPeer {
public:
    static constexpr int clusters = 4;
    static void discover(AicoreLifecycle &lifecycle, unsigned rotation) {
        constexpr uint32_t cluster_ids[]{1, 4, PLATFORM_AICORE_PER_DIE + 3, PLATFORM_AICORE_PER_DIE + 7};
        lifecycle.core_count_ = clusters * PLATFORM_CORES_PER_BLOCKDIM;
        for (int worker = 0; worker < lifecycle.core_count_; ++worker) {
            const bool cube = worker < clusters;
            const unsigned logical = cube ? worker : (worker - clusters) / 2;
            const uint32_t cluster = cluster_ids[(logical + rotation) % clusters];
            const uint32_t local = cluster % PLATFORM_AICORE_PER_DIE;
            lifecycle.cores_[worker].reg_addr = worker + 1;
            lifecycle.cores_[worker].core_type = cube ? CoreType::AIC : CoreType::AIV;
            lifecycle.physical_core_ids_[worker] =
                (cluster - local) * 3 + (cube ? local : PLATFORM_AICORE_PER_DIE + 2 * local + (worker - clusters) % 2);
        }
    }
};

namespace {
using namespace simpler::percounter;

std::vector<std::byte> recorded_body(int count, uint64_t key) {
    if (count == 2) {
        auto image = make_test_graph_image(key, 0, 1, TestRoot::PREDICATED);
        const auto *graph = reinterpret_cast<const Graph *>(image.data());
        reinterpret_cast<GraphSubTask *>(image.data() + graph->off_sub_tasks)[1].may_defer = 1;
        return image;
    }
    // Two independent roots feed a two-block consumer. The rest form a chain.
    std::vector<GraphSubTask> tasks(count);
    std::vector<int32_t> fanin_offsets{0}, fanout_offsets{0};
    std::vector<uint16_t> fanins, fanouts, roots;
    for (int i = 0; i < count; ++i) {
        auto &task = tasks[i];
        std::fill(std::begin(task.kernel_id), std::end(task.kernel_id), INVALID_KERNEL_ID);
        task.kernel_id[0] = 42;
        task.active_mask = LaneMask::aic();
        task.logical_block_num = task.total_required_subtasks = i == 2 ? 2 : 1;
        if (i < 2) roots.push_back(i);
        if (i == 2) fanins.push_back(0);
        if (i >= 2) fanins.push_back(i - 1);
        if (i == 0 && count > 2) fanouts.push_back(2);
        if (i >= 1 && i + 1 < count) fanouts.push_back(i + 1);
        fanin_offsets.push_back(fanins.size());
        fanout_offsets.push_back(fanouts.size());
    }
    Graph graph{};
    graph.graph_key = key;
    graph.task_count = count;
    graph.edge_count = fanins.size();
    graph.root_count = roots.size();
    graph.boundary_tensor_count = graph.boundary_scalar_count = 1;
    size_t storage_bytes{};
    always_assert(graph_execution_storage_bytes(count, 0, 0, graph.edge_count, &storage_bytes));
    graph.execution_storage_bytes = storage_bytes;
    std::vector<std::byte> image(sizeof(Graph));
    graph.off_fanin_offsets = append_section(image, fanin_offsets);
    graph.off_fanin_indices = append_section(image, fanins);
    graph.off_fanout_offsets = append_section(image, fanout_offsets);
    graph.off_fanout_indices = append_section(image, fanouts);
    graph.off_root_indices = append_section(image, roots);
    graph.off_sub_tasks = append_section(image, tasks);
    graph.off_sub_task_offsets = append_section(image, std::vector<uint64_t>(count));
    graph.total_bytes = image.size();
    std::memcpy(image.data(), &graph, sizeof(graph));
    return image;
}

class CalendarPrepare : public ::testing::Test {
protected:
    static constexpr int clusters = AicoreLifecycleTestPeer::clusters;
    static constexpr int workers = clusters * PLATFORM_CORES_PER_BLOCKDIM;
    static constexpr int threads = 5;
    static constexpr int max_shells = 4;
    using Memory = std::unique_ptr<void, decltype(&std::free)>;
    static Memory allocate(size_t bytes) {
        return Memory(std::aligned_alloc(128, CHIP_ALIGN_UP(bytes, 128)), &std::free);
    }
    Memory backing{nullptr, &std::free}, profiling{nullptr, &std::free};
    CalendarRowResidency residency{};
    Runtime runtime{};
    SharedMemoryHeader status{};
    uint32_t lifecycle{};
    struct alignas(32) Notification {
        uint32_t value;
    };
    std::vector<Notification> notifications;
    std::vector<std::byte> section;
    std::array<ChipTaskStorage, max_shells> shells{};
    std::array<simpler::hbg::Tensor, max_shells> tensors{};
    std::array<uint64_t, max_shells> scalars{};
    std::array<uint64_t, 43> callables{};
    std::vector<std::unique_ptr<AlignedStorage>> executions;
    std::array<std::array<uint8_t, 128>, max_shells> outputs{};
    RangeCalendarImage image;
    PercounterLayout layout{};
    std::vector<HostGraphTemplate> bodies;
    std::vector<TaskInput> outer;
    std::vector<GraphInvocationInput> invocations;
    size_t allocation_bytes{};
    PercounterControl *control() { return static_cast<PercounterControl *>(backing.get()); }
    CalendarRangeHeader *calendar() {
        return region_at<CalendarRangeHeader>(backing.get(), CHIP_ALIGN_UP(layout.total_size, 128));
    }
    template <typename T>
    T *entry(uint64_t offset) {
        return region_at<T>(calendar(), offset);
    }
    PercounterGraphPrepare &progress() {
        return *region_at<PercounterGraphPrepare>(control(), layout.graph_prepare_offset);
    }

    void build(const std::vector<int> &counts, bool sample = true, unsigned level = 2) {
        ASSERT_LE(counts.size(), shells.size());
        bodies.resize(counts.size());
        outer.assign(std::max<size_t>(1, counts.size()), TaskInput{});
        invocations.clear();
        executions.clear();
        section.clear();
        for (size_t rank = 0; rank < counts.size(); ++rank) {
            const auto recorded = recorded_body(counts[rank], rank + 5);
            TestGraphImageObject object(recorded);
            GraphImageValue decoded{};
            ASSERT_TRUE(graph_image_decode_framed(object.view(), object.image_offset(), &decoded));
            ASSERT_EQ(read_graph_template(object.view(), decoded, workers, &bodies[rank]).status, TemplateStatus::OK);
            auto &shell = shells[rank];
            shell.task.graph_image_offset = section.size() + object.image_offset();
            section.insert(section.end(), object.view().section, object.view().section + object.view().bytes);
            GraphExecutionStorageLayout storage{};
            const auto &graph = decoded.graph;
            ASSERT_TRUE(graph_execution_storage_layout(
                graph.task_count, graph.tensor_arg_count, graph.scalar_arg_count, graph.edge_count, &storage,
                GraphArgumentStorage::KERNEL_ARGUMENTS
            ));
            executions.push_back(std::make_unique<AlignedStorage>(storage.total_bytes));
            shell.task.graph_execution_address = reinterpret_cast<uint64_t>(executions.back()->data());
            shell.task.graph_execution_bytes = storage.total_bytes;
            shell.slot.task_kind = TaskKind::GRAPH;
            shell.task.task_id = TaskId::make_global(rank);
            shell.task.packed_buffer_base = outputs[rank].data();
            shell.task.packed_buffer_end = outputs[rank].data() + outputs[rank].size();
            shell.payload.tensor_count = shell.payload.scalar_count = 1;
            shell.payload.bind_regions(&tensors[rank], &scalars[rank], nullptr);
            tensors[rank] = make_test_boundary(0x10000 + rank * 128);
            scalars[rank] = 110 + rank;
            outer[rank].graph_invocation = rank;
            invocations.push_back({static_cast<int64_t>(rank), static_cast<uint32_t>(rank)});
        }
        if (counts.empty()) {
            outer[0].active_mask = outer[0].block_num = outer[0].subtask_count = 1;
            outer[0].core_type_index = 0;
        }
        GraphPlanInput graph{bodies.data(), bodies.size(), invocations.data(), invocations.size()};
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(outer, graph, &phases));
        std::vector<RangeCalendarInput> inputs;
        for (auto &phase : phases) {
            auto plan = std::make_shared<CalendarPlan>();
            ASSERT_TRUE(build_static_calendar(phase.tasks, clusters, {}, plan.get()));
            inputs.push_back({&phase, plan, sample});
        }
        ASSERT_TRUE(build_range_calendar(inputs, graph, outer.size(), clusters, &image));
        const auto header = image.load<CalendarRangeHeader>(0);
        const uint64_t children = std::accumulate(counts.begin(), counts.end(), uint64_t{0});
        ASSERT_TRUE(plan_layout(
            outer.size(), children + 1, &layout, clusters, 0,
            {children, counts.size(), counts.size() * sizeof(PercounterGraphTemplate)}, children, level, false, 0,
            header.boundary_count
        ));
        size_t end = CHIP_ALIGN_UP(CHIP_ALIGN_UP(layout.total_size, 128) + header.execution_bytes, 128);
        const size_t replica_offset = end;
        for (const auto &body : bodies)
            for (const auto &task : body.tasks)
                if (task.prefetch.argument_bytes) end += 3 * calendar_argument_copy_bytes(1);
        if (!backing || end > allocation_bytes) {
            // Reserve enough room for differently shaped snapshots replayed on one backing.
            allocation_bytes = end + 1024 * 1024;
            backing = allocate(allocation_bytes);
            ASSERT_TRUE(backing);
            residency = {};
        }
        profiling = level >= 2 ? allocate(layout.profiling_bytes) : Memory(nullptr, &std::free);
        uint32_t id = outer.size();
        auto offset = replica_offset;
        for (const auto &body : bodies) {
            for (const auto &task : body.tasks) {
                if (task.prefetch.argument_bytes) {
                    const auto at = header.patch_offset + id * sizeof(CalendarDispatchPatch);
                    auto patch = image.load<CalendarDispatchPatch>(at);
                    patch.argument_replica_base = reinterpret_cast<uintptr_t>(control()) + offset;
                    image.store(at, patch);
                    offset += 3 * calendar_argument_copy_bytes(1);
                }
                ++id;
            }
        }
        callables[42] = 0x42000;
        notifications.resize(header.notify_slots_count);
        runtime.set_worker_count(workers);
        runtime.set_gm_sm_ptr(&status);
        runtime.publish_scheduler_bootstrap(
            SCHEDULER_RUNTIME_MODE_CALENDAR, reinterpret_cast<uint64_t>(control()),
            reinterpret_cast<uint64_t>(&lifecycle)
        );
        runtime.publish_graph_section(
            GraphSectionSource::HostSnapshot, reinterpret_cast<uint64_t>(section.data()), section.size()
        );
    }

    void upload(bool managed = true) {
        GraphPlanInput graph{bodies.data(), bodies.size(), invocations.data(), invocations.size()};
        ExternalAddresses external{
            reinterpret_cast<uint64_t>(shells.data()), shells.size(), reinterpret_cast<uint64_t>(callables.data()),
            callables.size()
        };
        ASSERT_TRUE(build_tables(outer, layout, backing.get(), external, graph, profiling.get()));
        control()->row_residency_address = managed ? reinterpret_cast<uint64_t>(&residency) : 0;
        control()->calendar_offset = CHIP_ALIGN_UP(layout.total_size, 128);
        control()->image_bytes = allocation_bytes;
        control()->profiling_address = reinterpret_cast<uint64_t>(profiling.get());
        std::vector<uint64_t> addresses;
        for (auto &slot : notifications) {
            slot.value = 777;
            addresses.push_back(reinterpret_cast<uint64_t>(&slot));
        }
        ASSERT_TRUE(bind_range_calendar(image, layout, backing.get(), addresses));
        std::memcpy(calendar(), image.bytes.data(), image.bytes.size());
        status.sched_error_code = 0;
        for (auto &shell : shells)
            shell.slot.graph_context = nullptr;
    }

    void prepare(
        unsigned rotation, bool hit, SchedulerGraphResult expected = SchedulerGraphResult::OK, uint64_t failure_rank = 0
    ) {
        AicpuExecutor executor;
        AicoreLifecycleTestPeer::discover(executor.aicore_lifecycle_, rotation);
        ASSERT_EQ(executor.post_handshake_init(&runtime), 0);
        for (const auto &slot : notifications)
            EXPECT_EQ(slot.value, 0U);
        EXPECT_EQ(executor.reuse_calendar_rows_, hit);
        if (invocations.empty()) return;
        std::vector<std::thread> participants;
        for (int t = 0; t < threads; ++t)
            participants.emplace_back([&, t] {
                executor.prepare_calendar(&runtime, t, threads);
            });
        for (auto &p : participants)
            p.join();
        EXPECT_EQ(progress().error_invocation, failure_rank);
        EXPECT_EQ(progress().error, static_cast<uint64_t>(expected));
        EXPECT_EQ(executor.init_failed_.load(), expected != SchedulerGraphResult::OK);
        if (expected != SchedulerGraphResult::OK) {
            EXPECT_NE(status.sched_error_code.load(), 0);
            return;
        }
        uint64_t tasks = 0, written = 0, replicas = 0;
        for (int t = 0; profiling && t < threads; ++t) {
            const auto &timing = *percounter_aicpu_timing(control(), t);
            EXPECT_GT(timing.graph_prepare_start_cycles, 0U);
            EXPECT_LE(timing.graph_prepare_start_cycles, timing.graph_bind_end_cycles);
            EXPECT_LE(timing.graph_bind_end_cycles, timing.graph_prepare_end_cycles);
            EXPECT_EQ(timing.calendar_row_cache_hit, static_cast<uint64_t>(hit));
            tasks += timing.graph_tasks_prepared;
            replicas += timing.graph_replica_bytes_written;
            written += timing.calendar_bytes_written;
        }
        uint64_t expected_copies = 0;
        std::array<uint64_t, threads> owner_tasks{}, owner_copies{};
        for (size_t i = 0; i < bodies.size(); ++i) {
            auto *execution = graph_execution_from_outer_slot(shells[i].slot);
            ASSERT_NE(execution, nullptr);
            EXPECT_EQ(graph_execution_phase(*execution), GraphExecutionPhase::MATERIALIZED);
            EXPECT_EQ(execution->materialized_tasks, execution->task_count);
            EXPECT_EQ(execution->constructed_tasks, execution->task_count);
            uint64_t shell_bytes = 0;
            for (const auto &task : bodies[i].tasks)
                if (task.prefetch.argument_bytes) shell_bytes += 3 * calendar_argument_copy_bytes(1);
            expected_copies += shell_bytes;
            if (profiling) {
                auto *profile = calendar_graph_profile(control(), i);
                ASSERT_NE(profile, nullptr);
                EXPECT_GE(profile->materialize_end_cycles, profile->materialize_start_cycles);
                EXPECT_GT(profile->materialize_start_cycles, 0U);
                ASSERT_LT(profile->materializer_thread_id, threads);
                owner_tasks[profile->materializer_thread_id] += execution->task_count;
                owner_copies[profile->materializer_thread_id] += shell_bytes;
            }
        }
        if (profiling) {
            EXPECT_EQ(tasks, layout.task_count - layout.table_task_count);
            EXPECT_EQ(replicas, expected_copies);
            EXPECT_EQ(written, hit ? 0 : row_bytes().size());
            if (!executor.has_large_graph_invocations_) {
                for (int t = 0; t < threads; ++t) {
                    const auto &timing = *percounter_aicpu_timing(control(), t);
                    EXPECT_EQ(timing.graph_tasks_prepared, owner_tasks[t]);
                    EXPECT_EQ(timing.graph_replica_bytes_written, owner_copies[t]);
                }
            }
        }
    }

    std::vector<uint8_t> row_bytes() {
        std::vector<uint8_t> result;
        const auto *lanes = entry<CalendarLane>(calendar()->lanes_offset);
        for (uint32_t i = 0; i < calendar()->worker_count; ++i) {
            for (auto [offset, size] :
                 {std::pair{lanes[i].rows_offset, sizeof(CalendarExecutionRow)},
                  std::pair{lanes[i].diagnostics_offset, sizeof(CalendarRowDiagnostics)}}) {
                if (!offset) continue;
                const auto *first = entry<uint8_t>(offset);
                result.insert(result.end(), first, first + lanes[i].row_count * size);
            }
        }
        return result;
    }
};

TEST_F(CalendarPrepare, WarmRowsAndDiagnosticsEqualColdAssemblyOnAllFourReplicaMaps) {
    ASSERT_NO_FATAL_FAILURE(build({2, 4, 2}));
    ASSERT_FALSE(image.fused_fanins.empty());
    const auto header = image.load<CalendarRangeHeader>(0);
    ASSERT_NE(header.sample_index_offset, 0U);
    for (unsigned rotation = 0; rotation < 4; ++rotation) {
        SCOPED_TRACE(rotation);
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(rotation, false));
        EXPECT_EQ(control()->dispatch_replica_by_worker[0], rotation);
        const auto cold = row_bytes();
        ASSERT_FALSE(cold.empty());
        bool has_empty_lane = false, has_terminal_exit_wait = false;
        const auto *lanes = entry<CalendarLane>(header.lanes_offset);
        for (int w = 0; w < workers; ++w) {
            has_empty_lane |= lanes[w].business_end == 0;
            const auto *rows = entry<CalendarExecutionRow>(lanes[w].rows_offset);
            has_terminal_exit_wait |= rows[lanes[w].row_count - 1].wait_count != 0;
        }
        EXPECT_TRUE(has_empty_lane);
        EXPECT_TRUE(has_terminal_exit_wait);
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(rotation, true));
        EXPECT_EQ(row_bytes(), cold);
    }
}

TEST_F(CalendarPrepare, ReusedRowsStillBindRunValidTensorScalarHeapCallableAndPredicate) {
    ASSERT_NO_FATAL_FAILURE(build({2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    const auto cold = row_bytes();
    alignas(128) std::array<uint8_t, 128> new_heap{};
    AlignedStorage new_execution(shells[0].task.graph_execution_bytes, 0xee);
    tensors[0] = make_test_boundary(0x78000);
    scalars[0] = 991;
    callables[42] = 0xabcde;
    shells[0].task.graph_execution_address = reinterpret_cast<uint64_t>(new_execution.data());
    shells[0].task.packed_buffer_base = new_heap.data();
    shells[0].task.packed_buffer_end = new_heap.data() + new_heap.size();
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, true));
    EXPECT_EQ(row_bytes(), cold);
    const auto *patches = entry<CalendarDispatchPatch>(calendar()->patch_offset) + 1;
    const auto *execution = graph_execution_from_outer_slot(shells[0].slot);
    ASSERT_EQ(execution, new_execution.data());
    for (int child = 0; child < 2; ++child) {
        const auto &payload = execution->task_at(child).payload;
        const auto &patch = patches[child];
        const uint64_t expected_tensor = child ? reinterpret_cast<uint64_t>(new_heap.data()) + 16 : 0x78000;
        const uint64_t expected_scalar = child ? 18 : 991;
        for (uint32_t replica = 0; replica < 4; ++replica) {
            const auto *dispatch =
                entry<CalendarDispatch>(patch.dispatch_offsets[0] + replica * patch.dispatch_replica_stride);
            EXPECT_EQ(dispatch->kernel_entry, callables[42]);
            const auto *args = reinterpret_cast<const uint64_t *>(dispatch->args_address);
            const auto expected_desc =
                replica ? patch.argument_replica_base + (replica - 1) * calendar_argument_copy_bytes(1) :
                          reinterpret_cast<uint64_t>(payload.tensor_data());
            ASSERT_EQ(args[0], expected_desc);
            EXPECT_EQ(reinterpret_cast<const simpler::hbg::Tensor *>(args[0])->buffer.addr, expected_tensor);
            EXPECT_EQ(args[1], expected_scalar);
        }
    }
    ASSERT_NE(patches[0].predicate_extra_offset, 0U);
    EXPECT_EQ(
        entry<CalendarExecutionExtra>(patches[0].predicate_extra_offset)->predicate_address,
        reinterpret_cast<uint64_t>(&execution->task_at(0).payload.predicate)
    );
    EXPECT_EQ(execution->task_at(0).payload.predicate.addr, 0x78000U);
}

TEST_F(CalendarPrepare, WarmPrepareLeavesDestinationBytesUntouched) {
    ASSERT_NO_FATAL_FAILURE(build({2, 4, 2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    // A redundant assembly would restore the cold bytes and overwrite these sentinels.
    const auto *lanes = entry<CalendarLane>(calendar()->lanes_offset);
    for (uint32_t w = 0; w < calendar()->worker_count; ++w) {
        std::memset(entry<uint8_t>(lanes[w].rows_offset), 0x5a, lanes[w].row_count * sizeof(CalendarExecutionRow));
        if (lanes[w].diagnostics_offset)
            std::memset(
                entry<uint8_t>(lanes[w].diagnostics_offset), 0xa5, lanes[w].row_count * sizeof(CalendarRowDiagnostics)
            );
    }
    const auto sentinels = row_bytes();
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, true));
    EXPECT_EQ(row_bytes(), sentinels);
}

TEST_F(CalendarPrepare, ReplicaWritesMustSpareTheResidentRowInterval) {
    ASSERT_NO_FATAL_FAILURE(build({2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    const auto cold = row_bytes();
    ASSERT_NO_FATAL_FAILURE(upload());
    const auto *lanes = entry<CalendarLane>(calendar()->lanes_offset);
    auto &patch = entry<CalendarDispatchPatch>(calendar()->patch_offset)[control()->table_task_count];
    patch.argument_replica_base = reinterpret_cast<uint64_t>(entry<uint8_t>(lanes[0].rows_offset));
    ASSERT_NO_FATAL_FAILURE(prepare(0, true, SchedulerGraphResult::INVALID_ARGUMENTS, 1));
    EXPECT_EQ(row_bytes(), cold);
    EXPECT_EQ(residency.magic, 0U);
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
}

TEST_F(CalendarPrepare, DiagnosticRecipeAndOrdinaryRunsInvalidateCapturedRows) {
    for (bool sample : {true, false, true}) {
        ASSERT_NO_FATAL_FAILURE(build({2}, sample));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(0, false));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(0, true));
    }
    ASSERT_NO_FATAL_FAILURE(build({}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    ASSERT_EQ(residency.magic, 0U);
    ASSERT_NO_FATAL_FAILURE(build({2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
}

TEST_F(CalendarPrepare, AlternatingCapturedDiagnosticRecipesOnOneBackingAlwaysReassemble) {
    ASSERT_NO_FATAL_FAILURE(build({2, 2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    const auto captured_first = image;
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    const auto first_bytes = row_bytes();
    const auto first_header = *calendar();
    // A and B route two equal-size sample ranges to opposite destinations.
    ASSERT_GE(first_header.range_count, 2U);
    const auto *ranges = entry<CalendarRange>(first_header.range_offset);
    ASSERT_EQ(ranges[0].row_count, ranges[1].row_count);
    const auto a = first_header.sample_index_offset;
    const auto b = static_cast<uint32_t>(a + sizeof(uint32_t));
    const auto first_sample = image.load<uint32_t>(a);
    const auto second_sample = image.load<uint32_t>(b);
    ASSERT_NE(first_sample, second_sample);
    image.store(a, second_sample);
    image.store(b, first_sample);
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_EQ(calendar()->source_bytes, first_header.source_bytes);
    ASSERT_EQ(calendar()->execution_bytes, first_header.execution_bytes);
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    EXPECT_NE(row_bytes(), first_bytes);
    image = captured_first;
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    EXPECT_EQ(row_bytes(), first_bytes);
}

TEST_F(CalendarPrepare, FusedAndPartitionedShellsPublishTheSameChildren) {
    for (const auto &counts : {std::vector<int>{1, 2, 32}, std::vector<int>{33}, std::vector<int>{2, 33, 1}}) {
        SCOPED_TRACE(::testing::PrintToString(counts));
        ASSERT_NO_FATAL_FAILURE(build(counts));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(0, false));
        EXPECT_EQ(progress().next_task == 0, *std::max_element(counts.begin(), counts.end()) <= 32);
        for (size_t rank = 0; rank < counts.size(); ++rank) {
            const auto *execution = graph_execution_from_outer_slot(shells[rank].slot);
            ASSERT_EQ(execution->task_count, counts[rank]);
            for (int local = 0; local < counts[rank]; ++local) {
                EXPECT_EQ(execution->task_at(local).task.task_id, TaskId::make_sub_task(rank, local));
                EXPECT_EQ(execution->task_at(local).task.kernel_id[0], 42);
            }
        }
    }
}

TEST_F(CalendarPrepare, BindingFailureNamesTheShellAndRetryRequiresColdAssembly) {
    for (int count : {2, 33}) {
        SCOPED_TRACE(count);
        ASSERT_NO_FATAL_FAILURE(build({2, count}));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(0, false));
        // Only the second shell names the missing callable. Earlier children can prepare.
        const auto offset = shells[1].task.graph_image_offset;
        Graph graph{};
        std::memcpy(&graph, section.data() + offset, sizeof(graph));
        auto *bad_kernel = section.data() + offset + graph.off_sub_tasks + (count - 1) * sizeof(GraphSubTask) +
                           offsetof(GraphSubTask, kernel_id);
        int32_t invalid_callable = callables.size();
        std::memcpy(bad_kernel, &invalid_callable, sizeof(invalid_callable));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(1, false, SchedulerGraphResult::INVALID_CALLABLE, 2));
        EXPECT_EQ(residency.magic, 0U);
        if (count == 2) {
            const auto *profile = calendar_graph_profile(control(), 1);
            ASSERT_NE(profile, nullptr);
            const auto *timing = percounter_aicpu_timing(control(), profile->materializer_thread_id);
            ASSERT_NE(timing, nullptr);
            // The failing child's replicas are written before its rejected dispatch.
            EXPECT_EQ(
                timing->graph_replica_bytes_written,
                (timing->graph_tasks_prepared + 1) * 3 * calendar_argument_copy_bytes(1)
            );
        }
        int32_t valid_callable = 42;
        std::memcpy(bad_kernel, &valid_callable, sizeof(valid_callable));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(1, false));
        ASSERT_NO_FATAL_FAILURE(upload());
        ASSERT_NO_FATAL_FAILURE(prepare(1, true));
    }
}

TEST_F(CalendarPrepare, HitStillValidatesTheWholeCalendarBeforeWritingBindings) {
    ASSERT_NO_FATAL_FAILURE(build({2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    ASSERT_NO_FATAL_FAILURE(upload());
    auto *indices = entry<uint32_t>(calendar()->worker_index_offset);
    ++indices[calendar()->worker_count];
    AicpuExecutor executor;
    AicoreLifecycleTestPeer::discover(executor.aicore_lifecycle_, 0);
    EXPECT_NE(executor.post_handshake_init(&runtime), 0);
    EXPECT_EQ(shells[0].slot.graph_context.load(), nullptr);
    EXPECT_EQ(notifications.back().value, 777U);
}

TEST_F(CalendarPrepare, CorruptDispatchOffsetFailsAndRetryReassembles) {
    ASSERT_NO_FATAL_FAILURE(build({2}));
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
    const auto header = image.load<CalendarRangeHeader>(0);
    const auto range = image.load<CalendarRange>(header.range_offset);
    const auto saved = image.load<CalendarExecutionRow>(range.rows_offset);
    auto corrupt = saved;
    corrupt.dispatch_and_barriers = range.dispatch_replica_stride;
    image.store(range.rows_offset, corrupt);
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false, SchedulerGraphResult::INVALID_ARGUMENTS, UINT64_MAX));
    EXPECT_EQ(residency.magic, 0U);
    image.store(range.rows_offset, saved);
    ASSERT_NO_FATAL_FAILURE(upload());
    ASSERT_NO_FATAL_FAILURE(prepare(0, false));
}

TEST_F(CalendarPrepare, LevelZeroAndUnmanagedBackingPrepareFreshBindings) {
    ASSERT_NO_FATAL_FAILURE(build({2}, false, 0));
    const std::array<std::pair<bool, bool>, 4> runs{{{false, false}, {false, false}, {true, false}, {true, true}}};
    for (const auto [managed, expected_hit] : runs) {
        ASSERT_NO_FATAL_FAILURE(upload(managed));
        ASSERT_EQ(percounter_aicpu_timing(control(), 0), nullptr);
        ASSERT_NO_FATAL_FAILURE(prepare(0, expected_hit));
    }
}

}  // namespace
