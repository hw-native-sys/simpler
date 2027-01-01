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
// Each bind pairs the caller's arguments with this run's orchestration entries.
// A slot can reuse the same staging addresses for a different caller.

#include <gtest/gtest.h>
#include "host/host_dependency_capture_scope.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <future>
#include <initializer_list>
#include <mutex>
#include <optional>
#include <pthread.h>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arg_direction.h"
#include "callable.h"
#include "call_config.h"
#include "host/kernel_pipeline_contract.h"
#include "common/host_api.h"
#include "common/launch_entry_args.h"
#include "host_build_graph/host/worker_capacity.h"
#include "common/strace.h"
#include "host_log.h"
#include "host_build_graph/graph_execution.h"
#include "host_build_graph/host/graph_host_state.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host/raii_scope_guard.h"
#include "host/runtime_launch_image.h"
#include "host_build_graph/runtime_status.h"
#include "runtime.h"
#include "runtime_core.h"
#include "host_build_graph/host/orchestrator.h"
#include "support/calendar_notification_lease.h"
#include "host_build_graph/host/orch_ops.h"
#include "task_args.h"
#include "host/host_phase_records.h"
#include "host/platform_compile_info.h"
#include "worker/runtime_c_api.h"
#include "worker/native_run_context.h"
#if __has_include("scheduler/wire_types.h")
#include "aicpu/graph_prepare.h"
#include "aicpu/hbg_execution_image.h"
#include "scheduler/argument_replicas.h"
#include "scheduler/calendar_wire.h"
#include "host_build_graph/scheduler_args_dump.h"
#include "scheduler/wire_types.h"
#include "scheduler/launch_arguments.h"
#include "calendar_cache.h"
#include "calendar_costs.h"
#include "calendar_image.h"
#include "state.h"
#include "../../a5/runtime/host_build_graph/calendar_test_builder.h"

namespace {
const simpler::percounter::PercounterControl *calendar_control(const Runtime &runtime) {
    const uint64_t address = runtime.dev.scheduler_bootstrap.worker_context_base;
    for (const auto &region : runtime.pending_publication().prerequisites) {
        const uint64_t base = reinterpret_cast<uint64_t>(region.device_target);
        if (address < base || address - base > region.bytes ||
            sizeof(simpler::percounter::PercounterControl) > region.bytes - (address - base))
            continue;
        return reinterpret_cast<const simpler::percounter::PercounterControl *>(
            static_cast<const uint8_t *>(region.source) + (address - base)
        );
    }
    return nullptr;
}
}  // namespace
#else
#include "kernel_binding.h"
#endif

extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const WorkerLayout *layout
);
extern "C" int copy_in_run_inputs_impl(const Runtime *runtime, const HostApi *api);
extern "C" int copy_back_run_outputs_impl(const Runtime *runtime, const HostApi *api, int execution_rc, int launched);
extern "C" int release_run_bindings_impl(Runtime *runtime, const HostApi *api);
extern "C" int publish_run_image_impl(Runtime *runtime, const HostApi *api);

namespace {

constexpr size_t kAlign = 1024;

// Mirrors the file-local HostOrchEntryPoints in runtime_maker.cpp: bind reads
// exactly these function pointers out of host_orch_func_ptr. A field added there
// and not here is read past the end of this object, so the two must move together.
using TestOrchEntryFunc = void (*)(const ChipTaskArgs &);
using TestOrchBindFunc = void (*)(OrchContext *);
using TestOrchFinishFunc = void (*)();
struct TestHostOrchEntryPoints {
    TestOrchEntryFunc entry{nullptr};
    TestOrchBindFunc bind{nullptr};
    TestOrchFinishFunc finish{+[]() {}};
};

void empty_orch_entry(const ChipTaskArgs & /*args*/) {}
void empty_orch_bind(OrchContext * /*ctx*/) {}

// The wait callback releases a real recorder job only while its borrowed build
// state is still alive. The test's boundary outlives bind even on the negative
// path, so a missing wait is an assertion failure rather than a use-after-free.
struct RecordingLifetime {
    OrchOps ops{};
    GraphTaskArgs boundary;
    std::mutex mutex;
    std::condition_variable cv;
    bool release_job{false};
    bool job_finished{false};
    bool throw_from_entry{false};
    int wait_calls{0};
};

RecordingLifetime *g_recording = nullptr;
OrchContext *g_recording_orch_context = nullptr;

void recording_wait(OrchContext *ctx) {
    EXPECT_NE(ctx->orchestrator, nullptr);
    EXPECT_NE(ctx->orchestrator->graph_host_state, nullptr);
    EXPECT_NE(ctx->tensor_access, nullptr);
    ++g_recording->wait_calls;
    {
        std::lock_guard<std::mutex> lock(g_recording->mutex);
        g_recording->release_job = true;
    }
    g_recording->cv.notify_all();
    graph_record_wait_impl(ctx);
    EXPECT_TRUE(g_recording->job_finished);
}

void recording_bind(OrchContext *ctx) {
    g_recording_orch_context = ctx;
    // The unbind a bind frame performs on its way out carries no context, matching
    // the .so's own framework_bind_orch_context, which only stores the pointer.
    if (ctx == nullptr) return;
    g_recording->ops = *ctx->ops;
    g_recording->ops.graph_record_wait = recording_wait;
    ctx->ops = &g_recording->ops;
}

void recording_entry(const ChipTaskArgs &) {
    std::function<void(const GraphTaskArgs &)> job = [](const GraphTaskArgs &) {
        std::unique_lock<std::mutex> lock(g_recording->mutex);
        g_recording->cv.wait(lock, [] {
            return g_recording->release_job;
        });
        g_recording->job_finished = true;
    };
    if (!graph_record_start_impl(g_recording_orch_context, g_recording->boundary, &job)) {
        throw std::runtime_error("could not start recorder");
    }
    if (g_recording->throw_from_entry) throw std::runtime_error("host orchestration failed");
}

enum class InputProducer { None, Allocated, Overlapping, Disjoint };

struct HostAccessProbe {
    OrchContext *orch_ctx{nullptr};
    InputProducer producer{InputProducer::None};
    bool write{false};
    // A failure of the orchestration's own, reported before it touches any tensor — the order a
    // real callback can take, and the one that decides whether a later refused access may speak
    // for the run.
    int32_t pre_fatal{0};
    std::vector<uint64_t> reads;
    int32_t error{0};
};

HostAccessProbe *g_access = nullptr;

void access_bind(OrchContext *ctx) { g_access->orch_ctx = ctx; }

void access_entry(const ChipTaskArgs &args) {
    OrchContext *ctx = g_access->orch_ctx;
    if (g_access->pre_fatal != 0) {
        ctx->orchestrator->report_fatal(g_access->pre_fatal, "access_entry", "an independent orchestration failure");
    }
    for (int i = 0; i < args.tensor_count(); ++i) {
        simpler::hbg::Tensor tensor = args.tensor(i).ref();
        if (g_access->producer != InputProducer::None) {
            CoreTaskArgs task_args;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            if (g_access->producer == InputProducer::Allocated) {
                const uint32_t shape[] = {1};
                TensorCreateInfo output(shape, 1, DataType::UINT8);
                task_args.add_output(output);
                const TaskOutputTensors result = ctx->orchestrator->submit_task(kernels, task_args);
                ASSERT_EQ(result.size(), 1u);
                tensor = result.get_ref(0);
                ASSERT_TRUE(tensor.owner_task_id.is_valid());
            } else {
                const simpler::hbg::Tensor written = tensor.slice(0, 0, 1);
                task_args.add_output(written);
                const TaskOutputTensors result = ctx->orchestrator->submit_task(kernels, task_args);
                ASSERT_TRUE(result.task_id().is_valid());
                // Both the original device view and its aliases stay device-only.
                ASSERT_FALSE(tensor.owner_task_id.is_valid());
                tensor = tensor.slice(0, g_access->producer == InputProducer::Disjoint ? 1 : 0, 2);
            }
        }
        const uint32_t index[] = {0};
        if (g_access->write) {
            set_tensor_data(ctx, tensor, 1, index, 0x5a);
        } else {
            g_access->reads.push_back(get_tensor_data(ctx, tensor, 1, index));
        }
        g_access->error = ctx->orchestrator->fatal_code.load(std::memory_order_acquire);
    }
}

struct FakeHostApi {
    int staging_status{0};
    int arena_status{0};
    int scheduler_state_status{0};
    int calendar_counter_status{0};
    bool retain_plan{false};
    std::shared_ptr<void> prepare_plan;

    int retained_queries = 0;
    void *retained_addr = nullptr;
    size_t retained_size = 0;
    std::unordered_set<void *> live;
    std::vector<uint8_t> gm_heap;
    std::vector<uint8_t> runtime_arena;
    size_t requested_arena_bytes{0};
    size_t requested_heap_bytes{0};
    size_t requested_heap_alloc_bytes{0};
    std::vector<uint8_t> sm_mirror;
    std::vector<uint8_t> graph_staging;
    // The section the bind handed to the carrier, and how many times it did.
    std::vector<uint8_t> published_section;
    size_t section_publications{0};
    // Stands in for a carrier that cannot take this length.
    bool refuse_section{false};
    size_t graph_image_bytes{0};
    // One pipeline slot's retained scheduler-state pair, as the runner holds
    // it: grow-only, so a bind that fits the retained capacity gets the same
    // two addresses back and allocates nothing. `grows` counts replacements,
    // `scheduler_acquires` the requests.
    struct SchedulerStateSlot {
        // The raw allocation, which is what a free takes.
        void *device{nullptr};
        // The aligned base inside it, which is what the acquire hands out and
        // what a run publishes. Distinct from `device` whenever malloc returns
        // an address the alignment has to move.
        void *device_published{nullptr};
        std::vector<uint8_t> host;
        size_t capacity{0};
        int grows{0};
    };
    // Wider than any grant this fixture drives; the production storage is sized
    // to the grant and this is only the stand-in it writes through.
    std::array<SchedulerStateSlot, 4> scheduler_slots{};
    std::array<SchedulerStateSlot, 4> scheduler_profiles{};
    int scheduler_acquires{0};
    size_t graph_image_offset{0};
    int device_malloc_count{0};
    int copy_count{0};
    int copy_from_count{0};
    int fail_copy_on{0};
    int orchestration_count{0};
    // Retained across binds, like the runner's block: what the bind assembles has
    // to still be readable when the publication reads it.
    std::vector<uint8_t> image_staging;
    // A real record pool, so what the prepare path records is observable. Armed
    // unconditionally: whether the runner would offer one is the platform's
    // decision and not what these tests are about.
    simpler::dfx::HostPhaseRecordStore phase_records;
    uint64_t phase_finish_calls = 0;

    HostPhaseRecordPool *arm_phase_pool() { return prepare_plan ? phase_records.resume() : phase_records.arm(true); }

    size_t phase_records_of(HostPhaseKind kind, uint64_t *payload_out = nullptr) const {
        size_t found = 0;
        for (const auto &record : phase_records.records()) {
            if (record.kind != static_cast<uint32_t>(kind)) continue;
            if (payload_out != nullptr) *payload_out = record.payload;
            ++found;
        }
        return found;
    }
    size_t phase_records_total() const { return phase_records.records().size(); }
    struct H2D {
        void *dst;
        const void *src;
        size_t bytes;
    };
    std::vector<H2D> copies;

    ~FakeHostApi() { release_all(); }
    void release_all() {
        for (void *p : live)
            std::free(p);
        live.clear();
        retained_addr = nullptr;
        retained_size = 0;
        // The runner's finalize returns these; a bind never does, which is what
        // the retention means.
        for (SchedulerStateSlot &slot : scheduler_slots) {
            slot = SchedulerStateSlot{};
        }
        for (SchedulerStateSlot &slot : scheduler_profiles) {
            slot = SchedulerStateSlot{};
        }
        scheduler_acquires = 0;
    }
};

FakeHostApi *g_fake = nullptr;

OrchContext *g_orch_runtime = nullptr;
void capture_orch_bind(OrchContext *ctx) { g_orch_runtime = ctx; }
void set_outer_bucket(uint64_t bucket) { g_orch_runtime->ops->set_outer_calendar_hash(g_orch_runtime, bucket); }
void early_resolve_graph_chain_orch_entry(const ChipTaskArgs &) {
    ++g_fake->orchestration_count;
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    auto graph = orch.graph_begin(0x544, boundary);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    simpler::hbg::Tensor cur = graph.params->tensor(0).ref();
    TensorCreateInfo outputs[4] = {
        TensorCreateInfo(shape, 1, DataType::UINT32),
        TensorCreateInfo(shape, 1, DataType::UINT32),
        TensorCreateInfo(shape, 1, DataType::UINT32),
        TensorCreateInfo(shape, 1, DataType::UINT32),
    };
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (int i = 0; i < 4; ++i) {
        CoreTaskArgs task;
        task.add_input(cur);
        task.add_output(outputs[i]);
        task.set_allow_early_resolve(true);
        TaskOutputTensors out = orch.submit_task(kernels, task);
        ASSERT_TRUE(out.task_id().is_valid());
        cur = out.get_ref(0);
    }
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

void recording_orch_entry(const ChipTaskArgs &) {
    ++g_fake->orchestration_count;
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    auto graph = orch.graph_begin(0x521, boundary);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs task;
    task.add_input(graph.params->tensor(0).ref());
    TensorCreateInfo output(shape, 1, DataType::UINT32);
    task.add_output(output);
    ASSERT_TRUE(orch.submit_dummy_task(task).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

void delayed_graph_recording_orch_entry(const ChipTaskArgs &) {
    ++g_fake->orchestration_count;
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const GraphScopeResult graph = orch.graph_begin(0x522, boundary);
    ASSERT_TRUE(graph.recording);

    std::promise<void> start_recording;
    std::future<void> ready = start_recording.get_future();
    bool recorded = false;
    std::thread recorder([&] {
        ready.wait();
        if (!orch.graph_prepare(graph.recording_handle, boundary)) {
            orch.graph_abort(graph.recording_handle);
            return;
        }
        CoreTaskArgs task;
        task.add_input(graph.params->tensor(0).ref());
        TensorCreateInfo output(shape, 1, DataType::UINT32);
        task.add_output(output);
        if (!orch.submit_dummy_task(task).task_id().is_valid()) {
            orch.graph_abort(graph.recording_handle);
            return;
        }
        recorded = orch.graph_end();
    });

    CoreTaskArgs ordinary;
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    const bool submitted = orch.submit_task(kernels, ordinary).task_id().is_valid();
    // The recorder starts after the submit thread advances past its owning Graph shell.
    start_recording.set_value();
    recorder.join();
    ASSERT_TRUE(submitted);
    ASSERT_TRUE(recorded);
    orch.graph_commit();
}

void concurrent_graph_recording_orch_entry(const ChipTaskArgs &) {
    ++g_fake->orchestration_count;
    auto *ctx = g_orch_runtime;
    auto &orch = *ctx->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);

    std::array<GraphScopeResult, 2> graphs;
    graphs[0] = orch.graph_begin(0x531, boundary);
    ASSERT_TRUE(graphs[0].recording);
    graphs[1] = orch.graph_begin(0x532, boundary);
    if (!graphs[1].recording) orch.graph_abort(graphs[0].recording_handle);
    ASSERT_TRUE(graphs[1].recording);

    struct Probe {
        std::mutex mutex;
        std::condition_variable cv;
        int prepared{0};
        bool release{false};
        std::array<bool, 2> recorded{};
    } probe;
    std::array<bool, 2> started{};
    auto drain = RAIIScopeGuard([&]() {
        {
            std::lock_guard<std::mutex> lock(probe.mutex);
            probe.release = true;
        }
        probe.cv.notify_all();
        graph_record_wait_impl(ctx);
        for (size_t i = 0; i < graphs.size(); ++i) {
            if (!started[i]) orch.graph_abort(graphs[i].recording_handle);
        }
    });

    for (size_t i = 0; i < graphs.size(); ++i) {
        std::function<void(const GraphTaskArgs &)> job = [&, i, handle = graphs[i].recording_handle](
                                                             const GraphTaskArgs &record_args
                                                         ) {
            if (!orch.graph_prepare(handle, record_args)) {
                orch.graph_abort(handle);
                return;
            }
            {
                std::lock_guard<std::mutex> lock(probe.mutex);
                ++probe.prepared;
            }
            probe.cv.notify_all();
            {
                std::unique_lock<std::mutex> lock(probe.mutex);
                if (!probe.cv.wait_for(lock, std::chrono::seconds(5), [&] {
                        return probe.release;
                    })) {
                    lock.unlock();
                    orch.graph_abort(handle);
                    return;
                }
            }
            TaskId previous = TaskId::invalid();
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            for (size_t task_index = 0; task_index < i + 2; ++task_index) {
                CoreTaskArgs task;
                task.add_input(record_args.tensor(0).ref());
                TensorCreateInfo output(shape, 1, DataType::UINT32);
                task.add_output(output);
                // Both recorders use the same local IDs while the submitter
                // advances the outer fanin epoch on its own thread.
                previous =
                    orch.calendar_supported ?
                        orch.submit_task_with_resource_deps(kernels, task, &previous, previous.is_valid()).task_id() :
                        orch.submit_dummy_task(task).task_id();
                if (!previous.is_valid()) {
                    orch.graph_abort(handle);
                    return;
                }
            }
            probe.recorded[i] = orch.graph_end();
        };
        started[i] = graph_record_start_impl(ctx, *graphs[i].params, &job);
        ASSERT_TRUE(started[i]);
    }

    {
        std::unique_lock<std::mutex> lock(probe.mutex);
        ASSERT_TRUE(probe.cv.wait_for(lock, std::chrono::seconds(5), [&] {
            return probe.prepared == 2;
        }));
    }
    CoreTaskArgs ordinary;
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(kernels, ordinary).task_id().is_valid());
    {
        std::lock_guard<std::mutex> lock(probe.mutex);
        probe.release = true;
    }
    probe.cv.notify_all();
    // After the common start signal, the submitter and both recorders access
    // their phases without another inter-thread ordering point.
    for (int i = 0; i < 16; ++i) {
        ASSERT_TRUE(orch.submit_task(kernels, ordinary).task_id().is_valid());
    }
    graph_record_wait_impl(ctx);
    ASSERT_TRUE(probe.recorded[0]);
    ASSERT_TRUE(probe.recorded[1]);
    orch.graph_commit();
    EXPECT_TRUE(orch.calendar.resources.empty());
    if (orch.calendar_supported) {
        const auto &graphs_by_key = orch.graph_host_state->graphs;
        using Rows = std::vector<simpler::hbg::CalendarResources>;
        EXPECT_EQ(graphs_by_key.at(0x531).calendar.resources, (Rows{{1, {0}}}));
        EXPECT_EQ(graphs_by_key.at(0x532).calendar.resources, (Rows{{1, {0}}, {2, {1}}}));
    }
}

void scalar_dump_orch_entry(const ChipTaskArgs &) {
    CoreTaskArgs args;
    args.add_scalar(uint32_t{37});
    args.launch_spec.set_block_num(5);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 1;
    ASSERT_TRUE(g_orch_runtime->orchestrator->submit_task(kernels, args).task_id().is_valid());
}

void native_scalar_dump_orch_entry(const ChipTaskArgs &) {
    auto &orch = *g_orch_runtime->orchestrator;
    GraphTaskArgs boundary;
    boundary.add_scalar(uint32_t{37});
    const auto graph = orch.graph_begin(0x526, boundary);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs child;
    child.add_scalar(graph.params->scalar(0));
    child.launch_spec.set_block_num(3);
    MixedKernels kernels{};
    kernels.aic_kernel_id = kernels.aiv0_kernel_id = kernels.aiv1_kernel_id = 1;
    ASSERT_TRUE(orch.submit_task(kernels, child).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

void pending_inline_dump_orch_entry(const ChipTaskArgs &) {
    auto &orch = *g_orch_runtime->orchestrator;
    CoreTaskArgs producer;
    producer.add_scalar(uint32_t{13});
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    const auto producer_id = orch.submit_task(kernels, producer).task_id();
    ASSERT_TRUE(producer_id.is_valid());
    CoreTaskArgs control;
    control.add_scalar(uint32_t{37});
    control.set_dependencies(&producer_id, 1);
    ASSERT_TRUE(orch.submit_dummy_task(control).task_id().is_valid());
    EXPECT_FALSE(orch.sm_header->tasks.is_completed(1));
}

void native_inline_dump_orch_entry(const ChipTaskArgs &args) {
    pending_inline_dump_orch_entry(args);
    native_scalar_dump_orch_entry(args);
}

void ordinary_orch_entry(const ChipTaskArgs &) {
    CoreTaskArgs args;
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    ASSERT_TRUE(g_orch_runtime->orchestrator->submit_task(kernels, args).task_id().is_valid());
}

void two_task_orch_entry(const ChipTaskArgs &) {
    CoreTaskArgs args;
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    for (int i = 0; i < 2; ++i) {
        ASSERT_TRUE(g_orch_runtime->orchestrator->submit_task(kernels, args).task_id().is_valid());
    }
}

void mixed_orch_entry(const ChipTaskArgs &) {
    CoreTaskArgs args;
    MixedKernels kernels{};
    kernels.aic_kernel_id = 0;
    kernels.aiv0_kernel_id = 0;
    ASSERT_TRUE(g_orch_runtime->orchestrator->submit_task(kernels, args).task_id().is_valid());
}

void host_get_set_orch_entry(const ChipTaskArgs &args) {
    uint32_t index[] = {0};
    EXPECT_EQ(get_tensor_data(g_orch_runtime, args.tensor(0).ref(), 1, index), 0x37u);
    set_tensor_data(g_orch_runtime, args.tensor(0).ref(), 1, index, 0x52);
    EXPECT_EQ(get_tensor_data(g_orch_runtime, args.tensor(0).ref(), 1, index), 0x52u);
}

void *fake_device_malloc(void *, size_t size) {
    ++g_fake->device_malloc_count;
    // Plain malloc, like the sim backend: the bump is what aligns its base.
    void *p = std::malloc(std::max<size_t>(size, 1));
    if (p != nullptr) g_fake->live.insert(p);
    return p;
}
void fake_device_free(void *, void *p) {
    if (p == nullptr) return;
    EXPECT_EQ(g_fake->live.count(p), 1u);
    g_fake->live.erase(p);
    std::free(p);
}
int fake_copy_to_device(void *, void *dev, const void *host, size_t n) {
    ++g_fake->copy_count;
    if (g_fake->fail_copy_on == g_fake->copy_count) return -17;
    g_fake->copies.push_back({dev, host, n});
    std::memcpy(dev, host, n);
    return 0;
}
int fake_copy_from_device(void *, void *host, const void *dev, size_t n) {
    ++g_fake->copy_from_count;
    std::memcpy(host, dev, n);
    return 0;
}
void fake_get_retained(void *, uint32_t, void **addr, size_t *size) {
    ++g_fake->retained_queries;
    if (addr != nullptr) *addr = g_fake->retained_addr;
    if (size != nullptr) *size = g_fake->retained_size;
}
int fake_setup_static_arena_with_heap_target(
    void *, uint32_t /*pipeline_slot*/, RegionBanks, size_t heap, size_t heap_alloc, size_t, size_t arena
) {
    if (g_fake->arena_status != 0) return g_fake->arena_status;
    g_fake->requested_arena_bytes = arena;
    g_fake->requested_heap_bytes = heap;
    g_fake->requested_heap_alloc_bytes = heap_alloc;
    const size_t alloc_bytes = std::max(heap, heap_alloc);
    g_fake->gm_heap.assign(std::max<size_t>(alloc_bytes, kAlign) + kAlign, 0);
    g_fake->runtime_arena.assign(std::max<size_t>(arena, kAlign) + kAlign, 0);
    return 0;
}
int fake_setup_static_arena(
    void *ctx, uint32_t pipeline_slot, RegionBanks banks, size_t heap, size_t sm, size_t arena
) {
    return fake_setup_static_arena_with_heap_target(ctx, pipeline_slot, banks, heap, 0, sm, arena);
}
void *aligned_in(std::vector<uint8_t> &v) {
    auto raw = reinterpret_cast<uintptr_t>(v.data());
    return reinterpret_cast<void *>((raw + kAlign - 1) & ~static_cast<uintptr_t>(kAlign - 1));
}
void *fake_acquire_gm_heap(void *, uint32_t /*pipeline_slot*/, uint32_t) { return aligned_in(g_fake->gm_heap); }
void *fake_acquire_runtime_arena(void *, uint32_t) { return aligned_in(g_fake->runtime_arena); }
int fake_acquire_sm_mirror(void *, uint32_t, size_t bytes, size_t alignment, void **out) {
    g_fake->sm_mirror.assign(bytes + alignment, 0);
    auto raw = reinterpret_cast<uintptr_t>(g_fake->sm_mirror.data());
    *out = reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
    return 0;
}
int fake_acquire_run_image_staging(void *, uint32_t, size_t bytes, size_t alignment, void **out, size_t) {
    // Grow-only and never re-seated once large enough, so an address handed to one
    // bind stays valid — the property the publication depends on.
    if (g_fake->image_staging.size() < bytes + alignment) g_fake->image_staging.assign(bytes + alignment, 0);
    auto raw = reinterpret_cast<uintptr_t>(g_fake->image_staging.data());
    *out = reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
    return 0;
}
int fake_acquire_graph_staging(void *, uint32_t, size_t bytes, size_t alignment, void **stage) {
    auto align = [alignment](std::vector<uint8_t> &v) {
        auto raw = reinterpret_cast<uintptr_t>(v.data());
        return reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
    };
    // Grow-only and content-preserving, as the platform's staging is: the
    // recorders' objects are already in this block's prefix.
    if (bytes > g_fake->graph_image_bytes) {
        std::vector<uint8_t> staging(bytes + alignment, 0);
        void *new_base = align(staging);
        if (g_fake->graph_image_bytes != 0) {
            std::memcpy(new_base, g_fake->graph_staging.data() + g_fake->graph_image_offset, g_fake->graph_image_bytes);
        }
        g_fake->graph_image_offset = static_cast<uint8_t *>(new_base) - staging.data();
        g_fake->graph_staging = std::move(staging);
        g_fake->graph_image_bytes = bytes;
    }
    *stage = g_fake->graph_staging.data() + g_fake->graph_image_offset;
    return 0;
}
// The carrier stands in for the launch package: the section is copied into
// storage the fake owns, and the reported source says so. Nothing device-side is
// allocated or uploaded, which is the property these cases check.
int fake_publish_graph_section(
    void *, uint32_t, const void *bytes, size_t length, uint32_t *source_out, uint64_t *base_out
) {
    if (bytes == nullptr || length == 0) return -1;
    if (g_fake->refuse_section) return -1;
    g_fake->published_section.assign(static_cast<const uint8_t *>(bytes), static_cast<const uint8_t *>(bytes) + length);
    ++g_fake->section_publications;
    if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::LaunchEnvelope);
    if (base_out != nullptr) *base_out = 0;
    return 0;
}
int fake_acquire_scheduler_state_storage(
    void *runner_ctx, uint32_t slot, size_t bytes, size_t alignment, void **device_out, void **host_out,
    SchedulerStorageKind kind
) {
    *device_out = nullptr;
    *host_out = nullptr;
    if (g_fake->scheduler_state_status != 0) return g_fake->scheduler_state_status;
    if (slot >= g_fake->scheduler_slots.size() || bytes == 0 || alignment == 0) return -1;
    auto &entry =
        kind == SchedulerStorageKind::Profiling ? g_fake->scheduler_profiles[slot] : g_fake->scheduler_slots[slot];
    ++g_fake->scheduler_acquires;
    if (entry.device == nullptr || entry.capacity < bytes) {
        void *grown = fake_device_malloc(runner_ctx, bytes + alignment - 1);
        if (grown == nullptr) return -1;
        if (entry.device != nullptr) fake_device_free(runner_ctx, entry.device);
        entry.device = grown;
        entry.host.assign(bytes + alignment - 1, 0);
        entry.capacity = bytes;
        ++entry.grows;
    }
    const auto align = [alignment](void *p) {
        const auto raw = reinterpret_cast<uintptr_t>(p);
        return reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
    };
    entry.device_published = align(entry.device);
    *device_out = entry.device_published;
    *host_out = align(entry.host.data());
    return 0;
}

void fake_get_graph_staging(void *, uint32_t, void **addr, size_t *size) {
    if (addr != nullptr) {
        *addr = g_fake->graph_image_bytes == 0 ? nullptr : g_fake->graph_staging.data() + g_fake->graph_image_offset;
    }
    if (size != nullptr) *size = g_fake->graph_image_bytes;
}

int fake_acquire_retained_temp(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
) {
    if (g_fake->staging_status != 0) return g_fake->staging_status;
    fake_get_retained(runner_ctx, pipeline_slot, addr_out, size_out);
    if (bytes == 0 || bytes <= *size_out) return 0;
    if (*addr_out != nullptr) fake_device_free(runner_ctx, *addr_out);
    void *grown = fake_device_malloc(runner_ctx, bytes);
    g_fake->retained_addr = grown;
    g_fake->retained_size = grown == nullptr ? 0 : bytes;
    *addr_out = g_fake->retained_addr;
    *size_out = g_fake->retained_size;
    return grown == nullptr ? -1 : 0;
}

// The caller-device-buffer half of the platform: what this run declared it produces, and what
// another run is standing as having declared. Two separate pieces of state on purpose — the bind
// under test writes the first, and the second is the fixture playing a concurrently live run.
struct CallerDeviceWriteState {
    std::vector<std::pair<uint64_t, uint64_t>> declared_by_this_run;
    int declare_calls{0};
    // What the platform's own table reports back. Non-zero stands for a table that could not
    // record the statement, which is the failure the bind must not continue past.
    int declare_rc{0};
    std::vector<std::pair<uint64_t, uint64_t>> declared_by_other_run;
    int query_calls{0};
    bool other_run_writes(uint64_t addr, uint64_t bytes) const {
        for (const auto &[base, size] : declared_by_other_run) {
            if (addr >= base && addr - base <= size && bytes <= size - (addr - base)) return true;
        }
        return false;
    }
};

CallerDeviceWriteState *g_writes = nullptr;

int fake_declare_caller_device_writes(void *, uint64_t, const CallerBufferSpan *spans, uint32_t count) {
    if (g_writes == nullptr) return 0;
    ++g_writes->declare_calls;
    if (g_writes->declare_rc != 0) return g_writes->declare_rc;
    g_writes->declared_by_this_run.clear();
    for (uint32_t i = 0; i < count; ++i) {
        g_writes->declared_by_this_run.emplace_back(spans[i].addr, spans[i].bytes);
    }
    return 0;
}

int fake_caller_device_span_written_by_other_run(void *, uint64_t, uint64_t addr, uint64_t bytes) {
    if (g_writes == nullptr) return 0;
    ++g_writes->query_calls;
    const bool refused = g_writes->other_run_writes(addr, bytes);
    return refused ? 1 : 0;
}

const HostApiOps &fake_ops() {
    static const HostApiOps ops = []() {
        HostApiOps r{};
        r.device_malloc = fake_device_malloc;
        r.device_free = fake_device_free;
        r.copy_to_device = fake_copy_to_device;
        r.copy_from_device = fake_copy_from_device;
        r.get_retained_temp_buffer = fake_get_retained;
        r.acquire_retained_temp = fake_acquire_retained_temp;
        r.setup_static_arena = fake_setup_static_arena;
        r.setup_static_arena_with_heap_target = fake_setup_static_arena_with_heap_target;
        r.acquire_pooled_gm_heap = fake_acquire_gm_heap;
        r.acquire_pooled_runtime_arena = fake_acquire_runtime_arena;
        r.acquire_sm_mirror = fake_acquire_sm_mirror;
        r.acquire_run_image_staging = fake_acquire_run_image_staging;
        r.acquire_scheduler_notifications = [](void *, uint32_t, SchedulerNotificationPurpose purpose, size_t count,
                                               SchedulerDoneNotifications *out) {
            if (purpose == SchedulerNotificationPurpose::CALENDAR_COUNTER && g_fake->calendar_counter_status != 0)
                return g_fake->calendar_counter_status;
            return scheduler_test::acquire_notifications(purpose, count, out);
        };
        r.host_phase_pool_arm = [](void *, uint32_t, int) -> void * {
            return g_fake->arm_phase_pool();
        };
        r.host_phase_pool_finish = [](void *, uint32_t, uint64_t tasks, uint64_t invocation) {
            g_fake->phase_records.finish(tasks, invocation);
            ++g_fake->phase_finish_calls;
        };
        r.acquire_graph_staging = fake_acquire_graph_staging;
        r.publish_graph_section = fake_publish_graph_section;
        r.get_graph_staging = fake_get_graph_staging;
        r.acquire_scheduler_state_storage = fake_acquire_scheduler_state_storage;
        r.declare_caller_device_writes = fake_declare_caller_device_writes;
        r.caller_device_span_written_by_other_run = fake_caller_device_span_written_by_other_run;
        r.get_prepare_plan = [](void *, uint32_t) {
            return g_fake->prepare_plan;
        };
        r.set_prepare_plan = [](void *, uint32_t, std::shared_ptr<void> plan) {
            if (g_fake->retain_plan) g_fake->prepare_plan = std::move(plan);
        };
        return r;
    }();
    return ops;
}

// A caller device allocation, in the address space this bind passes through untouched. Its bytes
// live in host storage only so the fake platform's copy hooks have somewhere to point.
ChipTensor child_memory_tensor(std::vector<uint8_t> &storage) {
    ChipTensor t;
    uint32_t shape[1] = {static_cast<uint32_t>(storage.size())};
    t.init_external(storage.data(), storage.size(), shape, 1, DataType::UINT8, AddressSpace::DEVICE);
    return t;
}

ChipTensor host_tensor(std::vector<uint8_t> &storage) {
    ChipTensor t;
    uint32_t shape[1] = {static_cast<uint32_t>(storage.size())};
    t.init_external(storage.data(), storage.size(), shape, 1, DataType::UINT8, AddressSpace::HOST);
    return t;
}

class HbgBindLedgerTest : public ::testing::Test {
protected:
    void SetUp() override { g_fake = &fake_; }
    void TearDown() override {
        fake_.release_all();
        g_fake = nullptr;
    }

    // Binding requires at least one complete block of workers.
    static void init_runtime(Runtime &rt, int clusters = 1) {
        rt.dev.worker_count = clusters * PLATFORM_CORES_PER_BLOCKDIM;
        for (int i = 0; i < rt.dev.worker_count; ++i) {
            rt.get_workers()[i].core_type = CoreType::AIV;
            rt.get_workers()[i].physical_core_id = static_cast<uint32_t>(i);
        }
    }

    // a5 keeps a runtime-address keyed record of the scheduler state a run
    // published — where it is and how it is laid out, for the readers that come
    // after the bind. Drop that record while the runtime and its fake bank
    // still exist, or a later test inherits a stale one. The storage it
    // describes is the pipeline slot's and outlives every run.
    auto cleanup_runtime(Runtime &rt) {
        return RAIIScopeGuard([this, &rt, bank = g_fake]() {
            FakeHostApi *saved = g_fake;
            g_fake = bank;
            EXPECT_EQ(release_run_bindings_impl(&rt, &api_), 0);
            g_fake = saved;
        });
    }

    // `recording` is a stack object the pool's worker reads through a global, so
    // every exit from the test body — including an assertion or an exception the
    // body does not catch — has to release the job, drain the pool, and drop the
    // global before that object dies.
    auto enter_recording(RecordingLifetime &recording) {
        g_recording = &recording;
        eps_ = {recording_entry, recording_bind};
        return RAIIScopeGuard([&recording]() {
            {
                std::lock_guard<std::mutex> lock(recording.mutex);
                recording.release_job = true;
            }
            recording.cv.notify_all();
            graph_record_wait_impl(nullptr);
            g_recording_orch_context = nullptr;
            g_recording = nullptr;
        });
    }

    // What may still be allocated once a run has released its bindings: every
    // block a bind took for that run is back, and the only survivors are the
    // scheduler-state blocks their pipeline slots retain. Compared by identity
    // rather than by count, so a leak of any other buffer is still caught and
    // so the surviving addresses are the ones the slots actually hold.
    void expect_only_slot_scheduler_storage_live() const {
        std::unordered_set<void *> retained;
        for (const FakeHostApi::SchedulerStateSlot &slot : fake_.scheduler_slots) {
            if (slot.device != nullptr) retained.insert(slot.device);
        }
        for (const FakeHostApi::SchedulerStateSlot &slot : fake_.scheduler_profiles) {
            if (slot.device != nullptr) retained.insert(slot.device);
        }
        EXPECT_EQ(fake_.live, retained);
    }

    int bind(
        Runtime &rt, const ChipStorageTaskArgs &args, uint64_t task_window = 8, uint64_t heap_capacity = 0,
        const HostApi *api = nullptr
    ) {
        RuntimeEnv env;
        env.ring_task_window[0] = task_window;
        env.ring_heap[0] = heap_capacity;
        WorkerLayoutPtr layout;
        if (const int rc = resolve_worker_layout_impl(env, layout, nullptr); rc != 0) return rc;
        return bind_callable_to_runtime_impl(&rt, api ? api : &api_, &args, &eps_, layout.get());
    }

    // The two halves the c_api calls back to back for a run it is finalizing.
    int finish_run(Runtime &rt, int execution_rc, int launched = 1) {
        const int rc = copy_back_run_outputs_impl(&rt, &api_, execution_rc, launched);
        const int release_rc = release_run_bindings_impl(&rt, &api_);
        return rc != 0 ? rc : release_rc;
    }

    void install_callable_tables(Runtime &rt, size_t count = 1) {
        ASSERT_LE(count, callables_.size());
        for (size_t i = 0; i < count; ++i) {
            callables_[i] = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
            reinterpret_cast<CoreCallable *>(callables_[i].data())->set_resolved_addr(0x1000 * (i + 1));
            object_table_[i] = reinterpret_cast<uint64_t>(callables_[i].data());
        }
        rt.set_host_callable_table(object_table_, count, nullptr);
    }

    void check_coalesced_transfer(bool retry);

    std::array<std::vector<uint8_t>, 2> callables_;
    uint64_t object_table_[2]{};

    FakeHostApi fake_;
    HostApi api_{nullptr, 0, 0, &fake_ops()};
    TestHostOrchEntryPoints eps_{empty_orch_entry, empty_orch_bind};
};

class HbgHostAccessContractTest : public HbgBindLedgerTest {
protected:
    void SetUp() override {
        HbgBindLedgerTest::SetUp();
        g_access = &access_;
        g_writes = &writes_;
        eps_ = {access_entry, access_bind};
    }
    void TearDown() override {
        g_writes = nullptr;
        g_access = nullptr;
        HbgBindLedgerTest::TearDown();
    }

    // Whether the maker this target links states which caller device buffers a run produces. The
    // statement is the a2a3 maker's; the a5 maker makes none, so nothing it prepares can make
    // another run's build wait — which is a fact about that maker, not a gap in this file, and the
    // cases below assert whichever of the two holds here.
    static constexpr bool kMakerDeclaresCallerWrites =
#if defined(SIMPLER_TEST_HBG_MAKER_DECLARES_CALLER_WRITES)
        true;
#else
        false;
#endif

    HostAccessProbe access_;
    CallerDeviceWriteState writes_;
};

}  // namespace

// An empty caller tensor is accepted and passed through with a null address.
// hbg used to reject it: the staging loop handed it to HostTensorAccessor::add,
// which refuses an empty region, and the bind failed with "no host view". TRB
// has always passed it through, and hbg now matches.

TEST_F(HbgBindLedgerTest, CalendarResourceEdgesAreCopiedAndNeverBecomeDeviceWaits) {
    if (std::strcmp(get_platform(), "a5sim") != 0) GTEST_SKIP();
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId first = orch.submit_task(kernels, args).task_id();
            const TaskId second = orch.submit_task(kernels, args).task_id();
            ASSERT_TRUE(second.is_valid());
            TaskId deps[]{first, second, first};
            args.set_dependencies(&second, 1);
            const auto id =
                g_orch_runtime->ops->submit_task_with_resource_deps(g_orch_runtime, kernels, args, deps, 3).task_id();
            ASSERT_TRUE(id.is_valid());
            deps[0] = TaskId::invalid();
            ASSERT_EQ(orch.calendar.resources.size(), 1u);
            EXPECT_EQ(orch.calendar.resources.front().task, id.local_id());
            EXPECT_EQ(orch.calendar.resources.front().predecessors, std::vector<int32_t>{first.local_id()});
            auto &payload = orch.sm_header->tasks.get_slot_state_by_task_id(id.local_id()).to_payload();
            ASSERT_EQ(payload.fanin_count, 1);
            EXPECT_EQ(payload.fanin_data()[0], second.local_id());

            CoreTaskArgs empty;
            std::vector<TaskId> many;
            std::vector<int32_t> expected;
            for (int i = 0; i < 65; ++i) {
                auto next = orch.submit_task(kernels, empty).task_id();
                ASSERT_TRUE(next.is_valid());
                many.push_back(next);
                expected.push_back(next.local_id());
            }
            std::reverse(many.begin(), many.end());
            many.push_back(many.front());
            many.push_back(second);
            ASSERT_TRUE(
                orch.submit_task_with_resource_deps(kernels, args, many.data(), many.size()).task_id().is_valid()
            );
            ASSERT_EQ(orch.calendar.resources.size(), 2u);
            EXPECT_EQ(orch.calendar.resources.back().predecessors, expected);
        },
        capture_orch_bind
    };

    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, /*task_window=*/128), 0);
}

TEST_F(HbgBindLedgerTest, InvalidCalendarEndpointLeavesNoPartialTask) {
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const auto a = orch.submit_task(kernels, args).task_id();
            ASSERT_TRUE(a.is_valid());
            const TaskId deps[]{a, a, a, a, TaskId::make_sub_task(0, 0)};
            const bool supported = std::strcmp(get_platform(), "a5sim") == 0;
            EXPECT_FALSE(
                orch.submit_task_with_resource_deps(kernels, args, deps, supported ? 5 : 1).task_id().is_valid()
            );
            EXPECT_TRUE(orch.is_fatal());
            EXPECT_EQ(orch.task_allocator.active_count(), 1);
            EXPECT_TRUE(orch.calendar.resources.empty());
        },
        capture_orch_bind
    };
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    ChipStorageTaskArgs args;
    EXPECT_NE(bind(runtime, args, 4), 0);
}

TEST_F(HbgBindLedgerTest, InvalidResourceListCannotOpenGraphRecording) {
    eps_ = {
        +[](const ChipTaskArgs &input) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            const auto producer = orch.submit_task(kernels, CoreTaskArgs{}).task_id();
            const auto dummy = orch.submit_dummy_task(CoreTaskArgs{}).task_id();
            const TaskId bad[] = {dummy, TaskId::make_sub_task(0, 0), TaskId::make_global(2), TaskId::make_param(0)};
            const auto index = input.scalar(0);
            const TaskId deps[]{producer, index < 4 ? bad[index] : producer};
            const auto result = orch.graph_begin(1, GraphTaskArgs{}, {}, {index == 4 ? nullptr : deps, 2});
            if (result.recording) orch.graph_abort(result.recording_handle);
            EXPECT_TRUE(result.has_error);
            EXPECT_FALSE(result.recording);
            EXPECT_TRUE(orch.is_fatal());
            EXPECT_EQ(orch.task_allocator.active_count(), 2);
            EXPECT_TRUE(orch.calendar.resources.empty());
        },
        capture_orch_bind
    };
    const bool supported = std::strcmp(get_platform(), "a5sim") == 0;
    for (int i = 0; i < (supported ? 5 : 6); ++i) {
        SCOPED_TRACE(i);
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        ChipStorageTaskArgs args;
        args.add_scalar(i);
        EXPECT_NE(bind(runtime, args), 0);
    }
}

TEST_F(HbgBindLedgerTest, AnEmptyTensorIsPassedThroughAndTakesNoSlice) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> empty;
    std::vector<uint8_t> real(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(empty));
    args.add_tensor(host_tensor(real));
    args.tensor(0).tag = TensorArgType::INOUT;
    args.tensor(1).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    const auto &bound = runtime.get_orch_args();
    ASSERT_EQ(bound.tensor_count(), 2);
    EXPECT_EQ(bound.tensor(0).buffer.addr, 0u);
    ASSERT_NE(bound.tensor(1).data_as<uint8_t>(), nullptr);
    EXPECT_EQ(bound.tensor(1).nbytes(), real.size());
    EXPECT_EQ(std::memcmp(bound.tensor(1).data_as<uint8_t>(), real.data(), real.size()), 0);
    void *backing = fake_.retained_addr;
    ASSERT_NE(backing, nullptr);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_FALSE(runtime.has_pending_outputs());
    EXPECT_EQ(fake_.retained_addr, backing);
    EXPECT_EQ(fake_.live.count(backing), 1u);
}

// Preparation and publication are two steps. The bind assembles the run's device
// image into staging that outlives it and records where the bytes go; the write
// happens afterwards, on the caller's schedule. Asserted by which bytes moved
// when, because that is what a later ordered or captured write depends on — a
// bind that still performed the copy itself would fail the first assertion.
TEST_F(HbgBindLedgerTest, PreparingTheRunImageDoesNotPublishIt) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);

    const auto &publication = runtime.pending_publication();
    ASSERT_NE(publication.bytes, 0u) << "the bind recorded no image to publish";
    ASSERT_NE(publication.device_target, nullptr);
    ASSERT_NE(publication.source, nullptr);

    void *const target = publication.device_target;
    const uint64_t bytes = publication.bytes;
    const size_t resource_count = publication.resources.size();
    const bool has_feedback = static_cast<bool>(publication.on_execution_complete);
    const auto copies_to_target = [this, target]() {
        size_t n = 0;
        for (const auto &copy : fake_.copies) {
            if (copy.dst == target) ++n;
        }
        return n;
    };
    EXPECT_EQ(copies_to_target(), 0u) << "the bind published the image itself";

    // The staging the slot owns survives the bind, so the source is still
    // readable here — which is what lets the write happen on the caller's
    // schedule. Stamp it and watch the stamp arrive.
    auto *source = const_cast<uint8_t *>(static_cast<const uint8_t *>(publication.source));
    source[0] = 0xa5;
    source[bytes - 1] = 0x5a;

    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(copies_to_target(), 1u) << "the publication did not perform exactly one write";
    for (const auto &copy : fake_.copies) {
        if (copy.dst != target) continue;
        EXPECT_EQ(copy.bytes, bytes);
    }
    const auto *published = static_cast<const uint8_t *>(target);
    EXPECT_EQ(published[0], 0xa5);
    EXPECT_EQ(published[bytes - 1], 0x5a);

    // Consumed: a second publication is an error, not a second write.
    EXPECT_EQ(runtime.pending_publication().bytes, 0u);
    EXPECT_EQ(runtime.prepared_shared_resources().size(), resource_count);
    EXPECT_EQ(static_cast<bool>(runtime.completion_feedback()), has_feedback);
    EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(copies_to_target(), 1u);

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_TRUE(runtime.prepared_shared_resources().empty());
    EXPECT_FALSE(runtime.completion_feedback());
}

TEST_F(HbgBindLedgerTest, CaptureKeepsNotificationResourcesWithoutRetainingCompletionFeedback) {
    Runtime runtime;
    init_runtime(runtime);
    auto resource = std::make_shared<uint32_t>(0);
    std::weak_ptr<uint32_t> lifetime = resource;
    runtime.retain_pending_resource(resource);
    resource.reset();
    auto sample = std::make_shared<uint32_t>(0);
    std::weak_ptr<uint32_t> feedback_lifetime = sample;
    runtime.on_pending_execution_complete([sample = std::move(sample)](const HostApi &) {
        ++*sample;
    });
    runtime.retain_prepared_publication(runtime.take_pending_publication());
    auto captured = runtime.prepared_shared_resources();
    ASSERT_EQ(captured.size(), 1u);
    ASSERT_TRUE(runtime.completion_feedback());
    runtime.completion_feedback()(api_);
    ASSERT_FALSE(feedback_lifetime.expired());
    EXPECT_EQ(*feedback_lifetime.lock(), 1u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_TRUE(feedback_lifetime.expired());
    EXPECT_FALSE(lifetime.expired());
    captured.clear();
    EXPECT_TRUE(lifetime.expired());
}

// Preparation and metadata staging share one trace. The staging segment names
// the host work even on a synchronous fallback backend; it is not a device
// upload anchor. The actual launch-owned enqueue is outside the bind interval.
TEST_F(HbgBindLedgerTest, ThePublicationRecordsTheImageStagingSegment) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x33);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    const uint64_t published_bytes = runtime.pending_publication().bytes;
    ASSERT_NE(published_bytes, 0u);

    // The bind recorded its own segments, so the pool is live and armed.
    EXPECT_GT(fake_.phase_records_total(), 0u) << "no phase records at all: the recorder was never armed";
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindImageStage), 0u)
        << "the bind recorded image staging it did not perform";

    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

    uint64_t recorded_bytes = 0;
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindImageStage, &recorded_bytes), 1u)
        << "the publication's host staging segment was dropped";
    EXPECT_EQ(recorded_bytes, published_bytes) << "the segment's byte count is not the staged image size";
    // The trace closes once, over preparation and publication together.
    EXPECT_EQ(fake_.phase_finish_calls, 1u);

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.phase_finish_calls, 1u) << "releasing a published run closed a second trace";
}

TEST_F(HbgBindLedgerTest, StagedImageRecordsHostWorkWithoutAnUploadAnchor) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x33);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    args.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args), 0);
    const auto copies_before = fake_.copies.size();
    std::vector<HostMetadataRegion> staged;
    HostApiOps ops = fake_ops();
    ops.stage_launch_metadata = [](void *context, uint32_t, const HostMetadataRegion *regions, size_t count) {
        auto &snapshot = *static_cast<std::vector<HostMetadataRegion> *>(context);
        snapshot.assign(regions, regions + count);
        return 0;
    };
    HostApi api(&staged, 0, 0, &ops);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api), 0);
    ASSERT_FALSE(staged.empty());
    EXPECT_EQ(fake_.copies.size(), copies_before);
    EXPECT_TRUE(fake_.phase_records.device_upload_records().empty());
    size_t stages = 0;
    for (const auto &record : fake_.phase_records.records())
        if (std::strcmp(host_phase_kind_name(static_cast<HostPhaseKind>(record.kind)), "image_stage") == 0) {
            ++stages;
            EXPECT_EQ(record.payload, staged.back().bytes);
        }
    EXPECT_EQ(stages, 1u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

// A preparation nobody publishes still closes its trace exactly once, at the
// point the run's bindings are released — so an abandoned bind reports its
// breakdown rather than leaving the trace open for the next one to inherit.
TEST_F(HbgBindLedgerTest, AnAbandonedPreparationClosesItsTraceOnRelease) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x44);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_NE(runtime.pending_publication().bytes, 0u);
    EXPECT_EQ(fake_.phase_finish_calls, 0u) << "the bind closed a trace the publication still owns";

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.phase_finish_calls, 1u);
    EXPECT_EQ(runtime.pending_publication().bytes, 0u) << "the abandoned record outlived the run";
}

// A bind whose publication never runs leaves the execution image unwritten: its
// device target holds none of these bytes, and the record and its staging are
// still there, so the caller may publish later or abandon the run. Other device
// writes the bind performs — an INOUT tensor's input copy, for one — are not in
// question here.
TEST_F(HbgBindLedgerTest, AnUnpublishedBindLeavesTheImageTargetUnwritten) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x22);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    const auto &publication = runtime.pending_publication();
    ASSERT_NE(publication.bytes, 0u);
    for (const auto &copy : fake_.copies) {
        EXPECT_NE(copy.dst, publication.device_target) << "an unpublished bind wrote to the image target";
    }
    // Still publishable, which is what makes abandoning a choice rather than a
    // loss.
    EXPECT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, HeapBudgetAccountsForTheAlignedGraphExecutionTail) {
    if (std::strcmp(get_platform(), "a5sim") == 0) GTEST_SKIP() << "A2/A3 bind selects the planning budget";

    // The independent outputs exhaust the default search. Only the last can reuse the first.
    // A single Graph adds a pinned, cache-line-aligned execution area to the raw layout.
    constexpr int outputs = 6000;
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            uint32_t shape[] = {16};
            TensorCreateInfo output(shape, 1, DataType::INT32);
            CoreTaskArgs task;
            task.add_output(output);
            const TaskId first = orch.submit_task(kernels, task).task_id();
            ASSERT_TRUE(first.is_valid());
            for (int i = 1; i < outputs - 1; ++i)
                ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());
            task.set_dependencies(&first, 1);
            ASSERT_TRUE(orch.submit_task(kernels, task).task_id().is_valid());

            GraphTaskArgs boundary;
            const auto graph = orch.graph_begin(0x527, boundary);
            ASSERT_TRUE(graph.recording);
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            RAIIScopeGuard abort_recording([&] {
                orch.graph_abort(graph.recording_handle);
            });
            ASSERT_TRUE(orch.submit_dummy_task(CoreTaskArgs{}).task_id().is_valid());
            const bool recorded = orch.graph_end();
            abort_recording.dismiss();
            ASSERT_TRUE(recorded);
        },
        capture_orch_bind
    };

    size_t execution = 0;
    ASSERT_TRUE(graph_execution_storage_bytes(1, 0, 0, 0, &execution));
    const uint64_t tail = CHIP_ALIGN_UP(execution, CHIP_ALIGN_SIZE);
    ASSERT_GT(tail, 0u);
    ASSERT_LT(tail, PACKED_OUTPUT_ALIGN);
    // Packing puts the Graph first, then 5999 output slots, each starting on a 1 KiB boundary.
    constexpr uint64_t packed = outputs * PACKED_OUTPUT_ALIGN;
    const uint64_t raw = packed + tail;
    constexpr uint64_t aligned = packed + PACKED_OUTPUT_ALIGN;
    for (uint64_t capacity : {packed - 1, packed, raw - 1, raw, aligned - 1, aligned}) {
        SCOPED_TRACE(capacity);
        // Keep the previous allocation live so a reused layout must bind to a new base.
        std::vector<uint8_t> previous_heap;
        previous_heap.swap(fake_.gm_heap);
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        ChipStorageTaskArgs args;
        install_callable_tables(runtime);
        const int rc = bind(runtime, args, /*task_window=*/8192, capacity);
        if (capacity < packed) {
            EXPECT_EQ(rc, PTO_RUNTIME_ERR_INVALID_ARGUMENT);
            EXPECT_TRUE(fake_.gm_heap.empty());
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            continue;
        }
        EXPECT_EQ(rc, 0);
        if (rc != 0) continue;
        const uint64_t expected_required = capacity < aligned ? packed : aligned;
        EXPECT_EQ(fake_.requested_heap_bytes, expected_required);
        EXPECT_EQ(
            fake_.requested_heap_alloc_bytes, simpler::hbg::quantize_graph_heap_growth(expected_required, capacity)
        );
        EXPECT_LE(fake_.requested_heap_alloc_bytes, capacity);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        const auto *sm = static_cast<const char *>(runtime.get_gm_sm_ptr());
        ASSERT_NE(sm, nullptr);
        ASSERT_EQ(reinterpret_cast<const SharedMemoryHeader *>(sm)->tasks.total_tasks, outputs + 1);
        const auto *tasks =
            reinterpret_cast<const ChipTaskStorage *>(sm + sm_layout::segment_offsets(outputs + 1).storage);
        ASSERT_NE(tasks[0].payload.tensor_data(), nullptr);
        ASSERT_NE(tasks[outputs - 1].payload.tensor_data(), nullptr);
        const uint64_t base = reinterpret_cast<uint64_t>(aligned_in(fake_.gm_heap));
        const uint64_t first = tasks[0].payload.tensor_data()[0].buffer.addr;
        const uint64_t last = tasks[outputs - 1].payload.tensor_data()[0].buffer.addr;
        EXPECT_EQ(first, capacity < aligned ? base + PACKED_OUTPUT_ALIGN : base);
        EXPECT_EQ(last, capacity < aligned ? first : base + packed - PACKED_OUTPUT_ALIGN);
        EXPECT_EQ(reinterpret_cast<uint64_t>(tasks[0].task.packed_buffer_base), first);
        EXPECT_EQ(reinterpret_cast<uint64_t>(tasks[outputs - 1].task.packed_buffer_base), last);
        EXPECT_EQ(
            reinterpret_cast<uint64_t>(tasks[outputs].task.packed_buffer_base),
            capacity < aligned ? base : base + packed
        );
    }
    expect_only_slot_scheduler_storage_live();
}

TEST_F(HbgBindLedgerTest, TaskImagePublicationMatchesTheDeviceArenaContract) {
    for (auto entry : {empty_orch_entry, ordinary_orch_entry, recording_orch_entry}) {
        SCOPED_TRACE(entry == recording_orch_entry ? "Graph" : entry == empty_orch_entry ? "empty" : "ordinary");
        eps_ = {entry, capture_orch_bind};
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto &publication = runtime.pending_publication();
        const auto *arena = static_cast<const char *>(fake_acquire_runtime_arena(nullptr, 0));
        const auto *sm = static_cast<const char *>(runtime.get_gm_sm_ptr());
        ASSERT_NE(publication.source, nullptr);
        ASSERT_NE(sm, nullptr);
        const auto published_bytes = publication.bytes;
        const bool resident = std::strcmp(get_platform(), "a5sim") == 0;
        if (resident) {
            EXPECT_EQ(sm, arena);
            EXPECT_EQ(publication.device_target, arena);
            EXPECT_EQ(fake_.requested_arena_bytes, published_bytes);
            EXPECT_EQ(runtime.get_prebuilt_arena_base(), nullptr);
            EXPECT_EQ(runtime.get_prebuilt_runtime_offset(), 0u);
        } else {
            ASSERT_EQ(runtime.get_prebuilt_arena_base(), arena);
            EXPECT_GT(sm, arena);
            EXPECT_LT(static_cast<const char *>(publication.device_target), sm);
            const auto *rt = reinterpret_cast<const RuntimeContext *>(
                static_cast<const char *>(publication.source) +
                (runtime.get_prebuilt_runtime_offset() - (static_cast<const char *>(publication.device_target) - arena))
            );
            EXPECT_NE(rt->scheduler, nullptr);
            EXPECT_NE(rt->aicore_mailbox, nullptr);
            EXPECT_EQ(fake_.requested_arena_bytes, static_cast<size_t>(sm - arena) + runtime.dev.sm_image_bytes);
        }
#if __has_include("scheduler/wire_types.h")
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->graph_invocation_count, entry == recording_orch_entry ? 1u : 0u);
        EXPECT_EQ(control->async_completion_capacity, 0u);
#endif
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        if (!resident) {
            const auto *header = static_cast<const SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
            EXPECT_EQ(header->tasks.total_tasks, runtime.dev.host_total_tasks);
            if (entry != empty_orch_entry) {
                ASSERT_EQ(header->tasks.total_tasks, 1);
                const auto *slot =
                    reinterpret_cast<const ChipTaskStorage *>(sm + sm_layout::segment_offsets(1).storage);
                const auto &payload = slot->payload;
                EXPECT_EQ(payload.dump_signature_offset, 0U);
                if (entry == ordinary_orch_entry) {
                    EXPECT_EQ(payload.kernel_entries[static_cast<int>(SubtaskSlot::AIV0)], 0x1000U);
                    EXPECT_EQ(payload.graph_bindings_offset, 0U);
                } else {
                    EXPECT_NE(payload.graph_bindings_offset, 0U);
                    const auto offset = reinterpret_cast<const char *>(&payload) - sm;
                    EXPECT_LT(offset + payload.graph_bindings_offset, runtime.dev.sm_image_bytes);
                }
            }
        }
    }
}

// What the device image is allowed to contain. The boundary is already a
// grouped host-only tail; naming the other side makes it checkable by content:
// the uploaded bytes are the descriptor and nothing behind it, so a value only
// the host reads cannot ride along. Found by searching for it, not by comparing
// a size — a size assertion passes even when a member is on the wrong side.
TEST_F(HbgBindLedgerTest, TheDeviceImageCarriesNoHostOnlyBytes) {
    Runtime runtime;
    init_runtime(runtime);

    constexpr int32_t kStamp = 0x5ea15ea1;
    runtime.set_active_callable_id(kStamp);
    std::vector<uint8_t> payload(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    constexpr uint64_t kScalar = 0xfeedfacecafebeedULL;
    args.add_scalar(kScalar);
    runtime.set_orch_args(args);
    args.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_TRUE(runtime.has_pending_outputs());

    // HBG snapshots the complete descriptor. Shared worker state is separate.
    RuntimeLaunchImage captured;
    captured.prepare(runtime, runtime_launch_entry_args_plan(runtime));
    const size_t image_bytes = captured.size();
    ASSERT_EQ(image_bytes, sizeof(DeviceRuntimeLaunchDesc));
    ASSERT_EQ(runtime_device_launch_size(runtime), image_bytes);
    ASSERT_EQ(runtime_device_initialized_prefix_size(runtime), image_bytes);
    ASSERT_EQ(runtime_device_extent_size(runtime), image_bytes);
    ASSERT_LT(image_bytes, sizeof(Runtime)) << "the whole object is still crossing to the device";

    std::vector<uint8_t> image(image_bytes);
    ASSERT_TRUE(captured.read(0, image.data(), image_bytes));

    auto contains = [&image](const void *needle, size_t bytes) {
        const auto *first = static_cast<const uint8_t *>(needle);
        return std::search(image.begin(), image.end(), first, first + bytes) != image.end();
    };
    EXPECT_FALSE(contains(&kStamp, sizeof(kStamp))) << "the callable stamp reached the device image";
    EXPECT_FALSE(contains(&kScalar, sizeof(kScalar))) << "an orchestration scalar reached the device image";
    const auto *snapshot = &args;
    EXPECT_FALSE(contains(&snapshot, sizeof(snapshot))) << "the host argument pointer reached the device image";

    // The device-read fields are in it, so the exclusions above are not vacuous.
    // The descriptor requires 64-byte alignment, which the byte buffer does not guarantee.
    DeviceRuntimeLaunchDesc uploaded{};
    std::memcpy(&uploaded, image.data(), image_bytes);
    EXPECT_EQ(uploaded.worker_count, runtime.get_worker_count());
    EXPECT_EQ(uploaded.sm_image_bytes, runtime.dev.sm_image_bytes);
    EXPECT_EQ(uploaded.gm_sm_ptr_, runtime.get_gm_sm_ptr());
    EXPECT_EQ(uploaded.prebuilt_runtime_offset_, runtime.get_prebuilt_runtime_offset())
        << "the retained prebuilt-arena ABI field must be inside the upload";
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, FailedRunWithoutTerminalStatusDoesNotReadSuccessorHeader) {
    SharedMemoryHeader successor{};
    successor.sched_error_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT, std::memory_order_relaxed);
    Runtime runtime;
    runtime.set_gm_sm_ptr(&successor);

    ASSERT_FALSE(api_.observed_run_status().has_value());
    EXPECT_EQ(copy_back_run_outputs_impl(&runtime, &api_, PTO_RUNTIME_ERR_INTERNAL, /*launched=*/1), 0);
    EXPECT_EQ(fake_.copy_from_count, 0);
}

TEST_F(HbgBindLedgerTest, InputOnlyRebindDropsPendingOutput) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> first(64, 0x11);
    ChipStorageTaskArgs args_a;
    args_a.add_tensor(host_tensor(first));
    args_a.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args_a), 0);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_TRUE(runtime.has_pending_outputs());

    // A failed finalize can leave a published bind without a copy-back.
    std::vector<uint8_t> second(64, 0x22);
    ChipStorageTaskArgs args_b;
    args_b.add_tensor(host_tensor(second));

    ASSERT_EQ(bind(runtime, args_b), 0);
    EXPECT_FALSE(runtime.has_pending_outputs());
    ASSERT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(first, std::vector<uint8_t>(64, 0x11));
}

TEST_F(HbgBindLedgerTest, MultiTensorA5BindAndValidateCoalesceRetainedTempCopies) { check_coalesced_transfer(false); }

TEST_F(HbgBindLedgerTest, A5CoalescedTransferSurvivesRetryAndSlotRetirement) { check_coalesced_transfer(true); }

void HbgBindLedgerTest::check_coalesced_transfer(bool retry) {
    if (std::strcmp(get_platform(), "a5sim") != 0) {
        GTEST_SKIP() << "A5 HBG coalesced retained-temp transfer";
    }

    struct StagingStub {
        std::vector<uint8_t> buf;
        std::atomic<bool> checked_out{false};
        int acquires{0};
        int releases{0};
    } staging_stub;

    HostApiOps ops = fake_ops();
    ops.acquire_host_transfer_staging = [](void *ctx, uint32_t, size_t bytes, size_t alignment,
                                           void **host_out) -> int {
        auto *s = static_cast<StagingStub *>(ctx);
        if (host_out != nullptr) *host_out = nullptr;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0) return -1;
        if (s->checked_out.exchange(true, std::memory_order_acq_rel)) return -1;
        ++s->acquires;
        if (s->buf.size() < bytes) s->buf.assign(bytes, 0xAA);
        *host_out = s->buf.data();
        return 0;
    };
    ops.release_host_transfer_staging = [](void *ctx, uint32_t) {
        auto *s = static_cast<StagingStub *>(ctx);
        ++s->releases;
        s->checked_out.store(false, std::memory_order_release);
    };

    const HostApi saved_api = api_;
    const auto restore_api = RAIIScopeGuard([&] {
        api_ = saved_api;
    });
    api_ = HostApi(&staging_stub, 0, 0, &ops);

    std::vector<uint8_t> out0(37, 0x10);
    std::vector<uint8_t> in1(1200, 0x21);
    std::vector<uint8_t> inout2(64, 0x32);
    std::vector<uint8_t> out3(520, 0x43);
    std::vector<uint8_t> in4(2048, 0x54);
    std::vector<uint8_t> inout5(96, 0x65);
    const auto in1_orig = in1;
    const auto in4_orig = in4;

    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(out0));
    args.add_tensor(host_tensor(in1));
    args.add_tensor(host_tensor(inout2));
    args.add_tensor(host_tensor(out3));
    args.add_tensor(host_tensor(in4));
    args.add_tensor(host_tensor(inout5));
    const TensorArgType tags[] = {
        TensorArgType::OUTPUT_EXISTING, TensorArgType::INPUT, TensorArgType::INOUT,
        TensorArgType::OUTPUT_EXISTING, TensorArgType::INPUT, TensorArgType::INOUT,
    };
    for (int i = 0; i < args.tensor_count(); ++i)
        args.tensor(i).tag = tags[i];

    eps_.entry = +[](const ChipTaskArgs &) {
        ++g_fake->orchestration_count;
    };
    ChipStorageTaskArgs refused = args;
    std::vector<uint8_t> reused(out0.size(), 0x77);
    if (retry) {
        fake_.retain_plan = true;
        fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind(attempt, refused), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_FALSE(attempt.has_pending_outputs());
        ASSERT_NE(fake_.prepare_plan, nullptr);
        EXPECT_EQ(fake_.copy_count, 1);
        EXPECT_EQ(fake_.orchestration_count, 1);
        refused.tensor(0) = host_tensor(reused);
        fake_.arena_status = 0;
    }

    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    ASSERT_EQ(bind(runtime, args), 0);
    fake_.prepare_plan.reset();
    EXPECT_EQ(fake_.orchestration_count, 1);
    // 4 copy-in tensors (in1, inout2, in4, inout5) coalesced into 1 H2D call.
    EXPECT_EQ(fake_.copy_count, 1);
    EXPECT_EQ(staging_stub.acquires, 1);
    EXPECT_EQ(staging_stub.releases, 1);
    EXPECT_FALSE(staging_stub.checked_out.load(std::memory_order_acquire));

    const auto &transfers = runtime.host_transfers();
    ASSERT_EQ(transfers.args, &args);
    const auto &dev_args = runtime.get_orch_args();
    ASSERT_EQ(dev_args.tensor_count(), 6);
    const uint8_t *host_ptrs[] = {out0.data(), in1.data(), inout2.data(), out3.data(), in4.data(), inout5.data()};
    for (int i = 0; i < 6; ++i) {
        EXPECT_EQ(args.tensor(i).data_as<uint8_t>(), host_ptrs[i]);
        EXPECT_EQ(transfers.inputs[i], tags[i] != TensorArgType::OUTPUT_EXISTING);
        EXPECT_EQ(transfers.outputs[i], tags[i] != TensorArgType::INPUT);
        ASSERT_NE(dev_args.tensor(i).data_as<uint8_t>(), nullptr);
        if (tags[i] != TensorArgType::OUTPUT_EXISTING) {
            EXPECT_EQ(std::memcmp(dev_args.tensor(i).data_as<uint8_t>(), host_ptrs[i], args.tensor(i).nbytes()), 0);
        }
    }

    // The device layout groups transfers by direction while tensor indices retain caller order.
    const uint8_t results[] = {0xA0, 0xEE, 0xB2, 0xC3, 0xEE, 0xD5};
    for (int i = 0; i < 6; ++i) {
        std::memset(dev_args.tensor(i).data_as<uint8_t>(), results[i], args.tensor(i).nbytes());
    }

    // Simulate retire_run_workspace detaching the slot's temporary_storage_ before
    // validate runs: D2H coalescing must use the run-owned Runtime bounds instead.
    fake_.retained_addr = nullptr;
    fake_.retained_size = 0;

    ASSERT_EQ(copy_back_run_outputs_impl(&runtime, &api_, 0, 1), 0);
    // 4 copy-back tensors (out0, inout2, out3, inout5) coalesced into 1 D2H call.
    EXPECT_EQ(fake_.copy_from_count, 1);
    EXPECT_EQ(staging_stub.acquires, 2);
    EXPECT_EQ(staging_stub.releases, 2);
    EXPECT_FALSE(staging_stub.checked_out.load(std::memory_order_acquire));
    EXPECT_EQ(out0, std::vector<uint8_t>(out0.size(), 0xA0));
    EXPECT_EQ(inout2, std::vector<uint8_t>(inout2.size(), 0xB2));
    EXPECT_EQ(out3, std::vector<uint8_t>(out3.size(), 0xC3));
    EXPECT_EQ(inout5, std::vector<uint8_t>(inout5.size(), 0xD5));
    EXPECT_EQ(in1, in1_orig);
    EXPECT_EQ(in4, in4_orig);
    EXPECT_EQ(reused, std::vector<uint8_t>(out0.size(), 0x77));
}

TEST_F(HbgBindLedgerTest, PureDeviceA5BindSkipsRetainedTempSlotAndTransferPlan) {
    if (std::strcmp(get_platform(), "a5sim") != 0) {
        GTEST_SKIP() << "A5 HBG pure-device bind skips retained-temp slot";
    }

    struct CountingStub {
        int get_retained_calls{0};
        int acquire_retained_calls{0};
        int staging_acquire_calls{0};
    } counts;

    HostApiOps ops = fake_ops();
    ops.get_retained_temp_buffer = [](void *ctx, uint32_t slot, void **addr, size_t *size) {
        ++static_cast<CountingStub *>(ctx)->get_retained_calls;
        fake_get_retained(ctx, slot, addr, size);
    };
    ops.acquire_retained_temp = [](void *ctx, uint32_t slot, size_t bytes, void **addr, size_t *size) -> int {
        ++static_cast<CountingStub *>(ctx)->acquire_retained_calls;
        return fake_acquire_retained_temp(ctx, slot, bytes, addr, size);
    };
    ops.acquire_host_transfer_staging = [](void *ctx, uint32_t, size_t, size_t, void **host_out) -> int {
        ++static_cast<CountingStub *>(ctx)->staging_acquire_calls;
        if (host_out != nullptr) *host_out = nullptr;
        return -1;
    };

    const HostApi saved_api = api_;
    const auto restore_api = RAIIScopeGuard([&] {
        api_ = saved_api;
    });
    api_ = HostApi(&counts, 0, 0, &ops);

    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);

    std::vector<uint8_t> dev0(64, 0x11);
    std::vector<uint8_t> dev1(128, 0x22);
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(dev0));
    args.add_tensor(child_memory_tensor(dev1));
    args.tensor(1).tag = TensorArgType::OUTPUT_EXISTING;

    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(counts.get_retained_calls, 0);
    EXPECT_EQ(counts.acquire_retained_calls, 0);
    EXPECT_EQ(counts.staging_acquire_calls, 0);
    EXPECT_EQ(runtime.retained_temp_base(), nullptr);
    EXPECT_EQ(runtime.retained_temp_size(), 0u);
    EXPECT_EQ(runtime.host_transfers().args, nullptr);
    EXPECT_TRUE(runtime.host_transfers().inputs.none());
    EXPECT_FALSE(runtime.has_pending_outputs());
}

TEST_F(HbgBindLedgerTest, ValidateAfterARebindLeavesTheEarlierRunsBufferAlone) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> first(64, 0x11);
    const std::vector<uint8_t> first_before = first;
    ChipStorageTaskArgs args_a;
    args_a.add_tensor(host_tensor(first));
    args_a.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args_a), 0);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

    std::vector<uint8_t> second(64, 0x22);
    ChipStorageTaskArgs args_b;
    args_b.add_tensor(host_tensor(second));
    args_b.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args_b), 0);

    ASSERT_EQ(runtime.get_orch_args().tensor_count(), 1);
    std::memset(runtime.get_orch_args().tensor(0).data_as<uint8_t>(), 0x5a, second.size());

    ASSERT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(second, std::vector<uint8_t>(64, 0x5a));
    EXPECT_EQ(first, first_before) << "the earlier run's host buffer was overwritten by this run's bytes";
}

TEST_F(HbgBindLedgerTest, AllMetadataSourcesSurviveBindAndPublishInOrder) {
    Runtime runtime;
    init_runtime(runtime);
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_EQ(fake_.orchestration_count, 1);
    const bool native = std::strcmp(get_platform(), "a5sim") == 0;
    const auto &pending = runtime.pending_publication();
    ASSERT_EQ(pending.prerequisites.size(), native ? 2u : 0u);
    EXPECT_EQ(fake_.section_publications, 1u);
    EXPECT_EQ(runtime.get_graph_section_source(), GraphSectionSource::LaunchEnvelope);
    EXPECT_EQ(runtime.get_graph_section_bytes(), fake_.published_section.size());
    EXPECT_EQ(runtime.get_graph_section_base(), 0u);
    uint64_t packed_bytes = 0;
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindGraphPack, &packed_bytes), 1u);
    EXPECT_GT(packed_bytes, 0u);
    // A5 records the aligned pack allocation and publishes through the last framed Graph.
    EXPECT_EQ(
        packed_bytes,
        native ? (fake_.published_section.size() + GRAPH_IMAGE_OBJECT_ALIGN - 1) & ~(GRAPH_IMAGE_OBJECT_ALIGN - 1) :
                 fake_.published_section.size()
    );
    auto *image_target = pending.device_target;
    const auto image_bytes = pending.bytes;
    std::vector<std::vector<uint8_t>> scheduler_snapshots;
    std::vector<const void *> scheduler_targets;
    for (const auto &region : pending.prerequisites) {
        scheduler_targets.push_back(region.device_target);
        const auto *source = static_cast<const uint8_t *>(region.source);
        scheduler_snapshots.emplace_back(source, source + region.bytes);
    }
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(fake_.copies.size(), 1u + scheduler_snapshots.size());
    EXPECT_EQ(fake_.copies.back().dst, image_target);
    EXPECT_EQ(fake_.copies.back().bytes, image_bytes);
    for (size_t i = 0; i < scheduler_snapshots.size(); ++i) {
        EXPECT_EQ(fake_.copies[i].dst, scheduler_targets[i]);
        EXPECT_EQ(fake_.copies[i].bytes, scheduler_snapshots[i].size());
        EXPECT_EQ(std::memcmp(scheduler_targets[i], scheduler_snapshots[i].data(), scheduler_snapshots[i].size()), 0);
    }
}

TEST_F(HbgBindLedgerTest, DelayedGraphRecordingKeepsItsOwningSubmitIndex) {
    Runtime runtime;
    init_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {delayed_graph_recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);

    const auto records = fake_.phase_records.records();
    const auto find_phase = [&](HostPhaseKind kind) {
        return std::find_if(records.begin(), records.end(), [kind](const HostPhaseRecord &record) {
            return record.kind == static_cast<uint32_t>(kind);
        });
    };
    const auto graph_submit = find_phase(HostPhaseKind::OrchGraphSubmit);
    const auto ordinary_submit = find_phase(HostPhaseKind::OrchSubmitTask);
    const auto sub_task = find_phase(HostPhaseKind::OrchRecordSubTask);
    const auto recorded_graph = find_phase(HostPhaseKind::OrchBuildGraphImage);
    ASSERT_NE(graph_submit, records.end());
    ASSERT_NE(ordinary_submit, records.end());
    ASSERT_NE(sub_task, records.end());
    ASSERT_NE(recorded_graph, records.end());
    EXPECT_EQ(ordinary_submit->index, graph_submit->index + 1);
    EXPECT_EQ(sub_task->index, graph_submit->index);
    EXPECT_EQ(recorded_graph->index, graph_submit->index);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, ConcurrentGraphRecordingsKeepTheirOwnSubmitIndices) {
    Runtime runtime;
    init_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {concurrent_graph_recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, 32), 0);

    const auto records = fake_.phase_records.records();
    const auto phases = [&](HostPhaseKind kind) {
        std::vector<HostPhaseRecord> found;
        for (const HostPhaseRecord &record : records) {
            if (record.kind == static_cast<uint32_t>(kind)) found.push_back(record);
        }
        return found;
    };
    const auto shells = phases(HostPhaseKind::OrchGraphSubmit);
    const auto ordinary = phases(HostPhaseKind::OrchSubmitTask);
    const auto subtasks = phases(HostPhaseKind::OrchRecordSubTask);
    const auto graphs = phases(HostPhaseKind::OrchBuildGraphImage);
    ASSERT_EQ(shells.size(), 2u);
    ASSERT_EQ(ordinary.size(), 17u);
    ASSERT_EQ(subtasks.size(), 5u);
    ASSERT_EQ(graphs.size(), 2u);
    EXPECT_EQ(fake_.phase_records.dropped_records(), 0u);
    EXPECT_EQ(shells[1].index, shells[0].index + 1);
    EXPECT_EQ(ordinary[0].index, shells[1].index + 1);
    EXPECT_NE(graphs[0].thread_id, graphs[1].thread_id);
    for (const HostPhaseRecord &recorded_graph : graphs) {
        ASSERT_TRUE(recorded_graph.payload == 2 || recorded_graph.payload == 3);
        const uint32_t owning_index = shells[recorded_graph.payload - 2].index;
        EXPECT_EQ(recorded_graph.index, owning_index);
        size_t own_subtasks = 0;
        for (const HostPhaseRecord &subtask : subtasks) {
            if (subtask.thread_id != recorded_graph.thread_id) continue;
            ++own_subtasks;
            EXPECT_EQ(subtask.index, owning_index);
        }
        EXPECT_EQ(own_subtasks, recorded_graph.payload);
    }
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, SchedulerModeChangesPublishOnlyThisRunsSources) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    const bool a5 = std::strcmp(get_platform(), "a5sim") == 0;
    uint32_t resident_mode = 0;
    // A5 publishes a calendar control for ordinary, MIX and Graph tasks.
    // Both architectures carry Graphs through the launch package.
    for (TestOrchEntryFunc entry : {ordinary_orch_entry, recording_orch_entry, mixed_orch_entry, ordinary_orch_entry}) {
        SCOPED_TRACE(entry == recording_orch_entry ? "graph" : entry == mixed_orch_entry ? "mixed" : "ordinary");
        const bool resident = a5;
        const bool graphs = entry == recording_orch_entry;
        fake_.copy_count = 0;
        fake_.copies.clear();
        fake_.section_publications = 0;
        eps_ = {entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        EXPECT_EQ(fake_.copy_count, 0);
        const auto &pending = runtime.pending_publication();
        // A5 publishes the calendar rows and the control as separate regions.
        ASSERT_EQ(pending.prerequisites.size(), resident ? 2u : 0u);
        EXPECT_EQ(fake_.section_publications, graphs ? 1u : 0u);
        std::vector<void *> destinations;
        std::vector<std::vector<uint8_t>> snapshots;
        for (const auto &region : pending.prerequisites) {
            EXPECT_EQ(region.phase, HostPhaseKind::Count);
            destinations.push_back(region.device_target);
            const auto *source = static_cast<const uint8_t *>(region.source);
            snapshots.emplace_back(source, source + region.bytes);
        }
        if (a5) {
            const uint32_t mode = runtime.dev.scheduler_bootstrap.runtime_mode;
            const uint64_t base = runtime.dev.scheduler_bootstrap.worker_context_base;
            EXPECT_NE(mode, 0u);
            if (resident_mode == 0) resident_mode = mode;
            EXPECT_EQ(mode, resident_mode);
            const auto &scheduler = pending.prerequisites.back();
            EXPECT_GE(base, reinterpret_cast<uint64_t>(scheduler.device_target));
            EXPECT_LT(base, reinterpret_cast<uint64_t>(scheduler.device_target) + scheduler.bytes);
            for (int i = 0; i < runtime.get_worker_count(); ++i) {
                EXPECT_EQ(runtime.get_workers()[i].task, 0u) << "handshake state is the AICPU's to write";
                EXPECT_EQ(runtime.get_workers()[i].aicpu_ready, 0u);
            }
        }
        destinations.push_back(pending.device_target);
        const auto *source = static_cast<const uint8_t *>(pending.source);
        snapshots.emplace_back(source, source + pending.bytes);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(fake_.copies.size(), snapshots.size());
        for (size_t i = 0; i < snapshots.size(); ++i) {
            EXPECT_EQ(fake_.copies[i].dst, destinations[i]);
            EXPECT_EQ(fake_.copies[i].bytes, snapshots[i].size());
            EXPECT_EQ(std::memcmp(destinations[i], snapshots[i].data(), snapshots[i].size()), 0);
        }
        EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        expect_only_slot_scheduler_storage_live();
        EXPECT_TRUE(runtime.pending_publication().prerequisites.empty());
        if (a5) {
            // Release clears the host-authored selection, so the next upload cannot
            // inherit a mode whose state this run no longer describes.
            EXPECT_EQ(runtime.dev.scheduler_bootstrap.runtime_mode, 0u);
            EXPECT_EQ(runtime.dev.scheduler_bootstrap.worker_context_base, 0u);
        }
    }
}

TEST_F(HbgBindLedgerTest, SchedulerPublicationFailureAllowsFreshModeSelection) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    const bool a5 = std::strcmp(get_platform(), "a5sim") == 0;
    for (TestOrchEntryFunc entry : {ordinary_orch_entry, recording_orch_entry, mixed_orch_entry}) {
        SCOPED_TRACE(entry == recording_orch_entry ? "graph" : entry == mixed_orch_entry ? "mixed" : "ordinary");
        // A5 publishes two metadata regions before the run image.
        const size_t regions = a5 ? 3 : 1;
        for (size_t failure = 1; failure <= regions; ++failure) {
            SCOPED_TRACE(failure);
            fake_.copy_count = 0;
            fake_.copies.clear();
            fake_.section_publications = 0;
            eps_ = {entry, capture_orch_bind};
            ChipStorageTaskArgs args;
            ASSERT_EQ(bind(runtime, args), 0);
            ASSERT_EQ(runtime.pending_publication().prerequisites.size() + 1, regions);
            const uint32_t failed_mode = runtime.dev.scheduler_bootstrap.runtime_mode;
            auto owner = std::make_shared<size_t>(failure);
            std::weak_ptr<size_t> lifetime = owner;
            runtime.retain_pending_resource(owner);
            runtime.on_pending_execution_complete([owner = std::move(owner)](const HostApi &) {
                ADD_FAILURE() << "feedback after failed metadata copy " << *owner;
            });
            ASSERT_FALSE(lifetime.expired());
            fake_.fail_copy_on = static_cast<int>(failure);
            EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
            EXPECT_TRUE(lifetime.expired());
            EXPECT_EQ(fake_.copy_count, failure);
            EXPECT_EQ(fake_.copies.size(), failure - 1);
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            EXPECT_TRUE(runtime.pending_publication().prerequisites.empty());
            EXPECT_TRUE(runtime.prepared_shared_resources().empty());
            EXPECT_FALSE(runtime.completion_feedback());
            EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
            EXPECT_EQ(fake_.copy_count, failure);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            expect_only_slot_scheduler_storage_live();
            if (a5) {
                // A failed publication must leave no selection behind for the next one.
                EXPECT_EQ(runtime.dev.scheduler_bootstrap.runtime_mode, 0u);
                EXPECT_EQ(runtime.dev.scheduler_bootstrap.worker_context_base, 0u);
            }
            fake_.fail_copy_on = 0;
            const bool graphs = entry != recording_orch_entry;
            const bool resident = a5;
            eps_ = {graphs ? recording_orch_entry : ordinary_orch_entry, capture_orch_bind};
            ASSERT_EQ(bind(runtime, args), 0);
            const auto &replacement = runtime.pending_publication();
            ASSERT_EQ(replacement.prerequisites.size(), resident ? 2u : 0u);
            for (const auto &region : replacement.prerequisites) {
                EXPECT_EQ(region.phase, HostPhaseKind::Count);
            }
            if (a5) {
                const uint32_t mode = runtime.dev.scheduler_bootstrap.runtime_mode;
                const uint64_t base = runtime.dev.scheduler_bootstrap.worker_context_base;
                EXPECT_NE(mode, 0u);
                EXPECT_EQ(mode, failed_mode);
                const auto &scheduler = replacement.prerequisites.back();
                EXPECT_GE(base, reinterpret_cast<uint64_t>(scheduler.device_target));
                EXPECT_LT(base, reinterpret_cast<uint64_t>(scheduler.device_target) + scheduler.bytes);
            }
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            expect_only_slot_scheduler_storage_live();
        }
    }
}

TEST_F(HbgBindLedgerTest, HostGetSetCompletesBeforeMetadataPublication) {
    eps_ = {host_get_set_orch_entry, capture_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> input(64, 0x37);
    ChipStorageTaskArgs args;
    auto control = host_tensor(input);
    control.transfer = TensorTransfer::NONE;
    args.add_tensor(control);
    args.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_EQ(input[0], 0x52);
    EXPECT_FALSE(runtime.has_pending_outputs());
    for (const auto &copy : fake_.copies)
        EXPECT_NE(copy.dst, runtime.pending_publication().device_target);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_FALSE(runtime.has_pending_outputs());
}

TEST_F(HbgBindLedgerTest, EachMetadataFailureConsumesTheRecordAndStopsLaterWrites) {
    for (bool graph : {false, true}) {
        eps_ = {graph ? recording_orch_entry : empty_orch_entry, capture_orch_bind};
        size_t region_count = 0;
        {
            Runtime runtime;
            init_runtime(runtime);
            ChipStorageTaskArgs args;
            ASSERT_EQ(bind(runtime, args), 0);
            region_count = runtime.pending_publication().prerequisites.size() + 1;
            EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            expect_only_slot_scheduler_storage_live();
        }
        for (size_t failure = 1; failure <= region_count; ++failure) {
            Runtime runtime;
            init_runtime(runtime);
            ChipStorageTaskArgs args;
            fake_.copy_count = 0;
            ASSERT_EQ(bind(runtime, args), 0);
            EXPECT_EQ(fake_.copy_count, 0);
            fake_.fail_copy_on = static_cast<int>(failure);
            EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
            EXPECT_EQ(fake_.copy_count, failure);
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            EXPECT_TRUE(runtime.pending_publication().prerequisites.empty());
            EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
            EXPECT_EQ(fake_.copy_count, failure);
            EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            expect_only_slot_scheduler_storage_live();
            fake_.fail_copy_on = 0;
        }
    }
}

TEST_F(HbgBindLedgerTest, RepeatedArgumentsStillOrchestrateEveryInvocation) {
    eps_ = {recording_orch_entry, capture_orch_bind};
    for (uint64_t value : {11, 22, 11}) {
        Runtime runtime;
        init_runtime(runtime);
        ChipStorageTaskArgs args;
        args.add_scalar(value);
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    EXPECT_EQ(fake_.orchestration_count, 3);
}

TEST_F(HbgBindLedgerTest, RejectedRebindPreservesTheUnpublishedImage) {
    Runtime runtime;
    init_runtime(runtime);
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    const void *source = runtime.pending_publication().source;
    const auto bytes = runtime.pending_publication().bytes;
    EXPECT_NE(bind(runtime, args), 0);
    EXPECT_EQ(runtime.pending_publication().source, source);
    EXPECT_EQ(runtime.pending_publication().bytes, bytes);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, OldReleaseDoesNotCloseSuccessorTrace) {
    Runtime predecessor;
    Runtime successor;
    init_runtime(predecessor);
    init_runtime(successor);
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(predecessor, args), 0);
    ASSERT_EQ(publish_run_image_impl(&predecessor, &api_), 0);
    HostApi successor_api{nullptr, 1, 1, &fake_ops()};
    ASSERT_EQ(bind(successor, args, 8, 0, &successor_api), 0);
    const auto finishes_before = fake_.phase_finish_calls;
    ASSERT_EQ(release_run_bindings_impl(&predecessor, &api_), 0);
    EXPECT_EQ(fake_.phase_finish_calls, finishes_before);
    ASSERT_EQ(publish_run_image_impl(&successor, &successor_api), 0);
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindImageStage), 1u);
    EXPECT_EQ(release_run_bindings_impl(&successor, &successor_api), 0);
}

// Normal completion and exception unwinding must both join recorder jobs before
// the local GraphHostState/OrchestratorState and tensor views leave scope.
TEST_F(HbgBindLedgerTest, BindDrainsRecordersBeforeReleasingBuildState) {
    RecordingLifetime recording;
    auto recording_scope = enter_recording(recording);
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    ChipStorageTaskArgs args;

    EXPECT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(recording.wait_calls, 1);
}

TEST_F(HbgBindLedgerTest, ThrowingBindDrainsRecordersBeforeReleasingBuildState) {
    RecordingLifetime recording;
    recording.throw_from_entry = true;
    auto recording_scope = enter_recording(recording);
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    ChipStorageTaskArgs args;

    try {
        (void)bind(runtime, args);
        ADD_FAILURE() << "orchestration exception was swallowed";
    } catch (const std::runtime_error &error) {
        EXPECT_STREQ(error.what(), "host orchestration failed");
        EXPECT_EQ(recording.wait_calls, 1);
    }

    // A later bind can use the same runtime after the failed build is drained.
    eps_ = {empty_orch_entry, empty_orch_bind};
    EXPECT_EQ(bind(runtime, args), 0);
}

TEST_F(HbgBindLedgerTest, BindDrainsItsRecordersWithoutJoiningAnotherRuntime) {
    for (bool throws : {false, true}) {
        SCOPED_TRACE(throws);
        RecordingLifetime recording;
        recording.throw_from_entry = throws;
        auto recording_scope = enter_recording(recording);
        Runtime runtime;
        init_runtime(runtime);
        auto runtime_cleanup = cleanup_runtime(runtime);
        ChipStorageTaskArgs args;
        OrchContext other{};
        GraphTaskArgs boundary;
        std::promise<void> entered, release;
        auto released = release.get_future().share();
        std::function<void(const GraphTaskArgs &)> job = [&](const GraphTaskArgs &) {
            entered.set_value();
            released.wait();
        };
        ASSERT_TRUE(graph_record_start_impl(&other, boundary, &job));
        auto job_cleanup = RAIIScopeGuard([&]() {
            release.set_value();
            graph_record_wait_impl(&other);
        });
        ASSERT_EQ(entered.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        auto binding = std::async(std::launch::async, [&]() {
            if (throws) {
                EXPECT_THROW(bind(runtime, args), std::runtime_error);
            } else {
                EXPECT_EQ(bind(runtime, args), 0);
            }
            EXPECT_EQ(recording.wait_calls, 1);
        });
        const auto status = binding.wait_for(std::chrono::seconds(5));
        release.set_value();
        graph_record_wait_impl(&other);
        job_cleanup.dismiss();
        binding.get();
        EXPECT_EQ(status, std::future_status::ready) << "bind waited for another runtime's recorder";
    }
}

TEST_F(HbgHostAccessContractTest, ExplicitHostInoutReadsAndWritesOnlyCallerBytes) {
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> input(4, 0x17);
    ChipStorageTaskArgs args;
    auto control = host_tensor(input);
    control.transfer = TensorTransfer::NONE;
    args.add_tensor(control);
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(access_.reads.size(), 1u);
    EXPECT_EQ(access_.reads[0], 0x17u);
    EXPECT_EQ(access_.error, 0);
    EXPECT_FALSE(runtime.has_pending_outputs());
    // An unpublished record belongs to the run that prepared it, so this run ends
    // before the one below binds.
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    access_.write = true;
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(input[0], 0x5a);
    EXPECT_FALSE(runtime.has_pending_outputs());
}

TEST_F(HbgHostAccessContractTest, DeviceInputRefusesHostReadAndWrite) {
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> device_bytes(4, 0x29);
    ChipTensor child = host_tensor(device_bytes);
    child.address_space = AddressSpace::DEVICE;
    child.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args;
    args.add_tensor(child);
    args.tensor(0).tag = TensorArgType::INOUT;

    EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
    ASSERT_EQ(access_.reads.size(), 1u);
    EXPECT_EQ(access_.reads[0], 0u);
    EXPECT_EQ(fake_.retained_queries, 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    access_.write = true;
    EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
    EXPECT_EQ(device_bytes[0], 0x29);
}

TEST_F(HbgHostAccessContractTest, PureHostOutputRejectsGetAndSet) {
    for (bool write : {false, true}) {
        SCOPED_TRACE(write);
        access_.write = write;
        access_.error = 0;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        std::vector<uint8_t> output(4, 0x39);
        ChipStorageTaskArgs args;
        args.add_tensor(host_tensor(output));
        args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;
        EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(output, std::vector<uint8_t>(4, 0x39));
    }
}

TEST_F(HbgHostAccessContractTest, SuccessorReadsPredecessorOutputAfterExplicitCopyback) {
    Runtime predecessor;
    init_runtime(predecessor);
    auto predecessor_cleanup = cleanup_runtime(predecessor);
    std::vector<uint8_t> output(4, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(output));
    args.tensor(0).tag = TensorArgType::INOUT;
    eps_ = {empty_orch_entry, empty_orch_bind};
    ASSERT_EQ(bind(predecessor, args), 0);
    ASSERT_TRUE(predecessor.has_pending_outputs());
    ASSERT_EQ(predecessor.get_orch_args().tensor_count(), 1);

    // Model bytes from a completed kernel. A device fence alone would leave
    // the caller's host buffer stale; the explicit finalize copy-back is needed.
    *predecessor.get_orch_args().tensor(0).data_as<uint8_t>() = 0x42;
    EXPECT_EQ(output[0], 0x11);
    ASSERT_EQ(finish_run(predecessor, 0), 0);
    ASSERT_EQ(output[0], 0x42);

    Runtime successor;
    init_runtime(successor);
    auto successor_cleanup = cleanup_runtime(successor);
    eps_ = {access_entry, access_bind};
    ChipStorageTaskArgs host_args;
    auto control = host_tensor(output);
    control.transfer = TensorTransfer::NONE;
    host_args.add_tensor(control);
    host_args.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(successor, host_args), 0);
    ASSERT_EQ(access_.reads.size(), 1u);
    EXPECT_EQ(access_.reads.back(), 0x42u);
}

TEST_F(HbgHostAccessContractTest, IndependentAndSharedReadOnlyInputsCanPrepareBeforeCopyback) {
    Runtime predecessor;
    init_runtime(predecessor);
    auto predecessor_cleanup = cleanup_runtime(predecessor);
    std::vector<uint8_t> output(4, 0x11);
    std::vector<uint8_t> shared_input(4, 0x27);
    ChipStorageTaskArgs first_args;
    first_args.add_tensor(host_tensor(output));
    first_args.add_tensor(host_tensor(shared_input));
    first_args.tensor(0).tag = TensorArgType::INOUT;
    eps_ = {empty_orch_entry, empty_orch_bind};
    ASSERT_EQ(bind(predecessor, first_args), 0);
    ASSERT_EQ(predecessor.get_orch_args().tensor_count(), 2);
    *predecessor.get_orch_args().tensor(0).data_as<uint8_t>() = 0x42;

    // A separate fake bank retains the predecessor's staging, as the runner's
    // leased slot does. No wait/copy-back is called before this bind.
    FakeHostApi successor_bank;
    g_fake = &successor_bank;
    Runtime successor;
    init_runtime(successor);
    auto successor_cleanup = cleanup_runtime(successor);
    std::vector<uint8_t> independent(4, 0x38);
    ChipStorageTaskArgs second_args;
    auto shared = host_tensor(shared_input);
    auto other = host_tensor(independent);
    shared.transfer = other.transfer = TensorTransfer::NONE;
    second_args.add_tensor(shared);
    second_args.add_tensor(other);
    eps_ = {access_entry, access_bind};
    EXPECT_EQ(bind(successor, second_args), 0);
    EXPECT_EQ(access_.reads, (std::vector<uint64_t>{0x27, 0x38}));
    EXPECT_EQ(output[0], 0x11);
    EXPECT_EQ(finish_run(successor, 0), 0);

    g_fake = &fake_;
    EXPECT_EQ(finish_run(predecessor, 0), 0);
    EXPECT_EQ(output[0], 0x42);
    EXPECT_EQ(shared_input[0], 0x27);
}

TEST_F(HbgHostAccessContractTest, GetAndSetRejectCurrentGraphOutputsAndOverlappingWriters) {
    for (InputProducer producer : {InputProducer::Allocated, InputProducer::Overlapping}) {
        for (bool write : {false, true}) {
            SCOPED_TRACE(static_cast<int>(producer));
            SCOPED_TRACE(write);
            access_.producer = producer;
            access_.write = write;
            access_.error = 0;
            Runtime runtime;
            init_runtime(runtime);
            auto runtime_cleanup = cleanup_runtime(runtime);
            std::vector<uint8_t> input(4, 0x17);
            ChipStorageTaskArgs args;
            args.add_tensor(host_tensor(input));
            args.tensor(0).tag = TensorArgType::INOUT;

            EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
            EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
            EXPECT_EQ(input[0], 0x17) << "a rejected write must not reach the caller's buffer";
        }
    }
}

TEST_F(HbgHostAccessContractTest, DisjointDeviceWriterDoesNotGrantHostAccess) {
    for (bool write : {false, true}) {
        access_.producer = InputProducer::Disjoint;
        access_.write = write;
        access_.error = 0;
        Runtime runtime;
        init_runtime(runtime);
        auto runtime_cleanup = cleanup_runtime(runtime);
        // a5sim resolves the callable metadata while constructing its scheduler
        // image, even though this memory backend never launches the kernel.
        install_callable_tables(runtime);
        std::vector<uint8_t> input(4, 0x17);
        ChipStorageTaskArgs args;
        args.add_tensor(host_tensor(input));
        args.tensor(0).tag = TensorArgType::INOUT;

        EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(input[0], 0x17);
        EXPECT_EQ(input[1], 0x17);
        if (!write) EXPECT_EQ(access_.reads.back(), 0u);
    }
}

// Everything below drives the a5 resident scheduler path, which only that
// runtime stands up: a2a3 schedules on the AICPU throughout and acquires no
// scheduler-state storage at all.
class HbgCalendarStorageTest : public HbgBindLedgerTest {
protected:
    void SetUp() override {
        HbgBindLedgerTest::SetUp();
        if (std::strcmp(get_platform(), "a5sim") != 0) {
            GTEST_SKIP() << "only a5 host_build_graph publishes a calendar region";
        }
    }

    const FakeHostApi::SchedulerStateSlot &slot(uint32_t index) const { return fake_.scheduler_slots[index]; }

    void *published_scheduler_target(const Runtime &rt) const {
        const auto &prerequisites = rt.pending_publication().prerequisites;
        return prerequisites.empty() ? nullptr : prerequisites.back().device_target;
    }

    // Keep the predecessor's runner settings in place while preparing another
    // slot through the real NativeRunContext and real scheduler layout builder.
    void check_diagnostic_transition(int before_pmu, int after_pmu, int before_level, int after_level) {
        struct Runner {
            struct PreparedExecution {};
            struct ActiveExecution {};
            int pmu;
            uint32_t level;
            int queries{0};
        } runner{before_pmu, static_cast<uint32_t>(before_level)};
        HostApiOps ops = fake_ops();
        ops.get_pmu_enabled = [](void *ctx) {
            auto &r = *static_cast<Runner *>(ctx);
            ++r.queries;
            return r.pmu;
        };
        ops.get_chip_swimlane_level = [](void *ctx) {
            auto &r = *static_cast<Runner *>(ctx);
            ++r.queries;
            return r.level;
        };
        CallConfig before{};
        before.enable_pmu = before_pmu;
        before.enable_chip_swimlane = before_level;
        CallConfig after{};
        after.enable_pmu = after_pmu;
        after.enable_chip_swimlane = after_level;
        NativeRunDescriptor first_id{};
        NativeRunDescriptor second_id{};
        second_id.pipeline_slot = 1;
        second_id.arena_bank = 1;
        NativeRunContext<Runner> first(&runner, before, 0, first_id, &ops);
        NativeRunContext<Runner> second(&runner, after, 0, second_id, &ops);
        auto cleanup = RAIIScopeGuard([&]() {
            EXPECT_EQ(release_run_bindings_impl(second.runtime.get(), &second.host_api), 0);
            EXPECT_EQ(release_run_bindings_impl(first.runtime.get(), &first.host_api), 0);
        });
        init_runtime(*first.runtime);
        init_runtime(*second.runtime);
        // Production prepare_launch_shape fills these before binding.
        first.runtime->dev.chip_swimlane_level = static_cast<uint32_t>(before.enable_chip_swimlane);
        second.runtime->dev.chip_swimlane_level = static_cast<uint32_t>(after.enable_chip_swimlane);
        install_callable_tables(*first.runtime);
        second.runtime->set_host_callable_table(object_table_, 1, nullptr);
        eps_ = {ordinary_orch_entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(*first.runtime, args, 8, 0, &first.host_api), 0);
        ASSERT_GT(first.runtime->dev.scheduler_bootstrap.worker_context_base, 0u);
        const size_t predecessor_bytes = slot(0).capacity;
        const auto predecessor_host = slot(0).host;
#if __has_include("scheduler/wire_types.h")
        const auto check_diagnostics = [](const Runtime &rt, int level) {
            const auto *control = calendar_control(rt);
            ASSERT_NE(control, nullptr);
            EXPECT_EQ(control->profiling_address != 0, level >= 2);
        };
        check_diagnostics(*first.runtime, before_level);
#endif
        ASSERT_EQ(bind(*second.runtime, args, 8, 0, &second.host_api), 0);
        ASSERT_GT(second.runtime->dev.scheduler_bootstrap.worker_context_base, 0u);
        // Optional cells can occupy alignment padding without changing total capacity.
#if __has_include("scheduler/wire_types.h")
        check_diagnostics(*second.runtime, after_level);
        check_diagnostics(*first.runtime, before_level);
#endif
        EXPECT_EQ(slot(0).capacity, predecessor_bytes);
        EXPECT_EQ(slot(0).host, predecessor_host);
        EXPECT_EQ(runner.pmu, before_pmu);
        EXPECT_EQ(runner.level, static_cast<uint32_t>(before_level));
        EXPECT_EQ(runner.queries, 0);
    }
};

TEST_F(HbgCalendarStorageTest, PreparedSuccessorEnablesPmuWithoutChangingPredecessor) {
    check_diagnostic_transition(0, 1, 0, 0);
}

TEST_F(HbgCalendarStorageTest, PreparedSuccessorDisablesPmuWithoutChangingPredecessor) {
    check_diagnostic_transition(1, 0, 0, 0);
}

TEST_F(HbgCalendarStorageTest, PreparedSuccessorEnablesActivityWithoutChangingPredecessor) {
    check_diagnostic_transition(0, 0, 0, 3);
}

TEST_F(HbgCalendarStorageTest, PreparedSuccessorDisablesActivityWithoutChangingPredecessor) {
    check_diagnostic_transition(0, 0, 3, 0);
}

// The storage belongs to the pipeline slot, not to the run that used it: a
// second run of the same shape gets the same two blocks back, and the release
// that ends a run's bindings returns none of it.
TEST_F(HbgCalendarStorageTest, ASameSizedRunReusesItsSlotStorageAndAllocatesNothing) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;

    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(fake_.scheduler_acquires, 1);
    ASSERT_EQ(slot(0).grows, 1);
    void *const device = slot(0).device;
    ASSERT_NE(device, nullptr);
    void *const target = published_scheduler_target(runtime);
    ASSERT_NE(target, nullptr);
    EXPECT_GE(runtime.dev.scheduler_bootstrap.worker_context_base, reinterpret_cast<uint64_t>(target));

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.live.count(device), 1u) << "the slot keeps its storage past the run that used it";
    EXPECT_EQ(slot(0).device, device);
    EXPECT_EQ(runtime.dev.scheduler_bootstrap.worker_context_base, 0u) << "the run's claim on it ends here";

    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(fake_.scheduler_acquires, 2);
    EXPECT_EQ(slot(0).grows, 1) << "a same-sized run allocates nothing";
    EXPECT_EQ(slot(0).device, device);
    EXPECT_EQ(published_scheduler_target(runtime), target);
}

#if __has_include("scheduler/wire_types.h")
#if __has_include("calendar_cache.h") || __has_include("host/calendar_cache.h")
TEST_F(HbgCalendarStorageTest, KernelEntriesUseTheActiveRegistrationAndAddressSpace) {
    using simpler::percounter::resolve_kernel_entry;
    using Space = SchedulerCallableAddressSpace;
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    object_table_[0] = 0;
    for (const auto space : {Space::HOST, Space::DEVICE}) {
        EXPECT_EQ(resolve_kernel_entry(runtime, -1, space), 0U);
        EXPECT_EQ(resolve_kernel_entry(runtime, 0, space), 0U);
        EXPECT_EQ(resolve_kernel_entry(runtime, 2, space), 0U);
    }
    EXPECT_EQ(resolve_kernel_entry(runtime, 1, Space::HOST), 0x2000U);
    EXPECT_EQ(resolve_kernel_entry(runtime, 1, Space::DEVICE), object_table_[1] + CoreCallable::binary_data_offset());
    object_table_[0] = UINT64_MAX - alignof(CoreCallable) + 1;
    EXPECT_EQ(resolve_kernel_entry(runtime, 0, Space::DEVICE), 0U);
    object_table_[0] = 0;
    reinterpret_cast<CoreCallable *>(callables_[1].data())->set_resolved_addr(0);
    eps_ = {native_scalar_dump_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runtime.pending_publication().bytes, 0U);
}

namespace {
struct CalendarProbe {
    std::shared_ptr<void> cache;
    std::shared_ptr<void> structures;
    uint32_t cache_acquires{0};
    uint32_t sample_requests{0};
    uint32_t sample_storage_failures{0};
};

int allocate_calendar_sample(void *, uint32_t, size_t bytes, void **device, std::shared_ptr<void> *owner) {
    constexpr auto alignment = std::align_val_t{alignof(simpler::percounter::CalendarSampleHeader)};
    *device = ::operator new(bytes, alignment);
    std::memset(*device, 0, bytes);
    owner->reset(*device, [](void *p) {
        ::operator delete(p, alignment);
    });
    return 0;
}

void submit_calendar_sample(void *, std::shared_ptr<void> owner, std::function<void(const void *)> train) {
    train(owner.get());
}

HostApiOps calendar_ops() {
    auto ops = fake_ops();
    ops.reserve_calendar_sample = [](void *ctx, uint32_t slot, size_t bytes, void **device,
                                     std::shared_ptr<void> *owner) {
        ++static_cast<CalendarProbe *>(ctx)->sample_requests;
        return allocate_calendar_sample(ctx, slot, bytes, device, owner);
    };
    ops.submit_calendar_sample = submit_calendar_sample;
    ops.acquire_callable_host_state = [](void *ctx, int32_t, CallableHostStateKind kind,
                                         HostCallableStateFactory factory) {
        auto &p = *static_cast<CalendarProbe *>(ctx);
        if (kind == CallableHostStateKind::CalendarCache) ++p.cache_acquires;
        auto &slot = kind == CallableHostStateKind::GraphConfigStructures ? p.structures : p.cache;
        if (!slot) slot = factory();
        return slot;
    };
    return ops;
}

uint32_t complete_calendar_sample(const Runtime &runtime, uint64_t stride = 50, uint64_t duration = 40) {
    using namespace simpler::percounter;
    const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
    auto *control = reinterpret_cast<PercounterControl *>(base);
    auto *image = reinterpret_cast<uint8_t *>(base + control->calendar_offset);
    CalendarHeader header{};
    std::memcpy(&header, image, sizeof(header));
    if (!header.sample_bytes) return 0;
    EXPECT_TRUE(calendar_sample_region(control->calendar_sample_base, header.sample_bytes));
    if (!control->calendar_sample_base) return 0;
    const auto ranges = simpler::percounter::test_lane_slices(image, header);
    uint32_t sampled = 0;
    for (uint32_t i = 0; i < ranges.size(); ++i) {
        if (!ranges[i].sample_offset) continue;
        ++sampled;
        if (!calendar_sample_span(ranges[i].sample_offset, ranges[i].row_count, header.sample_bytes)) {
            ADD_FAILURE() << "sample rows exceed the private allocation";
            return 0;
        }
        auto *timings = reinterpret_cast<CalendarTiming *>(control->calendar_sample_base + ranges[i].sample_offset);
        for (uint32_t row = 0; row < ranges[i].row_count; ++row) {
            timings[row] = {};
            timings[row].start = 100 + row * stride;
            timings[row].end = timings[row].start + duration;
        }
    }
    reinterpret_cast<CalendarSampleHeader *>(control->calendar_sample_base)->complete = 1;
    return sampled;
}
}  // namespace

TEST_F(HbgCalendarStorageTest, OfflineAndColdSeedsEnforceResourceProgress) {
    using namespace simpler::percounter;
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(input.scalar(0) | (input.scalar(1) << 1) | (input.scalar(2) << 2));
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels vector{}, cube{};
            vector.aiv0_kernel_id = 0;
            cube.aic_kernel_id = 0;
            CoreTaskArgs independent;
            if (input.scalar(0)) {
                independent.launch_spec.set_may_defer(true);
            } else {
                CoreTaskPredicate predicate{};
                predicate.operand.tensor = &input.tensor(0).ref();
                predicate.operand.ndims = 1;
                predicate.op = PredicateOp::GT;
                independent.set_predicate(predicate);
            }
            const auto x = orch.submit_task(vector, independent).task_id();
            CoreTaskArgs task;
            CoreTaskArgs producer;
            if (input.scalar(1)) producer.set_dependencies(&x, 1);
            const auto a = orch.submit_task(cube, producer).task_id();
            const auto b = orch.submit_task_with_resource_deps(cube, task, &a, 1).task_id();
            ASSERT_TRUE(x.is_valid() && a.is_valid() && b.is_valid());
            const TaskId deps[]{x, b};
            task.set_dependencies(deps, 2);
            ASSERT_TRUE(orch.submit_task(vector, task).task_id().is_valid());
            if (input.scalar(2)) {
                auto *ctx = g_orch_runtime;
                auto profile = ctx->ops->calendar_cost_profile(ctx);
                ASSERT_EQ(profile.task_cycles.size(), 4U);
                profile.task_cycles = {100, 100, 100, 100};
                ASSERT_TRUE(ctx->ops->set_calendar_costs(ctx, profile));
            }
        },
        capture_orch_bind
    };
    for (uint64_t flags = 0; flags < 16; ++flags) {
        const bool defer = flags & 1;
        const bool upstream = flags & 2;
        const bool offline = flags & 4;
        const bool cached = flags & 8;
        SCOPED_TRACE(
            testing::Message() << "defer=" << defer << " upstream=" << upstream << " offline=" << offline
                               << " cached=" << cached
        );
        CalendarProbe probe;
        auto ops = calendar_ops();
        if (!cached) ops.acquire_callable_host_state = nullptr;
        Runtime runtime;
        init_runtime(runtime, 2);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Disabled
        );
        uint32_t ready = 1;
        uint32_t shape[]{1};
        ChipTensor operand;
        operand.init_external(&ready, sizeof(ready), shape, 1, DataType::UINT32, AddressSpace::DEVICE);
        ChipStorageTaskArgs args;
        args.add_tensor(operand);
        args.add_scalar(defer);
        args.add_scalar(upstream);
        args.add_scalar(offline);
        if (upstream) {
            EXPECT_NE(bind(runtime, args), 0);
            if (cached) {
                const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
                ASSERT_TRUE(cache);
                EXPECT_TRUE(cache->outer_calendars.empty());
            }
            continue;
        }
        for (int round = 0; round < (cached ? 2 : 1); ++round) {
            simpler::percounter::CalendarPlanningObserver no_replan;
            ASSERT_EQ(bind(runtime, args), 0);
            if (cached) {
                const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
                ASSERT_TRUE(cache);
                const auto &plan = cache->outer_calendars.at(flags & 7).plan;
                ASSERT_TRUE(plan);
                // A valid offline seed must survive the check without falling back to cold placement.
                if (!round) EXPECT_EQ(no_replan.outer.offline_seed, offline);
            }
            if (round) EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0u);
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    }
}

TEST_F(HbgCalendarStorageTest, UncertainResourceReceiverSurvivesTrainingAndReuse) {
    using namespace simpler::percounter;
    enum Seed : uint64_t { Cold, Offline, IncompleteProfile };
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(42);
            auto *ctx = g_orch_runtime;
            auto &orch = *ctx->orchestrator;
            MixedKernels cube{}, vector{};
            cube.aic_kernel_id = 0;
            vector.aiv0_kernel_id = 0;
            const auto a = orch.submit_task(cube, {}).task_id();
            ASSERT_TRUE(a.is_valid());
            const auto install_profile = [&] {
                auto profile = ctx->ops->calendar_cost_profile(ctx);
                ASSERT_TRUE(ctx->ops->set_calendar_costs(ctx, profile));
            };
            // Adding B after recording costs for A forces the ordinary cold fallback.
            if (input.scalar(1) == IncompleteProfile) install_profile();
            CoreTaskArgs receiver;
            if (input.scalar(0)) {
                receiver.launch_spec.set_may_defer(true);
            } else {
                CoreTaskPredicate predicate{};
                predicate.operand.tensor = &input.tensor(0).ref();
                predicate.operand.ndims = 1;
                predicate.op = PredicateOp::GT;
                receiver.set_predicate(predicate);
            }
            ASSERT_TRUE(orch.submit_task_with_resource_deps(vector, receiver, &a, 1).task_id().is_valid());
            if (input.scalar(1) == Offline) install_profile();
        },
        capture_orch_bind
    };
    for (bool defer : {false, true}) {
        for (Seed seed : {Cold, Offline, IncompleteProfile}) {
            SCOPED_TRACE(testing::Message() << "defer=" << defer << " seed=" << seed);
            auto cache = std::make_shared<CalendarCache>();
            CalendarProbe probe{cache};
            auto ops = calendar_ops();
            Runtime runtime;
            init_runtime(runtime, 2);
            auto cleanup = cleanup_runtime(runtime);
            install_callable_tables(runtime);
            api_ = HostApi(
                &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
                CalendarPgoMode::Default
            );
            uint32_t ready = 1;
            uint32_t shape[]{1};
            ChipTensor operand;
            operand.init_external(&ready, sizeof(ready), shape, 1, DataType::UINT32, AddressSpace::DEVICE);
            ChipStorageTaskArgs args;
            args.add_tensor(operand);
            args.add_scalar(defer);
            args.add_scalar(seed);
            CalendarPlanningObserver seed_planning;
            ASSERT_EQ(bind(runtime, args), 0);
            const auto initial = cache->outer_training.at(42).plan.lock();
            ASSERT_NE(initial, nullptr);
            EXPECT_EQ(seed_planning.outer.offline_seed, seed == Offline);
            auto feedback = runtime.pending_publication().on_execution_complete;
            ASSERT_TRUE(feedback);
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_GT(complete_calendar_sample(runtime), 0U);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            feedback(api_);

            const auto trained = cache->outer_calendars.at(42).plan;
            ASSERT_NE(trained, nullptr);
            simpler::percounter::CalendarPlanningObserver no_replan;
            for (uint32_t value : {0U, 1U}) {
                ready = value;
                ASSERT_EQ(bind(runtime, args), 0);
                EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
                EXPECT_EQ(cache->outer_calendars.at(42).plan, trained);
                EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0u);
                ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
                ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            }
        }
    }
}

TEST_F(HbgCalendarStorageTest, DuplicateResourceIdsCanOutnumberTaskSlots) {
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const auto a = orch.submit_task(kernels, args).task_id();
            ASSERT_TRUE(a.is_valid());
            const TaskId deps[]{a, a, a, a, a};
            ASSERT_TRUE(orch.submit_task_with_resource_deps(kernels, args, deps, 5).task_id().is_valid());
            ASSERT_EQ(orch.calendar.resources.size(), 1u);
            const auto &ids = orch.calendar.resources.front().predecessors;
            EXPECT_EQ(ids, std::vector<int32_t>{a.local_id()});
            EXPECT_EQ(ids.capacity(), 1u);
            args.set_dependencies(&a, 1);
            const auto c = orch.submit_task_with_resource_deps(kernels, args, deps, 5).task_id();
            ASSERT_TRUE(c.is_valid());
            EXPECT_EQ(orch.calendar.resources.size(), 1u);
            auto &payload = orch.sm_header->tasks.get_slot_state_by_task_id(c.local_id()).to_payload();
            ASSERT_EQ(payload.fanin_count, 1);
            EXPECT_EQ(payload.fanin_data()[0], a.local_id());
        },
        capture_orch_bind
    };
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, 4), 0);
}

std::shared_ptr<simpler::percounter::CalendarImage> ordinary_image(const simpler::percounter::OuterCalendarPlan &plan) {
    using namespace simpler::percounter;
    auto image = std::make_shared<CalendarImage>();
    if (!assemble_calendar(
            {{&plan.source, &plan.tail}}, {}, plan.task_count, plan.source.workers / PLATFORM_CORES_PER_BLOCKDIM,
            image.get()
        ))
        return {};
    return image;
}

void bucketed_ordinary_entry(const ChipTaskArgs &args) {
    set_outer_bucket(args.scalar_count() ? args.scalar(0) : 0);
    ordinary_orch_entry(args);
}

void bucketed_empty_entry(const ChipTaskArgs &args) { set_outer_bucket(args.scalar_count() ? args.scalar(0) : 1); }

TEST_F(HbgCalendarStorageTest, DisabledPgoReusesOrdinaryCalendarWithoutSamplingAndEvictsItsPlan) {
    using namespace simpler::percounter;
    CalendarProbe probe;
    auto ops = calendar_ops();
    auto cache = std::make_shared<CalendarCache>();
    cache->outer_calendars.set_max_entries(1);
    probe.cache = cache;
    eps_ = {bucketed_ordinary_entry, capture_orch_bind};
    const auto run_bind = [&](uint64_t outer_hash, CalendarFeedbackMode feedback) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, feedback,
            CalendarPgoMode::Disabled
        );
        ChipStorageTaskArgs args;
        args.add_scalar(outer_hash);
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_base, 0u);
        EXPECT_EQ(probe.sample_requests, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        EXPECT_TRUE(cache->outer_training.empty());
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->outer_calendars.size(), 1u);
        ASSERT_FALSE(cache->outer_calendars.at(outer_hash).plan->source.rows.empty());
    };

    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Isolated));
    const auto first = cache->outer_calendars.at(0).plan;
    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Synchronous));
    EXPECT_EQ(cache->outer_calendars.at(0).plan, first);
    ASSERT_NO_FATAL_FAILURE(run_bind(UINT64_MAX, CalendarFeedbackMode::Disabled));
    EXPECT_NE(cache->outer_calendars.at(UINT64_MAX).plan, first);
    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Isolated));
    EXPECT_NE(cache->outer_calendars.at(0).plan, first);
}

void host_selected_views_orch_entry(const ChipTaskArgs &args) {
    set_outer_bucket(17);
    ++g_fake->orchestration_count;
    auto *ctx = g_orch_runtime;
    const uint32_t index[]{0};
    const uint32_t select = ctx->ops->get_tensor_data(ctx, args.tensor(0).ref(), 1, index);
    ASSERT_LE(select, 1u);
    const auto input = args.tensor(1).ref().slice(0, 2 * select, 2 * select + 2);
    const uint32_t shape[]{2};
    TensorCreateInfo pair(shape, 1, DataType::UINT8);
    CoreTaskArgs produce;
    produce.add_input(input);
    produce.add_output(pair);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
    const auto result = ctx->ops->submit_task(ctx, kernels, produce);
    ASSERT_EQ(result.size(), 1u);

    const auto view = result.get_ref(0).slice(0, select, select + 1);
    auto &word = *reinterpret_cast<uint64_t *>(args.scalar(0));
    const simpler::hbg::IndirectTensorInput inputs[]{{view, word}};
    CoreTaskArgs consume;
    consume.add_output(args.tensor(2).ref());
    consume.add_scalar(args.scalar(0));
    kernels.aiv0_kernel_id = 1;
    ASSERT_NE(ctx->ops->submit_indirect_task, nullptr);
    ASSERT_TRUE(ctx->ops->submit_indirect_task(ctx, kernels, consume, inputs, 1).task_id().is_valid());
}

TEST_F(HbgCalendarStorageTest, WarmCalendarPublishesCurrentHostSelectedViews) {
    using namespace simpler::percounter;
    auto cache = std::make_shared<CalendarCache>();
    CalendarProbe probe{cache};
    auto ops = calendar_ops();
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
        CalendarPgoMode::Disabled
    );
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    eps_ = {host_selected_views_orch_entry, capture_orch_bind};

    // The fake device shares the caller's address space, including the argument table.
    std::vector<uint8_t> control(1), input{3, 5, 7, 11}, output(1);
    uint64_t word = 0;
    auto selector = host_tensor(control);
    selector.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args;
    args.add_tensor(selector);
    args.add_tensor(child_memory_tensor(input));
    args.add_tensor(child_memory_tensor(output));
    args.add_scalar(reinterpret_cast<uint64_t>(&word));
    args.tensor(2).tag = TensorArgType::OUTPUT_EXISTING;
    std::shared_ptr<const CalendarImage> image;
    for (uint32_t select : {0u, 1u, 0u}) {
        SCOPED_TRACE(select);
        control[0] = select;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(runtime.dev.host_total_tasks, 2);
        const auto *sm = static_cast<const char *>(runtime.get_gm_sm_ptr());
        ASSERT_NE(sm, nullptr);
        const auto *tasks = reinterpret_cast<const ChipTaskStorage *>(sm + sm_layout::segment_offsets(2).storage);
        ASSERT_EQ(tasks[1].payload.fanin_count, 1);
        EXPECT_EQ(tasks[1].payload.fanin_data()[0], 0);

        ASSERT_EQ(cache->outer_calendars.size(), 1u);
        const auto current = ordinary_image(*cache->outer_calendars.at(17).plan);
        ASSERT_NE(current, nullptr);
        if (!image) image = current;
        EXPECT_EQ(image->bytes, current->bytes);
        ASSERT_EQ(image->dispatches.size(), 2u);
        const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
        const auto *state = reinterpret_cast<const PercounterControl *>(base);
        ASSERT_NE(state, nullptr);
        const auto *calendar = reinterpret_cast<const uint8_t *>(base + state->calendar_offset);
        for (uint32_t replica = 0; replica < CALENDAR_DISPATCH_REPLICAS; ++replica) {
            SCOPED_TRACE(replica);
            const uint64_t *arguments[2]{};
            for (const auto &patch : image->dispatches) {
                CalendarDispatch dispatch{};
                std::memcpy(&dispatch, calendar + patch.offset + replica * image->dispatch_stride, sizeof(dispatch));
                ASSERT_EQ(dispatch.kernel_id, patch.global_task);
                ASSERT_LT(dispatch.kernel_id, 2u);
                EXPECT_EQ(dispatch.kernel_entry, 0x1000U * (dispatch.kernel_id + 1));
                arguments[dispatch.kernel_id] = reinterpret_cast<const uint64_t *>(dispatch.args_address);
            }
            ASSERT_NE(arguments[0], nullptr);
            ASSERT_NE(arguments[1], nullptr);
            // Execute the two copies through each replica's published kernel arguments.
            const auto &source = *reinterpret_cast<const simpler::hbg::Tensor *>(arguments[0][0]);
            const auto &pair = *reinterpret_cast<const simpler::hbg::Tensor *>(arguments[0][1]);
            const auto &dest = *reinterpret_cast<const simpler::hbg::Tensor *>(arguments[1][0]);
            const auto *table = reinterpret_cast<const uint64_t *>(arguments[1][1]);
            ASSERT_EQ(source.data_as<uint8_t>(), input.data());
            ASSERT_EQ(source.start_offset, 2u * select);
            ASSERT_EQ(pair.data_as<uint8_t>(), aligned_in(fake_.gm_heap));
            ASSERT_EQ(dest.data_as<uint8_t>(), output.data());
            ASSERT_EQ(table, &word);
            ASSERT_EQ(*table, pair.buffer.addr + select);
            std::copy_n(source.data_as<uint8_t>() + source.start_offset, 2, pair.data_as<uint8_t>());
            *dest.data_as<uint8_t>() = *reinterpret_cast<const uint8_t *>(*table);
            EXPECT_EQ(output[0], select == 0 ? 3 : 11);
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    EXPECT_EQ(fake_.orchestration_count, 3);
}

TEST_F(HbgCalendarStorageTest, OfflineCostsGuideTheColdOrderAndYieldToOnlineFeedback) {
    using namespace simpler::percounter;
    auto cache = std::make_shared<CalendarCache>();
    CalendarProbe probe{cache};
    auto ops = calendar_ops();
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
        CalendarPgoMode::Default
    );
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    eps_ = {
        [](const ChipTaskArgs &args) {
            set_outer_bucket(42);
            auto *ctx = g_orch_runtime;
            for (int32_t kernel : {0, 1}) {
                ASSERT_TRUE(ctx->ops->submit_task(ctx, MixedKernels{kernel}, {}).task_id().is_valid());
            }
            auto &profile = *reinterpret_cast<simpler::hbg::CalendarCostProfile *>(args.scalar(0));
            if (!profile.graph_signature) {
                profile = ctx->ops->calendar_cost_profile(ctx);
                profile.task_cycles = {2, 100};
            }
            ASSERT_TRUE(ctx->ops->set_calendar_costs(ctx, profile));
        },
        capture_orch_bind
    };

    simpler::hbg::CalendarCostProfile profile;
    ChipStorageTaskArgs args;
    args.add_scalar(reinterpret_cast<uint64_t>(&profile));
    ASSERT_EQ(bind(runtime, args), 0);
    const auto seed = cache->outer_training.at(42).plan.lock();
    ASSERT_NE(seed, nullptr);
    ASSERT_EQ(seed->source.row_tasks.size(), 2u);
    EXPECT_EQ(seed->source.row_tasks.front(), 1);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    feedback(api_);

    const auto trained = cache->outer_calendars.at(42).plan;
    ASSERT_NE(trained, nullptr);
    const auto &rows = trained->source.row_tasks;
    ASSERT_EQ(rows.size(), 2u);
    // A fresh cold placement would prioritize the opposite task.
    profile.task_cycles = {100, 100};
    profile.task_cycles.at(rows.front()) = 2;
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(cache->outer_calendars.at(42).plan, trained);
}

TEST_F(HbgCalendarStorageTest, OfflineSignatureChangesWithResourcePredecessors) {
    using namespace simpler::percounter;
    struct Case {
        int receiver;
        std::vector<size_t> predecessors;
        bool matches;
    };
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(input.scalar(2));
            auto *ctx = g_orch_runtime;
            auto &orch = *ctx->orchestrator;
            const auto &spec = *reinterpret_cast<const Case *>(input.scalar(0));
            auto &saved = *reinterpret_cast<simpler::hbg::CalendarCostProfile *>(input.scalar(1));
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId producers[] = {
                orch.submit_task(kernels, args).task_id(), orch.submit_task(kernels, args).task_id()
            };
            std::vector<TaskId> deps;
            for (auto index : spec.predecessors)
                deps.push_back(producers[index]);
            for (int task : {2, 3}) {
                const auto id =
                    task == spec.receiver ?
                        orch.submit_task_with_resource_deps(kernels, args, deps.data(), deps.size()).task_id() :
                        orch.submit_task(kernels, args).task_id();
                ASSERT_TRUE(id.is_valid());
            }
            const auto current = ctx->ops->calendar_cost_profile(ctx);
            ASSERT_NE(current.graph_signature, 0u);
            if (!saved.graph_signature) {
                saved = current;
                saved.task_cycles = {100, 20, 45, 30};
            }
            ASSERT_TRUE(ctx->ops->set_calendar_costs(ctx, current));
            EXPECT_EQ(saved.graph_signature == current.graph_signature, spec.matches);
            EXPECT_EQ(ctx->ops->set_calendar_costs(ctx, saved), spec.matches);
            EXPECT_EQ(ctx->calendar_costs->task_cycles.empty(), !spec.matches);
        },
        capture_orch_bind
    };
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);

    // Each group saves its first profile. Only the resource edges change.
    const std::vector<Case> single = {{2, {0}, true}, {2, {1}, false}, {3, {0}, false}, {-1, {}, false}};
    const std::vector<Case> multiple = {{2, {1, 0, 1}, true}, {2, {0, 1}, true}, {2, {0}, false}};
    uint64_t hash = 7;
    for (const auto *group : {&single, &multiple}) {
        simpler::hbg::CalendarCostProfile profile{};
        for (const auto &spec : *group) {
            api_ = HostApi(
                &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
                CalendarPgoMode::Disabled
            );
            ChipStorageTaskArgs args;
            args.add_scalar(reinterpret_cast<uint64_t>(&spec));
            args.add_scalar(reinterpret_cast<uint64_t>(&profile));
            args.add_scalar(hash++);
            ASSERT_EQ(bind(runtime, args), 0);
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    }
}

TEST_F(HbgCalendarStorageTest, ReusingAnOuterHashCannotChangeResourcePredecessors) {
    using namespace simpler::percounter;
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(7);
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId producers[] = {
                orch.submit_task(kernels, args).task_id(), orch.submit_task(kernels, args).task_id()
            };
            const auto index = input.scalar(0);
            ASSERT_TRUE(orch.submit_task_with_resource_deps(kernels, args, &producers[index], 1).task_id().is_valid());
        },
        capture_orch_bind
    };
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Default
    );
    const auto submit = [&](uint64_t predecessor) {
        ChipStorageTaskArgs args;
        args.add_scalar(predecessor);
        return bind(runtime, args);
    };
    ASSERT_EQ(submit(0), 0);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
    const auto seed = cache->outer_training.at(7).plan.lock();
    ASSERT_TRUE(seed);
    EXPECT_EQ(submit(1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(cache->outer_training.at(7).plan.lock(), seed);
    EXPECT_TRUE(cache->outer_calendars.empty());
    feedback(api_);
    feedback = nullptr;
    EXPECT_TRUE(cache->outer_training.empty());

    const auto original = cache->outer_calendars.at(7).plan;
    EXPECT_EQ(submit(1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(submit(0), 0);
    EXPECT_EQ(cache->outer_calendars.at(7).plan, original);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgCalendarStorageTest, ShellResourcesFollowInvocationsAndTheOuterHash) {
    using namespace simpler::percounter;
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(input.scalar(1));
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const auto before = orch.submit_task(kernels, args).task_id();
            const auto data = orch.submit_task(kernels, args).task_id();
            const simpler::hbg::GraphCalendarHint hint{1, 77, 1};
            GraphTaskArgs boundary;
            boundary.set_dependencies(&data, 1);
            TaskId deps[]{data, before, before};
            const auto first = orch.graph_begin(1, boundary, hint, {deps, input.scalar(0) ? 1U : 3U});
            ASSERT_TRUE(first.recording);
            deps[0] = first.task_id;
            GraphTaskArgs next;
            const auto pending = orch.graph_begin(1, next, hint, {deps, 1});
            EXPECT_FALSE(pending.recording);
            ASSERT_TRUE(orch.graph_prepare(first.recording_handle, boundary));
            const TaskId local = orch.submit_task(kernels, args).task_id();
            // Exercise the progress replay as well as the cold placement proof.
            CoreTaskArgs receiver;
            receiver.launch_spec.set_may_defer(true);
            EXPECT_TRUE(orch.submit_task_with_resource_deps(kernels, receiver, &local, 1).task_id().is_valid());
            ASSERT_TRUE(orch.graph_end());
            deps[0] = pending.task_id;
            const auto hit = orch.graph_begin(1, next, hint, {deps, 1});
            EXPECT_FALSE(hit.recording);
            deps[0] = hit.task_id;
            EXPECT_TRUE(orch.submit_task_with_resource_deps(kernels, args, deps, 1).task_id().is_valid());
            orch.graph_commit();
            auto &tasks = orch.sm_header->tasks;
            for (int id = 2; id <= 5; ++id) {
                auto &payload = tasks.get_slot_state_by_task_id(id).to_payload();
                EXPECT_EQ(payload.fanin_count, id == 2 ? 1 : 0);
                if (id == 2) EXPECT_EQ(payload.fanin_data()[0], data.local_id());
            }
        },
        capture_orch_bind
    };
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Default
    );
    const auto submit = [&](bool drop_edge, uint64_t outer_bucket = 7) {
        ChipStorageTaskArgs args;
        args.add_scalar(static_cast<uint64_t>(drop_edge));
        args.add_scalar(outer_bucket);
        return bind(runtime, args);
    };
    {
        CalendarPlanningObserver seed;
        ASSERT_EQ(submit(false), 0);
        EXPECT_GT(seed.graph.resource_progress, 0U);
    }
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(submit(true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    feedback(api_);
    feedback = {};
    const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
    const auto plan = cache->outer_calendars.at(7).plan;
    const std::vector<simpler::hbg::CalendarResources> expected{{2, {0}}, {3, {2}}, {4, {3}}, {5, {4}}};
    EXPECT_EQ(plan->contract.resources, expected);
    ASSERT_EQ(plan->sequence.size(), 5U);
    const std::vector<simpler::hbg::CalendarResources> local{{1, {0}}};
    EXPECT_EQ(cache->graph_plans.at({1, 77}).plan->contract.resources, local);
    EXPECT_EQ(submit(true), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    for (int hit = 0; hit < 3; ++hit) {
        CalendarPlanningObserver no_replan;
        ASSERT_EQ(submit(false), 0);
        EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0U);
        EXPECT_EQ(cache->outer_calendars.at(7).plan, plan);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }

    const auto graph_plan = cache->graph_plans.at({1, 77}).plan;
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Disabled
    );
    ASSERT_EQ(submit(true, 8), 0);
    EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, graph_plan);
    EXPECT_EQ(cache->outer_calendars.at(8).plan->contract.resources.size(), 3U);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgCalendarStorageTest, OnlySameRecordingCompletionsCanReplaceResourceEdges) {
    eps_ = {
        +[](const ChipTaskArgs &input) {
            auto &orch = *g_orch_runtime->orchestrator;
            auto &state = *orch.graph_host_state;
            const bool foreign = input.scalar(0);
            const bool inferred = input.scalar(1);
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            GraphTaskArgs boundary;
            uint32_t shape[]{16};
            TensorCreateInfo output(shape, 1, DataType::UINT32);
            CoreTaskArgs producer;
            producer.add_output(output);

            const auto first = orch.graph_begin(0x701, boundary, simpler::hbg::GraphCalendarHint{1, 77, 1});
            ASSERT_TRUE(orch.graph_prepare(first.recording_handle, boundary));
            const auto earlier = orch.submit_task(kernels, producer);
            // The second recording can reuse the first recording's tensor pool.
            const auto saved = earlier.get_ref(0);
            ASSERT_TRUE(orch.graph_end());

            const auto second = orch.graph_begin(0x702, boundary, simpler::hbg::GraphCalendarHint{2, 78, 1});
            ASSERT_TRUE(orch.graph_prepare(second.recording_handle, boundary));
            auto abort = RAIIScopeGuard([&] {
                orch.graph_abort(second.recording_handle);
            });
            const auto current = orch.submit_task(kernels, producer);
            const TaskId local = current.task_id();
            ASSERT_EQ(saved.owner_task_id.local_id(), local.local_id());
            ASSERT_NE(saved.owner_task_id.parent_id(), local.parent_id());
            ASSERT_EQ(saved.buffer.addr, current.get_ref(0).buffer.addr);
            const auto &source = foreign ? saved : current.get_ref(0);
            CoreTaskArgs receiver;
            if (inferred) {
                receiver.add_input(source);
            } else {
                receiver.set_dependencies(&source.owner_task_id, 1);
            }
            orch.submit_task_with_resource_deps(kernels, receiver, &local, 1);
            if (foreign) {
#ifndef NDEBUG
                EXPECT_THROW(orch.graph_end(), AssertionError);
                orch.graph_abort(second.recording_handle);
#else
                EXPECT_FALSE(orch.graph_end());
#endif
                EXPECT_EQ(state.graphs.count(0x702), 0u);
            } else {
                ASSERT_TRUE(orch.graph_end());
                const auto &record = state.graphs.at(0x702);
                EXPECT_TRUE(record.calendar.resources.empty());
                const auto *graph = graph_from_cache_record(state, record);
                ASSERT_NE(graph, nullptr);
                EXPECT_EQ(graph->edge_count, 1);
            }
            abort.dismiss();
            orch.graph_commit();
        },
        capture_orch_bind
    };
    for (const bool inferred : {false, true}) {
        for (const bool foreign : {false, true}) {
            SCOPED_TRACE(testing::Message() << "inferred=" << inferred << " foreign=" << foreign);
            Runtime runtime;
            init_runtime(runtime, 4);
            auto cleanup = cleanup_runtime(runtime);
            install_callable_tables(runtime);
            ChipStorageTaskArgs args;
            args.add_scalar(foreign);
            args.add_scalar(inferred);
            const int rc = bind(runtime, args);
            EXPECT_EQ(rc == 0, !foreign);
            if (rc == 0) {
                ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
                ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            }
        }
    }
}

TEST_F(HbgCalendarStorageTest, GraphResourceEdgesRequireAnEarlierKernelOfThisRecording) {
    eps_ = {
        +[](const ChipTaskArgs &input) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId outer = orch.submit_task(kernels, args).task_id();
            GraphTaskArgs boundary;
            const auto first = orch.graph_begin(0x701, boundary, simpler::hbg::GraphCalendarHint{1, 77, 1});
            ASSERT_TRUE(orch.graph_prepare(first.recording_handle, boundary));
            const auto foreign = orch.submit_task(kernels, args).task_id();
            ASSERT_TRUE(orch.graph_end());
            const auto second = orch.graph_begin(0x702, boundary, simpler::hbg::GraphCalendarHint{2, 78, 1});
            ASSERT_TRUE(orch.graph_prepare(second.recording_handle, boundary));
            const auto local = orch.submit_task(kernels, args).task_id();
            const auto dummy = orch.submit_dummy_task(args).task_id();
            EXPECT_EQ(local.local_id(), foreign.local_id());
            const TaskId invalid[] = {foreign,
                                      outer,
                                      first.task_id,
                                      dummy,
                                      TaskId::make_param(0),
                                      TaskId::make_sub_task(local.parent_id(), 2)};
            const TaskId deps[] = {local, invalid[input.scalar(0)]};
            EXPECT_FALSE(orch.submit_task_with_resource_deps(kernels, args, deps, 2).task_id().is_valid());
            EXPECT_TRUE(orch.is_fatal());
            EXPECT_FALSE(orch.graph_end());
            orch.graph_commit();
        },
        capture_orch_bind
    };
    for (uint64_t i = 0; i < 6; ++i) {
        SCOPED_TRACE(i);
        Runtime runtime;
        init_runtime(runtime, 4);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        ChipStorageTaskArgs args;
        args.add_scalar(i);
        EXPECT_NE(bind(runtime, args), 0);
    }
}

TEST_F(HbgCalendarStorageTest, GraphTrainingAccountsForResourceRowsAndPredecessors) {
    using namespace simpler::percounter;
    const auto storage = std::make_shared<CalendarStorage>();
    const auto baseline = std::make_shared<CalendarPlan>();
    const size_t fixed = sizeof(GraphCalendarTraining) + calendar_storage_bytes(*baseline);
    {
        GraphCalendarTraining sample;
        sample.baseline = baseline;
        sample.phase.contract.resources = {{2, {0, 1}}, {3, {1}}};
        const size_t resources = calendar_storage_bytes(sample.phase.contract);
        ASSERT_GT(resources, 0U);
        sample.account(storage);
        EXPECT_EQ(storage->training.load(), fixed + resources);
        EXPECT_EQ(storage->live.load(), fixed + resources);
        EXPECT_EQ(storage->peak.load(), fixed + resources);
    }
    EXPECT_EQ(storage->training.load(), 0U);
    EXPECT_EQ(storage->live.load(), 0U);
}

TEST_F(HbgCalendarStorageTest, GraphResourceEdgesSurviveTrainingAndRejectChangedPredecessors) {
    using namespace simpler::percounter;
    eps_ = {
        +[](const ChipTaskArgs &input) {
            set_outer_bucket(7);
            auto &orch = *g_orch_runtime->orchestrator;
            GraphTaskArgs boundary;
            const simpler::hbg::GraphCalendarHint hint{1, 77, 1};
            const auto graph = orch.graph_begin(0x701, boundary, hint);
            ASSERT_TRUE(graph.recording);
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId producers[] = {
                orch.submit_task(kernels, args).task_id(), orch.submit_task(kernels, args).task_id()
            };
            const TaskId published = orch.submit_task(kernels, args).task_id();
            args.set_dependencies(&published, 1);
            const auto protected_id = input.scalar(0) == 2 ? published : producers[input.scalar(0)];
            TaskId deps[]{published, protected_id, protected_id};
            uint32_t shape[]{16};
            TensorCreateInfo output(shape, 1, DataType::UINT32);
            args.add_output(output);
            const auto receiver = orch.submit_task_with_resource_deps(kernels, args, deps, 3);
            const TaskId receiver_id = receiver.task_id();
            ASSERT_TRUE(receiver_id.is_valid());
            // The tensor reader already waits for the writer. Its resource list
            // must disappear after inference, just like the explicit edge above.
            CoreTaskArgs reader;
            reader.add_input(receiver.get_ref(0));
            EXPECT_TRUE(orch.submit_task_with_resource_deps(kernels, reader, &receiver_id, 1).task_id().is_valid());
            EXPECT_TRUE(orch.graph_end());
            EXPECT_FALSE(orch.graph_begin(0x701, boundary, hint).recording);
            orch.graph_commit();
        },
        capture_orch_bind
    };
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
        CalendarPgoMode::GraphOnly
    );
    const auto submit = [&](uint64_t predecessor) {
        ChipStorageTaskArgs args;
        args.add_scalar(predecessor);
        return bind(runtime, args);
    };
    ASSERT_EQ(submit(0), 0);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
    const GraphBucketKey key{1, 77};
    const auto storage = cache->storage;
    EXPECT_GT(storage->training.load(), 0U);
    EXPECT_EQ(storage->live.load(), storage->training.load() + storage->encoded.load());
    EXPECT_EQ(submit(1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    ASSERT_EQ(submit(0), 0);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    feedback(api_);
    feedback = {};
    EXPECT_EQ(storage->training.load(), 0U);
    EXPECT_EQ(storage->live.load(), storage->encoded.load());
    const auto &entry = cache->graph_plans.at(key);
    const auto plan = entry.plan;
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->contract.resources.size(), 1U);
    EXPECT_EQ(plan->contract.resources.front().task, 3);
    EXPECT_EQ(plan->contract.resources.front().predecessors, std::vector<int32_t>{0});
    EXPECT_EQ(submit(1), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(submit(2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    CalendarPlanningObserver no_replan;
    ASSERT_EQ(submit(0), 0);
    EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0U);
    EXPECT_EQ(cache->graph_plans.at(key).plan, plan);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgCalendarStorageTest, OuterFeedbackCanReplanResourceEdgesAfterPrepareIsReleased) {
    eps_ = {
        +[](const ChipTaskArgs &) {
            set_outer_bucket(7);
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels vector{};
            vector.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId producer = orch.submit_task(vector, args).task_id();
            const TaskId consumer = orch.submit_task_with_resource_deps(vector, args, &producer, 1).task_id();
            ASSERT_TRUE(consumer.is_valid());
            ASSERT_EQ(orch.calendar.resources.size(), 1U);

            GraphTaskArgs boundary;
            const TaskId dependencies[]{producer, consumer};
            boundary.set_dependencies(dependencies, 2);
            const auto graph = orch.graph_begin(0x701, boundary, simpler::hbg::GraphCalendarHint{1, 77, 1});
            ASSERT_TRUE(graph.recording);
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            ASSERT_TRUE(orch.submit_task(vector, args).task_id().is_valid());
            ASSERT_TRUE(orch.graph_end());
            orch.graph_commit();

            MixedKernels cube{};
            cube.aic_kernel_id = 0;
            ASSERT_TRUE(orch.submit_task(cube, args).task_id().is_valid());
        },
        capture_orch_bind,
    };
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
        CalendarPgoMode::Default
    );
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    const auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    const auto cold = cache->outer_training.at(7).plan.lock();
    ASSERT_TRUE(cold);
    EXPECT_EQ(cold->sequence.size(), 3U);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime, 50000, 40000), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    const auto storage = cache->storage;
    const size_t live = storage->live.load();
    const size_t training = storage->training.load();
    const size_t encoded = storage->encoded.load();
    const size_t peak = storage->peak.load();
    feedback(api_);

    // The independent cube task fits alongside the two resource-linked vector tasks.
    const auto plan = cache->outer_calendars.at(7).plan;
    ASSERT_TRUE(plan);
    ASSERT_NE(plan, cold);
    // Publication transfers the contract before the CPU callback releases its training state.
    const size_t moved = simpler::percounter::calendar_storage_bytes(plan->contract);
    ASSERT_GT(moved, 0U);
    const size_t added = storage->encoded.load() - encoded;
    EXPECT_GE(training, moved);
    EXPECT_EQ(storage->peak.load(), std::max(peak, live + added - moved));
    EXPECT_EQ(storage->training.load(), 0U);
    EXPECT_EQ(storage->live.load(), storage->encoded.load());
    ASSERT_EQ(plan->sequence.size(), 2U);
    ASSERT_EQ(plan->graph_slots.size(), 1U);
    EXPECT_EQ(plan->graph_slots.front().shell_task_id, 2);
    EXPECT_EQ(plan->graph_slots.front().before.task_count, 3U);
    EXPECT_EQ(plan->tail.task_count, 0U);
    auto ids = plan->source.row_tasks;
    std::sort(ids.begin(), ids.end());
    EXPECT_EQ(ids, (std::vector<uint32_t>{0, 1, 3}));
    EXPECT_EQ(plan->contract.resources, cold->contract.resources);
    ASSERT_EQ(cache->graph_plans.size(), 1U);
    for (int hit = 0; hit < 3; ++hit) {
        simpler::percounter::CalendarPlanningObserver no_replan;
        ASSERT_EQ(bind(runtime, args), 0);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        EXPECT_EQ(cache->outer_calendars.at(7).plan, plan);
        EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
}

TEST_F(HbgCalendarStorageTest, FeedbackDisabledColdBindsPreserveHotOuterSignature) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    eps_ = {bucketed_ordinary_entry, capture_orch_bind};
    const auto run_bind = [&](uint64_t outer_hash, CalendarFeedbackMode mode, bool complete_feedback = false) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, mode, CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        args.add_scalar(outer_hash);
        ASSERT_EQ(bind(runtime, args), 0);
        auto feedback = runtime.pending_publication().on_execution_complete;
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        if (complete_feedback) {
            ASSERT_TRUE(feedback);
            EXPECT_GT(complete_calendar_sample(runtime), 0U);
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        if (complete_feedback) feedback(api_);
    };

    // 1. Train and publish one hot outer bucket via Synchronous feedback.
    ASSERT_NO_FATAL_FAILURE(run_bind(7, CalendarFeedbackMode::Synchronous, true));
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->outer_calendars.size(), 1u);
    ASSERT_EQ(cache->outer_calendars.count(7u), 1u);
    const auto hot_plan = cache->outer_calendars.at(7u).plan;

    // 2. Execute 130 cold binds with CalendarFeedbackMode::Disabled (standalone prepare).
    //    None of these one-shot outer buckets may be admitted or evict the hot outer entry.
    for (uint64_t i = 0; i < simpler::percounter::CalendarCache::DEFAULT_MAX_OUTER + 2; ++i) {
        ASSERT_NO_FATAL_FAILURE(run_bind(1000 + i, CalendarFeedbackMode::Disabled));
    }
    EXPECT_EQ(cache->outer_calendars.size(), 1u);
    ASSERT_EQ(cache->outer_calendars.count(7u), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7u).plan, hot_plan);

    // 3. Re-binding the hot outer bucket with feedback enabled hits the preserved plan directly.
    ASSERT_NO_FATAL_FAILURE(run_bind(7, CalendarFeedbackMode::Isolated));
    EXPECT_EQ(cache->outer_calendars.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7u).plan, hot_plan);
}
#endif

TEST_F(HbgCalendarStorageTest, StaticOrdinaryCalendarSkipsSampleStorageAndFeedback) {
    int sample_requests = 0;
    auto ops = fake_ops();
    ops.acquire_callable_host_state = [](void *, int32_t, CallableHostStateKind kind, HostCallableStateFactory) {
        EXPECT_EQ(kind, CallableHostStateKind::CalendarCache);
        return std::shared_ptr<void>{};
    };
    ops.submit_calendar_sample = submit_calendar_sample;
    ops.reserve_calendar_sample = [](void *ctx, uint32_t, size_t, void **, std::shared_ptr<void> *) {
        ++*static_cast<int *>(ctx);
        return -1;
    };
    api_ = HostApi(&sample_requests, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated);
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};

    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    const auto *control = calendar_control(runtime);
    ASSERT_NE(control, nullptr);
    EXPECT_EQ(control->calendar_sample_base, 0u);
    EXPECT_EQ(sample_requests, 0);
    EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
}

TEST_F(HbgCalendarStorageTest, SampleReservationFailureLeavesNoRowsAndAllowsRetry) {
    using namespace simpler::percounter;
    CalendarProbe probe;
    auto ops = calendar_ops();
    const auto reserve = ops.reserve_calendar_sample;
    ops.reserve_calendar_sample = [](void *ctx, uint32_t, size_t, void **, std::shared_ptr<void> *) {
        ++static_cast<CalendarProbe *>(ctx)->sample_storage_failures;
        return -1;
    };
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Default
    );
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {bucketed_ordinary_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    for (unsigned attempt = 1; attempt <= 2; ++attempt) {
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_NE(calendar_control(runtime), nullptr);
        EXPECT_EQ(probe.sample_storage_failures, attempt);
        EXPECT_EQ(slot(0).grows, 1);
        EXPECT_EQ(slot(1).grows, 0);
        EXPECT_EQ(calendar_control(runtime)->calendar_sample_base, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
        EXPECT_TRUE(cache->outer_training.empty());
        EXPECT_TRUE(cache->outer_calendars.empty());
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_EQ(complete_calendar_sample(runtime), 0u);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }

    ops.reserve_calendar_sample = reserve;
    for (bool complete : {false, true}) {
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_NE(calendar_control(runtime), nullptr);
        EXPECT_EQ(slot(1).grows, 0);
        const auto base = calendar_control(runtime)->calendar_sample_base;
        ASSERT_NE(base, 0u);
        auto *header = reinterpret_cast<CalendarSampleHeader *>(base);
        EXPECT_EQ(header->complete, 0u);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_GT(complete_calendar_sample(runtime), 0U);
        if (!complete) header->complete = 0;
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
        const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
        EXPECT_TRUE(cache->outer_training.empty());
        EXPECT_EQ(cache->outer_calendars.size(), complete ? 1U : 0U);
    }
}

void prefill_graph_and_changing_ordinary_orch_entry(const ChipTaskArgs &args) {
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const simpler::hbg::GraphCalendarHint hint{1, 42, 1};
    auto graph = orch.graph_begin(0x601, boundary, hint);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs body_task;
    body_task.add_input(graph.params->tensor(0).ref());
    MixedKernels body_kernels{};
    body_kernels.aic_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(body_kernels, body_task).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();

    // Ordinary phase changes task count and scalar value every round.
    const uint64_t round = args.scalar_count() > 0 ? args.scalar(0) : 0;
    set_outer_bucket(round % 3);
    const int ordinary_tasks = static_cast<int>((round % 3) + 1);
    for (int i = 0; i < ordinary_tasks; ++i) {
        CoreTaskArgs ordinary;
        ordinary.add_scalar(round * 10 + static_cast<uint64_t>(i));
        MixedKernels ordinary_kernels{};
        ordinary_kernels.aiv0_kernel_id = 0;
        ASSERT_TRUE(orch.submit_task(ordinary_kernels, ordinary).task_id().is_valid());
    }
}

TEST_F(HbgCalendarStorageTest, DelayedFeedbackSurvivesNextRunReusingTheExecutionImage) {
    using namespace simpler::percounter;
    CalendarProbe probe;
    auto ops = calendar_ops();
    ops.reserve_calendar_sample = nullptr;
    ops.submit_calendar_sample = nullptr;
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
        CalendarPgoMode::Default
    );
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {prefill_graph_and_changing_ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    args.add_scalar(0);
    ASSERT_EQ(bind(runtime, args), 0);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    auto *execution = reinterpret_cast<PercounterControl *>(runtime.dev.scheduler_bootstrap.worker_context_base);
    ASSERT_EQ(complete_calendar_sample(runtime), 2U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_FALSE(runtime.pending_publication().on_execution_complete);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(runtime.dev.scheduler_bootstrap.worker_context_base, reinterpret_cast<uint64_t>(execution));
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
    ASSERT_EQ(cache->outer_training.size(), 1U);
    ASSERT_EQ(cache->graph_training.size(), 1U);
    feedback(api_);
    EXPECT_EQ(cache->outer_calendars.size(), 1U);
    EXPECT_EQ(cache->graph_plans.size(), 1U);
}

TEST_F(HbgCalendarStorageTest, IncompleteGraphDeferDoesNotInvalidateOrdinaryTiming) {
    using namespace simpler::percounter;
    CalendarProbe probe;
    auto ops = calendar_ops();
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Default
    );
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {prefill_graph_and_changing_ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    args.add_scalar(0);
    ASSERT_EQ(bind(runtime, args), 0);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(complete_calendar_sample(runtime), 2U);
    const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
    const auto plan = cache->outer_training.at(0).plan.lock();
    ASSERT_TRUE(plan);
    ASSERT_EQ(plan->sequence.front().invocation, 0);
    auto *control = reinterpret_cast<PercounterControl *>(runtime.dev.scheduler_bootstrap.worker_context_base);
    auto *graph_timing =
        reinterpret_cast<CalendarTiming *>(control->calendar_sample_base + sizeof(CalendarSampleHeader));
    graph_timing->defer_register = graph_timing->end;
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    feedback(api_);
    EXPECT_EQ(cache->outer_calendars.size(), 1U);
    EXPECT_TRUE(cache->graph_plans.empty());
    EXPECT_TRUE(cache->graph_training.empty());
    ASSERT_EQ(bind(runtime, args), 0);
    feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(complete_calendar_sample(runtime), 1U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    feedback(api_);
    EXPECT_EQ(cache->graph_plans.size(), 1U);
}

const uint8_t *calendar_image_bytes(const Runtime &runtime, const simpler::percounter::PercounterControl *control) {
    const uint64_t address = runtime.dev.scheduler_bootstrap.worker_context_base + control->calendar_offset;
    for (const auto &region : runtime.pending_publication().prerequisites) {
        const uint64_t base = reinterpret_cast<uint64_t>(region.device_target);
        if (address < base || address - base > region.bytes ||
            sizeof(simpler::percounter::CalendarHeader) > region.bytes - (address - base))
            continue;
        return static_cast<const uint8_t *>(region.source) + (address - base);
    }
    return nullptr;
}

TEST_F(HbgCalendarStorageTest, GraphOnlyPgoCachesOuterPlansAndSamplesOnlyGraphMisses) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, CalendarFeedbackMode::Isolated,
        CalendarPgoMode::GraphOnly
    );
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {prefill_graph_and_changing_ordinary_orch_entry, capture_orch_bind};

    // Round 1: Graph bucket is cold, so it samples and trains; the outer plan is cached immediately.
    {
        ChipStorageTaskArgs args;
        args.add_scalar(0);
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(probe.sample_requests, 1);
        EXPECT_NE(control->calendar_sample_base, 0U);
        ASSERT_TRUE(runtime.pending_publication().on_execution_complete);
        auto feedback = runtime.pending_publication().on_execution_complete;
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_NE(header.sample_bytes, 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

        // Simulate device completion of the sampled Graph rows and finish PGO training.
        EXPECT_EQ(complete_calendar_sample(runtime), 1U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }

    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    EXPECT_EQ(cache->graph_plans.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.size(), 1u);

    // Three outer topologies share one trained Graph bucket.
    for (uint64_t round = 1; round <= 20; ++round) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            CalendarFeedbackMode::Isolated, CalendarPgoMode::GraphOnly
        );
        ChipStorageTaskArgs args;
        args.add_scalar(round);
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(probe.sample_requests, 1);
        EXPECT_EQ(control->calendar_sample_base, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_bytes, 0u);
        const auto *lanes = reinterpret_cast<const simpler::percounter::CalendarLane *>(image + header.lanes_offset);
        bool saw_plain_active_lane = false;
        for (uint32_t w = 0; w < header.worker_count; ++w) {
            EXPECT_EQ(lanes[w].diagnostics_offset, 0u);
            if (lanes[w].row_count != 0) {
                EXPECT_NE(lanes[w].flags & simpler::percounter::CALENDAR_LANE_PLAIN_CALLS, 0u);
                saw_plain_active_lane = true;
            }
        }
        EXPECT_TRUE(saw_plain_active_lane);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }

    EXPECT_EQ(cache->graph_plans.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.size(), 3u);
}

TEST_F(HbgCalendarStorageTest, EmptyInvocationBypassesBothCalendars) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    auto cache = std::make_shared<simpler::percounter::CalendarCache>();
    auto warm = std::make_shared<simpler::percounter::OuterCalendarPlan>();
    cache->publish_outer(2, {warm});
    probe.cache = cache;

    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {bucketed_empty_entry, capture_orch_bind};

    for (CalendarPgoMode mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly, CalendarPgoMode::Disabled}) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            CalendarFeedbackMode::Isolated, mode
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        ASSERT_EQ(cache->outer_calendars.size(), 1u);
        EXPECT_EQ(cache->outer_calendars.at(2).plan, warm);
        EXPECT_TRUE(cache->graph_plans.empty());
    }
}

TEST_F(HbgCalendarStorageTest, EmptyInvocationPreservesPublishedOuterPlanAndRows) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    auto cache = std::make_shared<simpler::percounter::CalendarCache>();
    cache->outer_calendars.set_max_entries(1);
    probe.cache = cache;
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);

    const auto submit = [&](TestOrchEntryFunc entry, uint64_t bucket, bool sample) {
        eps_ = {entry, capture_orch_bind};
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        args.add_scalar(bucket);
        ASSERT_EQ(bind(runtime, args), 0);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_EQ(static_cast<bool>(feedback), sample);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_base != 0, sample);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        if (sample) ASSERT_GT(complete_calendar_sample(runtime), 0u);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        if (feedback) feedback(api_);
    };
    ASSERT_NO_FATAL_FAILURE(submit(bucketed_ordinary_entry, 7, true));

    ASSERT_NO_FATAL_FAILURE(submit(bucketed_ordinary_entry, 7, false));
    const auto plan = cache->outer_calendars.at(7).plan;
    ASSERT_FALSE(plan->source.rows.empty());
    ASSERT_NO_FATAL_FAILURE(submit(bucketed_empty_entry, 8, false));
    ASSERT_EQ(cache->outer_calendars.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7).plan, plan);

    ASSERT_NO_FATAL_FAILURE(submit(bucketed_ordinary_entry, 7, false));
    EXPECT_EQ(cache->outer_calendars.at(7).plan, plan);
}

void parameterized_graph_two_task_orch_entry(const ChipTaskArgs & /*args*/) {
    set_outer_bucket(7);
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const simpler::hbg::GraphCalendarHint hint{2, 77, 1};
    auto graph = orch.graph_begin(0x701, boundary, hint);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));

    CoreTaskArgs producer;
    producer.add_input(graph.params->tensor(0).ref());
    producer.add_scalar(11);
    MixedKernels prod_kernels{};
    prod_kernels.aic_kernel_id = 0;
    const TaskId prod_id = orch.submit_task(prod_kernels, producer).task_id();
    ASSERT_TRUE(prod_id.is_valid());

    CoreTaskArgs consumer;
    consumer.add_input(graph.params->tensor(0).ref());
    consumer.add_scalar(22);
    consumer.set_dependencies(&prod_id, 1);
    MixedKernels cons_kernels{};
    cons_kernels.aiv0_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(cons_kernels, consumer).task_id().is_valid());

    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

TEST_F(HbgCalendarStorageTest, ParameterizedGraphCalendarRebindsDeviceBaseAndNotifications) {
    struct Probe {
        std::shared_ptr<void> cache;
        std::shared_ptr<void> structures;
        uint64_t notify_base{0x50000000ULL};
        uint32_t storage_slot{0};
        void *last_device_base{nullptr};
        void *last_host_base{nullptr};
        std::vector<uint64_t> last_notifications;
    } probe;
    auto ops = fake_ops();
    ops.acquire_callable_host_state = [](void *ctx, int32_t, CallableHostStateKind kind,
                                         HostCallableStateFactory factory) {
        auto &p = *static_cast<Probe *>(ctx);
        auto &slot = kind == CallableHostStateKind::GraphConfigStructures ? p.structures : p.cache;
        if (!slot) slot = factory();
        return slot;
    };
    ops.acquire_scheduler_state_storage = [](void *ctx, uint32_t slot, size_t bytes, size_t alignment, void **dev,
                                             void **host, SchedulerStorageKind kind) -> int {
        auto &p = *static_cast<Probe *>(ctx);
        const uint32_t target_slot = kind == SchedulerStorageKind::Execution ? p.storage_slot : slot;
        const int rc = fake_acquire_scheduler_state_storage(ctx, target_slot, bytes, alignment, dev, host, kind);
        if (rc == 0 && kind == SchedulerStorageKind::Execution) {
            p.last_device_base = *dev;
            p.last_host_base = *host;
        }
        return rc;
    };
    ops.reserve_calendar_sample = allocate_calendar_sample;
    ops.submit_calendar_sample = submit_calendar_sample;
    ops.acquire_scheduler_notifications = [](void *ctx, uint32_t, SchedulerNotificationPurpose purpose, size_t count,
                                             SchedulerDoneNotifications *out) -> int {
        auto &p = *static_cast<Probe *>(ctx);
        const int rc = scheduler_test::acquire_notifications(purpose, count, out);
        if (rc != 0) return rc;
        auto mapping = std::make_shared<std::vector<uint64_t>>(count);
        for (size_t i = 0; i < mapping->size(); ++i)
            (*mapping)[i] = p.notify_base + static_cast<uint64_t>(i) * 0x40ULL;
        out->mapping = std::move(mapping);
        p.last_notifications = out->addresses();
        return 0;
    };

    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, CalendarFeedbackMode::Isolated,
        CalendarPgoMode::Default
    );
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    eps_ = {parameterized_graph_two_task_orch_entry, capture_orch_bind};

    // The execution image uses separate Host staging and Device storage.
    {
        probe.storage_slot = 0;
        probe.notify_base = 0x50000000ULL;
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_NE(probe.last_device_base, nullptr);
        ASSERT_NE(probe.last_host_base, nullptr);
        ASSERT_NE(probe.last_device_base, probe.last_host_base);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        ASSERT_TRUE(runtime.pending_publication().on_execution_complete);
        auto feedback = runtime.pending_publication().on_execution_complete;
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        ASSERT_NE(header.sample_bytes, 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

        ASSERT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }

    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->graph_plans.size(), 1u);
    ASSERT_EQ(cache->outer_calendars.count(7), 1u);

    // Two device slots borrow the same local body with independent argument ranges and notification leases.
    struct BoundSnapshot {
        uint64_t device_base{0};
        uint64_t host_base{0};
        uint64_t progress_notify{0};
        std::vector<uint64_t> replica_bases;
        std::vector<simpler::percounter::CalendarWait> waits;
        std::vector<uint32_t> inline_wait_offsets;
        std::vector<uint64_t> lease_notifications;
    };
    BoundSnapshot snapshots[2];
    using namespace simpler::percounter;
    const auto retained = cache->graph_plans.at({1, 77}).plan;
    HostGraphTemplate body;
    body.tasks.resize(2);
    const GraphInvocationInput invocation{0, 0};
    CalendarImage reference;
    ASSERT_TRUE(assemble_calendar(
        {{&retained->source, &retained->body, 0}}, {&body, 1, &invocation, 1}, 1,
        retained->source.workers / PLATFORM_CORES_PER_BLOCKDIM, &reference
    ));
    const auto *reference_image = &reference;
    constexpr uint64_t kCalendarAlignment = 128;
    constexpr uint64_t copy_bytes = sizeof(simpler::hbg::Tensor) + 64;
    constexpr uint64_t kSingleTensorReplicaBytes = (simpler::percounter::CALENDAR_DISPATCH_REPLICAS - 1) * copy_bytes;
    for (int round = 0; round < 2; ++round) {
        probe.storage_slot = static_cast<uint32_t>(round + 2);
        probe.notify_base = round == 0 ? 0x60000000ULL : 0x70000000ULL;
        // Both registrations expose kernel id 0 to the same cached Graph plan.
        const auto *objects = object_table_ + round;
        runtime.set_host_callable_table(objects, 1, nullptr);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_NE(probe.last_device_base, nullptr);
        ASSERT_NE(probe.last_host_base, nullptr);
        ASSERT_NE(probe.last_device_base, probe.last_host_base);

        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        const uint64_t control_calendar_offset = control->calendar_offset;
        const uint64_t control_image_bytes = control->image_bytes;
        ASSERT_EQ(control->args_dump_offset, 0u);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, retained);

        auto &snap = snapshots[round];
        snap.device_base = reinterpret_cast<uint64_t>(probe.last_device_base);
        snap.host_base = reinterpret_cast<uint64_t>(probe.last_host_base);
        ASSERT_NE(snap.device_base, snap.host_base);
        ASSERT_GE(runtime.dev.scheduler_bootstrap.worker_context_base, snap.device_base);
        const uint64_t control_offset = runtime.dev.scheduler_bootstrap.worker_context_base - snap.device_base;
        const uint64_t calendar_offset = control_offset + control_calendar_offset;
        snap.lease_notifications = probe.last_notifications;

        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

        const uint8_t *dev_calendar = reinterpret_cast<const uint8_t *>(snap.device_base + calendar_offset);
        simpler::percounter::CalendarHeader dev_hdr{};
        std::memcpy(&dev_hdr, dev_calendar, sizeof(dev_hdr));
        const auto cached_hdr = reference_image->load<simpler::percounter::CalendarHeader>(0);
        EXPECT_EQ(cached_hdr.progress_notify, 0ULL);

        snap.progress_notify = dev_hdr.progress_notify;
        EXPECT_EQ(
            snap.progress_notify,
            snap.lease_notifications.at(1 + reference_image->completion.slot_count + reference_image->fanin_slot_count)
        );

        // The Host publishes one private argument interval, not a per-task address table.
        ASSERT_EQ(reference.task_count, 3u);
        ASSERT_EQ(reference.completion.tasks.size(), 1u);
        const uint64_t calendar_end = calendar_offset + dev_hdr.execution_bytes;
        const uint64_t expected_copies_begin = (calendar_end + kCalendarAlignment - 1) & ~(kCalendarAlignment - 1);
        EXPECT_EQ(control_image_bytes, expected_copies_begin + 2u * kSingleTensorReplicaBytes - control_offset);
        auto *base = const_cast<uint8_t *>(dev_calendar);
        const auto &h = *reinterpret_cast<const CalendarHeader *>(base);
        const auto &instance = calendar_graph_binding(h, 0);
        EXPECT_EQ(instance.argument_base, snap.device_base + expected_copies_begin);
        EXPECT_EQ(instance.argument_bytes, 2 * kSingleTensorReplicaBytes);
        EXPECT_EQ(reference.load<CalendarGraphBinding>(cached_hdr.patch_offset).argument_base, 0u);
        ASSERT_EQ(instance.task_count, 2u);
        ASSERT_GE(instance.bindings, h.source_bytes);
        ASSERT_GE(instance.auxiliary, h.source_bytes);
        auto *dev_control = reinterpret_cast<PercounterControl *>(snap.device_base + control_offset);
        ASSERT_EQ(dev_control->graph_templates_bytes, sizeof(PercounterGraphTemplate) + 2 * sizeof(uint64_t));
        const auto *record = region_at<PercounterGraphTemplate>(dev_control, dev_control->graph_templates_offset);
        ASSERT_EQ(record->entry_count, 2U);
        const auto *entries = reinterpret_cast<const uint64_t *>(record + 1);
        auto *counters = reinterpret_cast<PercounterCounter *>(
            reinterpret_cast<uint8_t *>(dev_control) + dev_control->counters_offset
        );
        std::fill_n(counters + 1, 2, PercounterCounter{});
        const std::vector<uint32_t> zero(h.completion_slots);
        CalendarGraphWriter writer{h, instance, base, counters + 1, 1, zero.data()};
        for (uint32_t local = 0; local < 2; ++local) {
            auto replica = instance.argument_base + local * kSingleTensorReplicaBytes;
            ASSERT_TRUE(writer.write_task(
                local, 0, 0, replica + sizeof(simpler::hbg::Tensor), {0, 64, sizeof(simpler::hbg::Tensor)},
                [&](uint32_t, uint32_t &, uint64_t &entry) {
                    entry = entries[local];
                    return true;
                }
            ));
            const auto &task = writer.task(local);
            for (auto index : task.bindings) {
                if (index == UINT32_MAX) continue;
                auto off = instance.bindings + index * sizeof(CalendarDispatch);
                const auto &dispatch = *reinterpret_cast<const CalendarDispatch *>(base + off);
                EXPECT_EQ(dispatch.kernel_entry, round == 0 ? 0x1000U : 0x2000U);
                for (uint32_t rep = 1; rep < CALENDAR_DISPATCH_REPLICAS; ++rep) {
                    const auto &copy = *reinterpret_cast<const CalendarDispatch *>(base + off + rep * h.replica_stride);
                    EXPECT_EQ(copy.kernel_entry, dispatch.kernel_entry);
                    EXPECT_EQ(copy.args_address, replica + (rep - 1) * copy_bytes + sizeof(simpler::hbg::Tensor));
                    if (rep == 1) snap.replica_bases.push_back(copy.args_address - sizeof(simpler::hbg::Tensor));
                    if (task.inline_wait) EXPECT_EQ(copy.waits_offset, dispatch.waits_offset + rep * h.replica_stride);
                }
                if (task.inline_wait) {
                    snap.inline_wait_offsets.push_back(dispatch.waits_offset);
                    EXPECT_EQ(
                        dispatch.inline_wait.read_cmd,
                        snap.lease_notifications.at(1 + writer.task(0).slot) | CALENDAR_WAIT_NOTIFY
                    );
                    EXPECT_EQ(dispatch.inline_wait.target, writer.task(0).target);
                    snap.waits.push_back(dispatch.inline_wait);
                }
            }
        }
        ASSERT_EQ(snap.replica_bases.size(), 2u);
        EXPECT_EQ(snap.replica_bases[1] - snap.replica_bases[0], kSingleTensorReplicaBytes);

        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }

    ASSERT_NE(snapshots[0].device_base, snapshots[1].device_base);
    ASSERT_NE(snapshots[0].progress_notify, snapshots[1].progress_notify);
    ASSERT_EQ(snapshots[0].replica_bases.size(), 2u);
    ASSERT_EQ(snapshots[1].replica_bases.size(), 2u);
    for (size_t i = 0; i < snapshots[0].replica_bases.size(); ++i) {
        EXPECT_NE(snapshots[0].replica_bases[i], snapshots[1].replica_bases[i]);
        EXPECT_EQ(
            snapshots[0].replica_bases[i] - snapshots[0].device_base,
            snapshots[1].replica_bases[i] - snapshots[1].device_base
        );
    }
    ASSERT_FALSE(snapshots[0].waits.empty());
    ASSERT_EQ(snapshots[0].waits.size(), snapshots[1].waits.size());
    for (size_t i = 0; i < snapshots[0].waits.size(); ++i) {
        EXPECT_NE(snapshots[0].waits[i].read_cmd, snapshots[1].waits[i].read_cmd);
        EXPECT_EQ(snapshots[0].waits[i].target, snapshots[1].waits[i].target);
    }
    EXPECT_FALSE(snapshots[0].inline_wait_offsets.empty());
}

TEST_F(HbgCalendarStorageTest, DisabledPgoPublishesBothPlansForDefaultWithoutSampling) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {prefill_graph_and_changing_ordinary_orch_entry, capture_orch_bind};

    const auto run = [&](CalendarPgoMode mode) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            CalendarFeedbackMode::Isolated, mode
        );
        ChipStorageTaskArgs args;
        args.add_scalar(0);
        ASSERT_EQ(bind(runtime, args), 0);
        EXPECT_EQ(probe.sample_requests, 0u);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_base, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_bytes, 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    };

    ASSERT_NO_FATAL_FAILURE(run(CalendarPgoMode::Disabled));
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_TRUE(cache);
    const auto outer = cache->outer_calendars.at(0).plan;
    const auto graph = cache->graph_plans.at({1, 42}).plan;

    for (auto mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly, CalendarPgoMode::Disabled}) {
        ASSERT_NO_FATAL_FAILURE(run(mode));
        EXPECT_EQ(cache->outer_calendars.at(0).plan, outer);
        EXPECT_EQ(cache->graph_plans.at({1, 42}).plan, graph);
    }
}

void single_graph_range_cache_orch_entry(const ChipTaskArgs &) {
    set_outer_bucket(77);
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const simpler::hbg::GraphCalendarHint hint{1, 77, 1};
    auto graph = orch.graph_begin(0x701, boundary, hint);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs body_task;
    body_task.add_input(graph.params->tensor(0).ref());
    MixedKernels body_kernels{};
    body_kernels.aic_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(body_kernels, body_task).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

void second_graph_range_cache_orch_entry(const ChipTaskArgs &) {
    set_outer_bucket(88);
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const simpler::hbg::GraphCalendarHint hint{1, 88, 1};
    auto graph = orch.graph_begin(0x702, boundary, hint);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs body_task;
    body_task.add_input(graph.params->tensor(0).ref());
    MixedKernels body_kernels{};
    body_kernels.aic_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(body_kernels, body_task).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

TEST_F(HbgCalendarStorageTest, FeedbackDisabledLeavesColdGraphUnpublishedButHitsPublishedPlans) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};

    for (int attempt = 0; attempt < 3; ++attempt) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Disabled,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);

    EXPECT_TRUE(cache->graph_plans.empty());
    EXPECT_TRUE(cache->outer_calendars.empty());

    // 2. Train once under Synchronous feedback so the Graph plan is published.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        ASSERT_TRUE(runtime.pending_publication().on_execution_complete);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }
    ASSERT_FALSE(cache->graph_plans.empty());
    ASSERT_FALSE(cache->outer_calendars.empty());
    const auto cached_entry = cache->graph_plans.at({1, 77}).plan;
    for (int pass = 0; pass < 2; ++pass) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Disabled,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, cached_entry);
    }
}

TEST_F(HbgCalendarStorageTest, FailedBackgroundSampleStorageRetriesDoNotEvictWarmGraph) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};

    // 1. Train once under Synchronous feedback so single_graph_range_cache_orch_entry publishes a plan.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);

    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    const auto warm_entry = cache->graph_plans.at({1, 77}).plan;

    // Roll back each cold reservation without evicting the independent warm plan.
    ops.reserve_calendar_sample = [](void *ctx, uint32_t, size_t, void **, std::shared_ptr<void> *) {
        ++static_cast<CalendarProbe *>(ctx)->sample_storage_failures;
        return -1;
    };
    eps_ = {second_graph_range_cache_orch_entry, capture_orch_bind};
    for (int attempt = 0; attempt < 10; ++attempt) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
    }
    EXPECT_EQ(probe.sample_storage_failures, 10U);

    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
    }
}

void five_aiv_graph_range_cache_orch_entry(const ChipTaskArgs &) {
    set_outer_bucket(91);
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    GraphTaskArgs boundary;
    auto input = simpler::hbg::make_tensor_external(data, shape, 1);
    boundary.add_input(input);
    const simpler::hbg::GraphCalendarHint hint{2, 91, 2};
    auto graph = orch.graph_begin(0x711, boundary, hint);
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    MixedKernels body_kernels{};
    body_kernels.aiv0_kernel_id = 0;
    for (int i = 0; i < 5; ++i) {
        CoreTaskArgs body_task;
        body_task.add_input(graph.params->tensor(0).ref());
        ASSERT_TRUE(orch.submit_task(body_kernels, body_task).task_id().is_valid());
    }
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
}

TEST_F(HbgCalendarStorageTest, ConcurrentReuseBindDoesNotRetainRolledBackOrReplacedTrainingPlan) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    Runtime runtime;
    init_runtime(runtime, 2);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);

    // Keep one independent Graph resident across training rollback and replacement.
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    const auto warm_entry = cache->graph_plans.at({1, 77}).plan;

    probe.sample_requests = 0;
    // 2. Subtest A (rollback): Bind A starts background training for P1; Bind B
    // hits the real REUSE path in state.h and completes; Bind A then rolls back.
    eps_ = {five_aiv_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(probe.sample_requests, 1U);
        auto feedback_a = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback_a);
        ASSERT_EQ(cache->graph_training.size(), 1U);
        const std::weak_ptr<const simpler::percounter::GraphCalendarPlan> p1_weak =
            cache->graph_training.begin()->second.plan;
        ASSERT_FALSE(p1_weak.expired());
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        // Concurrent Bind B hits REUSE on in-flight P1 while feedback_a is pending.
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ASSERT_EQ(bind(runtime, args), 0);
        EXPECT_EQ(probe.sample_requests, 1U);
        const auto *control_b = calendar_control(runtime);
        ASSERT_NE(control_b, nullptr);
        EXPECT_EQ(control_b->calendar_sample_base, 0U);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);

        // Roll back Bind A by dropping its pending completion callback.
        feedback_a = nullptr;
        EXPECT_TRUE(p1_weak.expired());
        EXPECT_TRUE(cache->graph_training.empty());
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
    }

    // 3. Subtest B (replace with faster P2): Bind A starts background training for P1;
    // Bind B hits REUSE and completes; Bind A finishes and publishes P2 != P1.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(probe.sample_requests, 2U);
        const auto *control_a = calendar_control(runtime);
        ASSERT_NE(control_a, nullptr);
        const uint64_t sample_base_a = control_a->calendar_sample_base;
        EXPECT_NE(control_a->calendar_sample_base, 0U);
        auto feedback_a = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback_a);
        ASSERT_EQ(cache->graph_training.size(), 1U);
        const auto training_key = cache->graph_training.begin()->first;
        const std::weak_ptr<const simpler::percounter::GraphCalendarPlan> p1_weak =
            cache->graph_training.begin()->second.plan;
        const auto *p1_raw = p1_weak.lock().get();
        ASSERT_NE(p1_raw, nullptr);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        // Complete Bind A's background sample with the second row on the 2-row lane
        // taking 5000 cycles so training publishes a faster replacement plan P2 != P1.
        auto *dev_image_a = reinterpret_cast<uint8_t *>(
            runtime.dev.scheduler_bootstrap.worker_context_base + control_a->calendar_offset
        );
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, dev_image_a, sizeof(header));
        const auto ranges = simpler::percounter::test_lane_slices(dev_image_a, header);
        for (uint32_t i = 0; i < ranges.size(); ++i) {
            if (ranges[i].sample_offset == 0) continue;
            auto *timings =
                reinterpret_cast<simpler::percounter::CalendarTiming *>(sample_base_a + ranges[i].sample_offset);
            for (uint32_t r = 0; r < ranges[i].row_count; ++r) {
                const uint64_t duration = (ranges[i].row_count == 2 && r == 1) ? 5000U : 100U;
                timings[r].start = 100 + r * 120;
                timings[r].end = timings[r].start + duration;
            }
        }
        reinterpret_cast<simpler::percounter::CalendarSampleHeader *>(sample_base_a)->complete = 1;
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        // Concurrent Bind B hits REUSE on in-flight P1 while feedback_a is pending.
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ASSERT_EQ(bind(runtime, args), 0);
        EXPECT_EQ(probe.sample_requests, 2U);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);

        feedback_a(api_);
        feedback_a = nullptr;

        ASSERT_EQ(cache->graph_plans.count(training_key), 1U);
        EXPECT_NE(cache->graph_plans.at(training_key).plan.get(), p1_raw);
        EXPECT_TRUE(p1_weak.expired());
        EXPECT_TRUE(cache->graph_training.empty());
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
    }

    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        EXPECT_EQ(cache->graph_plans.at({1, 77}).plan, warm_entry);
    }
}

struct IsolatedBindBank {
    std::unordered_set<void *> live;
    void *retained_addr{nullptr};
    size_t retained_size{0};
    std::vector<uint8_t> gm_heap;
    std::vector<uint8_t> runtime_arena;
    std::vector<uint8_t> sm_mirror;
    std::vector<uint8_t> image_staging;
    std::vector<uint8_t> graph_staging;
    size_t graph_image_offset{0};
    size_t graph_image_bytes{0};
    std::array<FakeHostApi::SchedulerStateSlot, 4> scheduler_slots{};
    std::array<FakeHostApi::SchedulerStateSlot, 4> scheduler_profiles{};
    simpler::dfx::HostPhaseRecordStore phase_records;
    std::shared_ptr<void> cache;
    std::shared_ptr<void> structures;
    std::shared_ptr<void> prepare_plan;
    uint64_t notify_base{0x51000000ULL};
    std::vector<uint64_t> last_notifications;
    void *last_device_base{nullptr};
    void *last_host_base{nullptr};
    std::function<int(size_t, SchedulerDoneNotifications *)> on_notify_acquire;

    ~IsolatedBindBank() {
        for (void *p : live)
            std::free(p);
        live.clear();
    }

    static void *align_ptr(void *p, size_t alignment) {
        const auto raw = reinterpret_cast<uintptr_t>(p);
        return reinterpret_cast<void *>((raw + alignment - 1) & ~(alignment - 1));
    }

    static void *device_malloc_cb(void *ctx, size_t size) {
        auto &b = *static_cast<IsolatedBindBank *>(ctx);
        void *p = std::malloc(std::max<size_t>(size, 1));
        if (p != nullptr) b.live.insert(p);
        return p;
    }

    static void device_free_cb(void *ctx, void *p) {
        if (p == nullptr) return;
        auto &b = *static_cast<IsolatedBindBank *>(ctx);
        b.live.erase(p);
        std::free(p);
    }

    static HostApiOps make_ops() {
        HostApiOps r{};
        r.device_malloc = device_malloc_cb;
        r.device_free = device_free_cb;
        r.copy_to_device = [](void *, void *dev, const void *host, size_t n) {
            std::memcpy(dev, host, n);
            return 0;
        };
        r.copy_from_device = [](void *, void *host, const void *dev, size_t n) {
            std::memcpy(host, dev, n);
            return 0;
        };
        r.get_retained_temp_buffer = [](void *ctx, uint32_t, void **addr, size_t *size) {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (addr != nullptr) *addr = b.retained_addr;
            if (size != nullptr) *size = b.retained_size;
        };
        r.acquire_retained_temp = [](void *ctx, uint32_t, size_t bytes, void **addr_out, size_t *size_out) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (bytes == 0 || bytes <= b.retained_size) {
                if (addr_out != nullptr) *addr_out = b.retained_addr;
                if (size_out != nullptr) *size_out = b.retained_size;
                return 0;
            }
            if (b.retained_addr != nullptr) device_free_cb(ctx, b.retained_addr);
            void *grown = device_malloc_cb(ctx, bytes);
            b.retained_addr = grown;
            b.retained_size = grown == nullptr ? 0 : bytes;
            if (addr_out != nullptr) *addr_out = b.retained_addr;
            if (size_out != nullptr) *size_out = b.retained_size;
            return grown == nullptr ? -1 : 0;
        };
        r.setup_static_arena = [](void *ctx, uint32_t, RegionBanks, size_t heap, size_t, size_t arena) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            b.gm_heap.assign(std::max<size_t>(heap, kAlign) + kAlign, 0);
            b.runtime_arena.assign(std::max<size_t>(arena, kAlign) + kAlign, 0);
            return 0;
        };
        r.acquire_pooled_gm_heap = [](void *ctx, uint32_t, uint32_t) -> void * {
            return aligned_in(static_cast<IsolatedBindBank *>(ctx)->gm_heap);
        };
        r.acquire_pooled_runtime_arena = [](void *ctx, uint32_t) -> void * {
            return aligned_in(static_cast<IsolatedBindBank *>(ctx)->runtime_arena);
        };
        r.acquire_sm_mirror = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **out) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            b.sm_mirror.assign(bytes + alignment, 0);
            *out = align_ptr(b.sm_mirror.data(), alignment);
            return 0;
        };
        r.acquire_run_image_staging = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **out,
                                         size_t) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (b.image_staging.size() < bytes + alignment) b.image_staging.assign(bytes + alignment, 0);
            *out = align_ptr(b.image_staging.data(), alignment);
            return 0;
        };
        r.acquire_graph_staging = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **stage) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (bytes > b.graph_image_bytes) {
                std::vector<uint8_t> staging(bytes + alignment, 0);
                void *new_base = align_ptr(staging.data(), alignment);
                if (b.graph_image_bytes != 0) {
                    std::memcpy(new_base, b.graph_staging.data() + b.graph_image_offset, b.graph_image_bytes);
                }
                b.graph_image_offset = static_cast<uint8_t *>(new_base) - staging.data();
                b.graph_staging = std::move(staging);
                b.graph_image_bytes = bytes;
            }
            *stage = b.graph_staging.data() + b.graph_image_offset;
            return 0;
        };
        r.get_graph_staging = [](void *ctx, uint32_t, void **addr, size_t *size) {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (addr != nullptr) {
                *addr = b.graph_image_bytes == 0 ? nullptr : b.graph_staging.data() + b.graph_image_offset;
            }
            if (size != nullptr) *size = b.graph_image_bytes;
        };
        r.publish_graph_section = [](void *, uint32_t, const void *, size_t, uint32_t *source_out,
                                     uint64_t *base_out) -> int {
            if (source_out != nullptr) *source_out = static_cast<uint32_t>(GraphSectionSource::LaunchEnvelope);
            if (base_out != nullptr) *base_out = 0;
            return 0;
        };
        r.acquire_scheduler_state_storage = [](void *ctx, uint32_t slot, size_t bytes, size_t alignment,
                                               void **device_out, void **host_out, SchedulerStorageKind kind) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            *device_out = nullptr;
            *host_out = nullptr;
            if (slot >= b.scheduler_slots.size() || bytes == 0 || alignment == 0) return -1;
            auto &entry =
                kind == SchedulerStorageKind::Profiling ? b.scheduler_profiles[slot] : b.scheduler_slots[slot];
            if (entry.device == nullptr || entry.capacity < bytes) {
                void *grown = device_malloc_cb(ctx, bytes + alignment - 1);
                if (grown == nullptr) return -1;
                if (entry.device != nullptr) device_free_cb(ctx, entry.device);
                entry.device = grown;
                entry.host.assign(bytes + alignment - 1, 0);
                entry.capacity = bytes;
                ++entry.grows;
            }
            entry.device_published = align_ptr(entry.device, alignment);
            *device_out = entry.device_published;
            *host_out = align_ptr(entry.host.data(), alignment);
            if (kind == SchedulerStorageKind::Execution) {
                b.last_device_base = *device_out;
                b.last_host_base = *host_out;
            }
            return 0;
        };
        r.reserve_calendar_sample = allocate_calendar_sample;
        r.submit_calendar_sample = submit_calendar_sample;
        r.acquire_scheduler_notifications = [](void *ctx, uint32_t, SchedulerNotificationPurpose purpose, size_t count,
                                               SchedulerDoneNotifications *out) -> int {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            if (b.on_notify_acquire) {
                const int rc = b.on_notify_acquire(count, out);
                if (rc != 0) return rc;
            } else {
                const int rc = scheduler_test::acquire_notifications(purpose, count, out);
                if (rc != 0) return rc;
            }
            auto mapping = std::make_shared<std::vector<uint64_t>>(count);
            for (size_t i = 0; i < mapping->size(); ++i)
                (*mapping)[i] = b.notify_base + static_cast<uint64_t>(i) * 0x40ULL;
            out->mapping = std::move(mapping);
            b.last_notifications = out->addresses();
            return 0;
        };
        r.acquire_callable_host_state = [](void *ctx, int32_t, CallableHostStateKind kind,
                                           HostCallableStateFactory factory) {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            auto &slot = kind == CallableHostStateKind::GraphConfigStructures ? b.structures : b.cache;
            if (!slot) slot = factory();
            return slot;
        };
        r.host_phase_pool_arm = [](void *ctx, uint32_t, int) -> void * {
            auto &b = *static_cast<IsolatedBindBank *>(ctx);
            return b.prepare_plan ? b.phase_records.resume() : b.phase_records.arm(true);
        };
        r.host_phase_pool_finish = [](void *ctx, uint32_t, uint64_t tasks, uint64_t invocation) {
            static_cast<IsolatedBindBank *>(ctx)->phase_records.finish(tasks, invocation);
        };
        r.declare_caller_device_writes = [](void *, uint64_t, const CallerBufferSpan *, uint32_t) {
            return 0;
        };
        r.caller_device_span_written_by_other_run = [](void *, uint64_t, uint64_t, uint64_t) {
            return 0;
        };
        r.get_prepare_plan = [](void *ctx, uint32_t) {
            return static_cast<IsolatedBindBank *>(ctx)->prepare_plan;
        };
        r.set_prepare_plan = [](void *, uint32_t, std::shared_ptr<void>) {};
        return r;
    }
};

thread_local OrchContext *tl_overlap_orch_ctx = nullptr;
thread_local int tl_overlap_variant = 0;

void overlap_orch_bind(OrchContext *ctx) { tl_overlap_orch_ctx = ctx; }

void overlap_orch_entry(const ChipTaskArgs &) {
    tl_overlap_orch_ctx->ops->set_outer_calendar_hash(tl_overlap_orch_ctx, tl_overlap_variant * 0x101ULL);
    auto &orch = *tl_overlap_orch_ctx->orchestrator;
    const uint32_t shape[]{16};
    const TensorCreateInfo out_info(shape, 1, DataType::UINT32);
    MixedKernels aic{};
    aic.aic_kernel_id = 0;
    MixedKernels aiv{};
    aiv.aiv0_kernel_id = 0;

    if (tl_overlap_variant == 1) {
        // 4 tasks, 1 sink {3}: task 1 has an inline wait on task 0; task 3 has external waits on tasks 1 and 2.
        CoreTaskArgs t0_args;
        t0_args.add_output(out_info);
        t0_args.add_scalar(0x1110ULL);
        const auto t0 = orch.submit_task(aic, t0_args);
        ASSERT_TRUE(t0.task_id().is_valid());

        CoreTaskArgs t1_args;
        t1_args.add_input(t0.get_ref(0));
        t1_args.add_output(out_info);
        t1_args.add_scalar(0x1111ULL);
        const auto t1 = orch.submit_task(aiv, t1_args);
        ASSERT_TRUE(t1.task_id().is_valid());

        CoreTaskArgs t2_args;
        t2_args.add_output(out_info);
        t2_args.add_scalar(0x1112ULL);
        const auto t2 = orch.submit_task(aiv, t2_args);
        ASSERT_TRUE(t2.task_id().is_valid());

        CoreTaskArgs t3_args;
        t3_args.add_input(t1.get_ref(0));
        t3_args.add_input(t2.get_ref(0));
        t3_args.add_output(out_info);
        t3_args.add_scalar(0x1113ULL);
        ASSERT_TRUE(orch.submit_task(aic, t3_args).task_id().is_valid());
    } else if (tl_overlap_variant == 2) {
        // 5 tasks, 2 sinks {3, 4}: tasks 1, 2, 4 have inline waits; task 3 has external waits on tasks 1 and 2.
        CoreTaskArgs t0_args;
        t0_args.add_output(out_info);
        t0_args.add_scalar(0x2220ULL);
        const auto t0 = orch.submit_task(aic, t0_args);
        ASSERT_TRUE(t0.task_id().is_valid());

        CoreTaskArgs t1_args;
        t1_args.add_input(t0.get_ref(0));
        t1_args.add_output(out_info);
        t1_args.add_scalar(0x2221ULL);
        const auto t1 = orch.submit_task(aiv, t1_args);
        ASSERT_TRUE(t1.task_id().is_valid());

        CoreTaskArgs t2_args;
        t2_args.add_input(t0.get_ref(0));
        t2_args.add_output(out_info);
        t2_args.add_scalar(0x2222ULL);
        const auto t2 = orch.submit_task(aiv, t2_args);
        ASSERT_TRUE(t2.task_id().is_valid());

        CoreTaskArgs t3_args;
        t3_args.add_input(t1.get_ref(0));
        t3_args.add_input(t2.get_ref(0));
        t3_args.add_output(out_info);
        t3_args.add_scalar(0x2223ULL);
        ASSERT_TRUE(orch.submit_task(aic, t3_args).task_id().is_valid());

        CoreTaskArgs t4_args;
        t4_args.add_input(t2.get_ref(0));
        t4_args.add_output(out_info);
        t4_args.add_scalar(0x2224ULL);
        ASSERT_TRUE(orch.submit_task(aic, t4_args).task_id().is_valid());
    } else if (tl_overlap_variant == 3) {
        // 3-task chain used for the failed notification-lease rollback bind.
        CoreTaskArgs t0_args;
        t0_args.add_output(out_info);
        t0_args.add_scalar(0x3330ULL);
        const auto t0 = orch.submit_task(aic, t0_args);
        ASSERT_TRUE(t0.task_id().is_valid());

        CoreTaskArgs t1_args;
        t1_args.add_input(t0.get_ref(0));
        t1_args.add_output(out_info);
        t1_args.add_scalar(0x3331ULL);
        const auto t1 = orch.submit_task(aiv, t1_args);
        ASSERT_TRUE(t1.task_id().is_valid());

        CoreTaskArgs t2_args;
        t2_args.add_input(t1.get_ref(0));
        t2_args.add_output(out_info);
        t2_args.add_scalar(0x3332ULL);
        ASSERT_TRUE(orch.submit_task(aic, t2_args).task_id().is_valid());
    } else {
        // 3 tasks, 2 sinks {1, 2}: both consumers have inline waits on task 0.
        CoreTaskArgs t0_args;
        t0_args.add_output(out_info);
        t0_args.add_scalar(0x4440ULL);
        const auto t0 = orch.submit_task(aic, t0_args);
        ASSERT_TRUE(t0.task_id().is_valid());

        CoreTaskArgs t1_args;
        t1_args.add_input(t0.get_ref(0));
        t1_args.add_output(out_info);
        t1_args.add_scalar(0x4441ULL);
        ASSERT_TRUE(orch.submit_task(aiv, t1_args).task_id().is_valid());

        CoreTaskArgs t2_args;
        t2_args.add_input(t0.get_ref(0));
        t2_args.add_output(out_info);
        t2_args.add_scalar(0x4442ULL);
        ASSERT_TRUE(orch.submit_task(aiv, t2_args).task_id().is_valid());
    }
}

struct CallableTableSet {
    std::vector<uint8_t> callable;
    uint64_t object_table[1]{};
    void install(Runtime &rt, uint64_t entry_addr) {
        callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(entry_addr);
        object_table[0] = reinterpret_cast<uint64_t>(callable.data());
        rt.set_host_callable_table(object_table, 1, nullptr);
    }
};

TEST_F(HbgCalendarStorageTest, OverlappingCalendarPublishUsesDistinctPoolScratchAndReleasesEphemeralPlans) {
    using namespace simpler::percounter;
    const HostApiOps ops = IsolatedBindBank::make_ops();
    TestHostOrchEntryPoints overlap_eps{overlap_orch_entry, overlap_orch_bind};
    RuntimeEnv overlap_env;
    overlap_env.ring_task_window[0] = 16;
    WorkerLayoutPtr overlap_layout;
    ASSERT_EQ(resolve_worker_layout_impl(overlap_env, overlap_layout, nullptr), 0);

    struct OverlapGate {
        std::mutex mutex;
        std::condition_variable cv;
        bool bind1_in_notify{false};
        bool release_bind1{false};
        bool timed_out{false};
    } gate;

    IsolatedBindBank bank1;
    bank1.notify_base = 0x51000000ULL;
    HostApi api1(
        &bank1, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Disabled
    );
    Runtime rt1;
    init_runtime(rt1, 2);
    CallableTableSet tables1;
    tables1.install(rt1, 0x11000ULL);

    IsolatedBindBank bank2;
    bank2.notify_base = 0x62000000ULL;
    HostApi api2(
        &bank2, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Disabled
    );
    Runtime rt2;
    init_runtime(rt2, 2);
    CallableTableSet tables2;
    tables2.install(rt2, 0x22000ULL);

    IsolatedBindBank bank3;
    bank3.notify_base = 0x63000000ULL;
    HostApi api3(
        &bank3, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Default
    );
    Runtime rt3;
    init_runtime(rt3, 2);
    CallableTableSet tables3;
    tables3.install(rt3, 0x33000ULL);

    IsolatedBindBank bank4;
    bank4.notify_base = 0x74000000ULL;
    HostApi api4(
        &bank4, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, CalendarPgoMode::Disabled
    );
    Runtime rt4;
    init_runtime(rt4, 2);
    CallableTableSet tables4;
    tables4.install(rt4, 0x44000ULL);

    auto cleanup_runtimes = RAIIScopeGuard([&]() {
        EXPECT_EQ(release_run_bindings_impl(&rt4, &api4), 0);
        EXPECT_EQ(release_run_bindings_impl(&rt3, &api3), 0);
        EXPECT_EQ(release_run_bindings_impl(&rt2, &api2), 0);
        EXPECT_EQ(release_run_bindings_impl(&rt1, &api1), 0);
    });

    // Park bind #1 inside acquire_scheduler_notifications (while it holds scratch #1 from publish_scratch_pool).
    bank1.on_notify_acquire = [&](size_t count, SchedulerDoneNotifications *out) -> int {
        {
            std::lock_guard<std::mutex> lock(gate.mutex);
            gate.bind1_in_notify = true;
        }
        gate.cv.notify_all();
        {
            std::unique_lock<std::mutex> lock(gate.mutex);
            if (!gate.cv.wait_for(lock, std::chrono::seconds(10), [&] {
                    return gate.release_bind1;
                })) {
                gate.timed_out = true;
                return -1;
            }
        }
        return scheduler_test::acquire_notifications(SchedulerNotificationPurpose::CALENDAR_COUNTER, count, out);
    };

    int rc1 = -1;
    std::thread bind1_thread;
    auto unblock_bind1 = RAIIScopeGuard([&]() {
        {
            std::lock_guard<std::mutex> lock(gate.mutex);
            gate.release_bind1 = true;
        }
        gate.cv.notify_all();
        if (bind1_thread.joinable()) bind1_thread.join();
    });

    bind1_thread = std::thread([&]() {
        tl_overlap_variant = 1;
        ChipStorageTaskArgs args;
        rc1 = bind_callable_to_runtime_impl(&rt1, &api1, &args, &overlap_eps, overlap_layout.get());
    });

    // Wait explicitly until bind #1 is parked holding scratch #1 in publish_calendar_state.
    {
        std::unique_lock<std::mutex> lock(gate.mutex);
        ASSERT_TRUE(gate.cv.wait_for(lock, std::chrono::seconds(10), [&] {
            return gate.bind1_in_notify;
        }));
    }

    // While bind #1 holds scratch #1, bind #2 must acquire a distinct scratch from publish_scratch_pool and complete.
    {
        tl_overlap_variant = 2;
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind_callable_to_runtime_impl(&rt2, &api2, &args, &overlap_eps, overlap_layout.get()), 0);
        ASSERT_EQ(publish_run_image_impl(&rt2, &api2), 0);
    }

    // An error while a concurrent binder is active must release the cancelled seed.
    std::weak_ptr<const OuterCalendarPlan> failed_plan_weak;
    bool observed_failed_plan_alive = false;
    bank3.on_notify_acquire = [&](size_t, SchedulerDoneNotifications *) -> int {
        auto cache3 = std::static_pointer_cast<CalendarCache>(bank3.cache);
        if (cache3 != nullptr) {
            const std::scoped_lock lock(cache3->mutex);
            const auto it = cache3->outer_training.find(0x303ULL);
            if (it != cache3->outer_training.end()) {
                failed_plan_weak = it->second.plan;
                observed_failed_plan_alive = !failed_plan_weak.expired();
            }
        }
        return -1;
    };
    {
        tl_overlap_variant = 3;
        ChipStorageTaskArgs args;
        EXPECT_NE(bind_callable_to_runtime_impl(&rt3, &api3, &args, &overlap_eps, overlap_layout.get()), 0);
        ASSERT_TRUE(observed_failed_plan_alive);
        auto cache3 = std::static_pointer_cast<CalendarCache>(bank3.cache);
        ASSERT_NE(cache3, nullptr);
        EXPECT_TRUE(cache3->outer_training.empty());
        EXPECT_TRUE(failed_plan_weak.expired());
    }

    // Still holding scratch #1 in bind #1, run bind #4 to re-borrow scratch #2 after bind #3's failure rollback.
    {
        tl_overlap_variant = 4;
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind_callable_to_runtime_impl(&rt4, &api4, &args, &overlap_eps, overlap_layout.get()), 0);
        ASSERT_EQ(publish_run_image_impl(&rt4, &api4), 0);
    }

    // Release bind #1 and join cleanly.
    {
        std::lock_guard<std::mutex> lock(gate.mutex);
        gate.release_bind1 = true;
    }
    gate.cv.notify_all();
    bind1_thread.join();
    EXPECT_FALSE(gate.timed_out);
    ASSERT_EQ(rc1, 0);
    ASSERT_EQ(publish_run_image_impl(&rt1, &api1), 0);

    const auto verify_published_bind =
        [&](const Runtime &rt, const IsolatedBindBank &bank, const std::vector<uint64_t> &expected_sinks,
            const std::vector<uint32_t> &expected_tensor_counts, uint64_t expected_scalar_base,
            uint64_t expected_entry_addr, bool expect_inline_wait, bool expect_external_wait) {
            const size_t expected_tasks = expected_tensor_counts.size();
            ASSERT_NE(rt.dev.scheduler_bootstrap.worker_context_base, 0ULL);
            const auto *control =
                reinterpret_cast<const PercounterControl *>(rt.dev.scheduler_bootstrap.worker_context_base);
            EXPECT_EQ(control->table_task_count, expected_tasks);
            ASSERT_EQ(control->sink_count, expected_sinks.size());
            const auto *state_base = static_cast<const uint8_t *>(bank.last_device_base);
            ASSERT_NE(state_base, nullptr);
            const auto *sinks = reinterpret_cast<const uint64_t *>(state_base + control->sinks_offset);
            std::vector<uint64_t> actual_sinks(sinks, sinks + control->sink_count);
            std::sort(actual_sinks.begin(), actual_sinks.end());
            EXPECT_EQ(actual_sinks, expected_sinks);

            const auto *counters = reinterpret_cast<const PercounterCounter *>(state_base + control->counters_offset);
            const auto *dev_calendar = reinterpret_cast<const uint8_t *>(
                rt.dev.scheduler_bootstrap.worker_context_base + control->calendar_offset
            );
            ASSERT_NE(dev_calendar, nullptr);
            CalendarHeader hdr{};
            std::memcpy(&hdr, dev_calendar, sizeof(hdr));
            ASSERT_EQ(bank.last_notifications.size(), static_cast<size_t>(hdr.notify_slots_count) + 1);
            const auto *slot_table = reinterpret_cast<const uint64_t *>(dev_calendar + hdr.notify_slots_offset);
            for (uint32_t i = 0; i < hdr.notify_slots_count; ++i) {
                EXPECT_EQ(slot_table[i], bank.notify_base + static_cast<uint64_t>(i + 1) * 0x40ULL);
            }

            const auto cache = std::static_pointer_cast<CalendarCache>(bank.cache);
            ASSERT_NE(cache, nullptr);
            const uint64_t key = &bank == &bank1 ? 0x101 : &bank == &bank2 ? 0x202 : 0x404;
            const auto img = ordinary_image(*cache->outer_calendars.at(key).plan);
            ASSERT_NE(img, nullptr);
            ASSERT_EQ(img->completion.tasks.size(), expected_tasks);

            const auto is_own_notify = [&](uint64_t addr) {
                return addr >= bank.notify_base + 0x40ULL &&
                       addr < bank.notify_base + static_cast<uint64_t>(hdr.notify_slots_count + 1) * 0x40ULL &&
                       ((addr - bank.notify_base) % 0x40ULL) == 0;
            };

            bool saw_inline = false;
            bool saw_external_dispatch_wait = false;
            size_t inlined_wait_patches = 0;
            for (const auto &wp : img->waits) {
                if (wp.inlined) {
                    ++inlined_wait_patches;
                    continue;
                }
                CalendarWait bound_wait{};
                std::memcpy(&bound_wait, dev_calendar + wp.offset, sizeof(bound_wait));
                EXPECT_TRUE(is_own_notify(bound_wait.read_cmd & ~uint64_t{CALENDAR_WAIT_TAG_MASK}));
            }

            size_t inline_dispatches = 0;
            for (const auto &dp : img->dispatches) {
                ASSERT_LT(dp.global_task, expected_tasks);
                const auto &counter = counters[dp.global_task];
                EXPECT_TRUE(is_own_notify(counter.completion_notify_address));

                CalendarDispatch base_d{};
                std::memcpy(&base_d, dev_calendar + dp.offset, sizeof(base_d));
                EXPECT_EQ(base_d.kernel_entry, expected_entry_addr);
                EXPECT_EQ(base_d.done_add_cmd, a5_soc_sram_add_address(counter.completion_notify_address));
                const bool is_inline = base_d.waits_offset == dp.offset + offsetof(CalendarDispatch, inline_wait);
                if (is_inline) {
                    saw_inline = true;
                    ++inline_dispatches;
                    ASSERT_LT(dp.inline_wait_index, img->waits.size());
                    EXPECT_TRUE(img->waits[dp.inline_wait_index].inlined);
                    EXPECT_EQ(img->waits[dp.inline_wait_index].offset, base_d.waits_offset);
                    EXPECT_TRUE(is_own_notify(base_d.inline_wait.read_cmd & ~uint64_t{CALENDAR_WAIT_TAG_MASK}));
                } else {
                    EXPECT_EQ(dp.inline_wait_index, UINT32_MAX);
                    if (base_d.waits_offset != 0) saw_external_dispatch_wait = true;
                }

                for (uint32_t rep = 0; rep < CALENDAR_DISPATCH_REPLICAS; ++rep) {
                    CalendarDispatch rep_d{};
                    std::memcpy(&rep_d, dev_calendar + dp.offset + rep * img->dispatch_stride, sizeof(rep_d));
                    EXPECT_EQ(rep_d.kernel_entry, expected_entry_addr);
                    EXPECT_EQ(rep_d.done_add_cmd, base_d.done_add_cmd);
                    if (is_inline) {
                        EXPECT_EQ(rep_d.waits_offset, base_d.waits_offset + rep * img->dispatch_stride);
                        EXPECT_EQ(rep_d.inline_wait.read_cmd, base_d.inline_wait.read_cmd);
                        EXPECT_EQ(rep_d.inline_wait.target, base_d.inline_wait.target);
                    } else {
                        EXPECT_EQ(rep_d.waits_offset, base_d.waits_offset);
                    }
                    const auto *arg_words = reinterpret_cast<const uint64_t *>(rep_d.args_address);
                    ASSERT_NE(arg_words, nullptr);
                    EXPECT_EQ(arg_words[expected_tensor_counts[dp.global_task]], expected_scalar_base + dp.global_task);
                }
            }
            EXPECT_EQ(inline_dispatches, inlined_wait_patches);
            EXPECT_EQ(saw_inline, expect_inline_wait);
            EXPECT_EQ(saw_external_dispatch_wait, expect_external_wait);
        };

    ASSERT_NO_FATAL_FAILURE(verify_published_bind(rt1, bank1, {3}, {1, 2, 1, 3}, 0x1110ULL, 0x11000ULL, true, true));
    ASSERT_NO_FATAL_FAILURE(
        verify_published_bind(rt2, bank2, {3, 4}, {1, 2, 2, 3, 2}, 0x2220ULL, 0x22000ULL, true, true)
    );
    ASSERT_NO_FATAL_FAILURE(verify_published_bind(rt4, bank4, {1, 2}, {1, 2, 2}, 0x4440ULL, 0x44000ULL, true, false));

    // After teardown no pooled scratch may retain a plan.
    std::weak_ptr<const OuterCalendarPlan> plan1_weak;
    std::weak_ptr<const OuterCalendarPlan> plan2_weak;
    std::weak_ptr<const OuterCalendarPlan> plan4_weak;
    {
        auto c1 = std::static_pointer_cast<CalendarCache>(bank1.cache);
        auto c2 = std::static_pointer_cast<CalendarCache>(bank2.cache);
        auto c4 = std::static_pointer_cast<CalendarCache>(bank4.cache);
        ASSERT_NE(c1, nullptr);
        ASSERT_NE(c2, nullptr);
        ASSERT_NE(c4, nullptr);
        plan1_weak = c1->outer_calendars.at(0x101ULL).plan;
        plan2_weak = c2->outer_calendars.at(0x202ULL).plan;
        plan4_weak = c4->outer_calendars.at(0x404ULL).plan;
        ASSERT_FALSE(plan1_weak.expired());
        ASSERT_FALSE(plan2_weak.expired());
        ASSERT_FALSE(plan4_weak.expired());
    }
    ASSERT_EQ(release_run_bindings_impl(&rt4, &api4), 0);
    ASSERT_EQ(release_run_bindings_impl(&rt2, &api2), 0);
    ASSERT_EQ(release_run_bindings_impl(&rt1, &api1), 0);
    bank1.cache.reset();
    bank2.cache.reset();
    bank4.cache.reset();
    EXPECT_TRUE(plan1_weak.expired());
    EXPECT_TRUE(plan2_weak.expired());
    EXPECT_TRUE(plan4_weak.expired());
}

void two_mix_graphs_timing_orch_entry(const ChipTaskArgs &args) {
    set_outer_bucket(0);
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    const uint64_t timed_mask = args.scalar_count() > 0 ? args.scalar(0) : 0;
    const uint64_t bucket_mask = args.scalar_count() > 1 ? args.scalar(1) : timed_mask;
    for (uint32_t g = 0; g < 2; ++g) {
        const bool timed = ((timed_mask >> g) & 1U) != 0;
        GraphTaskArgs boundary;
        auto input = simpler::hbg::make_tensor_external(data, shape, 1);
        boundary.add_input(input);
        const uint64_t bucket = 201U + ((bucket_mask >> g) & 1U);
        const simpler::hbg::GraphCalendarHint hint{timed ? 12U : 11U, bucket, timed ? 12U : 11U};
        auto graph = orch.graph_begin(timed ? 0x722U : 0x721U, boundary, hint);
        if (graph.recording) {
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            TensorCreateInfo out_info(shape, 1, DataType::UINT32);

            CoreTaskArgs cube;
            cube.add_input(graph.params->tensor(0).ref());
            cube.add_output(out_info);
            cube.launch_spec.set_block_num(2);
            MixedKernels cube_kernels{};
            cube_kernels.aic_kernel_id = 0;
            const auto cube_out = orch.submit_task(cube_kernels, cube);
            ASSERT_TRUE(cube_out.task_id().is_valid());

            CoreTaskArgs vec;
            vec.add_input(cube_out.get_ref(0));
            vec.add_output(out_info);
            vec.launch_spec.set_block_num(4);
            vec.launch_spec.set_require_sync_start(true);
            MixedKernels vec_kernels{};
            vec_kernels.aiv0_kernel_id = 1;
            const auto vec_out = orch.submit_task(vec_kernels, vec);
            ASSERT_TRUE(vec_out.task_id().is_valid());

            CoreTaskArgs mix;
            mix.add_input(cube_out.get_ref(0));
            mix.add_input(vec_out.get_ref(0));
            mix.launch_spec.set_block_num(2);
            mix.launch_spec.set_require_sync_start(true);
            if (timed) mix.set_task_timing_slot(NUM_TASK_TIMING_SLOTS - 1);
            MixedKernels mix_kernels{};
            mix_kernels.aic_kernel_id = 0;
            mix_kernels.aiv0_kernel_id = 1;
            mix_kernels.aiv1_kernel_id = 0;
            ASSERT_TRUE(orch.submit_task(mix_kernels, mix).task_id().is_valid());

            ASSERT_TRUE(orch.graph_end());
        }
        orch.graph_commit();
    }
}

TEST_F(HbgCalendarStorageTest, StaticGraphRowsAreSharedOnlyWithinTheSameTemplate) {
    using namespace simpler::percounter;
    // Vary the second Graph's timing slot and Calendar bucket independently.
    constexpr uint64_t masks[][2] = {{0, 0}, {0, 2}, {2, 0}, {2, 2}};
    for (const auto &[timed_mask, bucket_mask] : masks) {
        SCOPED_TRACE(timed_mask);
        SCOPED_TRACE(bucket_mask);
        Runtime runtime;
        init_runtime(runtime, 2);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime, 2);
        eps_ = {two_mix_graphs_timing_orch_entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        args.add_scalar(timed_mask);
        args.add_scalar(bucket_mask);
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        constexpr uint64_t entries[]{0x1000, 0x2000, 0x1000, 0x2000, 0x1000};
        constexpr size_t template_bytes = sizeof(PercounterGraphTemplate) + sizeof(entries);
        ASSERT_EQ(control->graph_invocation_count, 2U);
        ASSERT_EQ(control->graph_templates_bytes, (timed_mask ? 2 : 1) * template_bytes);
        ASSERT_LE(control->graph_templates_offset + control->graph_templates_bytes, control->counters_offset);
        const auto *base = reinterpret_cast<const uint8_t *>(control);
        const auto *invocations =
            reinterpret_cast<const PercounterGraphInvocation *>(base + control->graph_invocations_offset);
        for (uint32_t rank = 0; rank < 2; ++rank) {
            const auto offset = control->graph_templates_offset + (timed_mask ? rank * template_bytes : 0);
            ASSERT_EQ(invocations[rank].template_offset, offset);
            const auto *body = reinterpret_cast<const PercounterGraphTemplate *>(base + offset);
            EXPECT_EQ(body->task_count, 3U);
            ASSERT_EQ(body->entry_count, 5U);
            EXPECT_EQ(std::memcmp(body + 1, entries, sizeof(entries)), 0);
        }
        EXPECT_EQ(control->calendar_sample_base, 0U);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const auto *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        ASSERT_EQ(header.boundary_count, 1U);
        ASSERT_EQ(header.worker_count, 6U);
        ASSERT_EQ(header.span_count, 2U);
        const auto slices = test_lane_slices(image, header);
        ASSERT_EQ(slices.size(), 2U * header.worker_count);
        for (uint32_t worker = 0; worker < header.worker_count; ++worker) {
            const auto &a = slices[2 * worker];
            const auto &b = slices[2 * worker + 1];
            ASSERT_EQ(a.worker, worker);
            ASSERT_EQ(b.worker, worker);
            // Timing on the second MIX selects a different template with the same task count.
            EXPECT_EQ(a.rows_offset == b.rows_offset, timed_mask == 0);
            EXPECT_NE(a.binding_offset, b.binding_offset);
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
}

TEST_F(HbgCalendarStorageTest, MixedTimingGraphsPreserveUntimedEntryBarriersInBothOrdersThroughBind) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    constexpr uint32_t clusters = 2;
    Runtime runtime;
    init_runtime(runtime, clusters);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    eps_ = {two_mix_graphs_timing_orch_entry, capture_orch_bind};

    // 1. Train both Graph templates (untimed and timed) once via Synchronous feedback

    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default
        );
        ChipStorageTaskArgs args;
        args.add_scalar(uint64_t{2});  // [untimed, timed]
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->graph_plans.size(), 2U);
    ASSERT_EQ(cache->outer_calendars.size(), 1U);

    struct MixPhaseSummary {
        size_t rows{0};
        size_t entry_barriers{0};
        size_t software_mix_sync{0};
        size_t software_waits{0};
        int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    };
    const auto inspect_mix_phase = [](const uint8_t *image, uint32_t rank) {
        using namespace simpler::percounter;
        MixPhaseSummary summary{};
        CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        CalendarGraphBinding binding{};
        std::memcpy(&binding, image + header.patch_offset + rank * sizeof(binding), sizeof(binding));
        CalendarGraphTask mix{};
        std::memcpy(&mix, image + binding.tasks + 2 * sizeof(mix), sizeof(mix));
        summary.timing_slot = mix.timing_slot;
        for (const auto &range : test_lane_slices(image, header)) {
            for (uint32_t i = 0; i < range.row_count; ++i) {
                simpler::percounter::CalendarExecutionRow row{};
                std::memcpy(&row, image + range.rows_offset + i * sizeof(row), sizeof(row));
                if ((row.flags & simpler::percounter::CALENDAR_EXEC_CONTROL) != 0) continue;
                if (range.binding_offset != binding.bindings) continue;
                const auto index = calendar_dispatch_offset(row.dispatch_and_barriers) / sizeof(CalendarDispatch);
                if (std::find(std::begin(mix.bindings), std::end(mix.bindings), index) == std::end(mix.bindings))
                    continue;
                if ((row.flags & simpler::percounter::CALENDAR_EXEC_BARRIER_RECEIVE) != 0) ++summary.entry_barriers;
                if (row.mix_delta != 0) ++summary.software_mix_sync;
                if (row.wait_count != 0) ++summary.software_waits;
                ++summary.rows;
            }
        }
        return summary;
    };

    // MIX is local task 2 in either instance.
    constexpr int32_t timed_slot = NUM_TASK_TIMING_SLOTS - 1;

    const auto check_order = [&](uint64_t timed_mask) {
        const bool p0_timed = (timed_mask & 1U) != 0;
        const bool p1_timed = (timed_mask & 2U) != 0;
        const bool expect_timing = p0_timed || p1_timed;
        const auto first = cache->outer_calendars.at(0).plan;
        for (int pass = 0; pass < 2; ++pass) {
            api_ = HostApi(
                &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
                CalendarPgoMode::Default
            );
            ChipStorageTaskArgs args;
            args.add_scalar(timed_mask);
            simpler::percounter::CalendarPlanningObserver no_replan;
            ASSERT_EQ(bind(runtime, args), 0);
            EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
            EXPECT_EQ(no_replan.outer.total() + no_replan.graph.total(), 0u);
            const auto *control = calendar_control(runtime);
            ASSERT_NE(control, nullptr);
            EXPECT_EQ(control->task_timing_offset != 0U, expect_timing);
            const uint8_t *image = calendar_image_bytes(runtime, control);
            ASSERT_NE(image, nullptr);

            const auto check_phase = [&](const MixPhaseSummary &summary, bool timed) {
                EXPECT_EQ(summary.rows, 3U * clusters);
                EXPECT_EQ(summary.timing_slot, timed ? timed_slot : TASK_TIMING_SLOT_NONE);
                if (timed) {
                    EXPECT_EQ(summary.entry_barriers, 0U);
                    EXPECT_EQ(summary.software_mix_sync, 3U * clusters);
                    EXPECT_GT(summary.software_waits, 0U);
                } else {
                    EXPECT_EQ(summary.entry_barriers, 3U * clusters);
                    EXPECT_EQ(summary.software_mix_sync, 0U);
                    EXPECT_EQ(summary.software_waits, 0U);
                }
            };
            check_phase(inspect_mix_phase(image, 0), p0_timed);
            check_phase(inspect_mix_phase(image, 1), p1_timed);

            EXPECT_EQ(cache->outer_calendars.at(0).plan, first);

            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    };

    SCOPED_TRACE("[untimed, untimed] positive control");
    ASSERT_NO_FATAL_FAILURE(check_order(0));
    SCOPED_TRACE("[untimed, timed] preserves entry barriers on untimed phase");
    ASSERT_NO_FATAL_FAILURE(check_order(2));
    SCOPED_TRACE("[timed, untimed] preserves entry barriers on untimed phase");
    ASSERT_NO_FATAL_FAILURE(check_order(1));
    SCOPED_TRACE("[untimed, untimed] warm re-hit preserves entry barriers");
    ASSERT_NO_FATAL_FAILURE(check_order(0));
}

void two_level_five_round_orch_entry(const ChipTaskArgs &args) {
    auto &orch = *g_orch_runtime->orchestrator;
    const uint64_t outer_branch = args.scalar(0);
    set_outer_bucket(outer_branch == 0 ? 0xA1 : 0xB2);
    const uint64_t sub_bucket = args.scalar(1);
    const uint64_t dynamic_scalar = args.scalar(2);

    // Phase 0: ordinary prologue task whose scalar and tensor address vary every round.
    CoreTaskArgs prologue;
    prologue.add_input(args.tensor(0).ref());
    prologue.add_scalar(dynamic_scalar);
    prologue.launch_spec.set_block_num(outer_branch == 0 ? 1 : 2);
    MixedKernels aiv{};
    aiv.aiv0_kernel_id = 0;
    const auto pre_out = orch.submit_task(aiv, prologue);
    ASSERT_TRUE(pre_out.task_id().is_valid());

    // Phase 1: sub-Graph invocation whose bucket varies independently of outer_calendar_hash.
    GraphTaskArgs boundary;
    boundary.add_input(args.tensor(0).ref());
    boundary.add_scalar(dynamic_scalar ^ 0x55aaULL);
    const simpler::hbg::GraphCalendarHint hint{700, sub_bucket, 1};
    auto graph = orch.graph_begin(0x7001, boundary, hint);
    const TaskId graph_id = graph.task_id;
    ASSERT_TRUE(graph_id.is_valid());
    if (graph.recording) {
        ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
        CoreTaskArgs body_task;
        body_task.add_input(graph.params->tensor(0).ref());
        body_task.add_scalar(graph.params->scalar(0));
        MixedKernels aic{};
        aic.aic_kernel_id = 0;
        ASSERT_TRUE(orch.submit_task(aic, body_task).task_id().is_valid());
        ASSERT_TRUE(orch.graph_end());
    }

    // Phase 2: ordinary epilogue task depending on the Graph shell plus an independent
    // ordinary task eligible to move earlier across the Graph phase during outer training.
    CoreTaskArgs movable;
    movable.add_scalar(dynamic_scalar + 1);
    ASSERT_TRUE(orch.submit_task(aiv, movable).task_id().is_valid());

    CoreTaskArgs epilogue;
    epilogue.add_scalar(dynamic_scalar + 2);
    epilogue.set_dependencies(&graph_id, 1);
    ASSERT_TRUE(orch.submit_task(aiv, epilogue).task_id().is_valid());
    orch.graph_commit();
}

TEST_F(HbgCalendarStorageTest, IndependentOuterAndGraphMissesAndUnseenHitCombinations) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    Runtime runtime;
    init_runtime(runtime, 2);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};

    // An entry that submits work without selecting a bucket fails before plan publication.
    {
        std::vector<uint8_t> buf(64, 0x11);
        ChipStorageTaskArgs args;
        args.add_tensor(child_memory_tensor(buf));
        args.add_scalar(uint64_t{0});
        args.add_scalar(uint64_t{10});
        args.add_scalar(uint64_t{1});
        api_ = HostApi(&probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous);
        EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }

    eps_ = {two_level_five_round_orch_entry, capture_orch_bind};
    struct RoundSpec {
        uint64_t outer_branch;
        uint64_t outer_hash;
        uint64_t sub_bucket;
        bool pmu_enabled;
        bool expect_outer_sample;
        bool expect_sub_sample;
        bool expect_zero_template_plans;
    };
    constexpr uint64_t outer_a = 0xA1;
    constexpr uint64_t outer_b = 0xB2;
    constexpr uint64_t sub_a = 0x10;
    constexpr uint64_t sub_b = 0x20;
    const RoundSpec rounds[] = {
        {0, outer_a, sub_a, false, true, true, false},  {0, outer_a, sub_b, false, false, true, false},
        {1, outer_b, sub_b, false, true, false, false}, {0, outer_a, sub_a, false, false, false, true},
        {0, outer_a, sub_b, false, false, false, true}, {0, outer_a, sub_a, false, false, false, true},
        {0, outer_a, sub_a, true, false, false, true},  {1, outer_b, sub_a, false, false, false, true},
    };

    std::shared_ptr<const simpler::percounter::OuterCalendarPlan> saved_outer_a;
    for (size_t i = 0; i < std::size(rounds); ++i) {
        SCOPED_TRACE(i + 1);
        const auto &spec = rounds[i];
        // Allocate a fresh backing buffer and fresh scalar value on every round to prove
        // GM address and scalar changes never cause false misses in either cache level.
        std::vector<uint8_t> fresh_buffer(64 + i * 32, static_cast<uint8_t>(i + 1));
        ChipStorageTaskArgs args;
        args.add_tensor(child_memory_tensor(fresh_buffer));
        args.add_scalar(spec.outer_branch);
        args.add_scalar(spec.sub_bucket);
        args.add_scalar(uint64_t{10000 + i * 777});
        const HostApi::DiagnosticConfig diag{0, spec.pmu_enabled};
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, diag, nullptr, CalendarFeedbackMode::Synchronous, CalendarPgoMode::Default
        );
        const uint64_t barriers_before =
            simpler::percounter::range_calendar_detail::barrier_planning_call_counter().load(std::memory_order_relaxed);
        const uint64_t paced_before =
            simpler::percounter::range_calendar_detail::paced_wait_planning_call_counter().load(
                std::memory_order_relaxed
            );
        using namespace simpler::percounter;
        CalendarPlanningObserver observed;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto check_scope = [](const CalendarPlanningStats &calls, bool miss) {
            if (!miss) {
                EXPECT_EQ(calls.total(), 0u);
                return;
            }
            EXPECT_GT(calls.search, 0u);
            EXPECT_GT(calls.emit, 0u);
            EXPECT_GT(calls.barriers, 0u);
            EXPECT_GT(calls.polling, 0u);
            EXPECT_GT(calls.waits, 0u);
        };
        check_scope(observed.outer, spec.expect_outer_sample);
        check_scope(observed.graph, spec.expect_sub_sample);
        EXPECT_EQ(observed.outer_input_builds, spec.expect_outer_sample || is_calendar_dfx_enabled());
        EXPECT_EQ(observed.graph_dependency_reads, spec.expect_sub_sample || is_calendar_dfx_enabled());
        EXPECT_EQ(observed.outer.fold, spec.expect_outer_sample);
        EXPECT_EQ(observed.outer.partition, spec.expect_outer_sample);
        EXPECT_EQ(observed.feedback.total(), 0u);
        if (spec.expect_zero_template_plans) {
            EXPECT_EQ(
                simpler::percounter::range_calendar_detail::barrier_planning_call_counter().load(
                    std::memory_order_relaxed
                ),
                barriers_before
            );
            EXPECT_EQ(
                simpler::percounter::range_calendar_detail::paced_wait_planning_call_counter().load(
                    std::memory_order_relaxed
                ),
                paced_before
            );
        }
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        const bool expect_any_sample = spec.expect_outer_sample || spec.expect_sub_sample;
        EXPECT_EQ(control->calendar_sample_base != 0U, expect_any_sample);

        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_bytes != 0U, expect_any_sample);

        auto feedback = runtime.pending_publication().on_execution_complete;
        EXPECT_EQ(static_cast<bool>(feedback), expect_any_sample);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
        const auto *counters =
            reinterpret_cast<const simpler::percounter::PercounterCounter *>(base + control->counters_offset);
        const auto *published = reinterpret_cast<const uint64_t *>(counters[0].arguments_address);
        ASSERT_NE(published, nullptr);
        const auto *tensor = reinterpret_cast<const simpler::hbg::Tensor *>(published[0]);
        ASSERT_NE(tensor, nullptr);
        EXPECT_EQ(tensor->buffer.addr, reinterpret_cast<uint64_t>(fresh_buffer.data()));
        EXPECT_EQ(published[1], 10000 + i * 777);
        if (expect_any_sample) {
            const auto sampled_ranges = complete_calendar_sample(runtime, 80, 60);
            EXPECT_GT(sampled_ranges, 0U);
            if (!spec.expect_outer_sample && spec.expect_sub_sample) EXPECT_EQ(sampled_ranges, 1U);
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        if (expect_any_sample) {
            feedback(api_);
            EXPECT_GT(observed.feedback.score, 0u);
        }

        auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
        ASSERT_NE(cache, nullptr);

        ASSERT_EQ(cache->outer_calendars.count(outer_a), 1U);
        ASSERT_EQ(cache->outer_calendars.count(spec.outer_hash), 1U);
        if (i == 0) {
            saved_outer_a = cache->outer_calendars.at(outer_a).plan;
            ASSERT_NE(saved_outer_a, nullptr);
            ASSERT_EQ(cache->outer_calendars.at(outer_a).plan->graph_slots.size(), 1U);
            EXPECT_EQ(cache->outer_calendars.at(outer_a).plan->graph_slots[0].shell_task_id, 1);
        } else {
            // Switching sub-Graph bucket (R2/R5), training outer_b (R3), or toggling PMU (R7)
            // never alters outer_a's published plan!
            EXPECT_EQ(cache->outer_calendars.at(outer_a).plan, saved_outer_a);
        }
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    EXPECT_EQ(cache->outer_calendars.size(), 2U);
    EXPECT_EQ(cache->graph_plans.size(), 2U);
}

enum class DfxMutationKind : uint64_t {
    None = 0,
    OuterBlockNum = 1,
    OuterKernelId = 2,
    OuterTimingSlot = 3,
    OuterFoldedDummyDep = 4,
    OuterGraphPosition = 5,
    GraphBlockNum = 6,
    GraphTimingSlot = 7,
    GraphPrefetch = 8,
    Empty = 9,
    GraphKernelId = 10,
};

enum class DfxSyncTask : uint64_t { None, Outer, Graph };

void calendar_dfx_validation_orch_entry(const ChipTaskArgs &args) {
    set_outer_bucket(args.scalar(4));
    auto &orch = *g_orch_runtime->orchestrator;
    const auto mutation = static_cast<DfxMutationKind>(args.scalar(0));
    if (mutation == DfxMutationKind::Empty) return;
    const auto sync_task = static_cast<DfxSyncTask>(args.scalar(3));
    const uint64_t sub_bucket = args.scalar(1);
    const uint64_t dynamic_scalar = args.scalar(2);

    MixedKernels aiv0{};
    aiv0.aiv0_kernel_id = (mutation == DfxMutationKind::OuterKernelId) ? 1 : 0;

    CoreTaskArgs prologue;
    prologue.add_input(args.tensor(0).ref());
    prologue.add_scalar(dynamic_scalar);
    prologue.launch_spec.set_block_num(mutation == DfxMutationKind::OuterBlockNum ? 2 : 1);
    if (sync_task == DfxSyncTask::Outer) {
        prologue.launch_spec.set_block_num(2);
        prologue.launch_spec.set_require_sync_start(true);
    }
    if (mutation == DfxMutationKind::OuterTimingSlot) {
        prologue.set_task_timing_slot(NUM_TASK_TIMING_SLOTS - 1);
    }
    const auto pre_out = orch.submit_task(aiv0, prologue);
    ASSERT_TRUE(pre_out.task_id().is_valid());
    const TaskId pre_id = pre_out.task_id();

    if (mutation == DfxMutationKind::OuterGraphPosition) {
        CoreTaskArgs extra_before_graph;
        extra_before_graph.add_scalar(dynamic_scalar + 99);
        MixedKernels plain_aiv{};
        plain_aiv.aiv0_kernel_id = 0;
        ASSERT_TRUE(orch.submit_task(plain_aiv, extra_before_graph).task_id().is_valid());
    }

    // Sub-Graph invocation: Force recording per sub_bucket / mutation via distinct graph_key
    // while keeping GraphCalendarHint (graph_id=880, config_id=1) constant when testing
    // sub-Graph DFX tampering under the same Config and calendar_hash.
    GraphTaskArgs boundary;
    boundary.add_input(args.tensor(0).ref());
    boundary.add_scalar(dynamic_scalar ^ 0x1234ULL);
    const simpler::hbg::GraphCalendarHint hint{880, sub_bucket, 1};
    const uint64_t record_key = 0x8800ULL + static_cast<uint64_t>(mutation) * 0x100ULL + sub_bucket;
    auto graph = orch.graph_begin(record_key, boundary, hint);
    const TaskId graph_id = graph.task_id;
    ASSERT_TRUE(graph_id.is_valid());
    if (graph.recording) {
        ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
        CoreTaskArgs body_task;
        body_task.add_input(graph.params->tensor(0).ref());
        if (mutation == DfxMutationKind::GraphPrefetch) {
            body_task.add_input(graph.params->tensor(0).ref());
        }
        body_task.add_scalar(graph.params->scalar(0));
        if (mutation == DfxMutationKind::GraphPrefetch) {
            body_task.add_scalar(uint64_t{7});
            body_task.add_scalar(uint64_t{8});
            body_task.add_scalar(uint64_t{9});
            body_task.add_scalar(uint64_t{10});
        }
        body_task.launch_spec.set_block_num(mutation == DfxMutationKind::GraphBlockNum ? 2 : 1);
        if (sync_task == DfxSyncTask::Graph) {
            body_task.launch_spec.set_block_num(2);
            body_task.launch_spec.set_require_sync_start(true);
        }
        if (mutation == DfxMutationKind::GraphTimingSlot) {
            body_task.set_task_timing_slot(NUM_TASK_TIMING_SLOTS - 1);
        }
        MixedKernels aic{};
        aic.aic_kernel_id = mutation == DfxMutationKind::GraphKernelId ? 1 : 0;
        ASSERT_TRUE(orch.submit_task(aic, body_task).task_id().is_valid());
        ASSERT_TRUE(orch.graph_end());
    }

    // Folded dependency-only task between prologue/Graph and epilogue so mutating
    // its fanin exercises pre-fold/post-fold dummy dependency DFX verification.
    CoreTaskArgs dummy_dep;
    const TaskId both_deps[2]{pre_id, graph_id};
    if (mutation == DfxMutationKind::OuterFoldedDummyDep) {
        dummy_dep.set_dependencies(both_deps, 2);
    } else {
        dummy_dep.set_dependencies(&graph_id, 1);
    }
    const auto dummy_out = orch.submit_dummy_task(dummy_dep);
    const TaskId dummy_id = dummy_out.task_id();
    ASSERT_TRUE(dummy_id.is_valid());

    if (mutation != DfxMutationKind::OuterGraphPosition) {
        CoreTaskArgs tail_independent;
        tail_independent.add_scalar(dynamic_scalar + 1);
        MixedKernels plain_aiv{};
        plain_aiv.aiv0_kernel_id = 0;
        ASSERT_TRUE(orch.submit_task(plain_aiv, tail_independent).task_id().is_valid());
    }

    CoreTaskArgs epilogue;
    epilogue.add_scalar(dynamic_scalar + 2);
    epilogue.set_dependencies(&dummy_id, 1);
    MixedKernels epilogue_aiv{};
    epilogue_aiv.aiv0_kernel_id = 0;
    ASSERT_TRUE(orch.submit_task(epilogue_aiv, epilogue).task_id().is_valid());
    orch.graph_commit();
}

class CalendarDfxTest : public HbgCalendarStorageTest {
protected:
    static constexpr const char *kDfx = "SIMPLER_HBG_CALENDAR_DFX_ENABLE";
    using Mutation = DfxMutationKind;
    using Cache = simpler::percounter::CalendarCache;
    CalendarProbe probe;
    HostApiOps ops = calendar_ops();
    Runtime runtime;
    std::optional<std::string> saved;
    DfxSyncTask sync_task{DfxSyncTask::None};

    void SetUp() override {
        HbgCalendarStorageTest::SetUp();
        if (const char *value = std::getenv(kDfx)) saved = value;
        init_runtime(runtime, 2);
        install_callable_tables(runtime, 2);
        eps_ = {calendar_dfx_validation_orch_entry, capture_orch_bind};
    }

    void TearDown() override {
        if (saved) setenv(kDfx, saved->c_str(), 1);
        else unsetenv(kDfx);
        EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        HbgCalendarStorageTest::TearDown();
    }

    int run_bind(
        uint64_t outer_hash, uint64_t sub_bucket, uint64_t dynamic_seed,
        CalendarPgoMode pgo_mode = CalendarPgoMode::Default, Mutation mutation = Mutation::None,
        std::function<void(const HostApi &)> *defer_feedback = nullptr
    ) {
        std::vector<uint8_t> buf(64 + (dynamic_seed % 64), static_cast<uint8_t>(dynamic_seed));
        ChipStorageTaskArgs args;
        args.add_tensor(child_memory_tensor(buf));
        args.add_scalar(static_cast<uint64_t>(mutation));
        args.add_scalar(sub_bucket);
        args.add_scalar(dynamic_seed);
        args.add_scalar(static_cast<uint64_t>(sync_task));
        args.add_scalar(outer_hash);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            defer_feedback ? CalendarFeedbackMode::Isolated : CalendarFeedbackMode::Synchronous, pgo_mode
        );
        const int rc = bind(runtime, args);
        if (rc != 0) return rc;
        const auto *control = calendar_control(runtime);
        if (control == nullptr) return -1;
        auto feedback = runtime.pending_publication().on_execution_complete;
        if (publish_run_image_impl(&runtime, &api_) != 0) return -1;
        if (feedback) {
            EXPECT_GT(complete_calendar_sample(runtime), 0U);
        }
        if (release_run_bindings_impl(&runtime, &api_) != 0) return -1;
        if (defer_feedback) *defer_feedback = std::move(feedback);
        else if (feedback) feedback(api_);
        return 0;
    }

    void expect_warm_bind(uint64_t dynamic_seed, CalendarPgoMode mode, const char *outer, const char *graph) {
        auto &log = HostLogger::get_instance();
        const auto saved_level = static_cast<simpler::log::LogLevel>(log.level());
        auto restore = RAIIScopeGuard([&] {
            log.set_level(saved_level, true);
        });
        log.set_level(simpler::log::LogLevel::INFO, true);
        ASSERT_TRUE(log.flush());
        testing::internal::CaptureStderr();
        std::function<void(const HostApi &)> feedback;
        const int status = run_bind(0x42, 0x10, dynamic_seed, mode, Mutation::None, &feedback);
        EXPECT_TRUE(log.flush());
        const auto messages = testing::internal::GetCapturedStderr();
        ASSERT_EQ(status, 0) << messages;
        EXPECT_FALSE(feedback);
        EXPECT_EQ(messages.find("A5 calendar: MISS "), std::string::npos) << messages;
        std::istringstream lines(messages);
        std::string outer_line, graph_line;
        for (std::string line; std::getline(lines, line);) {
            if (line.find(" kind=outer ") != std::string::npos) outer_line = line;
            if (line.find(" kind=graph_bucket ") != std::string::npos) graph_line = line;
        }
        EXPECT_NE(outer_line.find(std::string("A5 calendar: ") + outer + " plan="), std::string::npos) << messages;
        EXPECT_NE(graph_line.find(std::string("A5 calendar: ") + graph + " plan="), std::string::npos) << messages;
    }

    template <class Bind>
    void expect_rejection(Bind attempt, const char *scope, const char *reason) {
        auto &log = HostLogger::get_instance();
        const auto saved_level = static_cast<simpler::log::LogLevel>(log.level());
        auto restore = RAIIScopeGuard([&] {
            log.set_level(saved_level, true);
        });
        log.set_level(simpler::log::LogLevel::ERROR, true);
        ASSERT_TRUE(log.flush());
        testing::internal::CaptureStderr();
        const int status = attempt();
        EXPECT_TRUE(log.flush());
        const auto message = testing::internal::GetCapturedStderr();
        ASSERT_EQ(status, PTO_RUNTIME_ERR_INTERNAL) << message;
        const auto begin = message.find(scope);
        ASSERT_NE(begin, std::string::npos) << message;
        const auto line = message.substr(begin, message.find('\n', begin) - begin);
        EXPECT_NE(line.find(reason), std::string::npos) << line;
        EXPECT_EQ(message.find("has no registered callable"), std::string::npos) << message;
    }
};

TEST_F(CalendarDfxTest, CalendarDfxEnvGatesOuterAndGraphReferenceValidationAndRejectsCrossModeHits) {
    unsetenv(kDfx);
    const uint64_t builds_0 =
        simpler::percounter::calendar_dfx_reference_build_counter().load(std::memory_order_relaxed);
    const uint64_t compares_0 =
        simpler::percounter::calendar_dfx_reference_compare_counter().load(std::memory_order_relaxed);
    // Both replacement kernels must reach the scheduler with DFX off.
    for (const auto change : {Mutation::OuterKernelId, Mutation::GraphKernelId}) {
        ASSERT_EQ(run_bind(0, 0x10, 100, CalendarPgoMode::Disabled, change), 0);
        probe.cache.reset();
    }
    ASSERT_EQ(run_bind(0xC0, 0x10, 101), 0);
    ASSERT_EQ(run_bind(0xC0, 0x10, 202), 0);
    EXPECT_EQ(simpler::percounter::calendar_dfx_reference_build_counter().load(std::memory_order_relaxed), builds_0);
    EXPECT_EQ(
        simpler::percounter::calendar_dfx_reference_compare_counter().load(std::memory_order_relaxed), compares_0
    );
    EXPECT_EQ(probe.structures, nullptr);
    auto non_dfx_cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(non_dfx_cache, nullptr);
    ASSERT_EQ(non_dfx_cache->outer_calendars.count(0xC0), 1U);
    EXPECT_FALSE(non_dfx_cache->outer_calendars.at(0xC0).reference_structure);

    // 2. Enabling DFX against entries created in non-DFX mode rejects both outer and sub-Graph hits cleanly.
    setenv(kDfx, "1", 1);
    expect_rejection(
        [&] {
            return run_bind(0xC0, 0x10, 303);
        },
        "scope=outer outer_calendar_hash=00000000000000c0", "without DFX reference structure"
    );
    expect_rejection(
        [&] {
            return run_bind(0, 0x10, 304, CalendarPgoMode::GraphOnly);
        },
        "scope=graph Graph 880", "without DFX reference structure"
    );
    EXPECT_EQ(non_dfx_cache->outer_calendars.count(0xC0), 1U);
    EXPECT_EQ(non_dfx_cache->graph_plans.count(simpler::percounter::GraphBucketKey{1, 0x10}), 1U);

    // 3. Fresh Callable cache under SIMPLER_HBG_CALENDAR_DFX_ENABLE=1: builds references on MISS,
    //    allows dynamic GM/scalar changes and sub-Graph bucket switches on HIT, and rejects every
    //    outer or sub-Graph structural mutation without corrupting cached plans.
    probe.cache.reset();
    probe.structures.reset();
    const uint64_t builds_1 =
        simpler::percounter::calendar_dfx_reference_build_counter().load(std::memory_order_relaxed);
    const uint64_t compares_1 =
        simpler::percounter::calendar_dfx_reference_compare_counter().load(std::memory_order_relaxed);
    ASSERT_EQ(run_bind(0xD1, 0x10, 1001), 0);
    EXPECT_EQ(
        simpler::percounter::calendar_dfx_reference_build_counter().load(std::memory_order_relaxed), builds_1 + 2
    );
    EXPECT_NE(probe.structures, nullptr);

    // Warm HIT on (0xD1, 0x10) with fresh buffer/scalar + sub-Graph bucket switch (0xD1, 0x20) both succeed!
    ASSERT_EQ(run_bind(0xD1, 0x10, 2002), 0);
    EXPECT_GT(
        simpler::percounter::calendar_dfx_reference_compare_counter().load(std::memory_order_relaxed), compares_1
    );
    ASSERT_EQ(run_bind(0xD1, 0x20, 3003), 0);

    auto dfx_cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(dfx_cache, nullptr);
    const auto &first = dfx_cache->graph_plans.at({1, 0x10}).reference_structure;
    const auto &second = dfx_cache->graph_plans.at({1, 0x20}).reference_structure;
    ASSERT_TRUE(first && second);
    EXPECT_EQ(first, second);
    const auto saved_outer_plan = dfx_cache->outer_calendars.at(0xD1).plan;
    const auto saved_graph_plan = dfx_cache->graph_plans.at(simpler::percounter::GraphBucketKey{1, 0x10}).plan;

    struct Case {
        Mutation mutation;
        const char *scope;
        const char *reason;
    };
    const Case cases[]{
        {Mutation::OuterBlockNum, "scope=outer", "task=0 field=block_num expected=1 actual=2"},
        {Mutation::OuterKernelId, "scope=outer", "task=0 field=kernel_id expected=0 actual=1"},
        {Mutation::OuterTimingSlot, "scope=outer", "task=0 field=timing_slot "},
        {Mutation::OuterFoldedDummyDep, "scope=outer", "field=fanin_count "},
        {Mutation::OuterGraphPosition, "scope=outer", "field=graph_shell_task_id "},
        {Mutation::GraphBlockNum, "scope=graph Graph 880", "task=0 field=block_num expected=1 actual=2"},
        {Mutation::GraphKernelId, "scope=graph Graph 880", "task=0 field=kernel_id expected=0 actual=1"},
        {Mutation::GraphTimingSlot, "scope=graph Graph 880", "task=0 field=timing_slot "},
        {Mutation::GraphPrefetch, "scope=graph Graph 880", "task=0 field=prefetch_word "},
        {Mutation::Empty, "scope=outer", "field=task_count expected=5 actual=0"},
    };
    for (const auto &item : cases) {
        SCOPED_TRACE(item.reason);
        expect_rejection(
            [&] {
                return run_bind(0xD1, 0x10, 4000, CalendarPgoMode::Default, item.mutation);
            },
            item.scope, item.reason
        );
    }

    // Cached plans remain intact and still hit cleanly after rejected mutations.
    EXPECT_EQ(dfx_cache->outer_calendars.at(0xD1).plan, saved_outer_plan);
    EXPECT_EQ(dfx_cache->graph_plans.at(simpler::percounter::GraphBucketKey{1, 0x10}).plan, saved_graph_plan);
    ASSERT_EQ(run_bind(0xD1, 0x10, 5005), 0);
}

TEST_F(CalendarDfxTest, OnlyOuterMissAndStructuralDfxBuildOuterInputs) {
    using namespace simpler::percounter;
    unsetenv(kDfx);
    CalendarPlanningObserver observed;
    const auto mode = CalendarPgoMode::Disabled;
    ASSERT_EQ(run_bind(17, 1, 100, mode), 0);
    EXPECT_EQ(observed.outer_input_builds, 1u);
    const auto cache = std::static_pointer_cast<Cache>(probe.cache);
    const auto plan = cache->outer_calendars.at(17).plan;
    ASSERT_FALSE(plan->tasks.kernel_tasks.empty());
    ASSERT_EQ(plan->tasks.shapes.size(), plan->task_count);
    EXPECT_TRUE(plan->tasks.sinks.empty());
    EXPECT_TRUE(plan->fold.rows.empty());
    EXPECT_EQ(observed.graph_dependency_reads, 1u);
    ASSERT_EQ(run_bind(17, 1, 101, mode, Mutation::OuterKernelId), 0);
    EXPECT_EQ(observed.graph_dependency_reads, 1u);
    ASSERT_EQ(run_bind(17, 2, 102, mode), 0);
    EXPECT_EQ(observed.graph_dependency_reads, 2u);
    ASSERT_EQ(run_bind(17, 1, 103, mode), 0);
    EXPECT_EQ(observed.graph_dependency_reads, 2u);
    EXPECT_EQ(observed.outer_input_builds, 1u);
    ASSERT_NO_FATAL_FAILURE(expect_rejection(
        [&] {
            return run_bind(17, 1, 104, mode, Mutation::OuterTimingSlot);
        },
        "A5 HBG calendar: incompatible outer mapping", "key="
    ));
    EXPECT_EQ(observed.outer_input_builds, 1u);
    EXPECT_EQ(cache->outer_calendars.at(17).plan, plan);
    ASSERT_EQ(run_bind(17, 1, 105, mode), 0);
    EXPECT_EQ(observed.outer_input_builds, 1u);

    probe.cache.reset();
    setenv(kDfx, "1", 1);
    ASSERT_EQ(run_bind(18, 3, 106, mode), 0);
    ASSERT_EQ(run_bind(18, 3, 107, mode), 0);
    EXPECT_EQ(observed.outer_input_builds, 3u);
    EXPECT_EQ(observed.graph_dependency_reads, 4u);
}

TEST_F(CalendarDfxTest, RejectsChangedOrdinaryDimensionsWithDfxOffAndKeepsTheBucket) {
    unsetenv(kDfx);
    ASSERT_FALSE(simpler::percounter::is_calendar_dfx_enabled());
    eps_ = {
        [](const ChipTaskArgs &args) {
            set_outer_bucket(17);
            CoreTaskArgs task;
            task.launch_spec.set_block_num(args.scalar(1));
            MixedKernels kernels{};
            kernels.aic_kernel_id = 0;
            for (uint64_t i = 0; i < args.scalar(0); ++i) {
                ASSERT_TRUE(g_orch_runtime->orchestrator->submit_task(kernels, task).task_id().is_valid());
            }
        },
        capture_orch_bind
    };
    constexpr uint64_t bucket = 17;
    const auto submit = [&](uint64_t count, uint64_t blocks = 4) {
        ChipStorageTaskArgs args;
        args.add_scalar(count);
        args.add_scalar(blocks);
        return bind(runtime, args);
    };
    const auto bind_hot = [&] {
        simpler::percounter::CalendarPlanningObserver observed;
        ASSERT_EQ(submit(1), 0);
        EXPECT_EQ(observed.outer_input_builds, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        EXPECT_EQ(observed.outer.total() + observed.graph.total(), 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    };
    enum class Stage { Training, Published, Cached };
    for (const auto stage : {Stage::Training, Stage::Published, Stage::Cached}) {
        SCOPED_TRACE(static_cast<int>(stage));
        const bool published = stage != Stage::Training;
        probe.cache.reset();
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
            CalendarPgoMode::Default
        );
        ASSERT_EQ(submit(1), 0);
        auto cache = std::static_pointer_cast<Cache>(probe.cache);
        ASSERT_TRUE(cache);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_GT(complete_calendar_sample(runtime), 0U);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        const auto publish = [&] {
            feedback(api_);
            feedback = nullptr;
            ASSERT_EQ(cache->outer_calendars.count(bucket), 1U);
            ASSERT_TRUE(cache->outer_training.empty());
        };
        if (published) {
            ASSERT_NO_FATAL_FAILURE(publish());
        }
        const auto plan =
            published ? cache->outer_calendars.at(bucket).plan : cache->outer_training.at(bucket).plan.lock();
        ASSERT_TRUE(plan);
        ASSERT_EQ(plan->source.row_tasks.size(), 4U);
        if (stage == Stage::Cached) {
            ASSERT_NO_FATAL_FAILURE(bind_hot());
        }
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return submit(2, 2);
            },
            "A5 calendar: plan dimensions mismatch", "planned_tasks=1 current_tasks=2 planned_rows=4 current_rows=4"
        ));
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return submit(1, 8);
            },
            "A5 calendar: plan dimensions mismatch", "planned_tasks=1 current_tasks=1 planned_rows=4 current_rows=8"
        ));
        if (!published) {
            ASSERT_EQ(cache->outer_training.count(bucket), 1U);
            EXPECT_TRUE(cache->outer_calendars.empty());
            ASSERT_NO_FATAL_FAILURE(publish());
        }
        const auto stored = cache->outer_calendars.at(bucket).plan;
        if (published) EXPECT_EQ(stored, plan);
        ASSERT_NO_FATAL_FAILURE(bind_hot());
        EXPECT_EQ(cache->outer_calendars.at(bucket).plan, stored);
    }
}

TEST_F(CalendarDfxTest, EvictionOnlyRebuildsTheMissingScopeAndPinnedRowsSurvive) {
    using namespace simpler::percounter;
    unsetenv(kDfx);
    const auto cache = std::make_shared<Cache>();
    probe.cache = cache;
    cache->outer_calendars.set_max_entries(1);
    cache->graph_plans.set_max_entries(1);
    ASSERT_EQ(run_bind(0, 0, 1, CalendarPgoMode::Disabled), 0);
    const auto pinned = cache->graph_plans.at({1, 0}).plan;
    const auto original = pinned->source.rows;
    const auto outer = cache->outer_calendars.at(0).plan;
    CalendarPlanningObserver observer;
    ASSERT_EQ(run_bind(0, 1, 2, CalendarPgoMode::Disabled), 0);
    EXPECT_EQ(observer.outer.total(), 0u);
    EXPECT_GT(observer.graph.emit, 0u);
    EXPECT_EQ(cache->outer_calendars.at(0).plan, outer);
    EXPECT_EQ(cache->graph_plans.count({1, 0}), 0u);
    EXPECT_EQ(pinned->source.rows, original);
    const auto graph = cache->graph_plans.at({1, 1}).plan;
    observer.outer = {};
    observer.graph = {};
    ASSERT_EQ(run_bind(1, 1, 3, CalendarPgoMode::Disabled), 0);
    EXPECT_GT(observer.outer.emit, 0u);
    EXPECT_EQ(observer.graph.total(), 0u);
    EXPECT_EQ(cache->outer_calendars.count(0), 0u);
    EXPECT_EQ(cache->graph_plans.at({1, 1}).plan, graph);
    ASSERT_EQ(run_bind(1, 0, 4, CalendarPgoMode::Disabled), 0);
    EXPECT_NE(cache->graph_plans.at({1, 0}).plan, pinned);
}

TEST_F(CalendarDfxTest, LateFeedbackCannotPublishOverNewTrainingOrKeepARegistrationAlive) {
    unsetenv(kDfx);
    std::function<void(const HostApi &)> pending;
    ASSERT_EQ(run_bind(42, 9, 1, CalendarPgoMode::Default, Mutation::None, &pending), 0);
    auto cache = std::static_pointer_cast<Cache>(probe.cache);
    const auto prior_api = api_;
    const auto token = cache->next_training_token++;
    cache->outer_training.at(42).token = token;
    cache->graph_training.at({1, 9}).token = token;
    pending(prior_api);
    pending = nullptr;
    EXPECT_TRUE(cache->outer_calendars.empty());
    EXPECT_TRUE(cache->graph_plans.empty());
    EXPECT_EQ(cache->outer_training.at(42).token, token);
    EXPECT_EQ(cache->graph_training.at({1, 9}).token, token);
    ASSERT_EQ(run_bind(43, 10, 2, CalendarPgoMode::Default, Mutation::None, &pending), 0);
    const auto old_api = api_;
    std::weak_ptr<Cache> registration = cache;
    cache.reset();
    probe.cache.reset();
    ASSERT_TRUE(registration.expired());
    ASSERT_EQ(run_bind(43, 10, 3, CalendarPgoMode::Disabled), 0);
    cache = std::static_pointer_cast<Cache>(probe.cache);
    const auto outer = cache->outer_calendars.at(43).plan;
    const auto graph = cache->graph_plans.at({1, 10}).plan;
    pending(old_api);
    EXPECT_EQ(cache->outer_calendars.at(43).plan, outer);
    EXPECT_EQ(cache->graph_plans.at({1, 10}).plan, graph);
}

TEST_F(CalendarDfxTest, StorageAccountingIncludesBorrowedRetiredAndTrainingRows) {
    using namespace simpler::percounter;
    auto cache = std::make_shared<Cache>();
    probe.cache = cache;
    cache->graph_plans.set_max_entries(1);
    const auto storage = cache->storage;
    std::function<void(const HostApi &)> pending;
    ASSERT_EQ(run_bind(42, 9, 1, CalendarPgoMode::Default, Mutation::None, &pending), 0);
    ASSERT_TRUE(pending);
    const auto training = storage->training.load();
    const auto encoded = storage->encoded.load();
    EXPECT_GT(training, 0u);
    EXPECT_GT(encoded, 0u);
    ASSERT_EQ(run_bind(42, 9, 2, CalendarPgoMode::Default), 0);
    EXPECT_EQ(storage->live.load(), training + encoded);
    pending(api_);
    pending = nullptr;
    EXPECT_EQ(storage->training.load(), 0u);
    auto pinned = cache->graph_plans.at({1, 9}).plan;
    const auto bytes = sizeof(*pinned) + calendar_storage_bytes(pinned->source);
    ASSERT_EQ(run_bind(42, 10, 3, CalendarPgoMode::Disabled), 0);
    const auto peak = storage->live.load();
    EXPECT_GE(storage->peak.load(), peak);
    EXPECT_EQ(cache->graph_plans.count({1, 9}), 0u);
    pinned.reset();
    EXPECT_EQ(storage->live.load() + bytes, peak);
    probe.cache.reset();
    cache.reset();
    EXPECT_EQ(storage->live.load(), 0u);
}

TEST_F(CalendarDfxTest, RevisitingResidentGraphAfter257BucketsDoesNotPlanAgain) {
    using namespace simpler::percounter;
    unsetenv(kDfx);
    const auto start = range_calendar_detail::barrier_planning_call_counter().load();
    for (uint64_t key = 0; key < 257; ++key) {
        ASSERT_EQ(run_bind(0, key, key + 1, CalendarPgoMode::Disabled), 0);
    }
    const auto cache = std::static_pointer_cast<Cache>(probe.cache);
    ASSERT_EQ(cache->graph_plans.size(), 257U);
    const GraphBucketKey first{1, 0};
    const auto plan = cache->graph_plans.at(first).plan;
    const auto barriers = range_calendar_detail::barrier_planning_call_counter().load();
    const auto waits = range_calendar_detail::paced_wait_planning_call_counter().load();
    ASSERT_GT(barriers, start);
    ASSERT_EQ(run_bind(0, 0, 301, CalendarPgoMode::Default), 0);
    EXPECT_EQ(cache->graph_plans.at(first).plan, plan);
    EXPECT_EQ(range_calendar_detail::barrier_planning_call_counter().load(), barriers);
    EXPECT_EQ(range_calendar_detail::paced_wait_planning_call_counter().load(), waits);
}

TEST_F(CalendarDfxTest, RejectsChangedGraphRowsBeforeReusingTheImageWithDfxOff) {
    unsetenv(kDfx);
    ASSERT_FALSE(simpler::percounter::is_calendar_dfx_enabled());
    ASSERT_EQ(run_bind(17, 3, 101), 0);
    ASSERT_EQ(run_bind(17, 3, 102), 0);
    const auto cache = std::static_pointer_cast<Cache>(probe.cache);
    ASSERT_TRUE(cache);
    const auto image = cache->graph_plans.at({1, 3}).plan;
    ASSERT_TRUE(image);
    ASSERT_NO_FATAL_FAILURE(expect_rejection(
        [&] {
            return run_bind(17, 3, 103, CalendarPgoMode::Default, Mutation::GraphBlockNum);
        },
        "A5 calendar: plan dimensions mismatch", "planned_tasks=1 current_tasks=1 planned_rows=1 current_rows=2"
    ));
    ASSERT_EQ(run_bind(17, 3, 104), 0);
    EXPECT_EQ(cache->graph_plans.at({1, 3}).plan, image);
}

TEST_F(CalendarDfxTest, DisabledPgoReusesPendingTrainingWithoutReplacingIt) {
    setenv(kDfx, "1", 1);
    std::function<void(const HostApi &)> pending;
    ASSERT_EQ(run_bind(0x42, 0x10, 100, CalendarPgoMode::Default, Mutation::None, &pending), 0);
    ASSERT_TRUE(pending);
    auto cache = std::static_pointer_cast<Cache>(probe.cache);
    ASSERT_TRUE(cache);

    ASSERT_NO_FATAL_FAILURE(expect_warm_bind(101, CalendarPgoMode::Disabled, "REUSE", "REUSE"));
    EXPECT_EQ(probe.sample_requests, 1u);
    EXPECT_TRUE(cache->outer_calendars.empty());
    EXPECT_TRUE(cache->graph_plans.empty());
    EXPECT_EQ(cache->outer_training.size(), 1u);
    EXPECT_EQ(cache->graph_training.size(), 1u);
    pending(api_);
    pending = {};
    const auto outer = cache->outer_calendars.at(0x42).plan;
    const auto graph = cache->graph_plans.at({1, 0x10}).plan;
    ASSERT_NO_FATAL_FAILURE(expect_warm_bind(102, CalendarPgoMode::Disabled, "HIT", "HIT"));
    EXPECT_EQ(cache->outer_calendars.at(0x42).plan, outer);
    EXPECT_EQ(cache->graph_plans.at({1, 0x10}).plan, graph);
}

#if defined(__linux__)
struct CalendarPublication {
    pthread_mutex_t *mutex;
    HostApi api;
    std::function<void(const HostApi &)> feedback;
};
thread_local CalendarPublication *on_calendar_unlock = nullptr;

extern "C" int __real_pthread_mutex_unlock(pthread_mutex_t *);
extern "C" int __wrap_pthread_mutex_unlock(pthread_mutex_t *mutex) {
    const int rc = __real_pthread_mutex_unlock(mutex);
    auto *publication = on_calendar_unlock;
    if (rc == 0 && publication && mutex == publication->mutex) {
        on_calendar_unlock = nullptr;
        publication->feedback(publication->api);
        publication->feedback = {};
    }
    return rc;
}

TEST_F(HbgCalendarStorageTest, ConcurrentResourceMiss) {
    using namespace simpler::percounter;
    const HostApiOps ops = IsolatedBindBank::make_ops();
    TestHostOrchEntryPoints overlap_eps{
        +[](const ChipTaskArgs &input) {
            tl_overlap_orch_ctx->ops->set_outer_calendar_hash(tl_overlap_orch_ctx, 0x101);
            auto &orch = *tl_overlap_orch_ctx->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId producers[] = {
                orch.submit_task(kernels, args).task_id(), orch.submit_task(kernels, args).task_id()
            };
            ASSERT_TRUE(
                orch.submit_task_with_resource_deps(kernels, args, &producers[input.scalar(0)], 1).task_id().is_valid()
            );
        },
        overlap_orch_bind
    };
    RuntimeEnv overlap_env;
    overlap_env.ring_task_window[0] = 16;
    WorkerLayoutPtr overlap_layout;
    ASSERT_EQ(resolve_worker_layout_impl(overlap_env, overlap_layout, nullptr), 0);

    // Pause the first bind immediately after the cold lookup. The second
    // bind registers its seed or publishes a static plan before we resume.
    for (const auto mode : {CalendarPgoMode::Default, CalendarPgoMode::Disabled}) {
        SCOPED_TRACE(static_cast<int>(mode));
        const bool training = mode == CalendarPgoMode::Default;
        for (bool changed : {false, true}) {
            SCOPED_TRACE(changed);
            IsolatedBindBank bank1;
            bank1.notify_base = 0x51000000ULL;
            HostApi api1(
                &bank1, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated,
                CalendarPgoMode::Default
            );
            Runtime rt1;
            init_runtime(rt1, 2);
            CallableTableSet tables1;
            tables1.install(rt1, 0x11000ULL);

            IsolatedBindBank bank2;
            bank2.notify_base = 0x62000000ULL;
            HostApi api2(&bank2, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Isolated, mode);
            Runtime rt2;
            init_runtime(rt2, 2);
            CallableTableSet tables2;
            tables2.install(rt2, 0x11000ULL);

            auto cleanup_runtimes = RAIIScopeGuard([&]() {
                EXPECT_EQ(release_run_bindings_impl(&rt2, &api2), 0);
                EXPECT_EQ(release_run_bindings_impl(&rt1, &api1), 0);
            });
            auto cache = std::make_shared<CalendarCache>();
            bank1.cache = cache;
            bank2.cache = cache;

            const auto selected = [&] {
                return training ? cache->outer_training.at(0x101).plan.lock() : cache->outer_calendars.at(0x101).plan;
            };
            std::shared_ptr<const OuterCalendarPlan> initial;
            CalendarPublication publication{
                cache->mutex.native_handle(), api2, [&](const HostApi &) {
                    std::thread second([&] {
                        ChipStorageTaskArgs args;
                        args.add_scalar(changed ? 1 : 0);
                        ASSERT_EQ(
                            bind_callable_to_runtime_impl(&rt2, &api2, &args, &overlap_eps, overlap_layout.get()), 0
                        );
                        ASSERT_EQ(bool(rt2.pending_publication().on_execution_complete), training);
                        initial = selected();
                    });
                    second.join();
                }
            };
            on_calendar_unlock = &publication;
            auto reset = RAIIScopeGuard([] {
                on_calendar_unlock = nullptr;
            });
            ChipStorageTaskArgs args;
            args.add_scalar(0);
            const auto rc = bind_callable_to_runtime_impl(&rt1, &api1, &args, &overlap_eps, overlap_layout.get());
            ASSERT_FALSE(publication.feedback);
            ASSERT_TRUE(initial);
            EXPECT_EQ(selected(), initial);
            EXPECT_TRUE(cache->outer_builders.empty());
            EXPECT_EQ(cache->next_training_token, training ? 2u : 1u);
            EXPECT_EQ(rc, changed ? PTO_RUNTIME_ERR_INVALID_ARGUMENT : 0);
            EXPECT_FALSE(rt1.pending_publication().on_execution_complete);
        }
    }
}

TEST_F(CalendarDfxTest, ColdOuterBindChecksTheReferencePublishedAfterLookup) {
    setenv(kDfx, "1", 1);
    constexpr auto mode = CalendarPgoMode::Disabled;
    ASSERT_EQ(run_bind(0x42, 0x10, 100, mode), 0);
    const auto winner = std::static_pointer_cast<Cache>(probe.cache)->outer_calendars.at(0x42);
    ASSERT_TRUE(winner.reference_structure);

    for (bool training : {false, true}) {
        SCOPED_TRACE(training);
        auto cache = std::make_shared<Cache>();
        probe.cache = cache;
        // Publish the competing bind's plan immediately after the first lookup misses.
        CalendarPublication publication{
            cache->mutex.native_handle(), api_, [&](const HostApi &) {
                const std::scoped_lock lock(cache->mutex);
                if (training) {
                    cache->outer_training.emplace(
                        0x42, simpler::percounter::OuterTrainingSeed{1, winner.plan, winner.reference_structure}
                    );
                } else {
                    ASSERT_TRUE(cache->publish_outer(0x42, winner));
                }
            }
        };
        on_calendar_unlock = &publication;
        auto reset = RAIIScopeGuard([] {
            on_calendar_unlock = nullptr;
        });
        // Keep the dimensions identical so only the exact DFX comparison can reject the bind.
        simpler::percounter::CalendarPlanningObserver observed;
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return run_bind(0x42, 0x10, 101, mode, Mutation::OuterKernelId);
            },
            "scope=outer outer_calendar_hash=0000000000000042", "field=kernel_id expected=0 actual=1"
        ));
        ASSERT_FALSE(publication.feedback);
        EXPECT_TRUE(cache->outer_builders.empty());
        EXPECT_EQ(observed.outer.total(), 0U);
        ASSERT_EQ(run_bind(0x42, 0x10, 102, mode), 0);
        if (training) {
            EXPECT_TRUE(cache->outer_calendars.empty());
            EXPECT_EQ(cache->outer_training.at(0x42).plan.lock(), winner.plan);
        } else {
            EXPECT_TRUE(cache->outer_training.empty());
            EXPECT_EQ(cache->outer_calendars.at(0x42).plan, winner.plan);
        }
    }
}

TEST_F(CalendarDfxTest, ColdGraphBindRechecksBeforeDecodingDependencies) {
    using namespace simpler::percounter;
    unsetenv(kDfx);
    constexpr auto mode = CalendarPgoMode::Disabled;
    const GraphBucketKey key{1, 0x10};
    ASSERT_EQ(run_bind(0x42, key.calendar_hash, 100, mode), 0);
    const auto origin = std::static_pointer_cast<Cache>(probe.cache);
    const auto &winner = origin->graph_plans.at(key);
    for (bool training : {false, true}) {
        SCOPED_TRACE(training);
        auto cache = std::make_shared<Cache>();
        probe.cache = cache;
        ASSERT_TRUE(cache->publish_outer(0x42, origin->outer_calendars.at(0x42)));
        CalendarPublication after_graph{
            cache->mutex.native_handle(), api_, [&](const HostApi &) {
                const std::scoped_lock lock(cache->mutex);
                if (training) cache->graph_training.emplace(key, GraphTrainingSeed{winner.plan, {}, 1});
                else ASSERT_TRUE(cache->publish_graph(key, winner));
            }
        };
        // The outer lookup hits. The next cache unlock follows the Graph miss.
        CalendarPublication after_outer{cache->mutex.native_handle(), api_, [&](const HostApi &) {
                                            on_calendar_unlock = &after_graph;
                                        }};
        on_calendar_unlock = &after_outer;
        auto reset = RAIIScopeGuard([] {
            on_calendar_unlock = nullptr;
        });
        CalendarPlanningObserver observed;
        ASSERT_EQ(run_bind(0x42, key.calendar_hash, 101, mode), 0);
        ASSERT_FALSE(after_graph.feedback);
        EXPECT_EQ(observed.graph_dependency_reads, 0U);
        EXPECT_EQ(observed.graph.total(), 0U);
        EXPECT_EQ(observed.outer.total(), 0U);
        EXPECT_EQ(cache->graph_training.count(key), training ? 1U : 0U);
        EXPECT_EQ(cache->graph_plans.count(key), training ? 0U : 1U);
    }
}

TEST_F(CalendarDfxTest, GraphLookupValidatesTheReferenceOfTheSelectedPlan) {
    using namespace simpler::percounter;
    setenv(kDfx, "1", 1);
    constexpr auto mode = CalendarPgoMode::Disabled;
    const GraphBucketKey key{1, 0x10};
    ASSERT_EQ(run_bind(0x42, key.calendar_hash, 100, mode), 0);
    const auto origin = std::static_pointer_cast<Cache>(probe.cache);
    const auto winner = origin->graph_plans.at(key).plan;
    const auto check = [&](bool training, bool after_miss, const CalendarDfxReference &ref) {
        SCOPED_TRACE(training);
        SCOPED_TRACE(after_miss);
        auto cache = std::make_shared<Cache>();
        probe.cache = cache;
        ASSERT_TRUE(cache->publish_outer(0x42, origin->outer_calendars.at(0x42)));
        // Inject a bucket before either lookup without changing the process-wide DFX setting.
        CalendarPublication publish{cache->mutex.native_handle(), api_, [&](const HostApi &) {
                                        const std::scoped_lock lock(cache->mutex);
                                        if (training)
                                            cache->graph_training.emplace(key, GraphTrainingSeed{winner, ref, 1});
                                        else ASSERT_TRUE(cache->publish_graph(key, {winner, ref}));
                                    }};
        CalendarPublication outer{cache->mutex.native_handle(), api_, [&](const HostApi &) {
                                      on_calendar_unlock = &publish;
                                  }};
        on_calendar_unlock = after_miss ? &outer : &publish;
        auto reset = RAIIScopeGuard([] {
            on_calendar_unlock = nullptr;
        });
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return run_bind(0x42, key.calendar_hash, 101, mode);
            },
            "scope=graph Graph 880", ref ? "structure mismatch" : "without DFX reference structure"
        ));
        EXPECT_FALSE(publish.feedback);
        const auto *saved = cache->graph_reference(key);
        ASSERT_NE(saved, nullptr);
        EXPECT_EQ(*saved, ref);
        EXPECT_EQ(training ? cache->graph_training.at(key).plan.lock() : cache->graph_plans.at(key).plan, winner);
    };
    for (bool training : {false, true}) {
        for (bool after_miss : {false, true}) {
            check(training, after_miss, {});
            check(training, after_miss, std::make_shared<const std::vector<uint64_t>>());
        }
    }
}

TEST_F(CalendarDfxTest, OuterLookupPinsTrainingSeedsAcrossPublication) {
    // With DFX off, the first cache unlock ends the outer lookup. Complete
    // training there, before the same bind can look up another cache entry.
    unsetenv(kDfx);
    for (auto mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly, CalendarPgoMode::Disabled}) {
        SCOPED_TRACE(static_cast<int>(mode));
        probe.cache.reset();
        probe.sample_requests = 0;
        std::function<void(const HostApi &)> pending;
        ASSERT_EQ(run_bind(0x42, 0x10, 100, CalendarPgoMode::Default, Mutation::None, &pending), 0);
        ASSERT_TRUE(pending);
        auto cache = std::static_pointer_cast<Cache>(probe.cache);
        ASSERT_TRUE(cache);
        ASSERT_EQ(cache->outer_training.count(0x42), 1u);
        ASSERT_TRUE(cache->outer_calendars.empty());

        CalendarPublication publication{cache->mutex.native_handle(), api_, std::move(pending)};
        on_calendar_unlock = &publication;
        auto reset = RAIIScopeGuard([] {
            on_calendar_unlock = nullptr;
        });
        simpler::percounter::CalendarPlanningObserver observed;
        ASSERT_NO_FATAL_FAILURE(expect_warm_bind(101, mode, "REUSE", "HIT"));
        EXPECT_EQ(observed.outer_input_builds, 0u);
        EXPECT_EQ(observed.graph_dependency_reads, 0u);
        ASSERT_FALSE(publication.feedback);
        EXPECT_TRUE(cache->outer_training.empty());
        ASSERT_EQ(cache->outer_calendars.count(0x42), 1u);
        const auto published = cache->outer_calendars.at(0x42).plan;
        ASSERT_NO_FATAL_FAILURE(expect_warm_bind(102, mode, "HIT", "HIT"));
        EXPECT_EQ(probe.sample_requests, 1u);
        EXPECT_EQ(cache->outer_calendars.at(0x42).plan, published);
    }
}
#endif

TEST_F(CalendarDfxTest, VerifiesPendingTrainingBeforeAndAfterPublication) {
    const simpler::percounter::GraphBucketKey key{1, 0x10};
    for (const auto which : {DfxSyncTask::Outer, DfxSyncTask::Graph}) {
        sync_task = which;
        const bool outer = sync_task == DfxSyncTask::Outer;
        const auto mode = outer ? CalendarPgoMode::Default : CalendarPgoMode::GraphOnly;
        const auto change = outer ? Mutation::OuterKernelId : Mutation::GraphKernelId;
        const auto *scope = outer ? "scope=outer outer_calendar_hash=0000000000000042" : "scope=graph Graph 880";
        for (bool start_enabled : {true, false}) {
            SCOPED_TRACE(scope);
            SCOPED_TRACE(start_enabled);
            probe.cache.reset();
            probe.structures.reset();
            setenv(kDfx, start_enabled ? "1" : "0", 1);
            std::function<void(const HostApi &)> pending;
            ASSERT_EQ(run_bind(0x42, 0x10, 100, mode, Mutation::None, &pending), 0);
            ASSERT_TRUE(pending);
            auto cache = std::static_pointer_cast<Cache>(probe.cache);
            ASSERT_TRUE(cache);
            ASSERT_EQ(outer ? cache->outer_training.count(0x42) : cache->graph_training.count(key), 1u);
            const auto recorded = outer ? cache->outer_training.at(0x42).reference_structure :
                                          cache->graph_training.at(key).reference_structure;
            ASSERT_EQ(static_cast<bool>(recorded), start_enabled);
            // A Config reference must not mask a missing bucket reference.
            probe.structures.reset();
            setenv(kDfx, "1", 1);
            const auto reject = [&] {
                expect_rejection(
                    [&] {
                        // Keep the outer bucket cold when testing a Graph without a DFX reference.
                        const auto hash = !outer && !start_enabled ? 0x43 : 0x42;
                        return run_bind(hash, 0x10, 101, mode, start_enabled ? change : Mutation::None);
                    },
                    scope, start_enabled ? "field=kernel_id expected=0 actual=1" : "without DFX reference structure"
                );
            };
            ASSERT_NO_FATAL_FAILURE(reject());
            ASSERT_EQ(outer ? cache->outer_calendars.count(0x42) : cache->graph_plans.count(key), 0u);
            pending(api_);
            pending = nullptr;
            EXPECT_TRUE(cache->outer_training.empty());
            EXPECT_TRUE(cache->graph_training.empty());
            ASSERT_EQ(outer ? cache->outer_calendars.count(0x42) : cache->graph_plans.count(key), 1u);
            EXPECT_EQ(
                outer ? cache->outer_calendars.at(0x42).reference_structure :
                        cache->graph_plans.at(key).reference_structure,
                recorded
            );
            ASSERT_NO_FATAL_FAILURE(reject());
            if (start_enabled) ASSERT_EQ(run_bind(0x42, 0x10, 102, mode), 0);
        }
    }
}
#endif

TEST_F(HbgCalendarStorageTest, PhaseStorageUsesThisInvocationRatherThanTheRunnerLevel) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(api_.chip_swimlane_level(), 0U);
    runtime.dev.chip_swimlane_level = 0;
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_FALSE(runtime.pending_publication().prerequisites.empty());
    const size_t plain_bytes = runtime.pending_publication().prerequisites.back().bytes;
    EXPECT_EQ(fake_.scheduler_profiles[0].device, nullptr);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    runtime.dev.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_FALSE(runtime.pending_publication().prerequisites.empty());
    EXPECT_EQ(runtime.pending_publication().prerequisites.back().bytes, plain_bytes);
    ASSERT_NE(fake_.scheduler_profiles[0].device_published, nullptr);
#if __has_include("scheduler/wire_types.h")
    const auto *control = calendar_control(runtime);
    ASSERT_NE(control, nullptr);
    EXPECT_EQ(control->profiling_address, reinterpret_cast<uint64_t>(fake_.scheduler_profiles[0].device_published));
    EXPECT_EQ(control->profiling_bytes, fake_.scheduler_profiles[0].capacity);
#endif
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(api_.chip_swimlane_level(), 0U) << "the runner still describes the predecessor";
}

// A wider graph needs more state than the slot retained, so the slot replaces
// its block — and a narrower run afterwards fits what the wider one left.
TEST_F(HbgCalendarStorageTest, AWiderRunGrowsItsSlotAndANarrowerOneReusesIt) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    ChipStorageTaskArgs args;

    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(slot(0).grows, 1);
    void *const narrow = slot(0).device;
    const size_t narrow_capacity = slot(0).capacity;

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    eps_ = {two_task_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(slot(0).grows, 2) << "a wider graph does not fit the retained capacity";
    void *const wide = slot(0).device;
    EXPECT_NE(wide, narrow);
    EXPECT_GT(slot(0).capacity, narrow_capacity);
    EXPECT_EQ(fake_.live.count(narrow), 0u) << "the predecessor is released once the replacement is recorded";
    // The publication names the aligned base this acquire handed out. That base
    // sits inside the raw allocation above and equals it only when the
    // allocator happened to return an aligned address, so the two are asserted
    // separately: one is what a free takes, the other what the device reads.
    EXPECT_EQ(published_scheduler_target(runtime), slot(0).device_published);
    EXPECT_GE(
        static_cast<const uint8_t *>(published_scheduler_target(runtime)), static_cast<const uint8_t *>(slot(0).device)
    );
    EXPECT_LT(
        static_cast<const uint8_t *>(published_scheduler_target(runtime)),
        static_cast<const uint8_t *>(slot(0).device) + slot(0).capacity
    );

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(slot(0).grows, 2) << "a narrower run reuses what the wider one left";
    EXPECT_EQ(slot(0).device, wide);
}

// Two pipeline slots prepare at once, so their storage cannot be one block.
TEST_F(HbgCalendarStorageTest, TwoPipelineSlotsHoldDistinctStorage) {
    Runtime first;
    Runtime second;
    init_runtime(first);
    init_runtime(second);
    auto cleanup_first = cleanup_runtime(first);
    install_callable_tables(first);
    second.set_host_callable_table(object_table_, 1, nullptr);
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    HostApi other_slot{nullptr, 1, 1, &fake_ops()};
    auto cleanup_second = RAIIScopeGuard([&second, &other_slot]() {
        EXPECT_EQ(release_run_bindings_impl(&second, &other_slot), 0);
    });

    ASSERT_EQ(bind(first, args), 0);
    ASSERT_EQ(bind(second, args, 8, 0, &other_slot), 0);

    EXPECT_EQ(slot(0).grows, 1);
    EXPECT_EQ(slot(1).grows, 1);
    EXPECT_NE(slot(0).device, nullptr);
    EXPECT_NE(slot(1).device, nullptr);
    EXPECT_NE(slot(0).device, slot(1).device) << "one slot's state must not be the other's";
    EXPECT_NE(first.dev.scheduler_bootstrap.worker_context_base, second.dev.scheduler_bootstrap.worker_context_base);
}

// Graph and ordinary runs publish calendar storage owned by their slot.
TEST_F(HbgCalendarStorageTest, AGraphRunPublishesItsOwnCalendarStorage) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    ChipStorageTaskArgs args;

    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(slot(0).grows, 1);
    void *const retained = slot(0).device;
    const uint32_t resident_mode = runtime.dev.scheduler_bootstrap.runtime_mode;
    ASSERT_NE(resident_mode, 0u);
    const int acquires_after_resident = fake_.scheduler_acquires;

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    eps_ = {recording_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    const auto &pending = runtime.pending_publication();
    ASSERT_EQ(pending.prerequisites.size(), 2u);
    EXPECT_EQ(fake_.section_publications, 1u);
    EXPECT_EQ(runtime.get_graph_section_source(), GraphSectionSource::LaunchEnvelope);
    EXPECT_EQ(runtime.dev.scheduler_bootstrap.runtime_mode, resident_mode);
    const auto &region = pending.prerequisites.back();
    EXPECT_EQ(region.device_target, slot(0).device_published);
    EXPECT_GE(runtime.dev.scheduler_bootstrap.worker_context_base, reinterpret_cast<uint64_t>(region.device_target));
    EXPECT_LT(
        runtime.dev.scheduler_bootstrap.worker_context_base,
        reinterpret_cast<uint64_t>(region.device_target) + region.bytes
    );
    EXPECT_EQ(fake_.scheduler_acquires, acquires_after_resident + 1);
    EXPECT_EQ(fake_.live.count(slot(0).device), 1u);
    if (slot(0).device != retained) EXPECT_EQ(fake_.live.count(retained), 0u);
}

// Caller-write declarations remain a queue/lifetime contract. They do not grant
// host orchestration permission to dereference a DEVICE tensor.
TEST_F(HbgHostAccessContractTest, DeviceHostAccessIsRejectedRegardlessOfProducerReadiness) {
    for (bool pending_producer : {false, true}) {
        SCOPED_TRACE(pending_producer);
        access_ = HostAccessProbe{};
        writes_ = CallerDeviceWriteState{};
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        // Deliberately not host-readable: even an undeclared producer must not
        // cause a host load, map, or D2H fallback.
        const uint32_t shape[] = {64};
        ChipTensor tensor;
        tensor.init_external(reinterpret_cast<void *>(1), 64, shape, 1, DataType::UINT8, AddressSpace::DEVICE);
        if (pending_producer) writes_.declared_by_other_run.emplace_back(1, 64);
        ChipStorageTaskArgs args;
        args.add_tensor(tensor);
        EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(writes_.query_calls, 0);
        EXPECT_EQ(fake_.copy_count, 0);
    }
}

// A run declares its writable device arguments during binding.
// That declaration is what another run's build reads, so it has to be in place before this bind
// runs its orchestration.
TEST_F(HbgHostAccessContractTest, AnOutputDeviceTensorIsDeclaredAsProducedBeforeOrchestration) {
    eps_ = {empty_orch_entry, empty_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> produced(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(produced));
    args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;

    ASSERT_EQ(bind(runtime, args), 0);
    if (kMakerDeclaresCallerWrites) {
        EXPECT_EQ(writes_.declare_calls, 1);
        ASSERT_EQ(writes_.declared_by_this_run.size(), 1u);
        EXPECT_EQ(writes_.declared_by_this_run[0].first, reinterpret_cast<uint64_t>(produced.data()));
        EXPECT_EQ(writes_.declared_by_this_run[0].second, produced.size());
    } else {
        // This maker states nothing, so no other run's build is made to wait by this one.
        EXPECT_EQ(writes_.declare_calls, 0);
        EXPECT_TRUE(writes_.declared_by_this_run.empty());
    }
    // Declaring a device write requires no host tensor access.
    EXPECT_EQ(access_.error, 0);
}

// An INOUT device tensor is produced too, so it is declared. Read-before-write is still a write.
TEST_F(HbgHostAccessContractTest, AnInoutDeviceTensorIsDeclaredAsProduced) {
    eps_ = {empty_orch_entry, empty_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> inout(64, 0x22);
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(inout));
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(fake_.retained_queries, 0);
    EXPECT_EQ(writes_.declared_by_this_run.size(), kMakerDeclaresCallerWrites ? 1u : 0u);
}

// A statement the platform could not record is never reported as made: the bind fails, ahead of
// the orchestration that would otherwise build a graph writing bytes no other run knows about.
TEST_F(HbgHostAccessContractTest, ADeclarationThatCannotBeRecordedFailsTheBind) {
    eps_ = {empty_orch_entry, empty_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> produced(64, 0x33);
    writes_.declare_rc = PTO_RUNTIME_ERR_INTERNAL;
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(produced));
    args.tensor(0).tag = TensorArgType::OUTPUT_EXISTING;

    if (kMakerDeclaresCallerWrites) {
        EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(writes_.declare_calls, 1);
        // Before orchestration: the graph build never ran, so it read nothing and latched nothing.
        EXPECT_TRUE(access_.reads.empty());
    } else {
        // This maker asks the platform for no statement, so there is none to fail and the bind is
        // unaffected by a table that would have refused one.
        EXPECT_EQ(bind(runtime, args), 0);
        EXPECT_EQ(writes_.declare_calls, 0);
    }
    EXPECT_EQ(access_.error, 0);
}

TEST_F(HbgHostAccessContractTest, AnEarlierFatalSurvivesARefusedHostRead) {
    for (int32_t code : {SIMPLER_ERROR_FANIN_CAPACITY_EXCEEDED, SIMPLER_ERROR_INVALID_ARGS}) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        access_.pre_fatal = code;
        std::vector<uint8_t> device(64, 0x7f);
        ChipStorageTaskArgs args;
        args.add_tensor(child_memory_tensor(device));
        EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(code));
        EXPECT_EQ(access_.error, code);
        EXPECT_EQ(writes_.query_calls, 0);
    }
}

TEST_F(HbgHostAccessContractTest, ADeviceTensorWithoutADirectionIsRefused) {
    eps_ = {empty_orch_entry, empty_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> produced(64, 0x5e);
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(produced));

    args.tensor(0).tag = TensorArgType::NO_DEP;
    EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_TRUE(access_.reads.empty());
    EXPECT_EQ(writes_.declare_calls, 0);
}

// A host-memory argument is unaffected by any declaration: its region is the caller buffer this
// bind receives explicitly, and the device-readability query is never asked.
TEST_F(HbgHostAccessContractTest, AHostArgumentIsNeverRefusedByADeclaration) {
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> payload(64, 0x41);
    writes_.declared_by_other_run.emplace_back(reinterpret_cast<uint64_t>(payload.data()), payload.size());
    ChipStorageTaskArgs args;
    auto tensor = host_tensor(payload);
    tensor.transfer = TensorTransfer::NONE;
    args.add_tensor(tensor);

    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(access_.error, 0);
    EXPECT_EQ(writes_.query_calls, 0);
}

TEST_F(HbgBindLedgerTest, CarrierRefusalPreventsGraphPublication) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    fake_.refuse_section = true;
    EXPECT_NE(bind(runtime, args), 0);
    EXPECT_EQ(runtime.get_graph_section_source(), GraphSectionSource::None);
    EXPECT_EQ(runtime.get_graph_section_bytes(), 0u);
    EXPECT_TRUE(runtime.pending_publication().prerequisites.empty());
}

// A run with no Graph task names no section, so a reader cannot be handed a
// predecessor's bytes on a reused slot.
TEST_F(HbgBindLedgerTest, AnOrdinaryRunAfterAGraphRunNamesNoSection) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    // The ordinary run below selects a5's AICore scheduler, which resolves every
    // task's callable at bind, so this run needs the Host view a registration would
    // have installed.
    install_callable_tables(runtime);
    ChipStorageTaskArgs args;

    eps_ = {recording_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(runtime.get_graph_section_source(), GraphSectionSource::LaunchEnvelope);
    EXPECT_NE(runtime.get_graph_section_bytes(), 0u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    fake_.section_publications = 0;
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(fake_.section_publications, 0u);
    EXPECT_EQ(runtime.get_graph_section_source(), GraphSectionSource::None);
    EXPECT_EQ(runtime.get_graph_section_bytes(), 0u);
}

TEST_F(HbgBindLedgerTest, RejectsUnsupportedTransferBeforeReadingEarlierArguments) {
    Runtime runtime;
    init_runtime(runtime);
    const uint32_t shape[] = {16};
    // Any copy of the first input is a fault, not a weak copy-count assertion.
    const ChipTensor first = make_tensor_external(reinterpret_cast<void *>(1), shape, 1, DataType::UINT8);
    for (auto transfer :
         {TensorTransfer::H2D, TensorTransfer::D2H, TensorTransfer::MAP, static_cast<TensorTransfer>(255)}) {
        SCOPED_TRACE(static_cast<int>(transfer));
        ChipTensor invalid = first;
        invalid.transfer = transfer;
        if (transfer == TensorTransfer::H2D) invalid.address_space = AddressSpace::DEVICE;
        ChipStorageTaskArgs args;
        args.add_tensor(first);
        args.add_tensor(invalid);
        EXPECT_EQ(
            bind(runtime, args),
            transfer == TensorTransfer::MAP ? PTO_RUNTIME_ERR_UNSUPPORTED : PTO_RUNTIME_ERR_INVALID_ARGUMENT
        );
        EXPECT_EQ(fake_.copy_count, 0);
        EXPECT_TRUE(fake_.live.empty());
    }
}

TEST_F(HbgBindLedgerTest, HostBindingStagesOnlyTheDenseSingletonViewAndPreservesStrides) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> storage(127, 0x37);
    const uint32_t shape[] = {64, 1};
    const uint32_t gapped_strides[] = {2, 64};
    ChipStorageTaskArgs gapped;
    gapped.add_tensor(make_tensor_strided(storage.data(), shape, gapped_strides, 2, DataType::UINT8));
    EXPECT_EQ(bind(runtime, gapped), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_FALSE(runtime.has_pending_outputs());

    const uint32_t dense_strides[] = {1, 64};
    ChipStorageTaskArgs dense;
    dense.add_tensor(make_tensor_strided(storage.data(), shape, dense_strides, 2, DataType::UINT8));
    ASSERT_EQ(bind(runtime, dense), 0);
    ASSERT_EQ(runtime.get_orch_args().tensor_count(), 1);
    const auto &bound = runtime.get_orch_args().tensor(0);
    ASSERT_NE(bound.data_as<uint8_t>(), nullptr);
    EXPECT_EQ(bound.nbytes(), 64u);
    EXPECT_EQ(std::memcmp(bound.data_as<uint8_t>(), storage.data(), 64), 0);
    EXPECT_TRUE(bound.is_contiguous);
    EXPECT_EQ(bound.strides[0], 1u);
    EXPECT_EQ(bound.strides[1], 64u);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

TEST_F(HbgBindLedgerTest, RejectsUnsupportedHostLayoutBeforeReadingEarlierArguments) {
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    const uint32_t shape[] = {2, 2};
    const uint32_t strides[] = {3, 1};
    // A preflight that reaches the earlier input's bytes faults immediately.
    const ChipTensor first = make_tensor_external(reinterpret_cast<void *>(1), shape, 2, DataType::UINT8);
    for (bool offset_view : {false, true}) {
        SCOPED_TRACE(offset_view ? "offset" : "strided");
        ChipTensor unsupported = make_tensor_strided(reinterpret_cast<void *>(1), shape, strides, 2, DataType::UINT8);
        if (offset_view) {
            unsupported = first;
            unsupported.start_offset = 1;
            unsupported.buffer.size = 5;
        }
        for (auto direction : {TensorArgType::INPUT, TensorArgType::OUTPUT_EXISTING, TensorArgType::INOUT}) {
            SCOPED_TRACE(static_cast<int>(direction));
            ChipStorageTaskArgs args;
            args.add_tensor(first);
            args.add_tensor(unsupported);
            args.tensor(1).tag = direction;
            EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_UNSUPPORTED);
            EXPECT_EQ(fake_.copy_count, 0);
            EXPECT_EQ(fake_.device_malloc_count, 0);
            EXPECT_TRUE(fake_.gm_heap.empty());
            EXPECT_TRUE(fake_.runtime_arena.empty());
            EXPECT_TRUE(fake_.sm_mirror.empty());
            EXPECT_EQ(fake_.scheduler_acquires, 0);
        }
    }
}

TEST_F(HbgBindLedgerTest, AcceptsStridedDeviceViewWithOffsetWithoutTensorCopies) {
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> storage(6, 0x37);
    const uint32_t shape[] = {2, 2};
    const uint32_t strides[] = {3, 1};
    ChipTensor tensor = make_tensor_strided(
        storage.data(), shape, strides, 2, DataType::UINT8, AddressSpace::DEVICE, TensorTransfer::NONE
    );
    tensor.start_offset = 1;
    tensor.buffer.size = storage.size();
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    args.tensor(0).tag = TensorArgType::INOUT;

    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_FALSE(runtime.has_pending_outputs());
    EXPECT_EQ(fake_.retained_queries, 0);
    EXPECT_EQ(runtime.get_orch_args().tensor(0).data_as<uint8_t>(), storage.data());
    EXPECT_EQ(storage, std::vector<uint8_t>(6, 0x37));
}

TEST_F(HbgHostAccessContractTest, ExplicitHostInputIsReadableWithoutTensorStaging) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> payload(16, 0x37);
    ChipTensor tensor = host_tensor(payload);
    tensor.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    ASSERT_EQ(bind(runtime, args), 0);
    EXPECT_EQ(access_.reads, std::vector<uint64_t>{0x37});
    EXPECT_FALSE(runtime.has_pending_outputs());
    EXPECT_EQ(fake_.retained_size, 0u);
}

TEST_F(HbgHostAccessContractTest, UploadedInputHasNoImplicitHostView) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> payload(16, 0x37);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
    EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
}

TEST_F(HbgBindLedgerTest, HostArgumentsCannotReachDeviceTasksOrGraphBoundaries) {
    eps_ = {
        +[](const ChipTaskArgs &args) {
            auto &orch = *g_orch_runtime->orchestrator;
            const auto &host = args.tensor(0).ref();
            const int mode = static_cast<int>(args.scalar<uint64_t>(0));
            if (mode == 3) {
                GraphTaskArgs boundary;
                boundary.add_input(host);
                EXPECT_FALSE(orch.graph_begin(0x543, boundary).recording);
            } else {
                CoreTaskArgs task;
                if (mode == 4) {
                    CoreTaskPredicate predicate;
                    predicate.operand.tensor = &host;
                    predicate.operand.ndims = 1;
                    predicate.op = PredicateOp::GT;
                    task.set_predicate(predicate);
                } else {
                    task.add_input(host);
                }
                MixedKernels kernels{};
                kernels.aiv0_kernel_id = 0;
                const auto result = (mode == 0 || mode == 4) ? orch.submit_task(kernels, task) :
                                    mode == 1                ? orch.submit_dummy_task(task) :
                                                               orch.alloc_tensors(task);
                EXPECT_FALSE(result.task_id().is_valid());
            }
        },
        capture_orch_bind
    };
    for (int mode = 0; mode < 5; ++mode) {
        SCOPED_TRACE(mode);
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        std::vector<uint8_t> input(4, 0x37);
        auto host = host_tensor(input);
        host.transfer = TensorTransfer::NONE;
        ChipStorageTaskArgs args;
        args.add_tensor(host);
        args.add_scalar(mode);
        EXPECT_EQ(bind(runtime, args), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(fake_.copy_count, 0);
        EXPECT_FALSE(runtime.has_pending_outputs());
    }
}

TEST_F(HbgBindLedgerTest, HostAndDeviceBindingsOfOneSourceRemainIndependent) {
    eps_ = {
        +[](const ChipTaskArgs &args) {
            auto *ctx = g_orch_runtime;
            const uint32_t index[] = {0};
            EXPECT_EQ(args.tensor(0).ref().address_space, AddressSpace::HOST);
            EXPECT_EQ(args.tensor(1).ref().address_space, AddressSpace::DEVICE);
            EXPECT_EQ(get_tensor_data(ctx, args.tensor(0).ref(), 1, index), 0x37u);
            set_tensor_data(ctx, args.tensor(0).ref(), 1, index, 0x52);
        },
        capture_orch_bind
    };
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> input(4, 0x37);
    auto host = host_tensor(input);
    host.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args;
    args.add_tensor(host);
    args.add_tensor(host_tensor(input));
    args.tensor(0).tag = TensorArgType::INOUT;
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_EQ(runtime.get_orch_args().tensor_count(), 2);
    EXPECT_FALSE(runtime.has_pending_outputs());
    EXPECT_EQ(input[0], 0x52);
    EXPECT_EQ(*runtime.get_orch_args().tensor(1).data_as<uint8_t>(), 0x37);
    EXPECT_EQ(fake_.copy_count, 1);
}

TEST_F(HbgBindLedgerTest, InvalidHostControlFailsBeforeAnyEarlierInputCopy) {
    for (bool missing_direction : {false, true}) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        const uint32_t shape[] = {4};
        auto first = make_tensor_external(reinterpret_cast<void *>(1), shape, 1, DataType::UINT8);
        auto host = first;
        host.transfer = TensorTransfer::NONE;
        if (missing_direction) host.tag = TensorArgType::NO_DEP;
        else host.buffer.size = 3;
        ChipStorageTaskArgs args;
        args.add_tensor(first);
        args.add_tensor(host);
        EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
        EXPECT_EQ(fake_.copy_count, 0);
        EXPECT_TRUE(fake_.live.empty());
    }
}

TEST_F(HbgBindLedgerTest, RejectsOverlappingWritableH2dCopiesBeforeAllocation) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> storage(64, 0x31);
    auto first = host_tensor(storage);
    auto overlap = first;
    overlap.buffer.addr += 8;
    overlap.buffer.size -= 8;
    overlap.shapes[0] = 16;
    ChipStorageTaskArgs args;
    args.add_tensor(first);
    args.add_tensor(overlap);
    args.tensor(1).tag = TensorArgType::INOUT;
    EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_EQ(fake_.device_malloc_count, 0);
}

TEST_F(HbgBindLedgerTest, AcceptsOverlappingReadOnlyH2dCopies) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> storage(64, 0x31);
    auto tensor = host_tensor(storage);
    ChipStorageTaskArgs args;
    args.add_tensor(tensor);
    args.add_tensor(tensor);
    EXPECT_EQ(bind(runtime, args), 0);
}

TEST_F(HbgBindLedgerTest, ManagedStagingStatusReachesThePrepareCallerUnchanged) {
    std::vector<uint8_t> input(16, 0x71);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(input));
    eps_ = {recording_orch_entry, capture_orch_bind};
    for (int status : {SIMPLER_RUNTIME_ERR_RESOURCE_WAIT, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE}) {
        Runtime runtime;
        init_runtime(runtime);
        fake_.staging_status = status;
        EXPECT_EQ(bind(runtime, args), status);
        EXPECT_EQ(fake_.orchestration_count, 0u);
        EXPECT_EQ(fake_.copy_count, 0);
    }
}

TEST_F(HbgBindLedgerTest, CalendarCounterWaitResumesBuiltPlanAndPublishesOnce) {
    if (std::strcmp(get_platform(), "a5sim") != 0) GTEST_SKIP() << "A5 calendar";
    fake_.retain_plan = true;
    fake_.calendar_counter_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    {
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind(attempt, args), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    ASSERT_NE(fake_.prepare_plan, nullptr);
    fake_.calendar_counter_status = 0;
    Runtime resumed;
    init_runtime(resumed);
    auto cleanup = cleanup_runtime(resumed);
    ASSERT_EQ(bind(resumed, args), 0);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(publish_run_image_impl(&resumed, &api_), 0);
}

#if SIMPLER_HOST_STRACE
TEST_F(HbgBindLedgerTest, OrchSpansExcludeParkedPreparation) {
    using simpler::log::LogLevel;
    auto &log = HostLogger::get_instance();
    const auto saved_level = static_cast<LogLevel>(log.level());
    auto restore = RAIIScopeGuard([&] {
        log.set_level(saved_level, true);
    });
    log.set_level(LogLevel::TIMING, true);
    ASSERT_TRUE(log.flush());

    auto ops = fake_ops();
    ops.host_phase_pool_arm = nullptr;
    api_ = HostApi(nullptr, 0, 0, &ops);
    fake_.retain_plan = true;
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    const auto bind_attempt = [&](Runtime &runtime, std::string_view part) {
        STRACE_CONTEXT(STRACE_ALLOC_INV(), 0x42, 2);
        testing::internal::CaptureStderr();
        const int rc = bind(runtime, args);
        EXPECT_TRUE(log.flush());
        std::istringstream messages(testing::internal::GetCapturedStderr());
        int count = 0;
        for (std::string line; std::getline(messages, line);) {
            if (line.find("name=chip.run.bind.orch ") == std::string::npos) continue;
            ++count;
            EXPECT_NE(line.find(part), std::string::npos) << line;
        }
        EXPECT_EQ(count, part.empty() ? 0 : 1) << messages.str();
        return rc;
    };

    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    for (const char *part : {"part=graph", ""}) {
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind_attempt(attempt, part), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    fake_.arena_status = 0;
    Runtime resumed;
    init_runtime(resumed);
    auto cleanup = cleanup_runtime(resumed);
    ASSERT_EQ(bind_attempt(resumed, "part=image"), 0);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(publish_run_image_impl(&resumed, &api_), 0);
}
#endif

TEST_F(HbgBindLedgerTest, AResourceWaitRetainsTheGraphAcrossRuntimeDestructionAndPublishesOnce) {
    fake_.retain_plan = true;
    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    std::vector<uint8_t> input(16, 0x71);
    std::vector<uint8_t> control(4, 0x33);
    std::vector<uint8_t> output(32, 0x22);
    auto host_control = host_tensor(control);
    host_control.transfer = TensorTransfer::NONE;
    ChipStorageTaskArgs args{};
    args.add_tensor(host_tensor(input));
    args.add_tensor(host_control);
    args.add_tensor(host_tensor(output));
    args.tensor(1).tag = TensorArgType::INOUT;
    args.tensor(2).tag = TensorArgType::INOUT;

    // The worker layout outlives the runtime instances used by individual attempts.
    RuntimeEnv env;
    env.ring_task_window[0] = 8;
    WorkerLayoutPtr layout;
    ASSERT_EQ(resolve_worker_layout_impl(env, layout, nullptr), 0);
    ASSERT_NE(layout, nullptr);
    const auto bind_attempt = [&](Runtime &rt, const ChipStorageTaskArgs &attempt_args) {
        return bind_callable_to_runtime_impl(&rt, &api_, &attempt_args, &eps_, layout.get());
    };

    // A refusal releases that attempt's descriptor storage. Reuse it while
    // keeping the original backing buffers alive through the successful retry.
    ChipStorageTaskArgs first = args;
    std::vector<uint8_t> first_reuse(output.size(), 0x11);
    {
        HostDependencyCaptureScope capture(true);
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind_attempt(attempt, first), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_FALSE(attempt.has_pending_outputs());
        EXPECT_TRUE(attempt.pending_publication().prerequisites.empty());
    }
    first.tensor(2) = host_tensor(first_reuse);
    ASSERT_NE(fake_.prepare_plan, nullptr);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    ASSERT_EQ(fake_.copies.size(), 2u);
    ASSERT_EQ(fake_.copies[0].src, input.data());
    ASSERT_NE(fake_.copies[0].dst, nullptr);
    ASSERT_EQ(fake_.copies[1].src, output.data());
    void *const original_output = fake_.copies[1].dst;
    ASSERT_NE(original_output, nullptr);
    void *const staging_after_plan = fake_.retained_addr;
    const auto callback_records = fake_.phase_records_of(HostPhaseKind::BindHostOrch);
    EXPECT_EQ(callback_records, 1u);
    // Retrying an unchanged refusal preserves the same plan and source bytes.
    ChipStorageTaskArgs second = args;
    std::vector<uint8_t> second_reuse(output.size(), 0x55);
    {
        HostDependencyCaptureScope capture(true);
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind_attempt(attempt, second), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    second.tensor(2) = host_tensor(second_reuse);
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindHostOrch), callback_records);
    fake_.arena_status = 0;
    Runtime resumed;
    init_runtime(resumed);
    auto cleanup = cleanup_runtime(resumed);
    // The resumed attempt may run on a different lane thread. Capture belongs
    // to the saved plan, not to the original thread's diagnostic state.
    auto retry = std::async(std::launch::async, [&] {
        HostDependencyCaptureScope capture(true);
        const int rc = bind_attempt(resumed, args);
        if (rc != 0) return rc;
        const int published = publish_run_image_impl(&resumed, &api_);
        if (published != 0) return published;
        simpler::dfx::host_graph::HostGraphExport graph;
        EXPECT_EQ(dep_gen_host_graph_take(&graph), static_cast<int>(simpler::dfx::host_graph::TakeOutcome::Complete));
        EXPECT_FALSE(graph.tasks.empty());
        return 0;
    });
    ASSERT_EQ(retry.get(), 0);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(fake_.retained_addr, staging_after_plan);

    EXPECT_EQ(
        std::count_if(
            fake_.copies.begin(), fake_.copies.end(),
            [&](const auto &copy) {
                return copy.src == input.data() || copy.src == output.data();
            }
        ),
        2
    ) << "retry must not upload the inputs a second time";
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindHostOrch), callback_records);
    EXPECT_EQ(fake_.section_publications, 1u);
    EXPECT_EQ(resumed.get_graph_section_bytes(), fake_.published_section.size());
    EXPECT_FALSE(fake_.published_section.empty());
    EXPECT_EQ(resumed.pending_publication().bytes, 0u);
    EXPECT_NE(publish_run_image_impl(&resumed, &api_), 0);
    fake_.prepare_plan.reset();  // the runner releases the plan after proof/publication

    // The graph still writes the addresses it saw on the first attempt.
    ASSERT_TRUE(resumed.has_pending_outputs());
    const auto &bound = resumed.get_orch_args();
    ASSERT_EQ(bound.tensor_count(), 3);
    ASSERT_EQ(bound.tensor(0).data_as<uint8_t>(), fake_.copies[0].dst);
    ASSERT_EQ(bound.tensor(2).data_as<uint8_t>(), original_output);
    std::memset(original_output, 0x42, output.size());
    std::memset(bound.tensor(0).data_as<uint8_t>(), 0xab, input.size());
    EXPECT_EQ(output, std::vector<uint8_t>(32, 0x22));
    ASSERT_EQ(copy_back_run_outputs_impl(&resumed, &api_, 0, 1), 0);
    EXPECT_EQ(output, std::vector<uint8_t>(32, 0x42));
    EXPECT_EQ(first_reuse, std::vector<uint8_t>(32, 0x11));
    EXPECT_EQ(second_reuse, std::vector<uint8_t>(32, 0x55));
    EXPECT_EQ(input, std::vector<uint8_t>(16, 0x71));
    EXPECT_EQ(control, std::vector<uint8_t>(4, 0x33));
}

TEST_F(HbgBindLedgerTest, AResumedUnpublishedImageHasOneOwnerEvenWhenPublicationFails) {
    fake_.retain_plan = true;
    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    {
        HostDependencyCaptureScope capture(true);
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind(attempt, args), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    fake_.arena_status = 0;
    HostDependencyCaptureScope resumed_capture(true);
    Runtime resumed;
    init_runtime(resumed);
    ASSERT_EQ(bind(resumed, args), 0);
    const auto source = resumed.pending_publication().source;
    const auto bytes = resumed.pending_publication().bytes;
    ASSERT_NE(bytes, 0u);
    EXPECT_NE(bind(resumed, args), 0);
    EXPECT_EQ(resumed.pending_publication().source, source);
    EXPECT_EQ(resumed.pending_publication().bytes, bytes);
    fake_.fail_copy_on = fake_.copy_count + 1;
    EXPECT_NE(publish_run_image_impl(&resumed, &api_), 0);
    simpler::dfx::host_graph::HostGraphExport graph;
    EXPECT_EQ(dep_gen_host_graph_take(&graph), static_cast<int>(simpler::dfx::host_graph::TakeOutcome::NotCaptured));
    EXPECT_EQ(resumed.pending_publication().bytes, 0u);
    EXPECT_NE(publish_run_image_impl(&resumed, &api_), 0);
    EXPECT_EQ(release_run_bindings_impl(&resumed, &api_), 0);
    std::weak_ptr<void> owner = fake_.prepare_plan;
    fake_.prepare_plan.reset();  // terminal cleanup after native context retirement
    EXPECT_TRUE(owner.expired());
    EXPECT_EQ(fake_.orchestration_count, 1u);
    expect_only_slot_scheduler_storage_live();
}

TEST_F(HbgBindLedgerTest, AbandoningAWaitingPlanReleasesItsHostOwnerBeforeSlotReuse) {
    fake_.retain_plan = true;
    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    {
        Runtime attempt;
        init_runtime(attempt);
        ASSERT_EQ(bind(attempt, args), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    std::weak_ptr<void> owner = fake_.prepare_plan;
    fake_.prepare_plan.reset();  // the runner's proven-unlaunched abort boundary
    EXPECT_TRUE(owner.expired());
    fake_.arena_status = 0;
    Runtime next;
    init_runtime(next);
    auto cleanup = cleanup_runtime(next);
    ASSERT_EQ(bind(next, args), 0);
    EXPECT_EQ(fake_.orchestration_count, 2u);
    ASSERT_EQ(publish_run_image_impl(&next, &api_), 0);
    fake_.prepare_plan.reset();
}

TEST_F(HbgBindLedgerTest, ABackendWithoutPlanRetentionCannotRetryAnExecutedCallback) {
    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    ChipStorageTaskArgs args;
    EXPECT_EQ(bind(runtime, args), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(fake_.prepare_plan, nullptr);
}

TEST_F(HbgBindLedgerTest, LaunchStagingOwnsPrerequisitesAndImageWithoutPrepareDeviceCopies) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    struct Captured {
        void *target;
        std::vector<uint8_t> bytes;
        bool execution_image;
        size_t target_bytes;
    };
    struct Staging {
        std::vector<Captured> captured;
        int calls{0};
        int rc{0};
    } staging;
    HostApiOps ops = fake_ops();
    const bool a5 = std::strcmp(get_platform(), "a5sim") == 0;
    ops.launch_owns_execution_image = true;
    ops.stage_launch_metadata = [](void *ctx, uint32_t slot, const HostMetadataRegion *regions, size_t count) {
        EXPECT_EQ(slot, 0u);
        auto &state = *static_cast<Staging *>(ctx);
        ++state.calls;
        if (state.rc != 0) return state.rc;
        state.captured.clear();
        for (size_t i = 0; i < count; ++i) {
            const auto *source = static_cast<const uint8_t *>(regions[i].host_source);
            const auto &region = regions[i];
            const size_t target_bytes = std::min<uint64_t>(region.bytes, region.mutable_prefix_bytes);
            state.captured.push_back(
                {region.device_target, {source, source + region.bytes}, region.execution_image, target_bytes}
            );
        }
        return 0;
    };
    api_ = HostApi(&staging, 0, 0, &ops);
    const auto mixed = +[](const ChipTaskArgs &args) {
        ordinary_orch_entry(args);
        recording_orch_entry(args);
    };
    for (TestOrchEntryFunc entry :
         {ordinary_orch_entry, recording_orch_entry, mixed, empty_orch_entry, ordinary_orch_entry}) {
        if (entry == mixed && !a5) continue;
        const bool graph = entry == recording_orch_entry || entry == mixed;
        SCOPED_TRACE(entry == empty_orch_entry ? "empty" : entry == ordinary_orch_entry ? "resident" : "graph");
        eps_ = {entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto &pending = runtime.pending_publication();
        const size_t count = pending.prerequisites.size();
        ASSERT_EQ(count, a5 && !graph ? 2u : 0u);
        std::vector<Captured> expected;
        for (const auto &region : pending.prerequisites) {
            const auto *source = static_cast<const uint8_t *>(region.source);
            expected.push_back({region.device_target, {source, source + region.bytes}, false, region.bytes});
            std::memset(region.device_target, 0xa5, region.bytes);
        }
        void *image_target = pending.device_target;
        const auto *image_source = static_cast<const uint8_t *>(pending.source);
        const std::vector<uint8_t> image(image_source, image_source + pending.bytes);
        const size_t target_bytes = std::min(pending.bytes, pending.mutable_prefix_bytes);
        if (a5) {
#if __has_include("scheduler/wire_types.h")
            const auto tasks = runtime.dev.host_total_tasks;
            const auto working_bytes = sizeof(SharedMemoryHeader) + (graph ? sizeof(ChipTaskStorage) : 0);
            EXPECT_EQ(fake_.requested_arena_bytes, tasks ? working_bytes : pending.bytes);
            using namespace simpler::percounter;
            CalendarHeader header{};
            PercounterControl seed{};
            const auto *control = calendar_control(runtime);
            if (graph) {
                ASSERT_TRUE(pending.prerequisites.empty());
                const auto offset = runtime.dev.scheduler_bootstrap.packet_calendar_offset;
                ASSERT_GT(offset, 0u);
                const auto sm = reinterpret_cast<uintptr_t>(runtime.get_gm_sm_ptr());
                const auto start = sm - reinterpret_cast<uintptr_t>(image_target) + offset;
                ASSERT_LE(start + sizeof(CalendarLaunch), image.size());
                CalendarLaunch launch{};
                std::memcpy(&launch, image.data() + start, sizeof(launch));
                ASSERT_EQ(launch.sink_count, 0u);
                ASSERT_GE(launch.calendar_bytes, sizeof(header));
                const auto state = start + CalendarLaunch::state_offset(launch.calendar_bytes);
                ASSERT_GE(launch.state_bytes, sizeof(seed));
                ASSERT_LE(state + launch.state_bytes, image.size());
                std::memcpy(&seed, image.data() + state, sizeof(seed));
                EXPECT_EQ(seed.graph_invocation_count, 1U);
                EXPECT_EQ(seed.graph_storage_count, entry == mixed ? 2U : 1U);
                EXPECT_EQ(seed.image_bytes, launch.workspace_bytes);
                control = &seed;
                std::memcpy(&header, image.data() + start + sizeof(launch), sizeof(header));
                EXPECT_EQ(header.source_bytes, launch.calendar_bytes);
            } else {
                ASSERT_NE(control, nullptr);
                const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
                const auto &calendar_region = pending.prerequisites.front();
                EXPECT_EQ(reinterpret_cast<uint64_t>(calendar_region.device_target), base + control->calendar_offset);
                ASSERT_GE(calendar_region.bytes, sizeof(header));
                std::memcpy(&header, calendar_region.source, sizeof(header));
                EXPECT_EQ(header.source_bytes, calendar_region.bytes);
            }
            EXPECT_EQ(control->urma_report_address, 0u);
            ASSERT_LE(header.source_bytes, header.execution_bytes);
            ASSERT_LE(control->calendar_offset, control->image_bytes);
            EXPECT_LE(header.execution_bytes, control->image_bytes - control->calendar_offset);
            if (header.span_count) {
                ASSERT_GE(header.span_offset, sizeof(header));
                ASSERT_EQ(header.span_count, header.boundary_count + 1);
                ASSERT_LE(
                    header.span_offset + uint64_t{header.span_count} * sizeof(CalendarSpanRecord), header.source_bytes
                );
            }
#endif
        }
        if (a5 && runtime.dev.host_total_tasks == 0) {
            EXPECT_EQ(target_bytes, pending.bytes);
            EXPECT_TRUE(pending.image_references.empty());
        } else {
            ASSERT_LT(target_bytes, pending.bytes);
            ASSERT_EQ(pending.image_references.size(), 1u);
            const auto sm = reinterpret_cast<uintptr_t>(runtime.get_gm_sm_ptr());
            const auto prefix = sm - reinterpret_cast<uintptr_t>(image_target);
            EXPECT_EQ(target_bytes, prefix + sizeof(SharedMemoryHeader));
            const auto &reference = pending.image_references.front();
            EXPECT_EQ(
                reference.device_field_address,
                sm + offsetof(SharedMemoryHeader, tasks) + offsetof(SharedMemoryTaskHeader, initial_storage)
            );
            EXPECT_EQ(reference.image_offset, prefix + sizeof(SharedMemoryHeader));
            EXPECT_LT(reference.image_offset, pending.bytes);
        }
        expected.push_back({image_target, image, true, target_bytes});
        std::memset(image_target, 0xa5, target_bytes);
        const int copies = fake_.copy_count;
        const int calls = staging.calls;
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(staging.calls, calls + 1) << "each batch replaces the previous run's metadata";
        ASSERT_EQ(fake_.copy_count, copies);
        ASSERT_EQ(staging.captured.size(), expected.size());
        for (size_t i = 0; i < expected.size(); ++i) {
            EXPECT_EQ(staging.captured[i].target, expected[i].target);
            EXPECT_EQ(staging.captured[i].bytes, expected[i].bytes);
            EXPECT_EQ(staging.captured[i].target_bytes, expected[i].target_bytes);
            EXPECT_EQ(staging.captured[i].execution_image, expected[i].execution_image);
            const auto *target = static_cast<const uint8_t *>(expected[i].target);
            EXPECT_TRUE(std::all_of(target, target + expected[i].target_bytes, [](uint8_t b) {
                return b == 0xa5;
            }));
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    // Staging refusal prevents the large image copy and consumes the pending record.
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    staging.rc = -73;
    const int copies = fake_.copy_count;
    EXPECT_EQ(publish_run_image_impl(&runtime, &api_), -73);
    EXPECT_EQ(fake_.copy_count, copies);
    EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.copy_count, copies);
}

#if __has_include("scheduler/wire_types.h")

TEST_F(HbgBindLedgerTest, MissingFinishCallbackRejectsBeforeOrchestration) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    eps_.entry = +[](const ChipTaskArgs &) {
        FAIL() << "invalid callbacks reached orchestration";
    };
    eps_.finish = nullptr;
    ChipStorageTaskArgs args{};
    EXPECT_EQ(bind(runtime, args), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runtime.pending_publication().bytes, 0u);
}

TEST_F(HbgCalendarStorageTest, MixedFallbackReplaysHostBoundDispatchesAtBothPacketAddresses) {
    using namespace simpler::percounter;
    // Exactly 65,536 ordinary Tensor slots. The first vector has a predicate
    // and the last has a Scalar, so each takes one extra 64-byte line.
    constexpr uint32_t kernels = 2048;
    constexpr uint32_t tasks = kernels + 2;
    constexpr uint64_t words = 65536 + 2 * 8;
    auto ops = fake_ops();
    ops.launch_owns_execution_image = true;
    api_ = HostApi(nullptr, 0, 0, &ops);
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime, 2);
    eps_ = {
        +[](const ChipTaskArgs &input) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernel{};
            kernel.aiv0_kernel_id = 0;
            CoreTaskArgs task;
            for (int i = 0; i < 32; ++i)
                task.add_input(input.tensor(0).ref());
            CoreTaskPredicate predicate{};
            predicate.operand.tensor = &input.tensor(0).ref();
            predicate.operand.ndims = 1;
            predicate.op = PredicateOp::EQ;
            predicate.target = 19;
            task.set_predicate(predicate);
            ASSERT_TRUE(orch.submit_task(kernel, task).task_id().is_valid());
            task.set_predicate({});
            native_scalar_dump_orch_entry(input);
            ASSERT_TRUE(orch.submit_dummy_task(CoreTaskArgs{}).task_id().is_valid());
            for (uint32_t i = 1; i < kernels; ++i) {
                if (i + 1 == kernels) task.add_scalar(uint32_t{73});
                ASSERT_TRUE(orch.submit_task(kernel, task).task_id().is_valid());
            }
        },
        capture_orch_bind
    };
    uint32_t ready = 19;
    uint32_t shape[]{1};
    ChipTensor input;
    input.init_external(&ready, sizeof(ready), shape, 1, DataType::UINT32, AddressSpace::DEVICE);
    ChipStorageTaskArgs args;
    args.add_tensor(input);
    ASSERT_EQ(bind(runtime, args, 4096), 0);
    const auto &image = runtime.pending_publication();
    ASSERT_EQ(runtime.dev.host_total_tasks, tasks);
    ASSERT_EQ(image.tensor_elems, 65536U);
    ASSERT_EQ(image.image_references.size(), 1U);
    ASSERT_TRUE(image.relocations.empty());
    ASSERT_TRUE(image.prerequisites.empty());
    const auto offset = runtime.dev.scheduler_bootstrap.packet_calendar_offset;
    ASSERT_NE(offset, 0U);
    ASSERT_LE(offset + sizeof(CalendarLaunch), image.bytes);
    const size_t bytes = sizeof(HbgExecutionImage) + image.bytes + sizeof(HbgImageReference);
    auto *header = static_cast<SharedMemoryHeader *>(runtime.get_gm_sm_ptr());
    auto *control = reinterpret_cast<PercounterControl *>(runtime.dev.scheduler_bootstrap.worker_context_base);
    auto *shell = reinterpret_cast<ChipTaskStorage *>(header + 1);
    auto *pool_base = reinterpret_cast<uint64_t *>(shell + 1);
    const auto base = reinterpret_cast<uint64_t>(pool_base);
    ASSERT_EQ(fake_.requested_arena_bytes, sizeof(*header) + sizeof(*shell) + words * 8);
    std::array<std::vector<uint8_t>, 2> copies;
    for (auto &copy : copies) {
        copy.resize(kAlign + hbg_execution_image_offset(0) + bytes);
        auto *packet = static_cast<uint8_t *>(aligned_in(copy)) + hbg_execution_image_offset(0);
        new (packet) HbgExecutionImage{
            reinterpret_cast<uint64_t>(image.device_target), image.bytes, image.mutable_prefix_bytes,
            image.image_references.size()
        };
        auto *data = packet + sizeof(HbgExecutionImage);
        std::memcpy(data, image.source, image.bytes);
        std::memcpy(data + image.bytes, image.image_references.data(), sizeof(HbgImageReference));
        const auto maintain = [](const void *, size_t) {};
        ASSERT_EQ(restore_calendar_execution_image(packet, bytes, maintain, maintain), 0);
        runtime.dev.image_section.bytes = bytes;
        const auto *launch = reinterpret_cast<const CalendarLaunch *>(data + offset);
        ASSERT_EQ(launch->fallback_argument_words, words);
        ASSERT_TRUE(bind_calendar_launch(&runtime, control));
        ASSERT_EQ(control->fallback_argument_words, words);
        ASSERT_EQ(control->argument_base_field, 0U);
        ASSERT_EQ(control->graph_invocation_count, 1U);
        const auto *source = header->tasks.initial_storage;
        ASSERT_EQ(reinterpret_cast<const uint8_t *>(source), data + sizeof(*header));
        bind_calendar_graph_shell(*shell, source[1]);
        KernelArgumentPool pool{control->fallback_argument_words};
        ASSERT_TRUE(bind_calendar_launch_arguments(pool, pool_base, source[0]));
        for (uint32_t id = 3; id < tasks; ++id)
            ASSERT_TRUE(bind_calendar_launch_arguments(pool, pool_base, source[id]));
        ASSERT_TRUE(pool.full());
        const auto &calendar = *calendar_header_at(control);
        auto *prepare = percounter_region<PercounterGraphPrepare>(control, control->graph_prepare_offset);
        ASSERT_TRUE(initialize_calendar_graph_order(control, calendar, prepare));
        const auto *execution = calendar_execution_at(control);
        // Check execution records, not Host counters or the upload's shorter stride.
        for (uint32_t r = 0; r < 4; ++r) {
            const auto *rows = reinterpret_cast<const CalendarDispatch *>(
                execution + calendar.dispatch_offset + r * calendar.replica_stride
            );
            std::vector<bool> seen(tasks);
            for (uint32_t i = 0; i < calendar.outer_stride / sizeof(CalendarDispatch); ++i) {
                const auto &dispatch = rows[i];
                if (!dispatch.kernel_entry) continue;
                const uint32_t id = dispatch.profile_task_id;
                ASSERT_TRUE(id == 0 || (id >= 3 && id < tasks));
                ASSERT_FALSE(seen[id]);
                seen[id] = true;
                ASSERT_EQ(dispatch.args_address, base + (id == 0 ? 0 : 320 + (id - 3) * 256));
                const auto *vector = reinterpret_cast<const uint64_t *>(dispatch.args_address);
                EXPECT_EQ(vector[0], reinterpret_cast<uint64_t>(source[id].payload.tensor_data()));
                EXPECT_GE(vector[0], reinterpret_cast<uint64_t>(source + tasks));
                EXPECT_EQ(vector[31], vector[0] + 31 * sizeof(simpler::hbg::Tensor));
                EXPECT_LT(vector[31], reinterpret_cast<uint64_t>(data + offset));
                if (id == tasks - 1) EXPECT_EQ(vector[32], 73U);
                ASSERT_LE(dispatch.extra_offset + sizeof(CalendarExecutionExtra), calendar.execution_bytes);
                const auto &extra =
                    *reinterpret_cast<const CalendarExecutionExtra *>(execution + dispatch.extra_offset);
                EXPECT_EQ(extra.task_id, id);
                ASSERT_EQ(extra.predicate_address, id == 0 ? base + 296 : 0);
                if (id == 0) {
                    const auto *predicate = reinterpret_cast<const DispatchPredicate *>(extra.predicate_address);
                    EXPECT_EQ(predicate->addr, reinterpret_cast<uint64_t>(&ready));
                    EXPECT_EQ(predicate->target, 19);
                }
            }
            EXPECT_EQ(std::count(seen.begin(), seen.end(), true), kernels);
        }
    }
}

TEST(ArgsDumpSignatureTest, PreservesDirectionsAcrossWordsAndCountsTrailingScalars) {
    using Wide = args_dump_detail::PackedSignature<34>;
    std::array<ArgDirection, 34> directions{};
    directions[0] = ArgDirection::IN;
    directions[31] = ArgDirection::INOUT;
    directions[32] = ArgDirection::OUT;
    directions[33] = ArgDirection::SCALAR;
    auto storage = make_callable<34>(directions.data(), directions.size(), nullptr, 0);
    auto &callable = *reinterpret_cast<Callable<void, 34, 0> *>(storage.data());
    const auto packed = Wide::encode(callable);
    ASSERT_EQ(packed.sig_count(), 34);
    EXPECT_EQ(packed.directions[0], (UINT64_C(3) << 62) | 1);
    EXPECT_EQ(packed.directions[1], 2U);
    for (int32_t i = 0; i < packed.sig_count(); ++i)
        EXPECT_EQ(packed.sig(i), directions[i]);

    EXPECT_EQ(args_dump_detail::PackedSignature<33>::encode(callable).sig_count(), -1);
    callable.signature_[32] = static_cast<ArgDirection>(4);
    EXPECT_EQ(Wide::encode(callable).sig_count(), -1);
}

TEST_F(HbgCalendarStorageTest, HostBindsTheWidestActiveDumpSignatureAndKeepsEachRunIndependent) {
    using namespace simpler::percounter;
    // Device addresses are deliberately not dereferenceable on the Host.
    const uint64_t objects[] = {0, 0x1000, 0, 0, 0, 0x3000, 0, 0x5000};
    ArgsDumpSignature signatures[8]{};
    const auto pack = [](std::initializer_list<ArgDirection> directions) {
        auto storage = make_callable<CORE_MAX_TENSOR_ARGS>(directions.begin(), directions.size(), nullptr, 0);
        return ArgsDumpSignature::encode(*reinterpret_cast<const CoreCallable *>(storage.data()));
    };
    signatures[1] = pack({ArgDirection::OUT});
    signatures[5] = pack({ArgDirection::IN, ArgDirection::INOUT, ArgDirection::OUT});
    signatures[7] = pack({ArgDirection::OUT, ArgDirection::IN, ArgDirection::IN});
    Runtime runtime;
    runtime.set_host_callable_table(objects, 8, signatures);
    ASSERT_EQ(runtime.callable_table_len(), 8U);
    ASSERT_EQ(runtime.callable_signatures(), signatures);
    ASSERT_EQ(runtime.get_function_bin_addr(5), objects[5]);
    SchedulerArgsDumpTask task{};
    task.active_mask = 7;
    task.kernel_id[0] = 1;
    task.kernel_id[1] = 5;
    task.kernel_id[2] = 7;
    const auto append = [&](CalendarArgsDumpPlan &plan, DumpArgsLevel level, uint64_t mask) {
        task.dump_metadata.dump_arg_mask = mask;
        return append_calendar_args_dump_task(plan, runtime, SchedulerCallableAddressSpace::DEVICE, level, task, 3, 0);
    };
    CalendarArgsDumpPlan first;
    ASSERT_TRUE(append(first, DumpArgsLevel::FULL, 0));
    ASSERT_EQ(first.tasks.size(), 1U);
    EXPECT_EQ(first.tasks[0].output_tensor_mask, 6U);
    EXPECT_EQ(first.tasks[0].signature.sig(0), ArgDirection::IN);
    EXPECT_EQ(first.tasks[0].signature.sig(1), ArgDirection::INOUT);
    ASSERT_TRUE(append(first, DumpArgsLevel::HYBRID, 0));
    EXPECT_EQ(first.tasks.back().output_tensor_mask, 0U);
    ASSERT_TRUE(append(first, DumpArgsLevel::HYBRID, 2));
    EXPECT_EQ(first.tasks.back().output_tensor_mask, 2U);
    ASSERT_TRUE(append(first, DumpArgsLevel::PARTIAL, 5));
    EXPECT_EQ(first.tasks.back().output_tensor_mask, 4U);

    CalendarArgsDumpPlan next;
    ArgsDumpSignature rebound[8]{};
    rebound[5] = signatures[7];
    runtime.set_host_callable_table(objects, 8, rebound);
    ASSERT_TRUE(append(next, DumpArgsLevel::FULL, 0));
    EXPECT_EQ(next.tasks.back().output_tensor_mask, 1U);
    EXPECT_EQ(first.tasks[0].output_tensor_mask, 6U);
    EXPECT_EQ(first.tasks[0].signature.sig(2), ArgDirection::OUT);
    task.kernel_id[1] = 4;
    EXPECT_FALSE(append(next, DumpArgsLevel::FULL, 0));
    task.kernel_id[1] = 8;
    EXPECT_FALSE(append(next, DumpArgsLevel::FULL, 0));
    EXPECT_TRUE(append(next, DumpArgsLevel::PARTIAL, 0));
    EXPECT_EQ(next.tasks.size(), 1U);

    std::array<ArgDirection, CORE_MAX_TENSOR_ARGS> full{};
    full[0] = ArgDirection::IN;
    full.back() = ArgDirection::INOUT;
    auto storage = make_callable<CORE_MAX_TENSOR_ARGS>(full.data(), full.size(), nullptr, 0);
    rebound[5] = ArgsDumpSignature::encode(*reinterpret_cast<const CoreCallable *>(storage.data()));
    task.kernel_id[1] = 5;
    ASSERT_TRUE(append_calendar_args_dump_task(
        next, runtime, SchedulerCallableAddressSpace::DEVICE, DumpArgsLevel::FULL, task, 32, 0
    ));
    EXPECT_EQ(next.tasks.back().signature.sig(1), ArgDirection::SCALAR);
    EXPECT_EQ(next.tasks.back().signature.sig(31), ArgDirection::INOUT);
    EXPECT_EQ(next.tasks.back().output_tensor_mask, UINT64_C(1) << 31);
    EXPECT_EQ(next.tasks.front().output_tensor_mask, 1U);
}

TEST_F(HbgCalendarStorageTest, DumpSelectionCanChangeBetweenBindsOfOneRegistration) {
    for (TestOrchEntryFunc entry : {scalar_dump_orch_entry, native_scalar_dump_orch_entry}) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime, 2);
        runtime.set_host_callable_table(object_table_, 2, nullptr);
        eps_ = {entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        for (auto level : {DumpArgsLevel::OFF, DumpArgsLevel::FULL, DumpArgsLevel::OFF}) {
            runtime.dev.dump_args_level = static_cast<uint32_t>(level);
            ASSERT_EQ(bind(runtime, args), 0);
            const auto *control = calendar_control(runtime);
            ASSERT_NE(control, nullptr);
            EXPECT_EQ(control->args_dump_offset != 0, level == DumpArgsLevel::FULL);
            EXPECT_EQ(runtime.callable_table_len(), 2U);
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    }
}

TEST_F(HbgCalendarStorageTest, ArgsDumpUsesCalendarTaskIdentities) {
    using namespace simpler::percounter;
    api_ = HostApi(nullptr, 0, 0, &fake_ops(), HostApi::DiagnosticConfig{0, true});
    for (TestOrchEntryFunc entry : {scalar_dump_orch_entry, native_scalar_dump_orch_entry}) {
        const bool graph = entry == native_scalar_dump_orch_entry;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime, 2);
        eps_ = {entry, capture_orch_bind};
        runtime.dev.dump_args_level = static_cast<uint32_t>(DumpArgsLevel::FULL);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        ASSERT_NE(control->args_dump_offset, 0u);
        const auto *dump = reinterpret_cast<const SchedulerArgsDumpHeader *>(
            reinterpret_cast<const uint8_t *>(control) + control->args_dump_offset
        );
        ASSERT_EQ(dump->selected_count, 1u);
        EXPECT_EQ(dump->initialized_count, 1u);
        EXPECT_LE(control->args_dump_offset + dump->total_size, control->image_bytes);
        const auto *tasks = reinterpret_cast<const SchedulerArgsDumpTask *>(
            reinterpret_cast<const uint8_t *>(dump) + dump->tasks_offset
        );
        EXPECT_EQ(tasks[0].scalar_count, 1u);
        EXPECT_EQ(tasks[0].tensor_count, 0u);
        EXPECT_EQ(tasks[0].task_id, graph ? TaskId::make_sub_task(0, 0) : TaskId::make_global(0));
        EXPECT_EQ(tasks[0].kernel_id[1], 1U);
        EXPECT_EQ(tasks[0].expected_participants, graph ? 9u : 5u);
        EXPECT_EQ(tasks[0].scalars_address != 0, !graph);
        EXPECT_EQ(
            tasks[0].dump_metadata.scalar_dtypes[0], static_cast<uint8_t>(graph ? DataType::UINT64 : DataType::UINT32)
        );
        if (graph) {
            const auto *image = calendar_image_bytes(runtime, control);
            ASSERT_NE(image, nullptr);
            const auto *header = reinterpret_cast<const CalendarHeader *>(image);
            ASSERT_EQ(header->span_count, 1U);
            const auto *span = reinterpret_cast<const CalendarSpanRecord *>(image + header->span_offset);
            ASSERT_NE(span->pmu_offset, 0U);
            const auto *rows = reinterpret_cast<const CalendarExecutionRow *>(image + span->rows_offset);
            const auto *cells = reinterpret_cast<const CalendarPmuCell *>(image + span->pmu_offset);
            uint32_t participants = 0;
            for (uint32_t i = 0; i < span->row_count; ++i) {
                if (rows[i].flags & CALENDAR_EXEC_CONTROL) continue;
                EXPECT_EQ(cells[i].kernel_id, 1U);
                ++participants;
            }
            EXPECT_EQ(participants, tasks[0].expected_participants);
        }
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        EXPECT_EQ(tasks[0].returned_participants, 0u);
        EXPECT_EQ(tasks[0].before_state, 0u);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
}

TEST_F(HbgCalendarStorageTest, ArgsDumpExcludesControlRows) {
    api_ = HostApi(nullptr, 0, 0, &fake_ops());
    for (TestOrchEntryFunc entry : {pending_inline_dump_orch_entry, native_inline_dump_orch_entry}) {
        const bool graph = entry == native_inline_dump_orch_entry;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime, 2);
        eps_ = {entry, capture_orch_bind};
        runtime.dev.dump_args_level = static_cast<uint32_t>(DumpArgsLevel::FULL);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        ASSERT_NE(control->args_dump_offset, 0u);
        const auto *dump = reinterpret_cast<const SchedulerArgsDumpHeader *>(
            reinterpret_cast<const uint8_t *>(control) + control->args_dump_offset
        );
        EXPECT_EQ(dump->task_count, graph ? 4u : 2u);
        ASSERT_EQ(dump->selected_count, graph ? 2u : 1u);
        const auto *indices =
            reinterpret_cast<const uint32_t *>(reinterpret_cast<const uint8_t *>(dump) + dump->task_indices_offset);
        EXPECT_EQ(indices[0], 0u);
        EXPECT_EQ(indices[1], UINT32_MAX);
        if (graph) {
            EXPECT_EQ(indices[2], UINT32_MAX);
            EXPECT_EQ(indices[3], 1u);
        }
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
}

namespace {

template <typename Orchestrator>
void submit_sync_mix_training_dag(Orchestrator &orch, bool reject_case) {
    MixedKernels cube{};
    cube.aic_kernel_id = 0;
    MixedKernels vec{};
    vec.aiv0_kernel_id = 0;
    MixedKernels mix{};
    mix.aic_kernel_id = 0;
    mix.aiv0_kernel_id = 0;
    mix.aiv1_kernel_id = 0;

    if (!reject_case) {
        CoreTaskArgs t0;
        t0.launch_spec.set_block_num(1);
        ASSERT_TRUE(orch.submit_task(cube, t0).task_id().is_valid());

        CoreTaskArgs t1;
        t1.launch_spec.set_block_num(2);
        t1.launch_spec.set_require_sync_start(true);
        const TaskId mix_id = orch.submit_task(mix, t1).task_id();
        ASSERT_TRUE(mix_id.is_valid());

        CoreTaskArgs t2;
        t2.launch_spec.set_block_num(1);
        t2.set_dependencies(&mix_id, 1);
        ASSERT_TRUE(orch.submit_task(cube, t2).task_id().is_valid());
        return;
    }

    CoreTaskArgs t0;
    t0.launch_spec.set_block_num(2);
    const TaskId t0_id = orch.submit_task(cube, t0).task_id();
    ASSERT_TRUE(t0_id.is_valid());

    CoreTaskArgs t1;
    t1.launch_spec.set_block_num(2);
    t1.launch_spec.set_require_sync_start(true);
    t1.set_dependencies(&t0_id, 1);
    ASSERT_TRUE(orch.submit_task(mix, t1).task_id().is_valid());

    CoreTaskArgs t2;
    t2.launch_spec.set_block_num(2);
    const TaskId t2_id = orch.submit_task(cube, t2).task_id();
    ASSERT_TRUE(t2_id.is_valid());

    CoreTaskArgs t3;
    t3.launch_spec.set_block_num(4);
    t3.set_dependencies(&t2_id, 1);
    ASSERT_TRUE(orch.submit_task(vec, t3).task_id().is_valid());
}

void sync_mix_training_orch_entry(const ChipTaskArgs &args) {
    auto &orch = *g_orch_runtime->orchestrator;
    const bool in_graph = args.scalar(0) != 0;
    const bool reject_case = args.scalar(1) != 0;
    set_outer_bucket(reject_case ? 0x2002ULL : 0x2001ULL);
    const uint64_t graph_bucket = args.scalar(2);
    if (!in_graph) {
        submit_sync_mix_training_dag(orch, reject_case);
        return;
    }
    GraphTaskArgs boundary;
    boundary.add_scalar(graph_bucket);
    const simpler::hbg::GraphCalendarHint hint{
        static_cast<uint64_t>(reject_case ? 102 : 101), graph_bucket, static_cast<uint64_t>(reject_case ? 2 : 1)
    };
    const uint64_t record_key = 0x5100ULL + (reject_case ? 2U : 1U);
    auto graph = orch.graph_begin(record_key, boundary, hint);
    ASSERT_TRUE(graph.task_id.is_valid());
    if (graph.recording) {
        ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
        submit_sync_mix_training_dag(orch, reject_case);
        ASSERT_TRUE(orch.graph_end());
    }
    orch.graph_commit();
}

struct ScopedStderrCapture {
    bool active{true};

    ScopedStderrCapture() { testing::internal::CaptureStderr(); }
    ScopedStderrCapture(const ScopedStderrCapture &) = delete;
    ScopedStderrCapture &operator=(const ScopedStderrCapture &) = delete;

    std::string stop() {
        if (!active) return {};
        active = false;
        return testing::internal::GetCapturedStderr();
    }

    ~ScopedStderrCapture() {
        if (active) (void)testing::internal::GetCapturedStderr();
    }
};

bool has_log_line_containing_all(const std::string &log_text, std::initializer_list<std::string_view> tokens) {
    size_t start = 0;
    while (start <= log_text.size()) {
        const size_t nl = log_text.find('\n', start);
        const size_t len = nl == std::string::npos ? log_text.size() - start : nl - start;
        const std::string_view line(log_text.data() + start, len);
        if (std::all_of(tokens.begin(), tokens.end(), [&](std::string_view token) {
                return line.find(token) != std::string_view::npos;
            })) {
            return true;
        }
        if (nl == std::string::npos) break;
        start = nl + 1;
    }
    return false;
}

}  // namespace

TEST_F(HbgCalendarStorageTest, RepeatedGraphWithoutFeedbackSharesOneUnpublishedPlan) {
    using namespace simpler::percounter;
    auto &log = HostLogger::get_instance();
    const auto level = static_cast<simpler::log::LogLevel>(log.level());
    auto restore = RAIIScopeGuard([&] {
        log.set_level(level, true);
    });
    log.set_level(simpler::log::LogLevel::INFO, true);
    auto ops = calendar_ops();
    CalendarProbe probe;
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {
        [](const ChipTaskArgs &) {
            set_outer_bucket(77);
            auto &orch = *g_orch_runtime->orchestrator;
            GraphTaskArgs args;
            for (int i = 0; i < 2; ++i) {
                auto g = orch.graph_begin(0x701, args, simpler::hbg::GraphCalendarHint{1, 77, 1});
                ASSERT_EQ(g.recording, i == 0);
                if (!g.recording) continue;
                ASSERT_TRUE(orch.graph_prepare(g.recording_handle, args));
                ASSERT_TRUE(orch.submit_task(MixedKernels{0}, {}).task_id().is_valid());
                ASSERT_TRUE(orch.graph_end());
            }
            orch.graph_commit();
        },
        capture_orch_bind
    };
    for (auto mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly}) {
        api_ = HostApi(&probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Disabled, mode);
        for (int pass = 0; pass < 2; ++pass) {
            ChipStorageTaskArgs args;
            CalendarPlanningObserver observed;
            ASSERT_TRUE(log.flush());
            ScopedStderrCapture capture;
            ASSERT_EQ(bind(runtime, args), 0);
            ASSERT_TRUE(log.flush());
            const auto messages = capture.stop();
            std::istringstream lines(messages);
            int misses = 0;
            for (std::string line; std::getline(lines, line);) {
                if (line.find(" kind=graph_bucket ") == std::string::npos) continue;
                EXPECT_NE(line.find("A5 calendar: MISS "), std::string::npos) << line;
                ++misses;
            }
            EXPECT_EQ(misses, 2);
            EXPECT_EQ(observed.graph.emit, 1U);
            EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
            const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
            EXPECT_TRUE(cache->graph_training.empty());
            EXPECT_TRUE(cache->graph_plans.empty());
            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    }
}

TEST_F(HbgCalendarStorageTest, SyncMixTrainingAndCacheHitLogsSelectedVariantAndRejectFallback) {
    using namespace simpler::percounter;
    auto &log = HostLogger::get_instance();
    const auto prev_level = static_cast<simpler::log::LogLevel>(log.level());
    RAIIScopeGuard restore_level([&] {
        log.set_level(prev_level);
    });
    log.set_level(simpler::log::LogLevel::INFO);

    for (const bool in_graph : {false, true}) {
        for (const bool reject_case : {false, true}) {
            SCOPED_TRACE(in_graph ? "graph_bucket" : "outer");
            SCOPED_TRACE(reject_case ? "reject_fallback_cold" : "accept_submission");
            CalendarProbe probe;
            auto ops = calendar_ops();
            Runtime runtime;
            init_runtime(runtime, 2);
            auto cleanup = cleanup_runtime(runtime);
            install_callable_tables(runtime, 2);
            eps_ = {sync_mix_training_orch_entry, capture_orch_bind};

            const uint64_t outer_hash = reject_case ? 0x2002ULL : 0x2001ULL;
            const uint64_t graph_bucket = reject_case ? 0x3002ULL : 0x3001ULL;
            const GraphBucketKey graph_key{static_cast<uint64_t>(reject_case ? 2 : 1), graph_bucket};
            const auto pgo_mode = in_graph ? CalendarPgoMode::GraphOnly : CalendarPgoMode::Default;
            const std::vector<uint64_t> durations = reject_case ? std::vector<uint64_t>{10000, 1000, 20000, 15000} :
                                                                  std::vector<uint64_t>{40000, 1000, 20000};

            auto run_round = [&](bool train, std::string &captured_log) {
                ASSERT_TRUE(log.flush());
                ScopedStderrCapture stderr_capture;
                api_ = HostApi(
                    &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
                    CalendarFeedbackMode::Synchronous, pgo_mode
                );
                ChipStorageTaskArgs args;
                args.add_scalar(static_cast<uint64_t>(in_graph ? 1 : 0));
                args.add_scalar(static_cast<uint64_t>(reject_case ? 1 : 0));
                args.add_scalar(graph_bucket);
                ASSERT_EQ(bind(runtime, args), 0);
                const auto *control = calendar_control(runtime);
                ASSERT_NE(control, nullptr);
                auto feedback = runtime.pending_publication().on_execution_complete;
                ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
                if (train) {
                    ASSERT_TRUE(feedback);
                    auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
                    ASSERT_NE(cache, nullptr);
                    const CalendarSource *baseline;
                    const auto graph_seed = in_graph ? cache->graph_training.at(graph_key).plan.lock() : nullptr;
                    const auto outer_seed = in_graph ? nullptr : cache->outer_training.at(outer_hash).plan.lock();
                    ASSERT_TRUE(graph_seed || outer_seed);
                    baseline = graph_seed ? &graph_seed->source : &outer_seed->source;
                    const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
                    auto *dev_control = reinterpret_cast<PercounterControl *>(base);
                    auto *dev_image = reinterpret_cast<uint8_t *>(base + control->calendar_offset);
                    CalendarHeader header{};
                    std::memcpy(&header, dev_image, sizeof(header));
                    ASSERT_NE(header.sample_bytes, 0U);
                    const auto ranges = simpler::percounter::test_lane_slices(dev_image, header);
                    for (uint32_t w = 0; w < ranges.size(); ++w) {
                        if (ranges[w].sample_offset == 0) continue;
                        auto *timings = reinterpret_cast<CalendarTiming *>(
                            dev_control->calendar_sample_base + ranges[w].sample_offset
                        );
                        uint64_t cursor = 1000;
                        for (uint32_t r = 0; r < ranges[w].row_count; ++r) {
                            const uint32_t packed = baseline->lanes[ranges[w].worker].first + r;
                            const auto task_id = static_cast<size_t>(baseline->row_tasks[packed]);
                            ASSERT_LT(task_id, durations.size());
                            timings[r] = {};
                            timings[r].start = cursor;
                            timings[r].end = cursor + durations[task_id];
                            cursor = timings[r].end + 50;
                        }
                    }
                    reinterpret_cast<CalendarSampleHeader *>(dev_control->calendar_sample_base)->complete = 1;
                    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
                    feedback(api_);
                } else {
                    EXPECT_FALSE(feedback);
                    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
                }
                ASSERT_TRUE(log.flush());
                captured_log = stderr_capture.stop();
            };

            std::string train_log;
            ASSERT_NO_FATAL_FAILURE(run_round(true, train_log));
            const char *expected_variant = reject_case ? "cold" : "submission";
            const char *expected_kind = in_graph ? "kind=graph_bucket" : "kind=outer";
            const std::string store_variant = std::string("variant=") + expected_variant + " ";
            const std::string hit_variant = std::string("variant=") + expected_variant;
            if (reject_case) {
                EXPECT_TRUE(has_log_line_containing_all(
                    train_log,
                    {"A5 calendar: COHORT_START_REJECT ", "variant=submission ", "reason=last_completion_regressed "}
                )) << train_log;
            }
            EXPECT_TRUE(has_log_line_containing_all(train_log, {"A5 calendar: STORE ", expected_kind, store_variant}))
                << train_log;

            auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
            ASSERT_NE(cache, nullptr);
            if (in_graph) {
                const auto *entry = cache->graph_plans.find(graph_key);
                ASSERT_NE(entry, nullptr);
                EXPECT_STREQ(entry->variant, expected_variant);
            } else {
                const auto *entry = cache->outer_calendars.find(outer_hash);
                ASSERT_NE(entry, nullptr);
                ASSERT_NE(entry->plan, nullptr);
                EXPECT_STREQ(entry->plan->variant, expected_variant);
            }

            std::string hit_log;
            ASSERT_NO_FATAL_FAILURE(run_round(false, hit_log));
            EXPECT_TRUE(has_log_line_containing_all(hit_log, {"A5 calendar: HIT ", expected_kind, hit_variant}))
                << hit_log;
        }
    }
}

#else

TEST_F(HbgBindLedgerTest, RepeatedGraphUsesOneBoundEntryAndOnlyTheSelectedSignature) {
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            GraphTaskArgs boundary;
            auto graph = orch.graph_begin(0x556, boundary);
            ASSERT_TRUE(graph.recording);
            ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            for (bool mark : {false, true}) {
                CoreTaskArgs args;
                args.add_scalar(42);
                if (mark) args.dump();
                ASSERT_TRUE(orch.submit_task(kernels, args).task_id().is_valid());
            }
            ASSERT_TRUE(orch.graph_end());
            ASSERT_FALSE(orch.graph_begin(0x556, boundary).recording);
            orch.graph_commit();
        },
        capture_orch_bind
    };

    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    runtime.dev.dump_args_level = static_cast<uint32_t>(DumpArgsLevel::PARTIAL);
    ChipStorageTaskArgs args;
    EXPECT_NE(bind(runtime, args), 0);
    ASSERT_EQ(runtime.pending_publication().bytes, 0U);
    const ArgDirection direction = ArgDirection::SCALAR;
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(&direction, 1, nullptr, 0);
    const uint64_t objects[] = {reinterpret_cast<uint64_t>(callable.data())};
    runtime.set_host_callable_table(objects, 1, nullptr);
    for (const uint64_t entry : {0x1000U, 0x2000U}) {
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(entry);
        ASSERT_EQ(bind(runtime, args), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        const auto *sm = static_cast<const char *>(runtime.get_gm_sm_ptr());
        ASSERT_EQ(runtime.dev.host_total_tasks, 2);
        const auto *slots = reinterpret_cast<const ChipTaskStorage *>(sm + sm_layout::segment_offsets(2).storage);
        const GraphKernelBinding *rows = nullptr;
        for (int i = 0; i < 2; ++i) {
            const auto &payload = slots[i].payload;
            ASSERT_NE(payload.graph_bindings_offset, 0U);
            const auto offset = reinterpret_cast<const char *>(&payload) - sm + payload.graph_bindings_offset;
            ASSERT_LE(offset + 2 * sizeof(GraphKernelBinding), runtime.dev.sm_image_bytes);
            const auto *child = reinterpret_cast<const GraphKernelBinding *>(sm + offset);
            if (i) EXPECT_EQ(rows, child);
            rows = child;
        }
        for (int i = 0; i < 2; ++i)
            EXPECT_EQ(rows[i].kernel_entries[static_cast<int>(SubtaskSlot::AIV0)], entry);
        EXPECT_EQ(kernel_dump_signature(rows[0]), nullptr);
        const auto *signature = kernel_dump_signature(rows[1]);
        ASSERT_NE(signature, nullptr);
        ASSERT_EQ(signature->sig_count(), 1);
        EXPECT_EQ(signature->sig(0), ArgDirection::SCALAR);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
}

#endif

TEST_F(HbgBindLedgerTest, RecordedGraphHeapCompactionFollowsRuntimeEarlyDispatchPolicy) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    eps_ = {early_resolve_graph_chain_orch_entry, capture_orch_bind};

    install_callable_tables(runtime);

    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args), 0);
    ASSERT_GE(fake_.graph_image_bytes, sizeof(GraphImageHeader) + sizeof(Graph));
    const auto *base = reinterpret_cast<const std::byte *>(fake_.graph_staging.data() + fake_.graph_image_offset);
    GraphImageHeader framing{};
    std::memcpy(&framing, base, sizeof(framing));
    ASSERT_EQ(framing.magic, GRAPH_IMAGE_OBJECT_MAGIC);
    ASSERT_EQ(framing.graph_key, 0x544u);
    ASSERT_GE(framing.graph_image_bytes, sizeof(Graph));
    ASSERT_GE(fake_.graph_image_bytes, sizeof(GraphImageHeader) + framing.graph_image_bytes);
    const auto *recorded_graph = reinterpret_cast<const Graph *>(base + sizeof(GraphImageHeader));
    ASSERT_EQ(framing.graph_image_bytes, recorded_graph->total_bytes);
    ASSERT_EQ(recorded_graph->task_count, 4);
#if __has_include("scheduler/wire_types.h")
    EXPECT_EQ(recorded_graph->required_heap, 2u * PACKED_OUTPUT_ALIGN);
#else
    EXPECT_EQ(recorded_graph->required_heap, 4u * PACKED_OUTPUT_ALIGN);
#endif
    const auto *tasks = graph_image_array<GraphSubTask>(*recorded_graph, recorded_graph->off_sub_tasks, 4);
    ASSERT_NE(tasks, nullptr);
    for (int32_t i = 1; i < 4; ++i) {
        EXPECT_NE(tasks[i].ed_flags & ED_FLAG_CANDIDATE, 0);
    }
}

TEST(HbgInputCacheProofBinding, ReusedCallableAndFunctionIdsFollowOnlyTheirCurrentRegistration) {
    Runtime runtime;
    const uint64_t first_objects[] = {0, 0x1000};
    const uint64_t second_objects[] = {0, 0x2000};
    std::vector<CoreInputCacheProof> first(2), second(2);
    first[1].mode = CoreInputCacheMode::NO_CACHED_READS;
    second[1].mode = CoreInputCacheMode::SCALAR_RANGES;
    runtime.set_active_callable_id(7);
    runtime.set_host_callable_table(first_objects, 2, nullptr);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, first);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &first[1]);
    EXPECT_EQ(runtime.get_function_input_cache_proof(-1), nullptr);
    EXPECT_EQ(runtime.get_function_input_cache_proof(0), nullptr);
    EXPECT_EQ(runtime.get_function_input_cache_proof(2), nullptr);

    runtime.clear_callable_tables();
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    runtime.set_host_callable_table(second_objects, 2, nullptr);
    runtime.set_active_callable_id(7);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &second[1]);

    runtime.set_host_callable_table(second_objects, 2, nullptr);
    bind_registered_input_cache_proofs(runtime, {});
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    runtime.set_active_callable_id(8);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &second[1]);
}

TEST(HbgWorkerCapacity, QuantizeGraphHeapGrowthRespectsTiersAndCap) {
    using simpler::hbg::quantize_graph_heap_growth;
    constexpr uint64_t kKiB = 1024;
    constexpr uint64_t kMiB = 1024 * kKiB;
    EXPECT_EQ(quantize_graph_heap_growth(0, 256 * kMiB), 0u);
    EXPECT_EQ(quantize_graph_heap_growth(1 * kKiB, 256 * kMiB), 1 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(64 * kKiB, 256 * kMiB), 64 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(65 * kKiB, 256 * kMiB), 128 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(128 * kKiB, 256 * kMiB), 128 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(2 * kMiB, 256 * kMiB), 2 * kMiB);
    EXPECT_EQ(quantize_graph_heap_growth(2 * kMiB + 1 * kKiB, 256 * kMiB), 4 * kMiB);
    EXPECT_EQ(quantize_graph_heap_growth(4 * kMiB, 256 * kMiB), 4 * kMiB);
    // Clamps cleanly to cap without overflowing even near UINT64_MAX.
    EXPECT_EQ(quantize_graph_heap_growth(65 * kKiB, 100 * kKiB), 100 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(3 * kMiB, 3 * kMiB + 512 * kKiB), 3 * kMiB + 512 * kKiB);
    EXPECT_EQ(quantize_graph_heap_growth(UINT64_MAX - 1024, UINT64_MAX), UINT64_MAX);
}

TEST_F(HbgBindLedgerTest, BindRequestsActualRequiredHeapAndEnforcesCap) {
    eps_ = {
        +[](const ChipTaskArgs &args) {
            auto &orch = *g_orch_runtime->orchestrator;
            const uint32_t elements = static_cast<uint32_t>(args.scalar(0));
            uint32_t shape[] = {elements};
            TensorCreateInfo output(shape, 1, DataType::INT32);
            CoreTaskArgs task;
            task.add_output(output);
            ASSERT_TRUE(orch.submit_dummy_task(task).task_id().is_valid());
        },
        capture_orch_bind
    };
    constexpr uint64_t kCap = 64ULL * 1024 * 1024;
    auto run_bind = [&](uint32_t elements, uint64_t cap) -> int {
        fake_.gm_heap.clear();
        fake_.requested_heap_bytes = 0;
        fake_.requested_heap_alloc_bytes = 0;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        ChipStorageTaskArgs args;
        args.add_scalar(elements);
        return bind(runtime, args, /*task_window=*/16, cap);
    };

    // Small graph under a 64 MiB cap requests its exact small span, not 64 MiB.
    ASSERT_EQ(run_bind(1024, kCap), 0);  // 4 KiB
    EXPECT_EQ(fake_.requested_heap_bytes, 4096u);
    EXPECT_EQ(fake_.requested_heap_alloc_bytes, 4096u);

    // Medium graph (80 KiB) quantizes to 128 KiB while staying far below cap.
    ASSERT_EQ(run_bind(20 * 1024, kCap), 0);  // 80 KiB
    EXPECT_EQ(fake_.requested_heap_bytes, 80u * 1024u);
    EXPECT_EQ(fake_.requested_heap_alloc_bytes, 128u * 1024u);

    // Graph exceeding cap is rejected before setup_static_arena touches device memory.
    EXPECT_EQ(run_bind(32 * 1024, 64u * 1024u), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    EXPECT_EQ(fake_.requested_heap_bytes, 0u);
    EXPECT_TRUE(fake_.gm_heap.empty());
}

TEST_F(HbgBindLedgerTest, CommitHostPlanRejectsPositiveAclErrorsWithoutMutatingTaskCountOrPublishing) {
    eps_ = {
        +[](const ChipTaskArgs &args) {
            auto &orch = *g_orch_runtime->orchestrator;
            const uint32_t elements = static_cast<uint32_t>(args.scalar(0));
            uint32_t shape[] = {elements};
            TensorCreateInfo output(shape, 1, DataType::INT32);
            CoreTaskArgs task;
            task.add_output(output);
            ASSERT_TRUE(orch.submit_dummy_task(task).task_id().is_valid());
        },
        capture_orch_bind
    };
    constexpr uint64_t kCap = 64ULL * 1024 * 1024;

    for (const int positive_acl_rc : {507899, 207001}) {
        SCOPED_TRACE(testing::Message() << "positive_acl_rc=" << positive_acl_rc);

        // Subcase 1: fresh bind with a pre-populated reusable runtime_arena
        // must propagate the positive ACL error instead of treating it as a
        // non-negative `host_total_tasks` count and continuing to publication.
        {
            fake_.retain_plan = false;
            fake_.prepare_plan.reset();
            fake_.gm_heap.clear();
            fake_.runtime_arena.assign(4096, 0);
            fake_.requested_heap_bytes = 0;
            fake_.requested_heap_alloc_bytes = 0;
            fake_.arena_status = positive_acl_rc;
            Runtime runtime;
            init_runtime(runtime);
            auto cleanup = cleanup_runtime(runtime);
            ChipStorageTaskArgs args;
            args.add_scalar(1024u);
            EXPECT_EQ(bind(runtime, args, /*task_window=*/16, kCap), positive_acl_rc);
            EXPECT_EQ(runtime.dev.host_total_tasks, 1);
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            EXPECT_EQ(fake_.requested_heap_bytes, 0u);
            fake_.arena_status = 0;
        }

        // Subcase 2: parked plan resume hitting a positive ACL error with a
        // pre-populated runtime_arena leaves `host_total_tasks` unchanged and
        // `plan->committed == false`, so clearing the fault allows a clean commit.
        {
            fake_.retain_plan = true;
            fake_.prepare_plan.reset();
            fake_.gm_heap.clear();
            fake_.runtime_arena.assign(4096, 0);
            fake_.requested_heap_bytes = 0;
            fake_.requested_heap_alloc_bytes = 0;
            fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
            Runtime runtime;
            init_runtime(runtime);
            auto cleanup = cleanup_runtime(runtime);
            ChipStorageTaskArgs args;
            args.add_scalar(1024u);
            ASSERT_EQ(bind(runtime, args, /*task_window=*/16, kCap), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
            ASSERT_NE(fake_.prepare_plan, nullptr);

            runtime.dev.host_total_tasks = 0;
            fake_.arena_status = positive_acl_rc;
            EXPECT_EQ(bind(runtime, args, /*task_window=*/16, kCap), positive_acl_rc);
            EXPECT_EQ(runtime.dev.host_total_tasks, 0);
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);

            // Clearing the fault commits the still-uncommitted parked plan cleanly.
            fake_.arena_status = 0;
            EXPECT_EQ(bind(runtime, args, /*task_window=*/16, kCap), 0);
            EXPECT_EQ(runtime.dev.host_total_tasks, 1);
            EXPECT_GT(runtime.pending_publication().bytes, 0u);
            fake_.prepare_plan.reset();
            fake_.retain_plan = false;
        }
    }
#ifdef CONTEXT_ARCH_A5
    // Subcase 3: 507899 from acquire_scheduler_state_storage
    // propagates through publish_calendar_state() -> commit_host_plan() without
    // collapsing to PTO_RUNTIME_ERR_INTERNAL.
    {
        constexpr int kResetFaultRc = 507899;
        fake_.scheduler_state_status = kResetFaultRc;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        ChipStorageTaskArgs args;
        args.add_scalar(1024u);
        EXPECT_EQ(bind(runtime, args, /*task_window=*/16, kCap), kResetFaultRc);
        fake_.scheduler_state_status = 0;
    }
#endif
}
