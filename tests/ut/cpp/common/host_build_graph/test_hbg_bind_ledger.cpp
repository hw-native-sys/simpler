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
// host_build_graph bind: the tensor-lease ledger belongs to one run.
//
// copy_back_run_outputs_impl is the only consumer of the ledger, and
// release_run_bindings_impl the only other place that clears it, so a run whose
// finalize never runs either — one whose attach_current_thread failed — leaves
// its leases behind. Since the staging slices come from a buffer the next bind
// re-slices from offset zero, an inherited lease names a byte range that now
// belongs to a different tensor, and the copy-back sends those bytes to the
// earlier run's host pointer.
//
// bind therefore clears the ledger on entry. These tests drive the real
// bind_callable_to_runtime_impl against a fake HostApi; no orchestration .so is
// needed because bind takes the resolved host-orch entry points as a parameter.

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
#include <mutex>
#include <optional>
#include <pthread.h>
#include <sstream>
#include <string>
#include <thread>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "arg_direction.h"
#include "callable.h"
#include "common/host_api.h"
#include "common/launch_entry_args.h"
#include "host_build_graph/graph_execution.h"
#include "host_build_graph/host/graph_host_state.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host/raii_scope_guard.h"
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
#include "scheduler/argument_replicas.h"
#include "scheduler/calendar_wire.h"
#include "scheduler/scheduler_args_dump.h"
#include "scheduler/wire_types.h"
#include "calendar_cache.h"
#include "calendar_group_plan.h"
#include "calendar_image.h"
#include "host_log.h"
#include "hierarchical/calendar_group.h"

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
#endif

extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const ChipStorageTaskArgs *orch_args, void *host_orch_func_ptr,
    const ArgDirection *signature, int sig_count, const uint64_t *ring_task_window, const uint64_t *ring_heap,
    const uint64_t *ring_dep_pool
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

// An orchestration that submits nothing: this suite is about the ledger, and a
// graph with no tasks exercises bind end to end all the same.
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
        std::function<void(const GraphTaskArgs &)> job =
            [&, i, handle = graphs[i].recording_handle](const GraphTaskArgs &record_args) {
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
                for (size_t task_index = 0; task_index < i + 2; ++task_index) {
                    CoreTaskArgs task;
                    task.add_input(record_args.tensor(0).ref());
                    TensorCreateInfo output(shape, 1, DataType::UINT32);
                    task.add_output(output);
                    if (!orch.submit_dummy_task(task).task_id().is_valid()) {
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
}

void scalar_dump_orch_entry(const ChipTaskArgs &) {
    CoreTaskArgs args;
    args.add_scalar(uint32_t{37});
    args.launch_spec.set_block_num(5);
    MixedKernels kernels{};
    kernels.aiv0_kernel_id = 0;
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
    kernels.aic_kernel_id = kernels.aiv0_kernel_id = kernels.aiv1_kernel_id = 0;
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
    std::memcpy(host, dev, n);
    return 0;
}
void fake_get_retained(void *, uint32_t, void **addr, size_t *size) {
    ++g_fake->retained_queries;
    if (addr != nullptr) *addr = g_fake->retained_addr;
    if (size != nullptr) *size = g_fake->retained_size;
}
void fake_set_retained(void *, uint32_t, void *addr, size_t size) {
    g_fake->retained_addr = addr;
    g_fake->retained_size = size;
}
int fake_setup_static_arena(void *, uint32_t /*pipeline_slot*/, RegionBanks, size_t heap, size_t, size_t arena) {
    if (g_fake->arena_status != 0) return g_fake->arena_status;
    g_fake->requested_arena_bytes = arena;
    g_fake->requested_heap_bytes = heap;
    g_fake->gm_heap.assign(std::max<size_t>(heap, kAlign) + kAlign, 0);
    g_fake->runtime_arena.assign(std::max<size_t>(arena, kAlign) + kAlign, 0);
    return 0;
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

// The grow the platform now owns, as the sequence the bump used to run itself.
int fake_acquire_retained_temp(
    void *runner_ctx, uint32_t pipeline_slot, size_t bytes, void **addr_out, size_t *size_out
) {
    if (g_fake->staging_status != 0) return g_fake->staging_status;
    fake_get_retained(runner_ctx, pipeline_slot, addr_out, size_out);
    if (bytes == 0 || bytes <= *size_out) return 0;
    if (*addr_out != nullptr) fake_device_free(runner_ctx, *addr_out);
    void *grown = fake_device_malloc(runner_ctx, bytes);
    fake_set_retained(runner_ctx, pipeline_slot, grown, grown == nullptr ? 0 : bytes);
    if (grown == nullptr) {
        *addr_out = nullptr;
        *size_out = 0;
        return -1;
    }
    *addr_out = grown;
    *size_out = bytes;
    return 0;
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
        r.set_retained_temp_buffer = fake_set_retained;
        r.acquire_retained_temp = fake_acquire_retained_temp;
        r.setup_static_arena = fake_setup_static_arena;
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

    // A Runtime as init leaves it: bind derives block_dim as
    // worker_count / PLATFORM_CORES_PER_BLOCKDIM and fails before it reaches the
    // staging ledger if that is zero.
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
        Runtime &rt, const ChipStorageTaskArgs &args, const ArgDirection *sig, int n, uint64_t task_window = 8,
        uint64_t heap_capacity = 0
    ) {
        // hbg reads only entry 0, through resolve_graph_task_capacity; the four
        // entries match RuntimeEnv's per-ring array width.
        const uint64_t win[4] = {task_window};
        const uint64_t heap[4] = {heap_capacity};
        return bind_callable_to_runtime_impl(
            &rt, &api_, &args, &eps_, sig, n, win, heap_capacity == 0 ? nullptr : heap, nullptr
        );
    }

    // The two halves the c_api calls back to back for a run it is finalizing.
    int finish_run(Runtime &rt, int execution_rc, int launched = 1) {
        const int rc = copy_back_run_outputs_impl(&rt, &api_, execution_rc, launched);
        const int release_rc = release_run_bindings_impl(&rt, &api_);
        return rc != 0 ? rc : release_rc;
    }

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

TEST_F(HbgBindLedgerTest, AnEmptyTensorIsPassedThroughAndTakesNoSlice) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> empty;
    std::vector<uint8_t> real(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(empty));
    args.add_tensor(host_tensor(real));
    ArgDirection sig[2] = {ArgDirection::INOUT, ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 2), 0);
    // Only the non-empty tensor takes a slice and a lease.
    ASSERT_EQ(runtime.tensor_leases().size(), 1u);
    EXPECT_EQ(runtime.tensor_leases()[0].host_ptr, real.data());
    EXPECT_EQ(runtime.tensor_leases()[0].size, 64u);
    void *backing = fake_.retained_addr;
    ASSERT_NE(backing, nullptr);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_TRUE(runtime.tensor_leases().empty());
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
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);

    const auto &publication = runtime.pending_publication();
    ASSERT_NE(publication.bytes, 0u) << "the bind recorded no image to publish";
    ASSERT_NE(publication.device_target, nullptr);
    ASSERT_NE(publication.source, nullptr);

    void *const target = publication.device_target;
    const uint64_t bytes = publication.bytes;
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
    auto initial = runtime.prepared_publication();
    ASSERT_NE(initial, nullptr);
    EXPECT_EQ(initial->source, source);
    EXPECT_EQ(initial->device_target, target);
    EXPECT_EQ(initial->bytes, bytes);
    EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
    EXPECT_EQ(copies_to_target(), 1u);

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(runtime.prepared_publication(), nullptr);
    EXPECT_EQ(initial->source, source);
    EXPECT_EQ(initial->bytes, bytes);
}

TEST_F(HbgBindLedgerTest, CapturedPublicationKeepsNotificationResourcesAfterBindingsRelease) {
    Runtime runtime;
    init_runtime(runtime);
    auto resource = std::make_shared<uint32_t>(0);
    std::weak_ptr<uint32_t> lifetime = resource;
    runtime.retain_pending_resource(resource);
    resource.reset();
    runtime.retain_prepared_publication(runtime.take_pending_publication());
    auto captured = runtime.prepared_publication();
    ASSERT_NE(captured, nullptr);
    ASSERT_EQ(captured->resources.size(), 1u);
    runtime.clear_pending_publication();
    runtime.clear_prepared_publication();
    EXPECT_FALSE(lifetime.expired());
    captured.reset();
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
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
    ArgDirection sig[1] = {ArgDirection::INOUT};
    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
            EXPECT_EQ(record.payload, runtime.prepared_publication()->bytes);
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
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
        const int rc = bind(runtime, args, nullptr, 0, /*task_window=*/8192, capacity);
        if (capacity < packed) {
            EXPECT_EQ(rc, PTO_RUNTIME_ERR_INVALID_ARGUMENT);
            EXPECT_TRUE(fake_.gm_heap.empty());
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            continue;
        }
        EXPECT_EQ(rc, 0);
        if (rc != 0) continue;
        EXPECT_EQ(fake_.requested_heap_bytes, capacity);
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
        auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
        const uint64_t objects[] = {reinterpret_cast<uint64_t>(callable.data())};
        const uint64_t entries[] = {0x1000};
        runtime.set_callable_tables(
            objects, reinterpret_cast<uint64_t>(objects), reinterpret_cast<uint64_t>(entries), 1
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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

    // Three host-only members, each given a recognisable value: the callable
    // stamp, an orchestration scalar, and a lease.
    constexpr int32_t kStamp = 0x5ea15ea1;
    runtime.set_active_callable_id(kStamp);
    std::vector<uint8_t> payload(64, 0x11);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    constexpr uint64_t kScalar = 0xfeedfacecafebeedULL;
    args.add_scalar(kScalar);
    runtime.set_orch_args(args);
    ArgDirection sig[1] = {ArgDirection::INOUT};
    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
    ASSERT_FALSE(runtime.tensor_leases().empty()) << "the bind must have recorded the host-only ledger";

    // Three boundaries, each with its own reason to exist. A steady-state run
    // stops before the handshake region, whose words the device writes; the
    // first publication onto an allocation adds that region and stops before
    // the gate tail, whose host storage is never initialized; the allocation
    // covers everything, because the device addresses the tail inside it.
    const size_t steady_bytes = runtime_device_copy_size(runtime);
    const size_t image_bytes = runtime_device_initialized_prefix_size(runtime);
    const size_t extent_bytes = runtime_device_extent_size(runtime);
    ASSERT_EQ(extent_bytes, sizeof(DeviceRuntimeLaunchDesc));
    ASSERT_EQ(steady_bytes, sizeof(DeviceRuntimeLaunchDesc));
    ASSERT_EQ(image_bytes, sizeof(DeviceRuntimeLaunchDesc));
    ASSERT_EQ(steady_bytes, image_bytes);
    ASSERT_EQ(image_bytes, extent_bytes);
    ASSERT_LT(image_bytes, sizeof(Runtime)) << "the whole object is still crossing to the device";

    // Search the longest thing the host ever publishes — the initializing
    // prefix — so the exclusions below cover every byte that can cross, not
    // just the ones a steady-state run re-sends.
    std::vector<uint8_t> image(image_bytes);
    std::memcpy(image.data(), &runtime, image_bytes);

    auto contains = [&image](const void *needle, size_t bytes) {
        const auto *first = static_cast<const uint8_t *>(needle);
        return std::search(image.begin(), image.end(), first, first + bytes) != image.end();
    };
    EXPECT_FALSE(contains(&kStamp, sizeof(kStamp))) << "the callable stamp reached the device image";
    EXPECT_FALSE(contains(&kScalar, sizeof(kScalar))) << "an orchestration scalar reached the device image";
    const void *const lease_dev_ptr = runtime.tensor_leases()[0].dev_ptr;
    EXPECT_FALSE(contains(&lease_dev_ptr, sizeof(lease_dev_ptr))) << "the tensor ledger reached the device image";

    // The device-read fields are in it, so the exclusions above are not vacuous.
    // Read through an aligned object rather than a cast over the byte buffer:
    // std::vector<uint8_t> carries no 64-byte guarantee and the descriptor is
    // alignas(64), so the cast would be a misaligned access. The image holds only
    // the uploaded prefix, so reconstruct into a zeroed descriptor and copy just
    // that many bytes — reading `sizeof(uploaded)` from it would run off the end.
    DeviceRuntimeLaunchDesc uploaded{};
    std::memcpy(&uploaded, image.data(), image_bytes);
    EXPECT_EQ(uploaded.worker_count, runtime.get_worker_count());
    EXPECT_EQ(uploaded.sm_image_bytes, runtime.dev.sm_image_bytes);
    EXPECT_EQ(uploaded.gm_sm_ptr_, runtime.get_gm_sm_ptr());
    EXPECT_EQ(uploaded.prebuilt_runtime_offset_, runtime.get_prebuilt_runtime_offset())
        << "the retained prebuilt-arena ABI field must be inside the upload";
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

// The regression barrier: a bind whose validate never ran must not leak its
// leases into the next bind's ledger.
TEST_F(HbgBindLedgerTest, SecondBindDoesNotInheritTheFirstBindsLeases) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> first(64, 0x11);
    ChipStorageTaskArgs args_a;
    args_a.add_tensor(host_tensor(first));
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args_a, sig, 1), 0);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_EQ(runtime.tensor_leases().size(), 1u);

    // No copy-back here: this is the finalize-attach-failure shape.
    std::vector<uint8_t> second(64, 0x22);
    ChipStorageTaskArgs args_b;
    args_b.add_tensor(host_tensor(second));

    ASSERT_EQ(bind(runtime, args_b, sig, 1), 0);
    EXPECT_EQ(runtime.tensor_leases().size(), 1u) << "the first bind's lease survived into the second bind";
    EXPECT_EQ(runtime.tensor_leases()[0].host_ptr, second.data());
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
}

// What the stale lease would actually do: the copy-back walks every recorded
// slice, so an inherited lease writes this run's bytes into the previous run's
// caller buffer.
TEST_F(HbgBindLedgerTest, ValidateAfterARebindLeavesTheEarlierRunsBufferAlone) {
    Runtime runtime;
    init_runtime(runtime);
    std::vector<uint8_t> first(64, 0x11);
    const std::vector<uint8_t> first_before = first;
    ChipStorageTaskArgs args_a;
    args_a.add_tensor(host_tensor(first));
    ArgDirection sig[1] = {ArgDirection::INOUT};
    ASSERT_EQ(bind(runtime, args_a, sig, 1), 0);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

    std::vector<uint8_t> second(64, 0x22);
    ChipStorageTaskArgs args_b;
    args_b.add_tensor(host_tensor(second));
    ASSERT_EQ(bind(runtime, args_b, sig, 1), 0);

    // Stand in for the kernel writing the second run's output. Written through
    // every recorded slice, so the assertion below still has something to catch
    // when a stale lease is present rather than aborting on the count.
    for (const TensorLease &lease : runtime.tensor_leases()) {
        std::memset(lease.dev_ptr, 0x5a, 64);
    }

    ASSERT_EQ(finish_run(runtime, 0), 0);
    EXPECT_EQ(second, std::vector<uint8_t>(64, 0x5a));
    EXPECT_EQ(first, first_before) << "the earlier run's host buffer was overwritten by this run's bytes";
}

TEST_F(HbgBindLedgerTest, AllMetadataSourcesSurviveBindAndPublishInOrder) {
    Runtime runtime;
    init_runtime(runtime);
    eps_ = {recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    const uint64_t objects[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entries[] = {0x1000};
    runtime.set_callable_tables(objects, reinterpret_cast<uint64_t>(objects), reinterpret_cast<uint64_t>(entries), 1);
    eps_ = {delayed_graph_recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);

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
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    const uint64_t objects[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entries[] = {0x1000};
    runtime.set_callable_tables(objects, reinterpret_cast<uint64_t>(objects), reinterpret_cast<uint64_t>(entries), 1);
    eps_ = {concurrent_graph_recording_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    const uint64_t task_window[4] = {32, 0, 0, 0};
    ASSERT_EQ(
        bind_callable_to_runtime_impl(&runtime, &api_, &args, &eps_, nullptr, 0, task_window, nullptr, nullptr), 0
    );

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
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    // The one-entry function tables a registration would own for this callable:
    // the object view addresses the CoreCallable, the entry view carries the
    // address the a5 AICore scheduler dispatches through.
    const uint64_t object_table[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entry_table[] = {0x1000};
    runtime.set_callable_tables(
        object_table, reinterpret_cast<uint64_t>(object_table), reinterpret_cast<uint64_t>(entry_table), 1
    );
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
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    // The one-entry function tables a registration would own for this callable:
    // the object view addresses the CoreCallable, the entry view carries the
    // address the a5 AICore scheduler dispatches through.
    const uint64_t object_table[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entry_table[] = {0x1000};
    runtime.set_callable_tables(
        object_table, reinterpret_cast<uint64_t>(object_table), reinterpret_cast<uint64_t>(entry_table), 1
    );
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
            ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
            ASSERT_EQ(runtime.pending_publication().prerequisites.size() + 1, regions);
            const uint32_t failed_mode = runtime.dev.scheduler_bootstrap.runtime_mode;
            fake_.fail_copy_on = static_cast<int>(failure);
            EXPECT_NE(publish_run_image_impl(&runtime, &api_), 0);
            EXPECT_EQ(fake_.copy_count, failure);
            EXPECT_EQ(fake_.copies.size(), failure - 1);
            EXPECT_EQ(runtime.pending_publication().bytes, 0u);
            EXPECT_TRUE(runtime.pending_publication().prerequisites.empty());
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
            ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    ArgDirection sig[] = {ArgDirection::INOUT};
    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_EQ(input[0], 0x52);
    EXPECT_TRUE(runtime.tensor_leases().empty());
    for (const auto &copy : fake_.copies)
        EXPECT_NE(copy.dst, runtime.pending_publication().device_target);
    EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    EXPECT_EQ(fake_.copy_count, 0);
    EXPECT_TRUE(runtime.tensor_leases().empty());
}

TEST_F(HbgBindLedgerTest, EachMetadataFailureConsumesTheRecordAndStopsLaterWrites) {
    for (bool graph : {false, true}) {
        eps_ = {graph ? recording_orch_entry : empty_orch_entry, capture_orch_bind};
        size_t region_count = 0;
        {
            Runtime runtime;
            init_runtime(runtime);
            ChipStorageTaskArgs args;
            ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
            region_count = runtime.pending_publication().prerequisites.size() + 1;
            EXPECT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
            expect_only_slot_scheduler_storage_live();
        }
        for (size_t failure = 1; failure <= region_count; ++failure) {
            Runtime runtime;
            init_runtime(runtime);
            ChipStorageTaskArgs args;
            fake_.copy_count = 0;
            ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    EXPECT_EQ(fake_.orchestration_count, 3);
}

TEST_F(HbgBindLedgerTest, RejectedRebindPreservesTheUnpublishedImage) {
    Runtime runtime;
    init_runtime(runtime);
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    const void *source = runtime.pending_publication().source;
    const auto bytes = runtime.pending_publication().bytes;
    EXPECT_NE(bind(runtime, args, nullptr, 0), 0);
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
    ASSERT_EQ(bind(predecessor, args, nullptr, 0), 0);
    ASSERT_EQ(publish_run_image_impl(&predecessor, &api_), 0);
    HostApi successor_api{nullptr, 1, 1, &fake_ops()};
    uint64_t win[4] = {8, 0, 0, 0};
    ASSERT_EQ(
        bind_callable_to_runtime_impl(&successor, &successor_api, &args, &eps_, nullptr, 0, win, nullptr, nullptr), 0
    );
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

    EXPECT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        (void)bind(runtime, args, nullptr, 0);
        ADD_FAILURE() << "orchestration exception was swallowed";
    } catch (const std::runtime_error &error) {
        EXPECT_STREQ(error.what(), "host orchestration failed");
        EXPECT_EQ(recording.wait_calls, 1);
    }

    // A later bind can use the same runtime after the failed build is drained.
    eps_ = {empty_orch_entry, empty_orch_bind};
    EXPECT_EQ(bind(runtime, args, nullptr, 0), 0);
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
                EXPECT_THROW(bind(runtime, args, nullptr, 0), std::runtime_error);
            } else {
                EXPECT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    ArgDirection sig[] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
    ASSERT_EQ(access_.reads.size(), 1u);
    EXPECT_EQ(access_.reads[0], 0x17u);
    EXPECT_EQ(access_.error, 0);
    EXPECT_TRUE(runtime.tensor_leases().empty());
    // An unpublished record belongs to the run that prepared it, so this run ends
    // before the one below binds.
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    access_.write = true;
    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
    EXPECT_EQ(input[0], 0x5a);
    EXPECT_TRUE(runtime.tensor_leases().empty());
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
    ArgDirection sig[] = {ArgDirection::INOUT};

    EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
    ASSERT_EQ(access_.reads.size(), 1u);
    EXPECT_EQ(access_.reads[0], 0u);
    EXPECT_TRUE(runtime.tensor_leases().empty()) << "child memory must not acquire host staging";
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    access_.write = true;
    EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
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
        ArgDirection signature[] = {ArgDirection::OUT};
        EXPECT_EQ(bind(runtime, args, signature, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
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
    ArgDirection sig[] = {ArgDirection::INOUT};
    eps_ = {empty_orch_entry, empty_orch_bind};
    ASSERT_EQ(bind(predecessor, args, sig, 1), 0);
    ASSERT_EQ(predecessor.tensor_leases().size(), 1u);

    // Model bytes from a completed kernel. A device fence alone would leave
    // the caller's host buffer stale; the explicit finalize copy-back is needed.
    *static_cast<uint8_t *>(predecessor.tensor_leases()[0].dev_ptr) = 0x42;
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
    ASSERT_EQ(bind(successor, host_args, sig, 1), 0);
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
    ArgDirection first_sig[] = {ArgDirection::INOUT, ArgDirection::IN};
    eps_ = {empty_orch_entry, empty_orch_bind};
    ASSERT_EQ(bind(predecessor, first_args, first_sig, 2), 0);
    ASSERT_EQ(predecessor.tensor_leases().size(), 2u);
    *static_cast<uint8_t *>(predecessor.tensor_leases()[0].dev_ptr) = 0x42;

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
    ArgDirection second_sig[] = {ArgDirection::IN, ArgDirection::IN};
    EXPECT_EQ(bind(successor, second_args, second_sig, 2), 0);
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
            ArgDirection sig[] = {ArgDirection::INOUT};

            EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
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
        auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
        reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
        const uint64_t object_table[] = {reinterpret_cast<uint64_t>(callable.data())};
        const uint64_t entry_table[] = {0x1000};
        runtime.set_callable_tables(
            object_table, reinterpret_cast<uint64_t>(object_table), reinterpret_cast<uint64_t>(entry_table), 1
        );
        std::vector<uint8_t> input(4, 0x17);
        ChipStorageTaskArgs args;
        args.add_tensor(host_tensor(input));
        ArgDirection sig[] = {ArgDirection::INOUT};

        EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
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

    void install_callable_tables(Runtime &rt, size_t count = 1) {
        ASSERT_LE(count, callables_.size());
        for (size_t i = 0; i < count; ++i) {
            callables_[i] = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
            entry_table_[i] = 0x1000 * (i + 1);
            reinterpret_cast<CoreCallable *>(callables_[i].data())->set_resolved_addr(entry_table_[i]);
            object_table_[i] = reinterpret_cast<uint64_t>(callables_[i].data());
        }
        rt.set_callable_tables(
            object_table_, reinterpret_cast<uint64_t>(object_table_), reinterpret_cast<uint64_t>(entry_table_), count
        );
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
        second.runtime->set_callable_tables(
            object_table_, reinterpret_cast<uint64_t>(object_table_), reinterpret_cast<uint64_t>(entry_table_), 1
        );
        eps_ = {ordinary_orch_entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        const uint64_t window[4] = {8, 0, 0, 0};
        ASSERT_EQ(
            bind_callable_to_runtime_impl(
                first.runtime.get(), &first.host_api, &args, &eps_, nullptr, 0, window, nullptr, nullptr
            ),
            0
        );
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
        ASSERT_EQ(
            bind_callable_to_runtime_impl(
                second.runtime.get(), &second.host_api, &args, &eps_, nullptr, 0, window, nullptr, nullptr
            ),
            0
        );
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

    std::array<std::vector<uint8_t>, 2> callables_;
    uint64_t object_table_[2]{};
    uint64_t entry_table_[2]{};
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

    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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

    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    EXPECT_EQ(fake_.scheduler_acquires, 2);
    EXPECT_EQ(slot(0).grows, 1) << "a same-sized run allocates nothing";
    EXPECT_EQ(slot(0).device, device);
    EXPECT_EQ(published_scheduler_target(runtime), target);
}

#if __has_include("scheduler/wire_types.h")
#if __has_include("calendar_cache.h") || __has_include("host/calendar_cache.h")
namespace {
struct CalendarProbe {
    std::shared_ptr<void> cache;
    std::shared_ptr<void> structures;
    uint32_t cache_acquires{0};
    uint32_t sample_requests{0};
    uint32_t sample_storage_failures{0};
};

int allocate_calendar_sample(
    void *ctx, uint32_t, size_t bytes, size_t alignment, void **dev, void **host, std::shared_ptr<void> *owner
) {
    ++static_cast<CalendarProbe *>(ctx)->sample_requests;
    const size_t align = std::max(alignment, alignof(std::max_align_t));
    auto storage = std::make_shared<std::vector<uint8_t>>(bytes + align, uint8_t{0});
    uintptr_t raw = reinterpret_cast<uintptr_t>(storage->data());
    uintptr_t aligned = (raw + align - 1) & ~(align - 1);
    *dev = reinterpret_cast<void *>(aligned);
    *host = reinterpret_cast<void *>(aligned);
    *owner = std::move(storage);
    return 0;
}

HostApiOps calendar_ops() {
    auto ops = fake_ops();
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
    CalendarRangeHeader header{};
    std::memcpy(&header, image, sizeof(header));
    if (!header.sample_index_offset) return 0;
    const auto *ranges = reinterpret_cast<const CalendarRange *>(image + header.range_offset);
    const auto *indexes = reinterpret_cast<const uint32_t *>(image + header.sample_index_offset);
    uint32_t sampled = 0;
    for (uint32_t i = 0; i < header.range_count; ++i) {
        if (!indexes[i]) continue;
        ++sampled;
        auto *timings = reinterpret_cast<CalendarTiming *>(image + indexes[i]);
        for (uint32_t row = 0; row < ranges[i].row_count; ++row) {
            timings[row] = {};
            timings[row].start = 100 + row * stride;
            timings[row].end = timings[row].start + duration;
        }
    }
    control->calendar_sample_complete = 1;
    return sampled;
}
}  // namespace

TEST_F(HbgCalendarStorageTest, DisabledPgoReusesOrdinaryCalendarWithoutSamplingAndEvictsItsImage) {
    using namespace simpler::percounter;
    CalendarProbe probe;
    auto ops = calendar_ops();
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
    auto cache = std::make_shared<CalendarCache>();
    cache->outer_calendars.set_max_entries(1);
    probe.cache = cache;
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    const auto run_bind = [&](uint64_t outer_hash, CalendarFeedbackMode feedback) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, feedback,
            CalendarPgoMode::Disabled, outer_hash
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_armed, 0u);
        EXPECT_EQ(probe.sample_requests, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        EXPECT_TRUE(cache->outer_training.empty());
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->outer_calendars.size(), 1u);
        ASSERT_EQ(cache->range_images.size(), 1u);
        EXPECT_EQ(
            cache->range_images.front()->key.outer_plan_uid, cache->outer_calendars.at(outer_hash).plan->plan_uid
        );
    };

    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Background));
    const auto first = cache->range_images.front();
    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Synchronous));
    EXPECT_EQ(cache->range_images.front(), first);
    ASSERT_NO_FATAL_FAILURE(run_bind(UINT64_MAX, CalendarFeedbackMode::Disabled));
    EXPECT_NE(cache->range_images.front(), first);
    ASSERT_NO_FATAL_FAILURE(run_bind(0, CalendarFeedbackMode::Background));
    EXPECT_NE(cache->range_images.front(), first);
}

TEST_F(HbgCalendarStorageTest, OuterFeedbackCanReplanResourceEdgesAfterPrepareIsReleased) {
    eps_ = {
        +[](const ChipTaskArgs &) {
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
        CalendarPgoMode::Default, uint64_t{7}
    );
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    auto feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
    ASSERT_GT(complete_calendar_sample(runtime, 50000, 40000), 0U);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    feedback(api_);

    // The independent cube task fits alongside the two resource-linked vector tasks.
    const auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    const auto &plan = cache->outer_calendars.at(7).plan;
    ASSERT_NE(plan, nullptr);
    EXPECT_EQ(plan->initial_phase_count, 3U);
    EXPECT_EQ(plan->placed_phase_count, 2U);
    EXPECT_EQ(plan->positions, (std::vector<uint32_t>{0, 0, UINT32_MAX, 0}));
}

TEST_F(HbgCalendarStorageTest, FeedbackDisabledColdBindsPreserveHotOuterSignature) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    eps_ = {ordinary_orch_entry, capture_orch_bind};
    const auto run_bind = [&](uint64_t outer_hash, CalendarFeedbackMode mode, bool complete_feedback = false) {
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, mode,
            CalendarPgoMode::Default, outer_hash
        );
        ChipStorageTaskArgs args;
        args.add_scalar(outer_hash);
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    const auto hot_plan_uid = cache->outer_calendars.at(7u).plan->plan_uid;

    // 2. Execute 130 cold binds with CalendarFeedbackMode::Disabled (standalone prepare).
    //    None of these one-shot outer buckets may be admitted or evict the hot outer entry.
    for (uint64_t i = 0; i < simpler::percounter::CalendarCache::DEFAULT_MAX_OUTER + 2; ++i) {
        ASSERT_NO_FATAL_FAILURE(run_bind(1000 + i, CalendarFeedbackMode::Disabled));
    }
    EXPECT_EQ(cache->outer_calendars.size(), 1u);
    ASSERT_EQ(cache->outer_calendars.count(7u), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7u).plan->plan_uid, hot_plan_uid);

    // 3. Re-binding the hot outer bucket with feedback enabled hits the preserved plan directly.
    ASSERT_NO_FATAL_FAILURE(run_bind(7, CalendarFeedbackMode::Background));
    EXPECT_EQ(cache->outer_calendars.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7u).plan->plan_uid, hot_plan_uid);
}
#endif

TEST_F(HbgCalendarStorageTest, StaticOrdinaryCalendarSkipsSampleStorageAndFeedback) {
    int sample_requests = 0;
    auto ops = fake_ops();
    ops.acquire_callable_host_state = [](void *, int32_t, CallableHostStateKind kind, HostCallableStateFactory) {
        EXPECT_EQ(kind, CallableHostStateKind::CalendarCache);
        return std::shared_ptr<void>{};
    };
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t, size_t, void **, void **,
                                             std::shared_ptr<void> *) {
        ++*static_cast<int *>(ctx);
        return -1;
    };
    api_ = HostApi(&sample_requests, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background);
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};

    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    const auto *control = calendar_control(runtime);
    ASSERT_NE(control, nullptr);
    EXPECT_EQ(control->calendar_sample_armed, 0u);
    EXPECT_EQ(sample_requests, 0);
    EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
}

TEST_F(HbgCalendarStorageTest, OneImageBudgetServesTwoColdCallsAndRetriesWhenCapacityReturns) {
    struct Probe {
        std::shared_ptr<void> cache;
        bool allow_second_image{false};
        int sample_requests{0};
        int timing_reads{0};
        uint32_t completion{0};
        const void *flag{nullptr};
        bool can_use(uint32_t slot) const {
            return allow_second_image || g_fake->scheduler_slots[slot].device ||
                   !g_fake->scheduler_slots[1 - slot].device;
        }
    } probe;
    auto ops = fake_ops();
    ops.acquire_callable_host_state = [](void *ctx, int32_t, CallableHostStateKind kind,
                                         HostCallableStateFactory factory) {
        EXPECT_EQ(kind, CallableHostStateKind::CalendarCache);
        auto &cache = static_cast<Probe *>(ctx)->cache;
        if (!cache) cache = factory();
        return cache;
    };
    // Slot zero models the ordinary device allocation, slot one the optional sample.
    ops.acquire_scheduler_state_storage = [](void *ctx, uint32_t slot, size_t bytes, size_t alignment, void **dev,
                                             void **host, SchedulerStorageKind kind) {
        if (!static_cast<Probe *>(ctx)->can_use(slot)) return -1;
        return fake_acquire_scheduler_state_storage(ctx, slot, bytes, alignment, dev, host, kind);
    };
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **dev,
                                             void **host, std::shared_ptr<void> *owner) {
        auto &p = *static_cast<Probe *>(ctx);
        ++p.sample_requests;
        if (!p.can_use(1)) return -1;
        *owner = p.cache;
        return fake_acquire_scheduler_state_storage(
            ctx, 1, bytes, alignment, dev, host, SchedulerStorageKind::Execution
        );
    };
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
        CalendarPgoMode::Default, uint64_t{0}
    );
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    for (int attempt = 1; attempt <= 2; ++attempt) {
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_NE(calendar_control(runtime), nullptr);
        EXPECT_EQ(probe.sample_requests, attempt);
        EXPECT_EQ(slot(0).grows, 1);
        EXPECT_EQ(slot(1).grows, 0);
        EXPECT_EQ(calendar_control(runtime)->calendar_sample_armed, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }

    probe.allow_second_image = true;
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    ASSERT_NE(calendar_control(runtime), nullptr);
    EXPECT_EQ(slot(0).grows, 1);
    EXPECT_EQ(slot(1).grows, 1);
    EXPECT_EQ(calendar_control(runtime)->calendar_sample_armed, 1u);
    EXPECT_EQ(calendar_control(runtime)->calendar_sample_complete, 0u);
    const auto &feedback = runtime.pending_publication().on_execution_complete;
    ASSERT_TRUE(feedback);
    probe.flag = reinterpret_cast<const void *>(
        runtime.dev.scheduler_bootstrap.worker_context_base +
        offsetof(simpler::percounter::PercounterControl, calendar_sample_complete)
    );
    ops.copy_from_device = [](void *ctx, void *dst, const void *src, size_t bytes) {
        auto &p = *static_cast<Probe *>(ctx);
        if (src == p.flag) {
            EXPECT_EQ(bytes, sizeof(p.completion));
            std::memcpy(dst, &p.completion, sizeof(p.completion));
            return 0;
        }
        ++p.timing_reads;
        return -1;
    };
    feedback(api_);
    EXPECT_EQ(probe.timing_reads, 0);
    probe.completion = 1;
    feedback(api_);
    EXPECT_GT(probe.timing_reads, 0);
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
    const int ordinary_tasks = static_cast<int>((round % 3) + 1);
    for (int i = 0; i < ordinary_tasks; ++i) {
        CoreTaskArgs ordinary;
        ordinary.add_scalar(round * 10 + static_cast<uint64_t>(i));
        MixedKernels ordinary_kernels{};
        ordinary_kernels.aiv0_kernel_id = 0;
        ASSERT_TRUE(orch.submit_task(ordinary_kernels, ordinary).task_id().is_valid());
    }
}

const uint8_t *calendar_image_bytes(const Runtime &runtime, const simpler::percounter::PercounterControl *control) {
    const uint64_t address = runtime.dev.scheduler_bootstrap.worker_context_base + control->calendar_offset;
    for (const auto &region : runtime.pending_publication().prerequisites) {
        const uint64_t base = reinterpret_cast<uint64_t>(region.device_target);
        if (address < base || address - base > region.bytes ||
            sizeof(simpler::percounter::CalendarRangeHeader) > region.bytes - (address - base))
            continue;
        return static_cast<const uint8_t *>(region.source) + (address - base);
    }
    return nullptr;
}

TEST_F(HbgCalendarStorageTest, GraphOnlyPgoCachesOuterPlansAndSamplesOnlyGraphMisses) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **dev,
                                             void **host, std::shared_ptr<void> *owner) {
        auto &p = *static_cast<CalendarProbe *>(ctx);
        ++p.sample_requests;
        *owner = p.cache;
        return fake_acquire_scheduler_state_storage(
            ctx, 1, bytes, alignment, dev, host, SchedulerStorageKind::Execution
        );
    };
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, CalendarFeedbackMode::Background,
        CalendarPgoMode::GraphOnly, uint64_t{0}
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
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(probe.sample_requests, 1);
        EXPECT_EQ(control->calendar_sample_armed, 1u);
        ASSERT_TRUE(runtime.pending_publication().on_execution_complete);
        auto feedback = runtime.pending_publication().on_execution_complete;
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_NE(header.sample_index_offset, 0u);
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
            CalendarFeedbackMode::Background, CalendarPgoMode::GraphOnly, round % 3
        );
        ChipStorageTaskArgs args;
        args.add_scalar(round);
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(probe.sample_requests, 1);
        EXPECT_EQ(control->calendar_sample_armed, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_index_offset, 0u);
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
    EXPECT_EQ(cache->range_images.size(), 3u);
    EXPECT_EQ(cache->phase_templates.size(), 4u);
}

TEST_F(HbgCalendarStorageTest, EmptyInvocationBypassesFullRangeImageCache) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    auto cache = std::make_shared<simpler::percounter::CalendarCache>();
    std::vector<std::shared_ptr<const simpler::percounter::CachedRangeCalendar>> warm_entries;
    warm_entries.reserve(simpler::percounter::CalendarCache::max_range_images);
    for (size_t i = 0; i < simpler::percounter::CalendarCache::max_range_images; ++i) {
        auto entry = std::make_shared<simpler::percounter::CachedRangeCalendar>();
        entry->key.outer_plan_uid = 0x9000u + static_cast<uint64_t>(i);
        entry->image = std::make_shared<simpler::percounter::RangeCalendarImage>();
        warm_entries.push_back(entry);
        cache->range_images.push_back(entry);
    }
    probe.cache = cache;

    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {empty_orch_entry, empty_orch_bind};

    for (CalendarPgoMode mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly, CalendarPgoMode::Disabled}) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            CalendarFeedbackMode::Background, mode, uint64_t{1}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        ASSERT_EQ(cache->range_images.size(), warm_entries.size());
        for (size_t i = 0; i < warm_entries.size(); ++i) {
            EXPECT_EQ(cache->range_images[i], warm_entries[i]);
        }
        EXPECT_TRUE(cache->phase_templates.empty());
    }
}

TEST_F(HbgCalendarStorageTest, EmptyInvocationPreservesPublishedOuterPlanAndFlatImage) {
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
            CalendarPgoMode::Default, bucket
        );
        ChipStorageTaskArgs args;
        args.add_scalar(bucket);
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        auto feedback = runtime.pending_publication().on_execution_complete;
        ASSERT_EQ(static_cast<bool>(feedback), sample);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_armed, sample);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        if (sample) ASSERT_GT(complete_calendar_sample(runtime), 0u);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        if (feedback) feedback(api_);
    };
    ASSERT_NO_FATAL_FAILURE(submit(ordinary_orch_entry, 7, true));
    EXPECT_TRUE(cache->range_images.empty());
    ASSERT_NO_FATAL_FAILURE(submit(ordinary_orch_entry, 7, false));
    ASSERT_EQ(cache->range_images.size(), 1u);
    const auto image = cache->range_images.front();
    const auto plan = cache->outer_calendars.at(7).plan;
    ASSERT_EQ(image->plans.size(), 1u);
    EXPECT_EQ(image->plans.front(), plan->ordinary_plans.at(0));
    EXPECT_EQ(image->key.outer_plan_uid, plan->plan_uid);
    const auto generation = cache->plan_eviction_generation;
    ASSERT_NO_FATAL_FAILURE(submit(empty_orch_entry, 8, false));
    ASSERT_EQ(cache->outer_calendars.size(), 1u);
    EXPECT_EQ(cache->outer_calendars.at(7).plan, plan);
    EXPECT_EQ(cache->plan_eviction_generation, generation);
    ASSERT_EQ(cache->range_images.size(), 1u);
    EXPECT_EQ(cache->range_images.front(), image);
    ASSERT_NO_FATAL_FAILURE(submit(ordinary_orch_entry, 7, false));
    ASSERT_EQ(cache->range_images.size(), 1u);
    EXPECT_EQ(cache->range_images.front(), image);
}

void parameterized_graph_two_task_orch_entry(const ChipTaskArgs & /*args*/) {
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

TEST_F(HbgCalendarStorageTest, ParameterizedGraphCachedImageRebindsDeviceBaseAndNotifications) {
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
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **dev,
                                             void **host, std::shared_ptr<void> *owner) -> int {
        auto &p = *static_cast<Probe *>(ctx);
        *owner = p.cache;
        const int rc =
            fake_acquire_scheduler_state_storage(ctx, 1, bytes, alignment, dev, host, SchedulerStorageKind::Execution);
        if (rc == 0) {
            p.last_device_base = *dev;
            p.last_host_base = *host;
        }
        return rc;
    };
    ops.acquire_scheduler_notifications = [](void *ctx, uint32_t, SchedulerNotificationPurpose purpose, size_t count,
                                             SchedulerDoneNotifications *out) -> int {
        auto &p = *static_cast<Probe *>(ctx);
        const int rc = scheduler_test::acquire_notifications(purpose, count, out);
        if (rc != 0) return rc;
        for (size_t i = 0; i < out->addresses.size(); ++i)
            out->addresses[i] = p.notify_base + static_cast<uint64_t>(i) * 0x40ULL;
        p.last_notifications = out->addresses;
        return 0;
    };

    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr, CalendarFeedbackMode::Background,
        CalendarPgoMode::Default, uint64_t{7}
    );
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {parameterized_graph_two_task_orch_entry, capture_orch_bind};

    // Round 0: warm and train using separate host/device scheduler state slots (slot 0 execution, slot 1 sample).
    {
        probe.storage_slot = 0;
        probe.notify_base = 0x50000000ULL;
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_NE(probe.last_device_base, nullptr);
        ASSERT_NE(probe.last_host_base, nullptr);
        ASSERT_NE(probe.last_device_base, probe.last_host_base);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        const uint64_t calendar_offset = control->calendar_offset;
        ASSERT_TRUE(runtime.pending_publication().on_execution_complete);
        auto feedback = runtime.pending_publication().on_execution_complete;
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        ASSERT_NE(header.sample_index_offset, 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);

        auto *dev_control = reinterpret_cast<simpler::percounter::PercounterControl *>(
            runtime.dev.scheduler_bootstrap.worker_context_base
        );
        auto *dev_image =
            reinterpret_cast<uint8_t *>(runtime.dev.scheduler_bootstrap.worker_context_base + calendar_offset);
        const auto *ranges =
            reinterpret_cast<const simpler::percounter::CalendarRange *>(dev_image + header.range_offset);
        const auto *sample_indexes = reinterpret_cast<const uint32_t *>(dev_image + header.sample_index_offset);
        for (uint32_t i = 0; i < header.range_count; ++i) {
            if (sample_indexes[i] == 0) continue;
            auto *timings = reinterpret_cast<simpler::percounter::CalendarTiming *>(dev_image + sample_indexes[i]);
            for (uint32_t r = 0; r < ranges[i].row_count; ++r) {
                timings[r].start = 100 + r * 50;
                timings[r].end = timings[r].start + 40;
                timings[r].defer_register = 0;
                timings[r].defer_completion = 0;
            }
        }
        dev_control->calendar_sample_complete = 1;
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        feedback(api_);
    }

    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->graph_plans.size(), 1u);
    ASSERT_EQ(cache->outer_calendars.count(7), 1u);

    // Round 1 (cacheable first build -> populates range_images) & Round 2 (shared range_images hit),
    // using distinct scheduler state slots (slot 2 vs slot 3, each with separate host & device storage)
    // and distinct notification leases; read back bound calendar patches from simulated device memory after publish.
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
    std::shared_ptr<const simpler::percounter::RangeCalendarImage> cached_img;
    constexpr uint64_t kCalendarAlignment = 128;
    constexpr uint64_t kSingleTensorReplicaBytes =
        (simpler::percounter::CALENDAR_DISPATCH_REPLICAS - 1) * simpler::percounter::calendar_argument_copy_bytes(1);
    for (int round = 0; round < 2; ++round) {
        probe.storage_slot = static_cast<uint32_t>(round + 2);
        probe.notify_base = round == 0 ? 0x60000000ULL : 0x70000000ULL;
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_NE(probe.last_device_base, nullptr);
        ASSERT_NE(probe.last_host_base, nullptr);
        ASSERT_NE(probe.last_device_base, probe.last_host_base);

        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        const uint64_t control_calendar_offset = control->calendar_offset;
        const uint64_t control_image_bytes = control->image_bytes;
        ASSERT_EQ(control->args_dump_offset, 0u);
        ASSERT_EQ(cache->range_images.size(), 1u);
        if (round == 0) {
            cached_img = cache->range_images.front()->image;
            ASSERT_NE(cached_img, nullptr);
        } else {
            EXPECT_EQ(cache->range_images.front()->image, cached_img);
        }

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
        simpler::percounter::CalendarRangeHeader dev_hdr{};
        std::memcpy(&dev_hdr, dev_calendar, sizeof(dev_hdr));
        const auto cached_hdr = cached_img->load<simpler::percounter::CalendarRangeHeader>(0);
        EXPECT_EQ(cached_hdr.progress_notify, 0ULL);

        snap.progress_notify = dev_hdr.progress_notify;
        EXPECT_EQ(
            snap.progress_notify,
            snap.lease_notifications.at(cached_img->completion.slot_count + cached_img->fanin_slot_count)
        );

        // Verify Graph body CalendarDispatchPatch::argument_replica_base directly in simulated device memory:
        // exact offset from device_base (not host_base) and exact spacing for 2 single-tensor tasks,
        // while confirming the immutable cached source keeps argument_replica_base == 0.
        const uint32_t outer_tasks = 1;  // single Graph shell task
        const uint32_t total_tasks = static_cast<uint32_t>(cached_img->completion.tasks.size());
        ASSERT_EQ(total_tasks, outer_tasks + 2u);
        const uint64_t calendar_end = calendar_offset + dev_hdr.execution_bytes;
        const uint64_t expected_copies_begin = (calendar_end + kCalendarAlignment - 1) & ~(kCalendarAlignment - 1);
        EXPECT_EQ(control_image_bytes, expected_copies_begin + 2u * kSingleTensorReplicaBytes - control_offset);
        for (uint32_t id = outer_tasks; id < total_tasks; ++id) {
            const uint32_t off = dev_hdr.patch_offset + id * sizeof(simpler::percounter::CalendarDispatchPatch);
            simpler::percounter::CalendarDispatchPatch dev_patch{};
            std::memcpy(&dev_patch, dev_calendar + off, sizeof(dev_patch));
            const auto cached_patch = cached_img->load<simpler::percounter::CalendarDispatchPatch>(off);
            EXPECT_EQ(cached_patch.argument_replica_base, 0ULL);
            const uint64_t expected_replica_base =
                snap.device_base + expected_copies_begin + (id - outer_tasks) * kSingleTensorReplicaBytes;
            EXPECT_EQ(dev_patch.argument_replica_base, expected_replica_base);
            snap.replica_bases.push_back(dev_patch.argument_replica_base);
        }
        ASSERT_EQ(snap.replica_bases.size(), 2u);
        EXPECT_EQ(snap.replica_bases[1] - snap.replica_bases[0], kSingleTensorReplicaBytes);

        // Verify exact wait flag, leased notification address, and target in simulated device memory vs cached source.
        size_t completion_waits = 0;
        for (const auto &wp : cached_img->waits) {
            simpler::percounter::CalendarWait dev_wait{};
            std::memcpy(&dev_wait, dev_calendar + wp.offset, sizeof(dev_wait));
            const auto cached_wait = cached_img->load<simpler::percounter::CalendarWait>(wp.offset);
            EXPECT_EQ(cached_wait.read_cmd, 0ULL);
            EXPECT_EQ(cached_wait.target, 0ULL);
            if (wp.kind == simpler::percounter::RangeCalendarImage::WaitKind::COMPLETION) {
                ++completion_waits;
                ASSERT_LT(wp.index, cached_img->completion.tasks.size());
                const auto &mapped = cached_img->completion.tasks[wp.index];
                ASSERT_NE(mapped.slot, UINT32_MAX);
                ASSERT_LT(mapped.slot, snap.lease_notifications.size());
                const uint64_t expected_notify = snap.lease_notifications[mapped.slot];
                if (mapped.defer_bit == 0) {
                    EXPECT_EQ(dev_wait.read_cmd, expected_notify | simpler::percounter::CALENDAR_WAIT_NOTIFY);
                    EXPECT_EQ(dev_wait.target, mapped.target);
                } else {
                    const uint32_t bit = static_cast<uint32_t>(__builtin_ctz(mapped.defer_bit));
                    EXPECT_EQ(dev_wait.read_cmd, expected_notify | simpler::percounter::CALENDAR_WAIT_DEFER);
                    EXPECT_EQ(dev_wait.target, (uint64_t{wp.index} << 32) | (uint64_t{bit} << 24) | mapped.target);
                }
            } else if (wp.kind == simpler::percounter::RangeCalendarImage::WaitKind::FANIN) {
                const size_t slot = cached_img->completion.slot_count + wp.index;
                ASSERT_LT(slot, snap.lease_notifications.size());
                EXPECT_EQ(
                    dev_wait.read_cmd, snap.lease_notifications[slot] | simpler::percounter::CALENDAR_WAIT_NOTIFY
                );
                EXPECT_EQ(dev_wait.target, wp.target);
            } else {
                FAIL() << "Unexpected wait kind in 2-task Graph test: " << static_cast<int>(wp.kind);
            }
            snap.waits.push_back(dev_wait);
        }
        EXPECT_GT(completion_waits, 0u);

        for (const auto &dp : cached_img->dispatches) {
            simpler::percounter::CalendarDispatch base_d{};
            std::memcpy(&base_d, dev_calendar + dp.offset, sizeof(base_d));
            if (base_d.waits_offset == dp.offset + offsetof(simpler::percounter::CalendarDispatch, inline_wait)) {
                snap.inline_wait_offsets.push_back(base_d.waits_offset);
                for (uint32_t rep = 1; rep < simpler::percounter::CALENDAR_DISPATCH_REPLICAS; ++rep) {
                    const uint32_t rep_off = dp.offset + rep * dp.replica_stride;
                    simpler::percounter::CalendarDispatch rep_d{};
                    std::memcpy(&rep_d, dev_calendar + rep_off, sizeof(rep_d));
                    EXPECT_EQ(rep_d.waits_offset, base_d.waits_offset + rep * dp.replica_stride);
                }
            }
        }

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
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {prefill_graph_and_changing_ordinary_orch_entry, capture_orch_bind};

    const auto run = [&](CalendarPgoMode mode) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            CalendarFeedbackMode::Background, mode, uint64_t{0}
        );
        ChipStorageTaskArgs args;
        args.add_scalar(0);
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        EXPECT_EQ(probe.sample_requests, 0u);
        const auto *control = calendar_control(runtime);
        ASSERT_NE(control, nullptr);
        EXPECT_EQ(control->calendar_sample_armed, 0u);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_index_offset, 0u);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    };

    ASSERT_NO_FATAL_FAILURE(run(CalendarPgoMode::Disabled));
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_TRUE(cache);
    const auto outer = cache->outer_calendars.at(0).plan;
    const auto graph = cache->graph_plans.at({1, 42}).plan;
    ASSERT_EQ(cache->range_images.size(), 1u);
    const auto image = cache->range_images.front();
    for (auto mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly, CalendarPgoMode::Disabled}) {
        ASSERT_NO_FATAL_FAILURE(run(mode));
        EXPECT_EQ(cache->outer_calendars.at(0).plan, outer);
        EXPECT_EQ(cache->graph_plans.at({1, 42}).plan, graph);
        ASSERT_EQ(cache->range_images.size(), 1u);
        EXPECT_EQ(cache->range_images.front(), image);
    }
}

void single_graph_range_cache_orch_entry(const ChipTaskArgs &) {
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

TEST_F(HbgCalendarStorageTest, FeedbackDisabledSkipsUnpublishedGraphImageCacheButHitsPublishedPlans) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};

    // 1. Feedback Disabled with no published plan: ephemeral plans must not populate range_images.
    for (int attempt = 0; attempt < 3; ++attempt) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Disabled,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    EXPECT_TRUE(cache->range_images.empty());
    EXPECT_TRUE(cache->graph_plans.empty());
    EXPECT_TRUE(cache->outer_calendars.empty());

    // 2. Train once under Synchronous feedback so the Graph plan is published.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    EXPECT_TRUE(cache->range_images.empty());
    EXPECT_FALSE(cache->phase_templates.empty());

    // 3. Feedback Disabled now selects the published plan, so range_images caches and hits it.
    std::shared_ptr<const simpler::percounter::CachedRangeCalendar> cached_entry;
    for (int pass = 0; pass < 2; ++pass) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Disabled,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        if (pass == 0) cached_entry = cache->range_images.front();
        else EXPECT_EQ(cache->range_images.front(), cached_entry);
    }
}

TEST_F(HbgCalendarStorageTest, FailedBackgroundSampleStorageRetriesDoNotEvictWarmRangeImage) {
    CalendarProbe probe;
    auto ops = calendar_ops();
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t, size_t, void **, void **,
                                             std::shared_ptr<void> *) -> int {
        ++static_cast<CalendarProbe *>(ctx)->sample_storage_failures;
        return -1;
    };

    Runtime runtime;
    init_runtime(runtime, 4);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};

    // 1. Train once under Synchronous feedback so single_graph_range_cache_orch_entry publishes a plan.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    EXPECT_TRUE(cache->range_images.empty());

    // Bind once unsampled to admit the warm entry into range_images.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    ASSERT_EQ(cache->range_images.size(), 1U);
    const auto warm_entry = cache->range_images.front();
    ASSERT_EQ(cache->phase_templates.size(), 1U);
    const auto warm_template = cache->phase_templates.front();
    ASSERT_NE(warm_template, nullptr);
    EXPECT_FALSE(warm_template->owner_plan.expired());

    // 2. Run 10 consecutive Background binds on a different Graph orchestration
    // whose background sample storage allocation fails (forcing GraphCalendarTraining
    // rollback and fresh plan creation every time). None of these sampled binds
    // may evict warm_entry from range_images or leave dead plans in phase_templates.
    eps_ = {second_graph_range_cache_orch_entry, capture_orch_bind};
    for (int attempt = 0; attempt < 10; ++attempt) {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{88}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        ASSERT_EQ(cache->phase_templates.size(), 1U);
        EXPECT_EQ(cache->phase_templates.front(), warm_template);
        EXPECT_FALSE(warm_template->owner_plan.expired());
    }
    EXPECT_EQ(probe.sample_storage_failures, 10U);

    // 3. Rebinding the original warm Graph hits warm_entry directly and keeps warm_template.
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        ASSERT_EQ(cache->phase_templates.size(), 1U);
        EXPECT_EQ(cache->phase_templates.front(), warm_template);
    }
}

void five_aiv_graph_range_cache_orch_entry(const ChipTaskArgs &) {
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
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;

    Runtime runtime;
    init_runtime(runtime, 2);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);

    // 1. Warm the cache with single_graph_range_cache_orch_entry so range_images
    // and phase_templates hold a pre-existing published entry.
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    }
    auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
    ASSERT_NE(cache, nullptr);
    ASSERT_EQ(cache->range_images.size(), 1U);
    const auto warm_entry = cache->range_images.front();
    ASSERT_EQ(cache->phase_templates.size(), 1U);
    const auto warm_template = cache->phase_templates.front();

    // 2. Subtest A (rollback): Bind A starts background training for P1; Bind B
    // hits the real REUSE path in state.h and completes; Bind A then rolls back.
    eps_ = {five_aiv_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{91}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(probe.sample_requests, 1U);
        auto feedback_a = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback_a);
        ASSERT_EQ(cache->graph_training.size(), 1U);
        const std::weak_ptr<const simpler::percounter::CalendarPlan> p1_weak =
            cache->graph_training.begin()->second.plan;
        ASSERT_FALSE(p1_weak.expired());
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        EXPECT_EQ(cache->phase_templates.size(), 2U);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        // Concurrent Bind B hits REUSE on in-flight P1 while feedback_a is pending.
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{91}
        );
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        EXPECT_EQ(probe.sample_requests, 1U);
        const auto *control_b = calendar_control(runtime);
        ASSERT_NE(control_b, nullptr);
        EXPECT_EQ(control_b->calendar_sample_armed, 0U);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);

        // Roll back Bind A by dropping its pending completion callback.
        feedback_a = nullptr;
        EXPECT_TRUE(p1_weak.expired());
        EXPECT_TRUE(cache->graph_training.empty());
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        ASSERT_EQ(cache->phase_templates.size(), 1U);
        EXPECT_EQ(cache->phase_templates.front(), warm_template);
    }

    // 3. Subtest B (replace with faster P2): Bind A starts background training for P1;
    // Bind B hits REUSE and completes; Bind A finishes and publishes P2 != P1.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{91}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(probe.sample_requests, 2U);
        const auto *control_a = calendar_control(runtime);
        ASSERT_NE(control_a, nullptr);
        const uint64_t sample_base_a = runtime.dev.scheduler_bootstrap.worker_context_base;
        const uint64_t sample_calendar_offset_a = control_a->calendar_offset;
        EXPECT_EQ(control_a->calendar_sample_armed, 1U);
        auto feedback_a = runtime.pending_publication().on_execution_complete;
        ASSERT_TRUE(feedback_a);
        ASSERT_EQ(cache->graph_training.size(), 1U);
        const auto training_key = cache->graph_training.begin()->first;
        const std::weak_ptr<const simpler::percounter::CalendarPlan> p1_weak =
            cache->graph_training.begin()->second.plan;
        const auto *p1_raw = p1_weak.lock().get();
        ASSERT_NE(p1_raw, nullptr);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

        // Concurrent Bind B hits REUSE on in-flight P1 while feedback_a is pending.
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{91}
        );
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        EXPECT_EQ(probe.sample_requests, 2U);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);

        // Complete Bind A's background sample with the second row on the 2-row lane
        // taking 5000 cycles so training publishes a faster replacement plan P2 != P1.
        auto *dev_control_a = reinterpret_cast<simpler::percounter::PercounterControl *>(sample_base_a);
        auto *dev_image_a = reinterpret_cast<uint8_t *>(sample_base_a + sample_calendar_offset_a);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, dev_image_a, sizeof(header));
        const auto *ranges =
            reinterpret_cast<const simpler::percounter::CalendarRange *>(dev_image_a + header.range_offset);
        const auto *sample_indexes = reinterpret_cast<const uint32_t *>(dev_image_a + header.sample_index_offset);
        for (uint32_t i = 0; i < header.range_count; ++i) {
            if (sample_indexes[i] == 0) continue;
            auto *timings = reinterpret_cast<simpler::percounter::CalendarTiming *>(dev_image_a + sample_indexes[i]);
            for (uint32_t r = 0; r < ranges[i].row_count; ++r) {
                const uint64_t duration = (ranges[i].row_count == 2 && r == 1) ? 5000U : 100U;
                timings[r].start = 100 + r * 120;
                timings[r].end = timings[r].start + duration;
            }
        }
        dev_control_a->calendar_sample_complete = 1;
        feedback_a(api_);
        feedback_a = nullptr;

        ASSERT_EQ(cache->graph_plans.count(training_key), 1U);
        EXPECT_NE(cache->graph_plans.at(training_key).plan.get(), p1_raw);
        EXPECT_TRUE(p1_weak.expired());
        EXPECT_TRUE(cache->graph_training.empty());
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        ASSERT_EQ(cache->phase_templates.size(), 1U);
        EXPECT_EQ(cache->phase_templates.front(), warm_template);
    }

    // 4. Rebinding the original warm Graph still hits warm_entry directly.
    eps_ = {single_graph_range_cache_orch_entry, capture_orch_bind};
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, uint64_t{77}
        );
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        ASSERT_EQ(cache->range_images.size(), 1U);
        EXPECT_EQ(cache->range_images.front(), warm_entry);
        ASSERT_EQ(cache->phase_templates.size(), 1U);
        EXPECT_EQ(cache->phase_templates.front(), warm_template);
    }
}

void two_mix_graphs_timing_orch_entry(const ChipTaskArgs &args) {
    auto &orch = *g_orch_runtime->orchestrator;
    uint32_t data[16]{};
    uint32_t shape[] = {16};
    const uint64_t timed_mask = args.scalar_count() > 0 ? args.scalar(0) : 0;
    for (uint32_t g = 0; g < 2; ++g) {
        const bool timed = ((timed_mask >> g) & 1U) != 0;
        GraphTaskArgs boundary;
        auto input = simpler::hbg::make_tensor_external(data, shape, 1);
        boundary.add_input(input);
        const simpler::hbg::GraphCalendarHint hint{timed ? 12U : 11U, timed ? 202U : 201U, timed ? 12U : 11U};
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
            vec_kernels.aiv0_kernel_id = 0;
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
            mix_kernels.aiv0_kernel_id = 0;
            mix_kernels.aiv1_kernel_id = 0;
            ASSERT_TRUE(orch.submit_task(mix_kernels, mix).task_id().is_valid());

            ASSERT_TRUE(orch.graph_end());
        }
        orch.graph_commit();
    }
}

TEST_F(HbgCalendarStorageTest, MixedTimingGraphsPreserveUntimedEntryBarriersInBothOrdersThroughBind) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    constexpr uint32_t clusters = 2;
    Runtime runtime;
    init_runtime(runtime, clusters);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {two_mix_graphs_timing_orch_entry, capture_orch_bind};

    // 1. Train both Graph templates (untimed and timed) once via Synchronous feedback
    // so both plans are published in cache->graph_plans before testing cold/warm range_images.
    {
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous,
            CalendarPgoMode::Default, uint64_t{0}
        );
        ChipStorageTaskArgs args;
        args.add_scalar(uint64_t{2});  // [untimed, timed]
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    EXPECT_TRUE(cache->range_images.empty());

    struct MixPhaseSummary {
        size_t rows{0};
        size_t entry_barriers{0};
        size_t software_mix_sync{0};
        size_t software_waits{0};
        int32_t timing_slot{TASK_TIMING_SLOT_NONE};
    };
    const auto inspect_mix_phase = [](const uint8_t *image, uint32_t target_global) {
        MixPhaseSummary summary{};
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        for (uint32_t r = 0; r < header.range_count; ++r) {
            simpler::percounter::CalendarRange range{};
            std::memcpy(&range, image + header.range_offset + r * sizeof(range), sizeof(range));
            for (uint32_t i = 0; i < range.row_count; ++i) {
                simpler::percounter::CalendarExecutionRow row{};
                std::memcpy(&row, image + range.rows_offset + i * sizeof(row), sizeof(row));
                if ((row.flags & simpler::percounter::CALENDAR_EXEC_CONTROL) != 0) continue;
                simpler::percounter::CalendarDispatch dispatch{};
                const uint32_t dispatch_offset =
                    range.binding_offset + simpler::percounter::calendar_dispatch_offset(row.dispatch_and_barriers);
                std::memcpy(&dispatch, image + dispatch_offset, sizeof(dispatch));
                if (dispatch.profile_task_id != target_global) continue;
                simpler::percounter::CalendarExecutionExtra extra{};
                std::memcpy(&extra, image + dispatch.extra_offset, sizeof(extra));
                if (summary.rows == 0) summary.timing_slot = extra.timing_slot;
                else EXPECT_EQ(extra.timing_slot, summary.timing_slot);
                if ((row.flags & simpler::percounter::CALENDAR_EXEC_BARRIER_RECEIVE) != 0) ++summary.entry_barriers;
                if (row.mix_delta != 0) ++summary.software_mix_sync;
                if (row.wait_count != 0) ++summary.software_waits;
                ++summary.rows;
            }
        }
        return summary;
    };

    // 2 outer shell tasks + 3 tasks per Graph body => MIX tasks at global IDs 4 and 7.
    constexpr uint32_t phase0_mix_global = 4;
    constexpr uint32_t phase1_mix_global = 7;
    constexpr int32_t timed_slot = NUM_TASK_TIMING_SLOTS - 1;

    const auto check_order = [&](uint64_t timed_mask, size_t expected_images) {
        const bool p0_timed = (timed_mask & 1U) != 0;
        const bool p1_timed = (timed_mask & 2U) != 0;
        const bool expect_timing = p0_timed || p1_timed;
        std::shared_ptr<const simpler::percounter::CachedRangeCalendar> cached_entry;
        // Pass 0 exercises cold range_images build; Pass 1 exercises warm range_images hit.
        for (int pass = 0; pass < 2; ++pass) {
            api_ = HostApi(
                &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
                CalendarPgoMode::Default, uint64_t{0}
            );
            ChipStorageTaskArgs args;
            args.add_scalar(timed_mask);
            ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
            check_phase(inspect_mix_phase(image, phase0_mix_global), p0_timed);
            check_phase(inspect_mix_phase(image, phase1_mix_global), p1_timed);

            ASSERT_EQ(cache->range_images.size(), expected_images);
            if (pass == 0) cached_entry = cache->range_images.front();
            else EXPECT_EQ(cache->range_images.front(), cached_entry);

            ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
            ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        }
    };

    SCOPED_TRACE("[untimed, untimed] positive control");
    ASSERT_NO_FATAL_FAILURE(check_order(0, 1));
    SCOPED_TRACE("[untimed, timed] preserves entry barriers on untimed phase");
    ASSERT_NO_FATAL_FAILURE(check_order(2, 2));
    SCOPED_TRACE("[timed, untimed] preserves entry barriers on untimed phase");
    ASSERT_NO_FATAL_FAILURE(check_order(1, 3));
    SCOPED_TRACE("[untimed, untimed] warm re-hit preserves entry barriers");
    ASSERT_NO_FATAL_FAILURE(check_order(0, 3));
}

void two_level_five_round_orch_entry(const ChipTaskArgs &args) {
    auto &orch = *g_orch_runtime->orchestrator;
    const uint64_t outer_branch = args.scalar(0);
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

TEST_F(HbgCalendarStorageTest, TwoLevelFiveRoundIndependentOuterAndSubGraphHitMissMatrix) {
    CalendarProbe probe;
    auto ops = calendar_ops();

    Runtime runtime;
    init_runtime(runtime, 2);
    auto cleanup = cleanup_runtime(runtime);
    install_callable_tables(runtime);
    eps_ = {two_level_five_round_orch_entry, capture_orch_bind};

    // Missing outer_calendar_hash under Default PGO mode fails directly in publish_calendar_state.
    {
        std::vector<uint8_t> buf(64, 0x11);
        ChipStorageTaskArgs args;
        args.add_tensor(child_memory_tensor(buf));
        args.add_scalar(uint64_t{0});
        args.add_scalar(uint64_t{10});
        args.add_scalar(uint64_t{1});
        api_ = HostApi(&probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Synchronous);
        EXPECT_EQ(bind(runtime, args, nullptr, 0), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
    }

    struct RoundSpec {
        uint64_t outer_branch;
        uint64_t outer_hash;
        uint64_t sub_bucket;
        bool pmu_enabled;
        bool expect_outer_sample;
        bool expect_sub_sample;
        bool expect_zero_template_plans;
        size_t expected_range_images;
    };
    constexpr uint64_t outer_a = 0xA1;
    constexpr uint64_t outer_b = 0xB2;
    constexpr uint64_t sub_a = 0x10;
    constexpr uint64_t sub_b = 0x20;
    const RoundSpec rounds[] = {
        {0, outer_a, sub_a, false, true, true, false, 0},    // R1: Outer MISS + Sub-Graph MISS
        {0, outer_a, sub_b, false, false, true, false, 0},   // R2: Outer HIT  + Sub-Graph MISS (warms outer_a tmpls)
        {1, outer_b, sub_b, false, true, false, false, 0},   // R3: Outer MISS + Sub-Graph HIT  (warms sub_b tmpl)
        {0, outer_a, sub_a, false, false, false, false, 1},  // R4: Outer HIT  + Sub-Graph HIT  (warms sub_a tmpl)
        {0, outer_a, sub_b, false, false, false, true, 2},   // R5: Partial reassembly of warm templates (0 plan calls)
        {0, outer_a, sub_a, false, false, false, true, 2},   // R6: Steady-state full range_images HIT (0 plan calls)
        {0, outer_a, sub_a, true, false, false, true, 3},    // R7: PMU toggle keeps plans HIT + 0 template plan calls
    };

    uint64_t outer_a_uid = 0;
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
            &probe, 0, RegionBanks{}, &ops, diag, nullptr, CalendarFeedbackMode::Synchronous, CalendarPgoMode::Default,
            spec.outer_hash
        );
        const uint64_t barriers_before =
            simpler::percounter::range_calendar_detail::barrier_planning_call_counter().load(std::memory_order_relaxed);
        const uint64_t paced_before =
            simpler::percounter::range_calendar_detail::paced_wait_planning_call_counter().load(
                std::memory_order_relaxed
            );
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        EXPECT_EQ(control->calendar_sample_armed != 0U, expect_any_sample);

        const uint8_t *image = calendar_image_bytes(runtime, control);
        ASSERT_NE(image, nullptr);
        simpler::percounter::CalendarRangeHeader header{};
        std::memcpy(&header, image, sizeof(header));
        EXPECT_EQ(header.sample_index_offset != 0U, expect_any_sample);

        auto feedback = runtime.pending_publication().on_execution_complete;
        EXPECT_EQ(static_cast<bool>(feedback), expect_any_sample);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        if (expect_any_sample) {
            const auto sampled_ranges = complete_calendar_sample(runtime, 80, 60);
            EXPECT_GT(sampled_ranges, 0U);
            if (!spec.expect_outer_sample && spec.expect_sub_sample) EXPECT_EQ(sampled_ranges, 1U);
        }
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
        if (expect_any_sample) feedback(api_);

        auto cache = std::static_pointer_cast<simpler::percounter::CalendarCache>(probe.cache);
        ASSERT_NE(cache, nullptr);
        EXPECT_EQ(cache->range_images.size(), spec.expected_range_images);
        ASSERT_EQ(cache->outer_calendars.count(outer_a), 1U);
        if (i == 0) {
            outer_a_uid = cache->outer_calendars.at(outer_a).plan->plan_uid;
            EXPECT_NE(outer_a_uid, 0U);
            ASSERT_EQ(cache->outer_calendars.at(outer_a).plan->graph_slots.size(), 1U);
            EXPECT_EQ(cache->outer_calendars.at(outer_a).plan->graph_slots[0].shell_task_id, 1);
        } else {
            // Switching sub-Graph bucket (R2/R5), training outer_b (R3), or toggling PMU (R7)
            // never alters outer_a's published plan!
            EXPECT_EQ(cache->outer_calendars.at(outer_a).plan->plan_uid, outer_a_uid);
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
    if (orch.calendar_size) {
        const CalendarPort port{1, CalendarPortRole::Publish, 0, 1, 1, 1, 3, 2};
        orch.register_communication(pre_id, &port, 1);
    }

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
    CalendarStoragePool pool;
    simpler::percounter::CalendarCache remote_cache;
    CalendarPhaseGroup *controlled{};
    CalendarFeedbackMode feedback_mode{CalendarFeedbackMode::Synchronous};
    uint32_t sampled_ranges{0};
    uint64_t port_bytes{0};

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
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, HostApi::DiagnosticConfig{0, false}, nullptr,
            defer_feedback ? CalendarFeedbackMode::Background : feedback_mode, pgo_mode, outer_hash
        );
        api_.set_calendar_phase_group(controlled);
        const int rc = bind(runtime, args, nullptr, 0);
        api_.set_calendar_phase_group(nullptr);
        if (rc != 0) return rc;
        const auto *control = calendar_control(runtime);
        if (control == nullptr) return -1;
        auto feedback = runtime.pending_publication().on_execution_complete;
        if (publish_run_image_impl(&runtime, &api_) != 0) return -1;
        sampled_ranges = complete_calendar_sample(runtime);
        EXPECT_EQ(sampled_ranges != 0, bool(feedback));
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

    int controlled_bind(
        uint64_t outer, uint64_t bucket, CalendarPgoMode mode = CalendarPgoMode::Default,
        Mutation change = Mutation::None
    ) {
        using namespace simpler::percounter;
        CalendarAttempt attempt({1, {0, 1}, 880, 1, {{1, 7, 1, 0, true, 1}}, true, 1}, pool);
        if (!attempt.reserve()) return -1;
        auto remote = attempt.member(1);
        auto peer = std::async(std::launch::async, [&] {
            CalendarExchange channel(remote);
            CalendarPreparedPlan result{};
            auto group = channel.descriptor(result);
            std::vector<CalendarPhase> phases(1);
            auto &phase = phases.front();
            phase.task_ids = {0};
            phase.tasks.resize(1);
            phase.tasks[0].active_mask = 2;
            phase.tasks[0].core_type_index = 1;
            phase.fanins.resize(1);
            phase.contract.communication.push_back({0, {{1, CalendarPortRole::Receive, 0, 1, 1, 1, 3, 1}}});
            if (!bind_calendar_contract(phase.tasks, phase.contract)) return false;
            std::vector<RangeCalendarInput> inputs;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            if (!calendar_group::prepare(
                    group, remote_cache, calendar_group::snapshot(remote_cache, {1}), CalendarPgoMode::Disabled, false,
                    1, phases, inputs, training
                ))
                return false;
            remote.bind_template(result.version, result.identity);
            attempt.prepared(1, remote);
            return true;
        });
        auto local = attempt.member(0);
        CalendarExchange channel(local);
        CalendarPreparedPlan result{};
        auto group = channel.descriptor(result);
        controlled = &group;
        const int rc = run_bind(outer, bucket, local.attempt, mode, change);
        controlled = nullptr;
        if (rc != 0) attempt.cancel();
        const bool prepared = peer.get();
        if (rc != 0) {
            attempt.retire(true);
            return rc;
        }
        if (!prepared) return -1;
        channel.report(local);
        port_bytes = local.gather_bytes;
        local.bind_template(result.version, result.identity);
        local.samples = result.samples;
        local.flags = result.flags;
        attempt.prepared(0, local);
        if (!attempt.committed()) return -1;
        attempt.retire(true);
        return 0;
    }

    template <class Bind>
    void expect_rejection(Bind attempt, const char *scope, const char *reason) {
        auto &log = HostLogger::get_instance();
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

TEST_F(CalendarDfxTest, ControlledOuterAndGraphBucketsSampleIndependently) {
    unsetenv(kDfx);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    const auto both = sampled_ranges;
    EXPECT_GT(both, 1u);
    EXPECT_GT(port_bytes, 0u);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    EXPECT_EQ(port_bytes, 0u);
    ASSERT_EQ(controlled_bind(7, 9), 0);
    EXPECT_EQ(sampled_ranges, 1u);
    EXPECT_GT(port_bytes, 0u);
    ASSERT_EQ(controlled_bind(8, 9, CalendarPgoMode::Default, Mutation::OuterKernelId), 0);
    EXPECT_GT(sampled_ranges, 0u);
    EXPECT_EQ(sampled_ranges, both - 1);
    EXPECT_GT(port_bytes, 0u);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    EXPECT_EQ(port_bytes, 0u);
    ASSERT_EQ(controlled_bind(0, 11, CalendarPgoMode::GraphOnly), 0);
    EXPECT_EQ(sampled_ranges, 1u);
    ASSERT_EQ(controlled_bind(0, 11, CalendarPgoMode::GraphOnly, Mutation::OuterBlockNum), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    EXPECT_GT(port_bytes, 0u);
}

TEST_F(CalendarDfxTest, ControlledBucketsShareStaticPlansAndPendingSeedsAcrossModes) {
    unsetenv(kDfx);
    ASSERT_EQ(controlled_bind(7, 2, CalendarPgoMode::Disabled), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    ASSERT_EQ(controlled_bind(8, 9, CalendarPgoMode::GraphOnly), 0);
    EXPECT_EQ(sampled_ranges, 1u);
    ASSERT_EQ(controlled_bind(8, 9, CalendarPgoMode::Disabled), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    ASSERT_EQ(controlled_bind(8, 9), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    ASSERT_EQ(controlled_bind(8, 11), 0);
    EXPECT_EQ(sampled_ranges, 1u);
}

TEST_F(CalendarDfxTest, ControlledDfxRecordsStaticPlansWhenFeedbackIsDisabled) {
    setenv(kDfx, "1", 1);
    feedback_mode = CalendarFeedbackMode::Disabled;
    ASSERT_EQ(controlled_bind(7, 2), 0);
    EXPECT_EQ(sampled_ranges, 0u);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    EXPECT_EQ(port_bytes, 0u);
    expect_rejection(
        [&] {
            return controlled_bind(7, 2, CalendarPgoMode::Default, Mutation::OuterKernelId);
        },
        "scope=outer", "field=kernel_id"
    );
    ASSERT_EQ(controlled_bind(7, 2), 0);
}

TEST_F(CalendarDfxTest, ControlledDfxRejectsUnrecordedAndChangedBucketsWithoutReplacingReferences) {
    unsetenv(kDfx);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    ASSERT_EQ(controlled_bind(7, 2), 0);
    setenv(kDfx, "1", 1);
    expect_rejection(
        [&] {
            return controlled_bind(7, 2);
        },
        "scope=outer", "without DFX reference"
    );
    expect_rejection(
        [&] {
            return controlled_bind(0, 2, CalendarPgoMode::GraphOnly);
        },
        "scope=graph", "without DFX reference"
    );
    ASSERT_EQ(controlled_bind(8, 9), 0);
    ASSERT_EQ(controlled_bind(8, 9), 0);
    expect_rejection(
        [&] {
            return controlled_bind(8, 9, CalendarPgoMode::Default, Mutation::OuterKernelId);
        },
        "scope=outer", "field=kernel_id"
    );
    expect_rejection(
        [&] {
            return controlled_bind(8, 9, CalendarPgoMode::Default, Mutation::GraphKernelId);
        },
        "scope=graph", "field=kernel_id"
    );
    ASSERT_EQ(controlled_bind(8, 9), 0);
    EXPECT_EQ(sampled_ranges, 0u);
}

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
    const uint64_t saved_outer_uid = dfx_cache->outer_calendars.at(0xD1).plan->plan_uid;
    const uint64_t saved_graph_uid =
        dfx_cache->graph_plans.at(simpler::percounter::GraphBucketKey{1, 0x10}).plan->plan_uid;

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
    EXPECT_EQ(dfx_cache->outer_calendars.at(0xD1).plan->plan_uid, saved_outer_uid);
    EXPECT_EQ(dfx_cache->graph_plans.at(simpler::percounter::GraphBucketKey{1, 0x10}).plan->plan_uid, saved_graph_uid);
    ASSERT_EQ(run_bind(0xD1, 0x10, 5005), 0);
}

TEST_F(CalendarDfxTest, RejectsChangedOrdinaryDimensionsWithDfxOffAndKeepsTheBucket) {
    unsetenv(kDfx);
    ASSERT_FALSE(simpler::percounter::is_calendar_dfx_enabled());
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
    eps_ = {
        [](const ChipTaskArgs &args) {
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
        return bind(runtime, args, nullptr, 0);
    };
    const auto bind_hot = [&] {
        ASSERT_EQ(submit(1), 0);
        EXPECT_FALSE(runtime.pending_publication().on_execution_complete);
        ASSERT_EQ(publish_run_image_impl(&runtime, &api_), 0);
        ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);
    };
    enum class Stage { Training, Published, Cached };
    for (const auto stage : {Stage::Training, Stage::Published, Stage::Cached}) {
        SCOPED_TRACE(static_cast<int>(stage));
        const bool published = stage != Stage::Training;
        probe.cache.reset();
        api_ = HostApi(
            &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
            CalendarPgoMode::Default, bucket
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
        const auto plan = published ? cache->outer_calendars.at(bucket).plan->ordinary_plans.at(0) :
                                      cache->outer_training.at(bucket).ordinary_seeds.at(0).lock();
        ASSERT_TRUE(plan && plan->prepared);
        ASSERT_EQ(plan->rows.size(), 4U);
        ASSERT_TRUE(cache->range_images.empty());
        std::shared_ptr<const simpler::percounter::RangeCalendarImage> warm_image;
        if (stage == Stage::Cached) {
            ASSERT_NO_FATAL_FAILURE(bind_hot());
            ASSERT_EQ(cache->range_images.size(), 1U);
            warm_image = cache->range_images.front()->image;
            ASSERT_NE(warm_image, nullptr);
        }
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return submit(2, 2);
            },
            "A5 calendar: plan dimensions mismatch",
            "phase=0 planned_tasks=1 current_tasks=2 planned_rows=4 current_rows=4"
        ));
        ASSERT_NO_FATAL_FAILURE(expect_rejection(
            [&] {
                return submit(1, 8);
            },
            "A5 calendar: plan dimensions mismatch",
            "phase=0 planned_tasks=1 current_tasks=1 planned_rows=4 current_rows=8"
        ));
        if (!published) {
            ASSERT_EQ(cache->outer_training.count(bucket), 1U);
            EXPECT_TRUE(cache->outer_calendars.empty());
            ASSERT_NO_FATAL_FAILURE(publish());
        }
        const auto stored = cache->outer_calendars.at(bucket).plan;
        if (published) EXPECT_EQ(stored->ordinary_plans.at(0), plan);
        ASSERT_NO_FATAL_FAILURE(bind_hot());
        ASSERT_EQ(cache->range_images.size(), 1U);
        if (warm_image) EXPECT_EQ(cache->range_images.front()->image, warm_image);
        EXPECT_EQ(cache->outer_calendars.at(bucket).plan, stored);
    }
}

TEST_F(CalendarDfxTest, RejectsChangedGraphRowsBeforeReusingTheImageWithDfxOff) {
    unsetenv(kDfx);
    ASSERT_FALSE(simpler::percounter::is_calendar_dfx_enabled());
    ASSERT_EQ(run_bind(17, 3, 101), 0);
    ASSERT_EQ(run_bind(17, 3, 102), 0);
    const auto cache = std::static_pointer_cast<Cache>(probe.cache);
    ASSERT_TRUE(cache);
    ASSERT_EQ(cache->range_images.size(), 1U);
    const auto image = cache->range_images.front()->image;
    ASSERT_TRUE(image);
    ASSERT_NO_FATAL_FAILURE(expect_rejection(
        [&] {
            return run_bind(17, 3, 103, CalendarPgoMode::Default, Mutation::GraphBlockNum);
        },
        "A5 calendar: plan dimensions mismatch", "planned_tasks=1 current_tasks=1 planned_rows=1 current_rows=2"
    ));
    ASSERT_EQ(run_bind(17, 3, 104), 0);
    ASSERT_EQ(cache->range_images.size(), 1U);
    EXPECT_EQ(cache->range_images.front()->image, image);
}

TEST_F(CalendarDfxTest, DisabledPgoReusesPendingTrainingWithoutReplacingIt) {
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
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
struct DeferredCalendarPublication {
    pthread_mutex_t *mutex;
    HostApi api;
    std::function<void(const HostApi &)> feedback;
};
thread_local DeferredCalendarPublication *on_calendar_unlock = nullptr;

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

TEST_F(CalendarDfxTest, OuterLookupPinsTrainingSeedsAcrossPublication) {
    // With DFX off, the first cache unlock ends the outer lookup. Complete
    // training there, before the same bind can look up another cache entry.
    unsetenv(kDfx);
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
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

        DeferredCalendarPublication publication{cache->mutex.native_handle(), api_, std::move(pending)};
        on_calendar_unlock = &publication;
        auto reset = RAIIScopeGuard([] {
            on_calendar_unlock = nullptr;
        });
        ASSERT_NO_FATAL_FAILURE(expect_warm_bind(101, mode, "REUSE", "HIT"));
        ASSERT_FALSE(publication.feedback);
        EXPECT_TRUE(cache->outer_training.empty());
        ASSERT_EQ(cache->outer_calendars.count(0x42), 1u);
        const auto published = cache->outer_calendars.at(0x42).plan;
        ASSERT_NO_FATAL_FAILURE(expect_warm_bind(102, mode, "HIT", "HIT"));
        EXPECT_EQ(probe.sample_requests, 1u);
        ASSERT_EQ(cache->range_images.size(), 1u);
        EXPECT_EQ(cache->range_images.front()->key.outer_plan_uid, published->plan_uid);
    }
}
#endif

TEST_F(CalendarDfxTest, VerifiesPendingTrainingBeforeAndAfterPublication) {
    ops.acquire_calendar_sample_storage = allocate_calendar_sample;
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
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    ASSERT_FALSE(runtime.pending_publication().prerequisites.empty());
    const size_t plain_bytes = runtime.pending_publication().prerequisites.back().bytes;
    EXPECT_EQ(fake_.scheduler_profiles[0].device, nullptr);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    runtime.dev.chip_swimlane_level = static_cast<uint32_t>(ChipSwimlaneLevel::SCHED_PHASES);
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    ASSERT_EQ(slot(0).grows, 1);
    void *const narrow = slot(0).device;
    const size_t narrow_capacity = slot(0).capacity;

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    eps_ = {two_task_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    second.set_callable_tables(
        object_table_, reinterpret_cast<uint64_t>(object_table_), reinterpret_cast<uint64_t>(entry_table_), 1
    );
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ChipStorageTaskArgs args;
    uint64_t win[4] = {8, 0, 0, 0};
    HostApi other_slot{nullptr, 1, 1, &fake_ops()};
    auto cleanup_second = RAIIScopeGuard([&second, &other_slot]() {
        EXPECT_EQ(release_run_bindings_impl(&second, &other_slot), 0);
    });

    ASSERT_EQ(bind(first, args, nullptr, 0), 0);
    ASSERT_EQ(bind_callable_to_runtime_impl(&second, &other_slot, &args, &eps_, nullptr, 0, win, nullptr, nullptr), 0);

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
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    ASSERT_EQ(slot(0).grows, 1);
    void *const retained = slot(0).device;
    const uint32_t resident_mode = runtime.dev.scheduler_bootstrap.runtime_mode;
    ASSERT_NE(resident_mode, 0u);
    const int acquires_after_resident = fake_.scheduler_acquires;

    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    eps_ = {recording_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        ArgDirection sig[] = {ArgDirection::IN};
        EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(access_.error, SIMPLER_ERROR_INVALID_ARGS);
        EXPECT_EQ(writes_.query_calls, 0);
        EXPECT_EQ(fake_.copy_count, 0);
    }
}

// A run that produces a caller device buffer says so, from the direction its signature carries.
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
    ArgDirection sig[1] = {ArgDirection::OUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
    ArgDirection sig[1] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
    ArgDirection sig[1] = {ArgDirection::OUT};

    if (kMakerDeclaresCallerWrites) {
        EXPECT_EQ(bind(runtime, args, sig, 1), PTO_RUNTIME_ERR_INTERNAL);
        EXPECT_EQ(writes_.declare_calls, 1);
        // Before orchestration: the graph build never ran, so it read nothing and latched nothing.
        EXPECT_TRUE(access_.reads.empty());
    } else {
        // This maker asks the platform for no statement, so there is none to fail and the bind is
        // unaffected by a table that would have refused one.
        EXPECT_EQ(bind(runtime, args, sig, 1), 0);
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
        ArgDirection sig[] = {ArgDirection::IN};
        EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(code));
        EXPECT_EQ(access_.error, code);
        EXPECT_EQ(writes_.query_calls, 0);
    }
}

// A device argument the callable's signature does not cover is refused. Direction is the only
// thing a device argument's handling turns on — it is passed through by address, never copied — so
// an uncovered index describes an argument list the callable does not, and neither answer about it
// is available: declaring it would refuse a legal shared read, and leaving it undeclared would let
// a concurrently preparing run read bytes nobody has produced.
TEST_F(HbgHostAccessContractTest, ADeviceTensorTheSignatureDoesNotCoverIsRefused) {
    eps_ = {empty_orch_entry, empty_orch_bind};
    Runtime runtime;
    init_runtime(runtime);
    auto runtime_cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> produced(64, 0x5e);
    ChipStorageTaskArgs args;
    args.add_tensor(child_memory_tensor(produced));

    // One tensor, an empty signature: the same shape a caller building its own ChipCallable can
    // register. A host argument in this position keeps its old conservative handling.
    const int32_t bind_status = bind(runtime, args, nullptr, 0);
    if (kMakerDeclaresCallerWrites) {
        EXPECT_EQ(bind_status, runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        // Refused before the orchestration it would have gated, so no graph build observed the
        // buffer.
        EXPECT_TRUE(access_.reads.empty());
    } else {
        // This maker reads no direction for a device argument and publishes no producer, so an
        // uncovered index is not its concern and the bind is unaffected.
        EXPECT_EQ(bind_status, 0);
    }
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
    ArgDirection sig[1] = {ArgDirection::IN};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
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
    EXPECT_NE(bind(runtime, args, nullptr, 0), 0);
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
    // task's callable at bind, so this run needs the tables a registration would
    // have installed.
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    const uint64_t object_table[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entry_table[] = {0x1000};
    runtime.set_callable_tables(
        object_table, reinterpret_cast<uint64_t>(object_table), reinterpret_cast<uint64_t>(entry_table), 1
    );
    ChipStorageTaskArgs args;

    eps_ = {recording_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
    ASSERT_EQ(runtime.get_graph_section_source(), GraphSectionSource::LaunchEnvelope);
    EXPECT_NE(runtime.get_graph_section_bytes(), 0u);
    ASSERT_EQ(release_run_bindings_impl(&runtime, &api_), 0);

    fake_.section_publications = 0;
    eps_ = {ordinary_orch_entry, capture_orch_bind};
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::IN};
        EXPECT_EQ(
            bind(runtime, args, sig, 2),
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
    const ArgDirection sig[] = {ArgDirection::IN};
    const uint32_t gapped_strides[] = {2, 64};
    ChipStorageTaskArgs gapped;
    gapped.add_tensor(make_tensor_strided(storage.data(), shape, gapped_strides, 2, DataType::UINT8));
    EXPECT_EQ(bind(runtime, gapped, sig, 1), PTO_RUNTIME_ERR_UNSUPPORTED);
    EXPECT_EQ(fake_.device_malloc_count, 0);
    EXPECT_TRUE(runtime.tensor_leases().empty());

    const uint32_t dense_strides[] = {1, 64};
    ChipStorageTaskArgs dense;
    dense.add_tensor(make_tensor_strided(storage.data(), shape, dense_strides, 2, DataType::UINT8));
    ASSERT_EQ(bind(runtime, dense, sig, 1), 0);
    ASSERT_EQ(runtime.tensor_leases().size(), 1u);
    EXPECT_EQ(runtime.tensor_leases()[0].size, 64u);
    ASSERT_NE(runtime.tensor_leases()[0].dev_ptr, nullptr);
    EXPECT_EQ(std::memcmp(runtime.tensor_leases()[0].dev_ptr, storage.data(), 64), 0);
    ASSERT_EQ(runtime.get_orch_args().tensor_count(), 1);
    const auto &bound = runtime.get_orch_args().tensor(0);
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
        for (auto direction : {ArgDirection::IN, ArgDirection::OUT, ArgDirection::INOUT}) {
            SCOPED_TRACE(static_cast<int>(direction));
            ChipStorageTaskArgs args;
            args.add_tensor(first);
            args.add_tensor(unsupported);
            const ArgDirection sig[] = {ArgDirection::IN, direction};
            EXPECT_EQ(bind(runtime, args, sig, 2), PTO_RUNTIME_ERR_UNSUPPORTED);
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
    const ArgDirection sig[] = {ArgDirection::INOUT};

    ASSERT_EQ(bind(runtime, args, sig, 1), 0);
    EXPECT_TRUE(runtime.tensor_leases().empty());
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
    const ArgDirection signature[] = {ArgDirection::IN};
    ASSERT_EQ(bind(runtime, args, signature, 1), 0);
    EXPECT_EQ(access_.reads, std::vector<uint64_t>{0x37});
    EXPECT_TRUE(runtime.tensor_leases().empty());
    EXPECT_EQ(fake_.retained_size, 0u);
}

TEST_F(HbgHostAccessContractTest, UploadedInputHasNoImplicitHostView) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    std::vector<uint8_t> payload(16, 0x37);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(payload));
    const ArgDirection signature[] = {ArgDirection::IN};
    EXPECT_EQ(bind(runtime, args, signature, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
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
        ArgDirection sig[] = {ArgDirection::IN};
        EXPECT_EQ(bind(runtime, args, sig, 1), runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS));
        EXPECT_EQ(fake_.copy_count, 0);
        EXPECT_TRUE(runtime.tensor_leases().empty());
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
    ArgDirection sig[] = {ArgDirection::INOUT, ArgDirection::IN};
    ASSERT_EQ(bind(runtime, args, sig, 2), 0);
    ASSERT_EQ(runtime.tensor_leases().size(), 1u);
    EXPECT_EQ(input[0], 0x52);
    EXPECT_EQ(*static_cast<uint8_t *>(runtime.tensor_leases()[0].dev_ptr), 0x37);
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
        if (!missing_direction) host.buffer.size = 3;
        ChipStorageTaskArgs args;
        args.add_tensor(first);
        args.add_tensor(host);
        const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::IN};
        EXPECT_EQ(bind(runtime, args, sig, missing_direction ? 1 : 2), PTO_RUNTIME_ERR_INVALID_ARGUMENT);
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
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::INOUT};
    EXPECT_EQ(bind(runtime, args, sig, 2), PTO_RUNTIME_ERR_UNSUPPORTED);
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
    const ArgDirection sig[] = {ArgDirection::IN, ArgDirection::IN};
    EXPECT_EQ(bind(runtime, args, sig, 2), 0);
}

TEST_F(HbgBindLedgerTest, ManagedStagingStatusReachesThePrepareCallerUnchanged) {
    std::vector<uint8_t> input(16, 0x71);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(input));
    const ArgDirection signature[] = {ArgDirection::IN};
    eps_ = {recording_orch_entry, capture_orch_bind};
    for (int status : {SIMPLER_RUNTIME_ERR_RESOURCE_WAIT, SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE}) {
        Runtime runtime;
        init_runtime(runtime);
        fake_.staging_status = status;
        EXPECT_EQ(bind(runtime, args, signature, 1), status);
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
        ASSERT_EQ(bind(attempt, args, nullptr, 0), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    ASSERT_NE(fake_.prepare_plan, nullptr);
    fake_.calendar_counter_status = 0;
    Runtime resumed;
    init_runtime(resumed);
    auto cleanup = cleanup_runtime(resumed);
    ASSERT_EQ(bind(resumed, args, nullptr, 0), 0);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(publish_run_image_impl(&resumed, &api_), 0);
}

TEST_F(HbgBindLedgerTest, AResourceWaitRetainsTheGraphAcrossRuntimeDestructionAndPublishesOnce) {
    fake_.retain_plan = true;
    fake_.arena_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
    eps_ = {recording_orch_entry, capture_orch_bind};
    std::vector<uint8_t> input(16, 0x71);
    ChipStorageTaskArgs args;
    args.add_tensor(host_tensor(input));
    const ArgDirection signature[] = {ArgDirection::IN};
    {
        HostDependencyCaptureScope capture(true);
        Runtime attempt;
        init_runtime(attempt);
        EXPECT_EQ(bind(attempt, args, signature, 1), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
        EXPECT_TRUE(attempt.tensor_leases().empty());
        EXPECT_TRUE(attempt.pending_publication().prerequisites.empty());
    }
    ASSERT_NE(fake_.prepare_plan, nullptr);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    const int copies_after_plan = fake_.copy_count;
    void *const staging_after_plan = fake_.retained_addr;
    const auto callback_records = fake_.phase_records_of(HostPhaseKind::BindHostOrch);
    EXPECT_EQ(callback_records, 1u);
    // Retrying an unchanged refusal preserves the same plan and source bytes.
    {
        HostDependencyCaptureScope capture(true);
        Runtime attempt;
        init_runtime(attempt);
        EXPECT_EQ(bind(attempt, args, signature, 1), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindHostOrch), callback_records);
    fake_.arena_status = 0;
    Runtime resumed;
    init_runtime(resumed);
    auto cleanup = cleanup_runtime(resumed);
    // The resumed attempt may run on a different lane thread. Capture belongs
    // to the saved plan, not to the original thread's diagnostic state.
    auto retry = std::async(std::launch::async, [&] {
        HostDependencyCaptureScope capture(true);
        const int rc = bind(resumed, args, signature, 1);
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
    EXPECT_GE(fake_.copy_count, copies_after_plan);
    EXPECT_EQ(
        std::count_if(
            fake_.copies.begin(), fake_.copies.end(),
            [&](const auto &copy) {
                return copy.src == input.data();
            }
        ),
        1
    ) << "HOST inputs are copied once";
    EXPECT_EQ(fake_.phase_records_of(HostPhaseKind::BindHostOrch), callback_records);
    EXPECT_EQ(fake_.section_publications, 1u);
    EXPECT_EQ(resumed.get_graph_section_bytes(), fake_.published_section.size());
    EXPECT_FALSE(fake_.published_section.empty());
    EXPECT_EQ(resumed.tensor_leases().size(), 1u);
    EXPECT_EQ(resumed.pending_publication().bytes, 0u);
    EXPECT_NE(publish_run_image_impl(&resumed, &api_), 0);
    fake_.prepare_plan.reset();  // the runner releases the plan after proof/publication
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
        ASSERT_EQ(bind(attempt, args, nullptr, 0), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    fake_.arena_status = 0;
    HostDependencyCaptureScope resumed_capture(true);
    Runtime resumed;
    init_runtime(resumed);
    ASSERT_EQ(bind(resumed, args, nullptr, 0), 0);
    const auto source = resumed.pending_publication().source;
    const auto bytes = resumed.pending_publication().bytes;
    ASSERT_NE(bytes, 0u);
    EXPECT_NE(bind(resumed, args, nullptr, 0), 0);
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
        ASSERT_EQ(bind(attempt, args, nullptr, 0), SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
    }
    std::weak_ptr<void> owner = fake_.prepare_plan;
    fake_.prepare_plan.reset();  // the runner's proven-unlaunched abort boundary
    EXPECT_TRUE(owner.expired());
    fake_.arena_status = 0;
    Runtime next;
    init_runtime(next);
    auto cleanup = cleanup_runtime(next);
    ASSERT_EQ(bind(next, args, nullptr, 0), 0);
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
    EXPECT_EQ(bind(runtime, args, nullptr, 0), SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE);
    EXPECT_EQ(fake_.orchestration_count, 1u);
    EXPECT_EQ(fake_.prepare_plan, nullptr);
}

TEST_F(HbgBindLedgerTest, LaunchStagingOwnsPrerequisitesAndImageWithoutPrepareDeviceCopies) {
    Runtime runtime;
    init_runtime(runtime);
    auto cleanup = cleanup_runtime(runtime);
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    const uint64_t objects[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entries[] = {0x1000};
    runtime.set_callable_tables(objects, reinterpret_cast<uint64_t>(objects), reinterpret_cast<uint64_t>(entries), 1);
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
    for (TestOrchEntryFunc entry : {ordinary_orch_entry, recording_orch_entry, empty_orch_entry, ordinary_orch_entry}) {
        SCOPED_TRACE(entry == empty_orch_entry ? "empty" : entry == ordinary_orch_entry ? "resident" : "graph");
        eps_ = {entry, capture_orch_bind};
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
        const auto &pending = runtime.pending_publication();
        const size_t count = pending.prerequisites.size();
        ASSERT_EQ(count, a5 ? 2u : 0u);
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
            EXPECT_EQ(target_bytes, pending.bytes);
            EXPECT_EQ(fake_.requested_arena_bytes, target_bytes);
            EXPECT_TRUE(pending.image_references.empty());
#if __has_include("scheduler/wire_types.h")
            // The calendar is staged independently of the execution image.
            using namespace simpler::percounter;
            const auto *control = calendar_control(runtime);
            ASSERT_NE(control, nullptr);
            const auto base = runtime.dev.scheduler_bootstrap.worker_context_base;
            EXPECT_EQ(control->urma_report_address, 0u);
            const auto &calendar_region = pending.prerequisites.front();
            EXPECT_EQ(reinterpret_cast<uint64_t>(calendar_region.device_target), base + control->calendar_offset);
            CalendarRangeHeader header{};
            ASSERT_GE(calendar_region.bytes, sizeof(header));
            std::memcpy(&header, calendar_region.source, sizeof(header));
            EXPECT_EQ(header.source_bytes, calendar_region.bytes);
            ASSERT_LE(header.source_bytes, header.execution_bytes);
            ASSERT_LE(control->calendar_offset, control->image_bytes);
            EXPECT_LE(header.execution_bytes, control->image_bytes - control->calendar_offset);
            ASSERT_GE(header.range_offset, sizeof(header));
            EXPECT_EQ(header.range_offset % alignof(CalendarRange), 0u);
            ASSERT_LT(header.range_offset, header.worker_index_offset);
            EXPECT_EQ(
                header.worker_index_offset - header.range_offset,
                sizeof(CalendarRange) * std::max(1u, header.range_count)
            );
            uint32_t last_index = 0;
            const size_t end = header.worker_index_offset + sizeof(uint32_t) * (uint64_t{header.worker_count} + 1);
            ASSERT_LE(end, calendar_region.bytes);
            std::memcpy(
                &last_index, static_cast<const uint8_t *>(calendar_region.source) + end - sizeof(last_index),
                sizeof(last_index)
            );
            EXPECT_EQ(last_index, header.range_count);
#endif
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
    ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
    EXPECT_EQ(bind(runtime, args, nullptr, 0), PTO_RUNTIME_ERR_INTERNAL);
    EXPECT_EQ(runtime.pending_publication().bytes, 0u);
}

TEST_F(HbgCalendarStorageTest, ArgsDumpUsesCalendarTaskIdentities) {
    api_ = HostApi(nullptr, 0, 0, &fake_ops());
    for (TestOrchEntryFunc entry : {scalar_dump_orch_entry, native_scalar_dump_orch_entry}) {
        const bool graph = entry == native_scalar_dump_orch_entry;
        Runtime runtime;
        init_runtime(runtime);
        auto cleanup = cleanup_runtime(runtime);
        install_callable_tables(runtime);
        eps_ = {entry, capture_orch_bind};
        runtime.dev.dump_args_level = static_cast<uint32_t>(DumpArgsLevel::FULL);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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
        EXPECT_EQ(tasks[0].expected_participants, graph ? 9u : 5u);
        EXPECT_EQ(tasks[0].scalars_address != 0, !graph);
        EXPECT_EQ(
            tasks[0].dump_metadata.scalar_dtypes[0], static_cast<uint8_t>(graph ? DataType::UINT64 : DataType::UINT32)
        );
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
        install_callable_tables(runtime);
        eps_ = {entry, capture_orch_bind};
        runtime.dev.dump_args_level = static_cast<uint32_t>(DumpArgsLevel::FULL);
        ChipStorageTaskArgs args;
        ASSERT_EQ(bind(runtime, args, nullptr, 0), 0);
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

#endif

TEST(HbgInputCacheProofBinding, ReusedCallableAndFunctionIdsFollowOnlyTheirCurrentRegistration) {
    Runtime runtime;
    const uint64_t first_objects[] = {0, 0x1000};
    const uint64_t second_objects[] = {0, 0x2000};
    std::vector<CoreInputCacheProof> first(2), second(2);
    first[1].mode = CoreInputCacheMode::NO_CACHED_READS;
    second[1].mode = CoreInputCacheMode::SCALAR_RANGES;
    runtime.set_active_callable_id(7);
    runtime.set_callable_tables(first_objects, 0x3000, 0, 2);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, first);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &first[1]);
    EXPECT_EQ(runtime.get_function_input_cache_proof(-1), nullptr);
    EXPECT_EQ(runtime.get_function_input_cache_proof(0), nullptr);
    EXPECT_EQ(runtime.get_function_input_cache_proof(2), nullptr);

    runtime.clear_callable_tables();
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    runtime.set_callable_tables(second_objects, 0x4000, 0, 2);
    runtime.set_active_callable_id(7);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &second[1]);

    runtime.set_callable_tables(second_objects, 0x4000, 0, 2);
    bind_registered_input_cache_proofs(runtime, {});
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    runtime.set_active_callable_id(8);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), nullptr);
    bind_registered_input_cache_proofs(runtime, second);
    EXPECT_EQ(runtime.get_function_input_cache_proof(1), &second[1]);
}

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
    auto callable = make_callable<CORE_MAX_TENSOR_ARGS>(nullptr, 0, nullptr, 0);
    reinterpret_cast<CoreCallable *>(callable.data())->set_resolved_addr(0x1000);
    // The one-entry function tables a registration would own for this callable:
    // the object view addresses the CoreCallable, the entry view carries the
    // address the a5 AICore scheduler dispatches through.
    const uint64_t object_table[] = {reinterpret_cast<uint64_t>(callable.data())};
    const uint64_t entry_table[] = {0x1000};
    runtime.set_callable_tables(
        object_table, reinterpret_cast<uint64_t>(object_table), reinterpret_cast<uint64_t>(entry_table), 1
    );
    ChipStorageTaskArgs args;
    ASSERT_EQ(bind(runtime, args, nullptr, 0, /*task_window=*/128), 0);
}

TEST_F(HbgBindLedgerTest, InvalidCalendarEndpointLeavesNoPartialTask) {
    eps_ = {
        +[](const ChipTaskArgs &) {
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const TaskId foreign = TaskId::make_sub_task(0, 0);
            ASSERT_TRUE(orch.submit_task(kernels, args).task_id().is_valid());
            EXPECT_FALSE(orch.submit_task_with_resource_deps(kernels, args, &foreign, 1).task_id().is_valid());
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
    EXPECT_NE(bind(runtime, args, nullptr, 0), 0);
}

#if __has_include("scheduler/wire_types.h")
TEST_F(HbgCalendarStorageTest, ControlledCounterWaitResumesColdTrainingAndCacheHitOnce) {
    using namespace simpler::percounter;
    fake_.retain_plan = true;
    eps_ = {
        +[](const ChipTaskArgs &) {
            ++g_fake->orchestration_count;
            auto &orch = *g_orch_runtime->orchestrator;
            MixedKernels kernels{};
            kernels.aiv0_kernel_id = 0;
            CoreTaskArgs args;
            const auto task = orch.submit_task(kernels, args).task_id();
            const CalendarPort port{1, CalendarPortRole::Publish, 0, 1, 1, 1, 3, 2};
            orch.register_communication(task, &port, 1);
        },
        capture_orch_bind
    };
    auto ops = fake_ops();
    struct Probe {
        std::shared_ptr<void> cache;
        bool sample_denied{false};
    } probe;
    ops.acquire_callable_host_state = [](void *ctx, int32_t, CallableHostStateKind, HostCallableStateFactory factory) {
        auto &state = static_cast<Probe *>(ctx)->cache;
        if (!state) state = factory();
        return state;
    };
    ops.acquire_calendar_sample_storage = [](void *ctx, uint32_t, size_t bytes, size_t alignment, void **dev,
                                             void **host, std::shared_ptr<void> *owner) {
        auto &p = *static_cast<Probe *>(ctx);
        if (!p.sample_denied) {
            p.sample_denied = true;
            return -1;
        }
        *owner = p.cache;
        return fake_acquire_scheduler_state_storage(
            ctx, 1, bytes, alignment, dev, host, SchedulerStorageKind::Execution
        );
    };
    api_ = HostApi(
        &probe, 0, RegionBanks{}, &ops, std::nullopt, nullptr, CalendarFeedbackMode::Background,
        CalendarPgoMode::Default, 0
    );
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33568, 9, {{1, 7, 1, 0, true, 1}}, true, 1};
    CalendarCache remote_cache;
    ChipStorageTaskArgs args;
    std::shared_ptr<const RangeCalendarImage> warm_image;
    std::vector<std::byte> unbound_bytes;
    for (unsigned step = 1; step <= 3; ++step) {
        const unsigned expected_version = step == 1 ? 1u : 2u;
        CalendarAttempt attempt(spec, pool);
        ASSERT_TRUE(attempt.reserve());
        auto local = attempt.member(0);
        auto remote = attempt.member(1);
        ASSERT_EQ(local.train, step == 2);
        auto peer = std::async(std::launch::async, [&] {
            CalendarExchange channel(remote);
            CalendarPreparedPlan result{};
            auto group = channel.descriptor(result);
            std::vector<CalendarPhase> phases(1);
            auto &p = phases.front();
            p.task_ids = {0};
            p.tasks.resize(1);
            p.tasks[0].active_mask = 2;
            p.tasks[0].core_type_index = 1;
            p.fanins.resize(1);
            p.contract.communication.push_back({0, {{1, CalendarPortRole::Receive, 0, 1, 1, 1, 3, 1}}});
            ASSERT_TRUE(bind_calendar_contract(p.tasks, p.contract));
            std::vector<RangeCalendarInput> ranges;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            ASSERT_TRUE(
                calendar_group::prepare(
                    group, remote_cache, calendar_group::snapshot(remote_cache, {7}), CalendarPgoMode::Default, true, 1,
                    phases, ranges, training
                )
            );
            remote.bind_template(result.version, result.identity);
            remote.samples = result.samples;
            remote.flags = result.flags;
            attempt.prepared(1, remote);
        });
        CalendarExchange channel(local);
        fake_.prepare_plan.reset();
        fake_.calendar_counter_status = SIMPLER_RUNTIME_ERR_RESOURCE_WAIT;
        {
            CalendarPreparedPlan first{};
            auto group = channel.descriptor(first);
            api_.set_calendar_phase_group(&group);
            Runtime initial;
            init_runtime(initial);
            install_callable_tables(initial);
            const auto status = bind(initial, args, nullptr, 0);
            if (status != SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) attempt.cancel();
            ASSERT_EQ(status, SIMPLER_RUNTIME_ERR_RESOURCE_WAIT);
            EXPECT_EQ(first.version, expected_version);
            EXPECT_TRUE(probe.sample_denied);
        }
        peer.get();
        ASSERT_FALSE(attempt.committed());
        const auto cache = std::static_pointer_cast<CalendarCache>(probe.cache);
        ASSERT_NE(cache, nullptr);
        if (step == 1) {
            EXPECT_TRUE(cache->range_images.empty());
        } else {
            ASSERT_EQ(cache->range_images.size(), 1u);
            if (step == 2) {
                warm_image = cache->range_images.front()->image;
                ASSERT_NE(warm_image, nullptr);
                unbound_bytes = warm_image->bytes;
            }
            EXPECT_EQ(cache->range_images.front()->image, warm_image);
        }
        CalendarPreparedPlan result{};
        auto retry = channel.descriptor(result);
        api_.set_calendar_phase_group(&retry);
        fake_.calendar_counter_status = 0;
        Runtime resumed;
        init_runtime(resumed);
        auto cleanup = cleanup_runtime(resumed);
        install_callable_tables(resumed);
        ASSERT_EQ(bind(resumed, args, nullptr, 0), 0);
        EXPECT_EQ(fake_.orchestration_count, step);
        EXPECT_EQ(result.version, expected_version);
        EXPECT_EQ(result.flags, step == 1 ? CALENDAR_PLAN_TRAIN_NEXT : 0u);
        channel.report(local);
        EXPECT_EQ(local.gather_bytes, step == 1 ? sizeof(calendar_group::ProgressPort) : 0u);
        local.bind_template(result.version, result.identity);
        local.samples = result.samples;
        local.flags = result.flags;
        attempt.prepared(0, local);
        ASSERT_TRUE(attempt.committed());
        ASSERT_TRUE(attempt.authorize(0, local));
        ASSERT_TRUE(attempt.authorize(1, remote));
        EXPECT_TRUE(local.consume());
        EXPECT_TRUE(remote.consume());
        EXPECT_FALSE(local.consume());
        EXPECT_FALSE(remote.consume());
        auto feedback = resumed.pending_publication().on_execution_complete;
        ASSERT_EQ(publish_run_image_impl(&resumed, &api_), 0);
        if (step == 1) {
            ASSERT_TRUE(feedback);
            auto *control = reinterpret_cast<PercounterControl *>(resumed.dev.scheduler_bootstrap.worker_context_base);
            ASSERT_EQ(control->calendar_sample_armed, 1u);
            control->calendar_sample_complete = 1;
            ops.copy_from_device = [](void *ctx, void *dst, const void *src, size_t bytes) {
                if (bytes != sizeof(CalendarTiming)) return fake_copy_from_device(ctx, dst, src, bytes);
                CalendarTiming timing{};
                timing.start = 100;
                timing.end = 140;
                std::memcpy(dst, &timing, sizeof(timing));
                return 0;
            };
            feedback(api_);
            const auto *bucket = cache->controlled_outer.find_if([](const auto &key, const auto &) {
                return key.hash == 0;
            });
            ASSERT_NE(bucket, nullptr);
            const auto &observation = (*bucket)->phases.front()->attempts.at(local.attempt);
            ASSERT_EQ(observation.costs.size(), 1u);
            EXPECT_EQ(observation.costs.front().occupancy_cycles, 40u);
        }
        if (step != 1) {
            EXPECT_FALSE(feedback);
            EXPECT_EQ(local.allgather_bytes, 1u);
            ASSERT_EQ(cache->range_images.size(), 1u);
            EXPECT_EQ(cache->range_images.front()->image, warm_image);
            EXPECT_EQ(warm_image->bytes, unbound_bytes);
        }
        api_.set_calendar_phase_group(nullptr);
        attempt.retire(true);
    }
}

TEST(CalendarGroupBind, PacketLimitCountsProjectedPorts) {
    using namespace simpler::percounter;
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33567, 9, {{1, 7, 1, 0, true, 1}}, true, 0};
    CalendarAttempt attempt(spec, pool);
    ASSERT_TRUE(attempt.reserve());
    auto run = [&](uint32_t rank) {
        CalendarExchange channel(attempt.member(rank));
        CalendarPreparedPlan result{};
        auto group = channel.descriptor(result);
        std::vector<CalendarPhase> phases(1);
        auto &ports = phases[0].contract.communication.emplace_back().ports;
        constexpr auto limit = calendar_group::max_packet / sizeof(calendar_group::ProgressPort);
        for (uint32_t i = 0; i <= limit; ++i)
            ports.push_back(
                {1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish, 0, 1, i + 1, 1, 3, rank ? 1u : 2u}
            );
        EXPECT_FALSE(calendar_group::validate_contract(group, 0, phases));
        ports.pop_back();
        EXPECT_TRUE(calendar_group::validate_contract(group, 0, phases));
    };
    auto peer = std::async(std::launch::async, run, 1);
    run(0);
    peer.get();
}

TEST(CalendarGroupBind, AnyPrivateMissRevalidatesAllRanksBeforeGrantingPermits) {
    using namespace simpler::percounter;
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33567, 9, {{1, 7, 1, 0, true, 1}}, true, 0};
    std::array<CalendarCache, 2> caches;
    std::array<std::shared_ptr<const CalendarPlan>, 2> previous;
    for (unsigned step = 0; step < 7; ++step) {
        SCOPED_TRACE(step);
        CalendarAttempt attempt(spec, pool);
        ASSERT_TRUE(attempt.reserve());
        const bool valid = step != 6;
        const bool hit = step == 1 || step == 5;
        if (step == 4) caches[1].group_versions.clear();
        auto run = [&](uint32_t rank) {
            auto member = attempt.member(rank);
            CalendarExchange channel(member);
            CalendarPreparedPlan prepared{};
            auto group = channel.descriptor(prepared);
            std::vector<CalendarPhase> phases(1);
            auto &phase = phases.front();
            phase.task_ids = {0};
            phase.tasks.resize(1);
            phase.tasks[0].active_mask = 2;
            phase.tasks[0].core_type_index = 1;
            phase.fanins.resize(1);
            CalendarPort port{
                1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish, 0, 1, 1, 1, 3, rank ? 1u : 2u
            };
            if (!valid && rank == 1) port.contribution++;
            phase.contract.communication.push_back({0, {port}});
            ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
            std::vector<RangeCalendarInput> inputs;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            const auto mode = step < 3 ? CalendarPgoMode::Default : CalendarPgoMode::Disabled;
            const uint64_t scalar = step < 2 ? 7 : 8;
            CalendarKey key{scalar, port.contribution};
            ASSERT_EQ(
                calendar_group::prepare(
                    group, caches[rank], calendar_group::snapshot(caches[rank], key), mode, true, 1, phases, inputs,
                    training
                ),
                valid
            );
            if (!valid) return;
            EXPECT_EQ(prepared.identity, hit ? member.expected_identity : member.attempt);
            EXPECT_EQ(prepared.version, 1u);
            channel.report(member);
            EXPECT_EQ(member.gather_bytes, hit ? 0u : sizeof(calendar_group::ProgressPort));
            if (hit && mode == CalendarPgoMode::Default) EXPECT_EQ(inputs.front().plan, previous[rank]);
            previous[rank] = inputs.front().plan;
            member.bind_template(prepared.version, prepared.identity);
            attempt.prepared(rank, member);
        };
        auto peer = std::async(std::launch::async, run, 1);
        run(0);
        peer.get();
        EXPECT_EQ(attempt.committed(), valid);
        if (!valid) attempt.cancel();
        attempt.retire(true);
    }
}

TEST(CalendarGroupBind, ReusesTrainedGroupsWhenOnlyOneRanksResourceEdgeAlternates) {
    using namespace simpler::percounter;
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33567, 9, {{1, 7, 1, 0, true, 1}}, true, 1};
    std::array<CalendarCache, 2> caches;
    std::array<uint64_t, 2> identities{};
    std::shared_ptr<const CalendarPlan> trained[2][2];
    for (unsigned step = 0; step < 6; ++step) {
        SCOPED_TRACE(step);
        const auto variant = step % 2;
        CalendarAttempt attempt(spec, pool);
        ASSERT_TRUE(attempt.reserve());
        if (step < 2) identities[variant] = attempt.member(0).attempt;
        auto run = [&](uint32_t rank) {
            auto member = attempt.member(rank);
            CalendarExchange channel(member);
            CalendarPreparedPlan prepared{};
            auto group = channel.descriptor(prepared);
            std::vector<TaskInput> tasks(2);
            for (auto &task : tasks) {
                task.active_mask = 2;
                task.core_type_index = 1;
            }
            simpler::hbg::CalendarContract contract;
            if (rank && variant) contract.resources.push_back({1, {0}});
            CalendarPort port{
                1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish, 0, 1, 1, 1, 3, rank ? 1u : 2u
            };
            contract.communication.push_back({0, {port}});
            ASSERT_TRUE(bind_calendar_contract(tasks, contract));
            Runtime runtime;
            auto key = make_calendar_key(runtime, tasks, std::vector<SchedulerTaskMetadata>(2));
            std::vector<CalendarPhase> phases;
            ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
            std::vector<RangeCalendarInput> inputs;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            ASSERT_TRUE(
                calendar_group::prepare(
                    group, caches[rank], calendar_group::snapshot(caches[rank], std::move(key)),
                    CalendarPgoMode::Default, true, 1, phases, inputs, training
                )
            );
            channel.report(member);
            EXPECT_EQ(prepared.identity, identities[variant]);
            EXPECT_EQ(prepared.version, step < 2 ? 1u : 2u);
            ASSERT_EQ(inputs.size(), 1u);
            if (step == 0 || (step == 1 && rank == 1)) {
                ASSERT_TRUE(training[0]);
                training[0]->record_group_observation({{40}, {60}}, {});
            } else if (step == 1) {
                EXPECT_FALSE(training[0]);
                EXPECT_GT(member.gather_bytes, 0u);
            } else {
                EXPECT_EQ(member.gather_bytes, 0u);
                EXPECT_EQ(member.allgather_bytes, 1u);
                EXPECT_FALSE(training[0]);
                if (step < 4) trained[variant][rank] = inputs[0].plan;
                else EXPECT_EQ(inputs[0].plan, trained[variant][rank]);
            }
            member.bind_template(prepared.version, prepared.identity);
            member.samples = prepared.samples;
            member.flags = prepared.flags;
            attempt.prepared(rank, member);
        };
        auto peer = std::async(std::launch::async, run, 1);
        run(0);
        peer.get();
        ASSERT_TRUE(attempt.committed());
        attempt.retire(true);
    }
}

TEST(CalendarGroupBind, ContractKeyTracksRoutesAndIgnoresCostHints) {
    using namespace simpler::percounter;
    std::vector<TaskInput> tasks(1);
    std::vector<SchedulerTaskMetadata> metadata(1);
    Runtime runtime;
    CalendarPort port{1, CalendarPortRole::Receive, 0, 1, 1, 1, 3, 2};
    tasks[0].ports = &port;
    tasks[0].port_count = 1;
    const auto key = make_calendar_key(runtime, tasks, metadata);
    port.model = port.prefix = port.tail = port.transit = port.margin = 1;
    EXPECT_EQ(key, make_calendar_key(runtime, tasks, metadata));
    ++port.contribution;
    EXPECT_NE(key, make_calendar_key(runtime, tasks, metadata));
}

TEST(CalendarGroupBind, ReportsRankAndRoundForConflictingPredecessors) {
    using namespace simpler::percounter::calendar_group;
    const ProgressPort ports[]{
        {3, 2, 2, CalendarPortRole::Publish, 1, 1, 0, 1}, {3, 1, 2, CalendarPortRole::Receive, 1, 1, 1, 1}
    };
    std::vector<PacketHeader> headers(2);
    for (auto &header : headers) {
        header.attempt = 17;
        header.bytes = sizeof(ProgressPort);
    }
    std::vector<uint8_t> payload(sizeof(ports));
    std::memcpy(payload.data(), ports, sizeof(ports));
    testing::internal::CaptureStderr();
    EXPECT_FALSE(match_ports(headers, payload, sizeof(ProgressPort)));
    const auto log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("attempt=17 rank=1 round=2"), std::string::npos) << log;
    EXPECT_NE(log.find("predecessor=1 expected_predecessor=0"), std::string::npos) << log;
}

TEST(CalendarGroupBind, LaterPhaseCannotPublishAnEarlierWaitedRound) {
    using namespace simpler::percounter;
    std::vector<CalendarPhase> phases(2);
    phases[0].contract.communication.push_back({0, {{2, CalendarPortRole::Receive, 0, 1, 1, 1, 3, 2}}});
    phases[1].contract.communication.push_back({1, {{1, CalendarPortRole::Publish, 0, 1, 1, 1, 3, 2}}});
    CalendarPhaseGroup group{};
    group.size = 2;
    group.allgather = [](void *, const void *, size_t, void *, size_t) {
        ADD_FAILURE() << "Cross-phase inversion must fail before port exchange";
        return -1;
    };
    group.gather = group.allgather;
    testing::internal::CaptureStderr();
    EXPECT_FALSE(calendar_group::validate_contract(group, 1, phases));
    const auto log = testing::internal::GetCapturedStderr();
    EXPECT_NE(log.find("phase=1 round=1 previous_wait=2"), std::string::npos) << log;
}

TEST(CalendarGroupBind, CopiesResourceEndpointsAndRekeysByEdgeType) {
    using namespace simpler::percounter;
    std::vector<TaskInput> tasks(2);
    for (auto &input : tasks) {
        input.active_mask = 2;
        input.core_type_index = 1;
    }
    std::vector<SchedulerTaskMetadata> metadata(2);
    Runtime runtime;
    const auto none = make_calendar_key(runtime, tasks, metadata);
    simpler::hbg::CalendarContract contract;
    contract.resources.push_back({1, {0}});
    ASSERT_TRUE(bind_calendar_contract(tasks, contract));
    const auto resource = make_calendar_key(runtime, tasks, metadata);
    EXPECT_NE(none, resource);
    GraphCalendarTraining training;
    {
        std::vector<CalendarPhase> phases;
        ASSERT_TRUE(plan_calendar_phases(tasks, {}, &phases));
        ASSERT_EQ(phases.size(), 1u);
        training.copy_phase(phases.front());
        EXPECT_NE(training.phase.tasks[1].resource_ids, phases[0].tasks[1].resource_ids);
    }
    EXPECT_EQ(training.phase.tasks[1].resource_ids[0], 0);
    tasks[1].fanin_count = 1;
    tasks[1].fanin_ids = tasks[1].resource_ids;
    tasks[1].resource_count = 0;
    const auto completion = make_calendar_key(runtime, tasks, metadata);
    EXPECT_NE(none, completion);
    EXPECT_NE(resource, completion);
}
#endif

#if __has_include("scheduler/wire_types.h")
// The two ranks exchange notifications twice. Moving task 1 ahead of independent
// task 0 permits the first exchange to overlap with task 0 on the same rank.
void make_fused_exchange(simpler::percounter::CalendarPhase &phase, uint32_t rank) {
    using namespace simpler::percounter;
    phase.task_ids = {0, 1, 2, 3};
    phase.tasks.resize(4);
    phase.fanins = {{}, {}, {1}, {2}};
    calendar_phase_detail::bind_fanins(phase);
    phase.tasks[0].active_mask = phase.tasks[1].active_mask = 1;
    for (int id : {2, 3}) {
        phase.tasks[id].active_mask = 2;
        phase.tasks[id].core_type_index = 1;
        const auto round = static_cast<uint32_t>(id - 1);
        const auto peers = rank ? 1u : 2u;
        phase.contract.communication.push_back(
            {id,
             {{round, CalendarPortRole::FusedPublish, 0, 1, 1, round, 3, peers, round - 1},
              {round, CalendarPortRole::Receive, 0, 1, 1, round, 3, peers, round - 1}}}
        );
    }
    ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
}

TEST(CalendarGroupBind, IndependentTrainingCanMixHotAndColdWithFreshPermits) {
    using namespace simpler::percounter;
    for (auto [samples, missing_peer_sample] : {std::pair{1u, false}, {1u, true}, {3u, false}, {3u, true}}) {
        SCOPED_TRACE(samples);
        SCOPED_TRACE(missing_peer_sample);
        CalendarStoragePool pool;
        CalendarGroupSpec spec{1, {0, 1}, 33570, 1, {{1, 7, 1, 0, true, 1}}, true, samples};
        std::array<CalendarCache, 2> caches;
        std::array<std::shared_ptr<const CalendarPlan>, 2> pinned;
        const HostApi api(nullptr, 0, 0, &fake_ops());
        for (uint32_t step = 1; step <= 110; ++step) {
            SCOPED_TRACE(step);
            spec.storage.front().epoch = step;
            CalendarAttempt attempt(spec, pool);
            ASSERT_TRUE(attempt.reserve());
            const bool train = step == samples + 1;
            std::array<CalendarPermit, 2> permits{attempt.member(0), attempt.member(1)};
            std::array<std::shared_ptr<GraphCalendarTraining>, 2> callbacks;
            auto prepare = [&](uint32_t rank) {
                auto &member = permits[rank];
                ASSERT_EQ(bool(member.train), train);
                CalendarExchange channel(member);
                CalendarPreparedPlan result{};
                auto group = channel.descriptor(result);
                std::vector<CalendarPhase> phases(1);
                ASSERT_NO_FATAL_FAILURE(make_fused_exchange(phases[0], rank));
                std::vector<RangeCalendarInput> inputs;
                std::vector<std::shared_ptr<GraphCalendarTraining>> training;
                ASSERT_TRUE(
                    calendar_group::prepare(
                        group, caches[rank], calendar_group::snapshot(caches[rank], {17}), CalendarPgoMode::Default,
                        true, 1, phases, inputs, training
                    )
                );
                if (step == 1 || train) {
                    calendar_group::Binding parked;
                    auto original = inputs[0].plan;
                    auto callback = training[0];
                    parked.park(group, std::move(inputs), std::move(training));
                    CalendarPreparedPlan resumed{};
                    auto retry = channel.descriptor(resumed);
                    ASSERT_TRUE(parked.resume(retry, phases, inputs, training));
                    ASSERT_EQ(inputs[0].phase, &phases[0]);
                    EXPECT_EQ(inputs[0].plan, original);
                    EXPECT_EQ(training[0], callback);
                    EXPECT_EQ(resumed.identity, result.identity);
                    EXPECT_EQ(resumed.version, result.version);
                    EXPECT_EQ(resumed.flags, result.flags);
                }
                member.bind_template(result.version, result.identity);
                member.samples = result.samples;
                member.flags = result.flags;
                channel.report(member);
                EXPECT_EQ(result.version, step <= samples ? 1u : 2u);
                EXPECT_EQ(result.flags, step == samples ? CALENDAR_PLAN_TRAIN_NEXT : 0u);
                EXPECT_EQ(inputs[0].sample, step <= samples);
                EXPECT_EQ(bool(training[0]), step <= samples);
                callbacks[rank] = training[0];
                if (step == 1) {
                    EXPECT_GT(member.allgather_bytes, 0u);
                    EXPECT_EQ(member.gather_bytes, 4 * sizeof(calendar_group::ProgressPort));
                } else {
                    EXPECT_EQ(member.allgather_bytes, 1u);
                    EXPECT_EQ(member.gather_bytes, 0u);
                    const bool expect_change = train && !(rank && missing_peer_sample);
                    EXPECT_EQ(calendar_plan_id(*inputs[0].plan) != calendar_plan_id(*pinned[rank]), expect_change);
                    if (!expect_change) EXPECT_EQ(inputs[0].plan, pinned[rank]);
                }
                pinned[rank] = inputs[0].plan;
            };
            auto peer = std::async(std::launch::async, prepare, 1);
            prepare(0);
            peer.get();
            ASSERT_FALSE(HasFatalFailure());
            attempt.prepared(1, permits[1]);
            EXPECT_FALSE(attempt.committed());
            EXPECT_FALSE(permits[1].consume());
            attempt.prepared(0, permits[0]);
            ASSERT_TRUE(attempt.committed());
            for (uint32_t rank = 0; rank < 2; ++rank) {
                ASSERT_TRUE(attempt.authorize(rank, permits[rank]));
                ASSERT_TRUE(permits[rank].consume());
                EXPECT_FALSE(permits[rank].consume());
                if (!callbacks[rank]) continue;
                if (missing_peer_sample && rank == 1 && step == 1) continue;
                const uint32_t tail = 10;
                const uint64_t clock = step * 1000000 + rank * 90000000;
                const uint32_t ticks[]{0, 50000, 120000 + rank * 1000, 221000, 221000 + tail};
                std::array<CalendarTiming, 4> records{};
                for (size_t i = 0; i < records.size(); ++i) {
                    const auto logical = pinned[rank]->logical_row_by_packed[i];
                    records[i].start = clock + ticks[logical];
                    records[i].end = clock + ticks[logical + 1];
                }
                callbacks[rank]->finish(api, records.data());
            }
            attempt.retire(true);
        }
    }
}

TEST(CalendarGroupBind, FusedBlocksRetainWorkBeforeLastEntryForSingleAndThreeSamples) {
    using namespace simpler::percounter;
    const HostApi api(nullptr, 0, 0, &fake_ops());
    CalendarPhase phase;
    phase.task_ids = {0, 1};
    phase.tasks.resize(2);
    phase.fanins.resize(2);
    phase.tasks[0].active_mask = phase.tasks[1].active_mask = 1;
    phase.tasks[0].block_num = 2;
    phase.tasks[0].sync_start = true;
    phase.contract.communication.push_back(
        {0, {{1, CalendarPortRole::FusedPublish, 0, 2, 1, 1, 3, 2}, {1, CalendarPortRole::Receive, 0, 2, 1, 1, 3, 2}}}
    );
    ASSERT_TRUE(bind_calendar_contract(phase.tasks, phase.contract));
    GraphCalendarTraining sample;
    sample.copy_phase(phase);
    sample.cluster_count = 2;
    ASSERT_TRUE(calendar_group::prepare_cold(phase, 2, sample.baseline));
    std::vector<std::vector<CalendarRowCost>> observations;
    sample.record_group_observation = [&](auto costs, auto) {
        observations.push_back(std::move(costs));
    };
    for (uint64_t delay : {0u, 5u, 10u}) {
        std::array<CalendarTiming, 3> records{};
        for (size_t i = 0; i < records.size(); ++i) {
            const auto row = sample.baseline->logical_row_by_packed[i];
            const uint64_t starts[]{100, 200, 230};
            const uint64_t ends[]{220, 240, 250};
            records[i].start = starts[row];
            records[i].end = ends[row] + delay;
        }
        sample.finish(api, records.data());
    }
    ASSERT_EQ(observations.size(), 3u);
    EXPECT_EQ(observations[0][0].occupancy_cycles, 120u);
    EXPECT_EQ(observations[0][1].occupancy_cycles, 40u);
    calendar_detail::Shape shape;
    ASSERT_TRUE(calendar_detail::describe(phase.tasks, 2, {}, &shape));
    auto costs = calendar_cohort_costs(phase.tasks, shape, observations);
    EXPECT_EQ(costs[0].occupancy_cycles, 120u);
    EXPECT_EQ(costs[1].occupancy_cycles, 40u);
    uint64_t full = 0, clipped = 0;
    ASSERT_TRUE(evaluate_calendar_protocol(phase, 2, *sample.baseline, costs, calendar_event_costs, &full, true));
    costs[0].occupancy_cycles = 20;
    ASSERT_TRUE(evaluate_calendar_protocol(phase, 2, *sample.baseline, costs, calendar_event_costs, &clipped, true));
    EXPECT_GT(full, clipped);
}

TEST(CalendarGroupBind, EachRankGuardsItsOwnCompleteSamples) {
    using namespace simpler::percounter;
    std::vector<CalendarPhase> phases(1);
    auto &phase = phases.front();
    ASSERT_NO_FATAL_FAILURE(make_fused_exchange(phase, 0));
    phase.tasks.emplace_back().active_mask = 2;
    phase.tasks.back().core_type_index = 1;
    phase.task_ids.push_back(4);
    phase.fanins.push_back({0});
    calendar_phase_detail::bind_fanins(phase);
    std::shared_ptr<const CalendarPlan> cold;
    ASSERT_TRUE(calendar_group::prepare_cold(phase, 1, cold));

    // Both Cube tasks feed a Vector branch. An early start for task 1
    // helps the first sample but delays the long branch of task 0 in the last.
    const std::vector<CalendarRowCost> first{{50000}, {70000}, {100000}, {10000}, {1000}};
    const std::vector<CalendarRowCost> last{{50000}, {70000}, {1000}, {1000}, {150000}};
    CalendarSearch search{phase, 1, cold, true};
    const auto faster = search.select(first, {}, {});
    ASSERT_TRUE(faster && faster != cold);
    uint64_t before = 0, after = 0;
    ASSERT_TRUE(evaluate_calendar_protocol(phase, 1, *cold, last, calendar_event_costs, &before, true));
    ASSERT_TRUE(evaluate_calendar_protocol(phase, 1, *faster, last, calendar_event_costs, &after, true));
    ASSERT_GT(after, before);

    for (bool veto : {false, true}) {
        CalendarPhaseGroup group{};
        group.samples = 3;
        group.attempt = 4;
        std::map<uint64_t, CalendarGroupObservation> batch;
        for (uint64_t i = 1; i <= 3; ++i)
            batch[i].record(veto && i == 3 ? last : first, {});
        auto chosen = calendar_group::train_local(group, phase, 0, 1, cold, std::move(batch));
        ASSERT_TRUE(chosen);
        EXPECT_EQ(calendar_plan_id(*chosen), calendar_plan_id(veto ? *cold : *faster));
    }
}

TEST(CalendarGroupBind, DuplicateReportIsIdempotentAndConflictsInvalidateTheObservation) {
    using namespace simpler::percounter;
    CalendarGroupObservation sample;
    CalendarTiming original{};
    original.start = 1;
    original.end = 101;
    sample.record({{100}}, {original});
    sample.record({{100}}, {original});
    EXPECT_FALSE(sample.conflict);
    auto other = original;
    ++other.start;
    sample.record({{100}}, {other});
    EXPECT_TRUE(sample.conflict);
    sample.record({{100}}, {original});
    EXPECT_TRUE(sample.conflict);
}

TEST(CalendarGroupBind, GraphIdentityRequiresInternedConfigAndPreservesOrderAndBucketZero) {
    using namespace simpler::percounter;
    const std::vector<GraphInvocationInput> calls{{9, 1}, {2, 0}, {8, 1}};
    std::map<int32_t, simpler::hbg::GraphCalendarHint> hints{{9, {4, 0, 13}}, {2, {4, 0, 14}}, {8, {4, 7, 13}}};
    calendar_group::PlanInputs buckets;
    ASSERT_TRUE(buckets.bind_graphs(calls, hints));
    EXPECT_EQ(buckets.graphs, (std::vector<GraphBucketKey>{{13, 0}, {14, 0}, {13, 7}}));
    hints.at(2).config_id = 0;
    EXPECT_FALSE(calendar_group::PlanInputs{}.bind_graphs(calls, hints));
    hints.erase(2);
    EXPECT_FALSE(calendar_group::PlanInputs{}.bind_graphs(calls, hints));
}

// Each rank has a port followed by three invocation phases A/B/A. Include
// unannounced private eviction, so a local hit cannot skip a peer's recheck.
TEST(CalendarGroupBind, RevalidatesCompositionButSamplesOnlyLastMissingInvocation) {
    using namespace simpler::percounter;
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33575, 1, {{1, 7, 1, 0, true, 1}}, true, 1};
    std::array<CalendarCache, 2> caches;
    std::array<std::map<GraphBucketKey, std::shared_ptr<const CalendarPlan>>, 2> retained;
    for (unsigned step = 0; step < 7; ++step) {
        SCOPED_TRACE(step);
        if (step == 6) ASSERT_TRUE(caches[1].controlled_graphs.erase({2, 2}));
        CalendarAttempt attempt(spec, pool);
        ASSERT_TRUE(attempt.reserve());
        auto run = [&](uint32_t rank) {
            auto member = attempt.member(rank);
            CalendarExchange channel(member);
            CalendarPreparedPlan prepared{};
            auto group = channel.descriptor(prepared);
            std::vector<CalendarPhase> phases(4);
            for (size_t i = 0; i < phases.size(); ++i) {
                auto &p = phases[i];
                p.invocation = static_cast<int32_t>(i) - 1;
                p.phase_exit_sync = true;
                p.task_ids = {0};
                p.tasks.resize(1);
                p.tasks[0].active_mask = 2;
                p.tasks[0].core_type_index = 1;
                p.fanins.resize(1);
            }
            phases[0].contract.communication.push_back(
                {0, {{1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish, 0, 1, 1, 1, 3, rank ? 1u : 2u}}}
            );
            ASSERT_TRUE(bind_calendar_contract(phases[0].tasks, phases[0].contract));
            calendar_group::PlanInputs buckets;
            buckets.outer_hash = step == 4 ? 8 : 7;
            const uint64_t b = rank && step >= 2 && step <= 4 ? 9 : 2;
            buckets.graphs = {{1, 1}, {2, b}, {1, 1}};
            std::vector<RangeCalendarInput> inputs;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            Runtime runtime;
            const auto key = calendar_group::snapshot(
                caches[rank], runtime, phases.front().tasks, std::vector<SchedulerTaskMetadata>(1)
            );
            if (step) EXPECT_EQ(key, caches[rank].recent_structure.lock());
            ASSERT_TRUE(
                calendar_group::prepare(
                    group, caches[rank], key, CalendarPgoMode::Default, true, 1, phases, inputs, training, buckets
                )
            );
            channel.report(member);
            EXPECT_EQ(member.gather_bytes != 0, step == 0 || step == 2 || step == 4 || step == 6);
            ASSERT_EQ(inputs.size(), 4U);
            EXPECT_EQ(inputs[1].plan, inputs[3].plan);
            EXPECT_STREQ(inputs[1].status, "REUSE");
            const bool sample[] = {
                step == 0 || step == 4, false, step == 0 || (rank && (step == 2 || step == 6)), step == 0
            };
            for (size_t i = 0; i < 4; ++i) {
                EXPECT_EQ(inputs[i].sample, sample[i]) << i;
                EXPECT_EQ(bool(training[i]), sample[i]) << i;
                if (training[i]) training[i]->record_group_observation({{200}}, {});
                if (i == 1) continue;
                const auto id = i ? buckets.graphs[i - 1] : GraphBucketKey{0, buckets.outer_hash};
                auto &previous = retained[rank][id];
                if (sample[i]) {
                    EXPECT_STREQ(inputs[i].status, "BUILD");
                    if (previous) EXPECT_NE(previous, inputs[i].plan);
                } else if (std::strcmp(inputs[i].status, "TRAIN") != 0) {
                    EXPECT_STREQ(inputs[i].status, "HIT");
                    EXPECT_EQ(previous, inputs[i].plan);
                }
                previous = inputs[i].plan;
            }
            member.bind_template(prepared.version, prepared.identity);
            member.samples = prepared.samples;
            member.flags = prepared.flags;
            attempt.prepared(rank, member);
        };
        auto peer = std::async(std::launch::async, run, 1);
        run(0);
        peer.get();
        ASSERT_TRUE(attempt.committed());
        attempt.retire(true);
    }
}

TEST(CalendarGroupBind, BoundsPartialThreeSampleBatchesAndReleasesEvictedBuckets) {
    using namespace simpler::percounter;
    CalendarStoragePool pool;
    CalendarGroupSpec spec{1, {0, 1}, 33576, 1, {{1, 7, 1, 0, true, 1}}, true, 3};
    std::array<CalendarCache, 2> caches;
    // The peer has no room even for one plan. It must still execute the
    // certified cold table and participate in the next proof exchange.
    caches[0].budget = std::make_shared<CalendarBudget>(32768);
    caches[1].budget = std::make_shared<CalendarBudget>(1);
    std::shared_ptr<const CalendarPlan> pinned;
    for (uint64_t step = 0; step < 100; ++step) {
        CalendarAttempt attempt(spec, pool);
        ASSERT_TRUE(attempt.reserve());
        auto run = [&](uint32_t rank) {
            auto member = attempt.member(rank);
            CalendarExchange channel(member);
            CalendarPreparedPlan prepared{};
            auto group = channel.descriptor(prepared);
            std::vector<CalendarPhase> phases(1);
            ASSERT_NO_FATAL_FAILURE(make_fused_exchange(phases[0], rank));
            calendar_group::PlanInputs buckets;
            buckets.outer_hash = step;
            std::vector<RangeCalendarInput> inputs;
            std::vector<std::shared_ptr<GraphCalendarTraining>> training;
            auto &cache = caches[rank];
            ASSERT_TRUE(
                calendar_group::prepare(
                    group, cache, calendar_group::snapshot(cache, {17}), CalendarPgoMode::Default, true, 1, phases,
                    inputs, training, buckets
                )
            );
            ASSERT_TRUE(inputs[0].plan);
            if (rank) {
                EXPECT_FALSE(inputs[0].cacheable);
                EXPECT_FALSE(training[0]);
                EXPECT_STREQ(inputs[0].status, "BUDGET");
                EXPECT_TRUE(cache.controlled_outer.empty());
            } else {
                if (!step) pinned = inputs[0].plan;
                if (training[0])
                    training[0]->record_group_observation({{20}, {20}, {30}, {50}}, std::vector<CalendarTiming>(4));
                EXPECT_LE(cache.budget->used.load(), cache.budget->limit);
            }
            member.bind_template(prepared.version, prepared.identity);
            member.samples = prepared.samples;
            member.flags = prepared.flags;
            attempt.prepared(rank, member);
        };
        auto peer = std::async(std::launch::async, run, 1);
        run(0);
        peer.get();
        ASSERT_TRUE(attempt.committed());
        attempt.retire(true);
    }
    auto &cache = caches[0];
    ASSERT_GT(cache.controlled_outer.size(), 1U);
    EXPECT_LT(cache.controlled_outer.size(), 100U);
    EXPECT_LE(cache.budget->peak.load(), cache.budget->limit);
    const auto occupied = cache.budget->used.load();
    cache.controlled_outer.clear();
    cache.group_versions.clear();
    EXPECT_LT(cache.budget->used.load(), occupied);
    EXPECT_GT(cache.budget->used.load(), 0U);
    EXPECT_EQ(pinned->rows.size(), 4U);
    pinned.reset();
    EXPECT_EQ(cache.budget->used.load(), 0U);
}

TEST(CalendarGroupBind, TrainingAndHitsPreserveCertifiedPhaseBoundaries) {
    using namespace simpler::percounter;
    for (auto mode : {CalendarPgoMode::Default, CalendarPgoMode::GraphOnly}) {
        const bool graph_only = mode == CalendarPgoMode::GraphOnly;
        CalendarPermit request{};
        request.domain = 33567;
        request.generation = 10;
        request.coordinator = getpid();
        request.size = 2;
        request.requested_samples = 1;
        request.storage_identity = 17;
        std::array<CalendarCache, 2> caches;
        std::array<std::vector<std::shared_ptr<const CalendarPlan>>, 2> winners;
        for (uint64_t attempt : {1u, 2u, 3u}) {
            request.attempt = attempt;
            request.mapping_id = attempt;
            request.previous_plan = attempt - 1;
            request.expected_identity = attempt == 1 ? 0 : 1;
            request.train = attempt == 2;
            CalendarExchange owner(request, true);
            auto run = [&](uint32_t rank) {
                CalendarPermit member = request;
                member.rank = rank;
                CalendarExchange channel(member);
                CalendarPreparedPlan prepared{};
                auto group = channel.descriptor(prepared);
                if (attempt > 1) group.gather = nullptr;
                std::vector<TaskInput> outer(3);
                outer[0].active_mask = 2;
                outer[0].core_type_index = 1;
                outer[1].active_mask = outer[2].active_mask = 1;
                CalendarPort port{1, rank ? CalendarPortRole::Receive : CalendarPortRole::Publish,
                                  0, 1,
                                  1, 1,
                                  3, rank ? 1u : 2u,
                                  0, 1,
                                  0, rank ? 100000u : 0u};
                outer[0].ports = &port;
                outer[0].port_count = 1;
                std::vector<CalendarPhase> phases;
                std::vector<int32_t> locals(outer.size(), -1);
                ASSERT_TRUE(calendar_phase_detail::append_ordinary_phase(outer, {0}, locals, phases, true));
                ASSERT_TRUE(calendar_phase_detail::append_ordinary_phase(outer, {1, 2}, locals, phases, true));
                calendar_group::PlanInputs buckets;
                if (graph_only) {
                    phases[1].invocation = 0;
                    buckets.graphs.push_back({1, 13});
                }
                std::vector<RangeCalendarInput> entries;
                std::vector<std::shared_ptr<GraphCalendarTraining>> training;
                ASSERT_TRUE(
                    calendar_group::prepare(
                        group, caches[rank], calendar_group::snapshot(caches[rank], {13}), mode, true, 1, phases,
                        entries, training, buckets
                    )
                );
                ASSERT_EQ(entries.size(), 2u);
                if (attempt == 1) {
                    ASSERT_EQ(bool(training[0]), !graph_only);
                    EXPECT_EQ(entries[0].sample, !graph_only);
                    ASSERT_TRUE(training[1]);
                    if (training[0]) training[0]->record_group_observation({{100000}}, {});
                    training[1]->record_group_observation({{90000}, {80000}}, {});
                    EXPECT_EQ(prepared.flags, CALENDAR_PLAN_TRAIN_NEXT);
                } else {
                    EXPECT_EQ(prepared.version, 2u);
                    EXPECT_EQ(prepared.flags, 0u);
                    EXPECT_EQ(phases.front().task_ids, (std::vector<uint32_t>{0}));
                    EXPECT_EQ(phases.back().task_ids, (std::vector<uint32_t>{1, 2}));
                    if (attempt == 2) winners[rank] = {entries[0].plan, entries[1].plan};
                    else {
                        EXPECT_EQ(entries[0].plan, winners[rank][0]);
                        EXPECT_EQ(entries[1].plan, winners[rank][1]);
                    }
                }
            };
            auto peer = std::async(std::launch::async, run, 1);
            run(0);
            peer.get();
        }
    }
}
#endif
