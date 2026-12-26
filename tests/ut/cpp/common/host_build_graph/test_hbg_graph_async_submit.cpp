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
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <memory>
#include <cstdint>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <tuple>
#include <vector>

#include "host_build_graph/host/graph_recorder_pool.h"
#include "orchestration_api.h"

namespace {

// The handshakes below wait for an event the peer thread is guaranteed to
// publish, so this bound only decides how long a genuine failure takes to
// report. All of this repo's self-hosted CPU runners share one machine, so it is
// budgeted for a badly loaded host rather than for the expected microseconds.
constexpr std::chrono::seconds kHandshakeTimeout{5};

OrchContext *g_bound_orch_context = nullptr;

extern "C" OrchContext *framework_current_orch_context(void) { return g_bound_orch_context; }
extern "C" void framework_bind_orch_context(OrchContext *ctx) { g_bound_orch_context = ctx; }

// One recording's formal parameters and the tensor storage its TensorRefs point at.
// The two travel together because gen_scalar_params_from_args resolves against storage
// this object owns, the way an entry's GraphBoundary does.
struct FakeBoundary {
    std::array<simpler::hbg::Tensor, GRAPH_MAX_TENSOR_ARGS> tensors{};
    GraphTaskArgs params;
};

struct FakeRuntime {
    const OrchOps *ops;
    std::mutex mutex;
    std::condition_variable cv;
    bool record_entered{false};
    bool later_submit_entered{false};
    bool overlapped{false};
    bool record_every_begin{false};
    bool gate_four_prepares{false};
    int four_prepare_overlaps{0};
    int prepare_overlaps{0};
    int begin_calls{0};
    std::optional<simpler::hbg::GraphCalendarHint> begin_calendar_hint;
    uint32_t begin_explicit_dep_count{0};
    TaskId begin_first_explicit_dep{TaskId::invalid()};
    int prepare_calls{0};
    int config_body_calls{0};
    int end_calls{0};
    // A recorded body reports a fatal on the recorder thread while the bind thread
    // reads it, which is what the runtime's own fatal_code is atomic for.
    std::atomic<bool> fatal{false};
    // The code the last report_fatal carried, so a case can tell which refusal fired
    // rather than only that one did. Atomic for the same reason `fatal` is.
    std::atomic<int32_t> fatal_code{0};
    std::atomic<int> report_fatal_calls{0};
    // graph_end's view of the fatal at the moment it ran, so a test can tell "end
    // was reached after the body latched" from "end was reached at all".
    bool end_saw_fatal{false};
    std::atomic<int> abort_calls{0};
    const void *abort_handle{nullptr};
    // Written from a recorder worker (the recorded body calls rt_graph_commit) and from
    // the main thread, so it cannot be a plain int.
    std::atomic<int> commit_calls{0};
    int scope_begin_calls{0};
    int scope_end_calls{0};
    std::thread::id record_thread;
    std::thread::id prepare_thread;
    std::thread::id submit_thread;

    // What graph_prepare actually received, so the parameter list the body resolves
    // against can be compared against the boundary the caller passed.
    bool prepare_saw_args{false};
    const void *prepare_handle{nullptr};
    int32_t recorded_tensor_count{-1};
    int32_t recorded_scalar_count{-1};
    uint64_t recorded_tensor_addr{0};
    uint64_t recorded_tensor_size{0};
    uint32_t recorded_ndims{0};
    uint64_t recorded_scalar{0};
    TensorArgType recorded_tag{};
    const void *recorded_args_object{nullptr};
    const void *recorded_tensor_storage{nullptr};

    // Stands in for the in-flight entry's own copy of the formal parameters: the real
    // graph_begin builds one per entry and hands it out through GraphScopeResult, and the
    // recorded body reads that rather than the caller's arguments. One per recording, so
    // a queued body still reads what its own begin built after a later begin has run.
    // The storage is owned by the test, not by this struct, which is what keeps
    // FakeRuntime standard-layout so the offsetof guards below stay well-defined.
    FakeBoundary *boundaries{nullptr};
    int32_t boundary_capacity{0};
};

static_assert(offsetof(FakeRuntime, ops) == 0);

FakeRuntime *as_fake(OrchContext *ctx) { return reinterpret_cast<FakeRuntime *>(ctx); }

bool fake_is_fatal(OrchContext *ctx) { return as_fake(ctx)->fatal.load(std::memory_order_acquire); }

// What a refusal latches. The real runtime's report_fatal also logs; a case here only
// needs the code, which is what tells a boundary refusal apart from any other fatal.
void fake_report_fatal(OrchContext *ctx, int32_t error_code, const char * /*func*/, const char * /*fmt*/, ...) {
    FakeRuntime &fake = *as_fake(ctx);
    fake.fatal_code.store(error_code, std::memory_order_release);
    fake.report_fatal_calls.fetch_add(1, std::memory_order_acq_rel);
    fake.fatal.store(true, std::memory_order_release);
}

GraphScopeResult fake_graph_begin(
    OrchContext *ctx, uint64_t, const GraphTaskArgs &args,
    const std::optional<simpler::hbg::GraphCalendarHint> &calendar_hint, simpler::hbg::ResourcePredecessors
) {
    FakeRuntime &fake = *as_fake(ctx);
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.begin_calls++;
    fake.begin_calendar_hint = calendar_hint;
    fake.begin_explicit_dep_count = args.explicit_dep_count();
    fake.begin_first_explicit_dep = args.explicit_dep_count() == 0 ? TaskId::invalid() : args.explicit_dep(0);
    GraphScopeResult result;
    result.task_id = TaskId::make_global(fake.begin_calls);
    result.has_error = false;
    result.recording = fake.record_every_begin || fake.begin_calls == 1;
    if (result.recording) {
        // Each recording resolves against its own list, so a body queued by an earlier
        // begin is unaffected by a later one -- as with an entry's own GraphBoundary.
        // A non-void return rules out ASSERT_, and EXPECT_ would record the failure and
        // then index past the array anyway, so a test owning too few boundaries reports
        // no recording instead.
        if (fake.begin_calls > fake.boundary_capacity) {
            ADD_FAILURE() << "test must own one boundary per recording";
            result.recording = false;
            return result;
        }
        FakeBoundary &boundary = fake.boundaries[fake.begin_calls - 1];
        // Deep-copy the parameters the way graph_begin does: tensors first, so the
        // TensorRefs that follow point at storage this object owns, then resolved values.
        boundary.params.reset();
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            boundary.tensors[static_cast<size_t>(i)] = args.tensor(i).ref();
        }
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            boundary.params.add_input(boundary.tensors[static_cast<size_t>(i)]);
        }
        boundary.params.gen_scalar_params_from_args(args);
        // The handle the recording thread must hand back to graph_prepare, and the
        // parameters the recorded body reads.
        result.recording_handle = &fake;
        result.params = &boundary.params;
    }
    if (!result.recording) {
        fake.later_submit_entered = true;
        fake.cv.notify_all();
    }
    return result;
}

bool fake_graph_prepare(OrchContext *ctx, void *recording_handle, const GraphTaskArgs &args) {
    FakeRuntime &fake = *as_fake(ctx);
    std::unique_lock<std::mutex> lock(fake.mutex);
    fake.prepare_calls++;
    fake.prepare_handle = recording_handle;
    fake.prepare_thread = std::this_thread::get_id();
    fake.prepare_saw_args = true;
    fake.recorded_tensor_count = args.tensor_count();
    fake.recorded_scalar_count = args.scalar_count();
    fake.recorded_args_object = &args;
    if (args.tensor_count() > 0) {
        const simpler::hbg::Tensor &tensor = args.tensor(0).ref();
        fake.recorded_tensor_addr = tensor.buffer.addr;
        fake.recorded_tensor_size = tensor.buffer.size;
        fake.recorded_ndims = tensor.ndims;
        fake.recorded_tag = args.tag(0);
        fake.recorded_tensor_storage = &tensor;
    }
    if (args.scalar_count() > 0) {
        // pack_scalars, not scalar<uint64_t>(0): this records what the boundary holds, and a
        // boundary parameter is usually dynamic — reading one as a value is the freeze that
        // Arg::scalar<T> refuses.
        std::vector<uint64_t> packed(static_cast<size_t>(args.scalar_count()));
        args.pack_scalars(packed.data());
        fake.recorded_scalar = packed[0];
    }
    if (fake.gate_four_prepares) {
        fake.cv.notify_all();
        const bool all_prepared = fake.cv.wait_for(lock, kHandshakeTimeout, [&] {
            return fake.prepare_calls == 4;
        });
        if (all_prepared) fake.four_prepare_overlaps++;
        return true;
    }
    // The hash-keyed outer shell is enough for the caller to continue. Hold
    // prepare until the later same-hash submission proves that start() did not
    // retain the old worker-ready handshake.
    const bool saw_later_submit = fake.cv.wait_for(lock, kHandshakeTimeout, [&] {
        return fake.later_submit_entered;
    });
    if (saw_later_submit) fake.prepare_overlaps++;
    return true;
}

void fake_graph_abort(OrchContext *ctx, void *recording_handle) {
    FakeRuntime &fake = *as_fake(ctx);
    fake.abort_handle = recording_handle;
    fake.abort_calls.fetch_add(1, std::memory_order_acq_rel);
}

bool fake_graph_end(OrchContext *ctx) {
    FakeRuntime &fake = *as_fake(ctx);
    std::lock_guard<std::mutex> lock(fake.mutex);
    fake.end_calls++;
    fake.submit_thread = std::this_thread::get_id();
    // Mirrors the real graph_end's contract: on a fatal it retires the entry itself
    // and reports that no Graph was published.
    fake.end_saw_fatal = fake.fatal.load(std::memory_order_acquire);
    return !fake.end_saw_fatal;
}

void fake_graph_commit(OrchContext *ctx) { as_fake(ctx)->commit_calls++; }

void fake_scope_begin(OrchContext *ctx, ScopeMode) { as_fake(ctx)->scope_begin_calls++; }

void fake_scope_end(OrchContext *ctx) { as_fake(ctx)->scope_end_calls++; }

// The pool is the runtime's now, so rt_graph_submit reaches it through these two rather
// than through a static in the orchestration header. Wiring them to the same process-wide
// pool the runtime uses is what keeps this test exercising the asynchronous path -- with
// them null, rt_graph_submit correctly falls back to recording inline and the test would
// be asserting the fallback instead.
// This test's own pool, not the runtime's: the point is the pool's behaviour, and a
// file-local instance keeps the test from linking the runtime translation unit that owns
// the process-wide one.
GraphAsyncRecordingState &test_pool() {
    static GraphAsyncRecordingState pool;
    return pool;
}

bool fake_graph_record_start(OrchContext *ctx, const GraphTaskArgs &args, void *job) {
    auto *record = static_cast<std::function<void(const GraphTaskArgs &)> *>(job);
    return test_pool().start(args, std::move(*record), ctx);
}

void fake_graph_record_wait(OrchContext *ctx) { test_pool().wait(ctx); }

const OrchOps kFakeOps = {
    .scope_begin = fake_scope_begin,
    .scope_end = fake_scope_end,
    .is_fatal = fake_is_fatal,
    .report_fatal = fake_report_fatal,
    .graph_begin = fake_graph_begin,
    .graph_prepare = fake_graph_prepare,
    .graph_abort = fake_graph_abort,
    .graph_end = fake_graph_end,
    .graph_commit = fake_graph_commit,
    .graph_record_start = fake_graph_record_start,
    .graph_record_wait = fake_graph_record_wait,
};

}  // namespace

TEST(HbgGraphAsyncSubmit, AllocationForwardsAllOutputsInOrderAndRejectsOverflow) {
    OrchOps ops = kFakeOps;
    ops.alloc_tensors = [](OrchContext *, const CoreTaskArgs &args) {
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            EXPECT_EQ(args.tag(i), TensorArgType::OUTPUT);
            EXPECT_EQ(args.tensor(i).create_info().shapes[0], static_cast<uint32_t>(i + 1));
        }
        TaskOutputTensors outputs;
        outputs.set_task_id(TaskId::make_global(args.tensor_count()));
        return outputs;
    };
    FakeRuntime fake{};
    fake.ops = &ops;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    std::array<TensorCreateInfo, MAX_TENSOR_ARGS + 1> infos;
    for (uint32_t i = 0; i < infos.size(); ++i) {
        const uint32_t shape[] = {i + 1};
        infos[i] = TensorCreateInfo(shape, 1);
    }
    EXPECT_EQ(alloc_tensors(infos[0], infos[1]).task_id(), TaskId::make_global(2));
    EXPECT_EQ(
        alloc_tensors(static_cast<const TensorCreateInfo *>(infos.data()), uint32_t{3}).task_id(),
        TaskId::make_global(3)
    );
    const auto accepted = std::apply(
        [](const auto &...outputs) {
            return alloc_tensors(outputs...);
        },
        infos
    );
    EXPECT_EQ(accepted.task_id(), TaskId::make_global(MAX_TENSOR_ARGS + 1));
    const std::vector<TensorCreateInfo> wide(simpler::hbg::KERNEL_TENSOR_LIMIT + 1, infos[0]);
    const auto rejected = alloc_tensors(wide.data(), static_cast<uint32_t>(wide.size()));
    framework_bind_orch_context(nullptr);
    EXPECT_FALSE(rejected.task_id().is_valid());
    EXPECT_EQ(fake.report_fatal_calls, 1);
    EXPECT_EQ(fake.fatal_code, SIMPLER_ERROR_INVALID_ARGS);
}

TEST(HbgGraphAsyncSubmit, PrewarmedRecorderPoolGrowsPastThePrewarmedCount) {
    // One more than the prewarmed count, so the pool must create a worker for
    // the last job rather than queue it behind a busy one.
    constexpr int kGraphCount = 9;
    GraphAsyncRecordingState pool;
    ASSERT_TRUE(pool.prewarm());
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    int entered = 0;
    bool release = false;
    std::set<std::thread::id> worker_ids;
    GraphTaskArgs empty_args;

    for (int i = 0; i < kGraphCount; ++i) {
        ASSERT_TRUE(pool.start(empty_args, [&](const GraphTaskArgs &) {
            std::unique_lock<std::mutex> lock(gate_mutex);
            worker_ids.insert(std::this_thread::get_id());
            entered++;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&]() {
                return release;
            });
        }));
    }

    bool all_entered = false;
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        all_entered = gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return entered == kGraphCount;
        });
        release = true;
    }
    gate_cv.notify_all();
    pool.wait();

    EXPECT_TRUE(all_entered) << "every Graph recording must start before any one of them finishes";
    EXPECT_EQ(worker_ids.size(), static_cast<size_t>(kGraphCount))
        << "a concurrent miss past the prewarmed count must grow the pool instead of queueing";
}

TEST(HbgGraphAsyncSubmit, OwnerWaitIncludesClosureDestructionAcrossReuse) {
    GraphAsyncRecordingState pool;
    GraphTaskArgs args;
    int owner = 0;
    struct Capture {
        explicit Capture(std::shared_future<void> release) :
            released(std::move(release)) {}
        ~Capture() {
            destroying.set_value();
            EXPECT_EQ(released.wait_for(kHandshakeTimeout), std::future_status::ready);
        }
        std::promise<void> destroying;
        std::shared_future<void> released;
    };
    for (int round = 0; round < 2; ++round) {
        SCOPED_TRACE(round);
        std::promise<void> release;
        auto capture = std::make_shared<Capture>(release.get_future().share());
        auto destroying = capture->destroying.get_future();
        const bool queued = pool.start(args, [capture = std::move(capture)](const GraphTaskArgs &) {}, &owner);
        EXPECT_TRUE(queued);
        EXPECT_EQ(destroying.wait_for(kHandshakeTimeout), std::future_status::ready);
        std::promise<void> wait_entered;
        auto waiting = std::async(std::launch::async, [&]() {
            wait_entered.set_value();
            pool.wait(&owner);
        });
        EXPECT_EQ(wait_entered.get_future().wait_for(kHandshakeTimeout), std::future_status::ready);
        const auto status = waiting.wait_for(std::chrono::milliseconds(100));
        release.set_value();
        waiting.get();
        EXPECT_EQ(status, std::future_status::timeout);
    }
}

TEST(HbgGraphAsyncSubmit, OwnerWaitCountsQueuedJobsAndExcludesRejectedJobs) {
    GraphAsyncRecordingState pool;
    GraphTaskArgs args;
    int running_owner = 0, queued_owner = 0, rejected_owner = 0;
    std::promise<void> release;
    auto released = release.get_future().share();
    std::array<std::promise<void>, MAX_RECORDED_GRAPHS_PER_RUN> entered;
    std::atomic<size_t> completed{0};
    for (auto &signal : entered) {
        EXPECT_TRUE(pool.start(
            args,
            [&signal, &released](const GraphTaskArgs &) {
                signal.set_value();
                released.wait();
            },
            &running_owner
        ));
    }
    for (auto &signal : entered) {
        EXPECT_EQ(signal.get_future().wait_for(kHandshakeTimeout), std::future_status::ready);
    }
    for (size_t i = 0; i < MAX_RECORDED_GRAPHS_PER_RUN; ++i) {
        EXPECT_TRUE(pool.start(
            args,
            [&](const GraphTaskArgs &) {
                pool.wait(&queued_owner);
                ++completed;
            },
            &queued_owner
        ));
    }
    EXPECT_FALSE(pool.start(args, [](const GraphTaskArgs &) {}, &rejected_owner));
    auto rejected_wait = std::async(std::launch::async, [&]() {
        pool.wait(&rejected_owner);
    });
    std::promise<void> queued_wait_entered;
    auto queued_wait = std::async(std::launch::async, [&]() {
        queued_wait_entered.set_value();
        pool.wait(&queued_owner);
    });
    const auto rejected_status = rejected_wait.wait_for(kHandshakeTimeout);
    EXPECT_EQ(queued_wait_entered.get_future().wait_for(kHandshakeTimeout), std::future_status::ready);
    const auto queued_status = queued_wait.wait_for(std::chrono::milliseconds(100));
    release.set_value();
    rejected_wait.get();
    queued_wait.get();
    pool.wait(&running_owner);
    EXPECT_EQ(rejected_status, std::future_status::ready);
    EXPECT_EQ(queued_status, std::future_status::timeout);
    EXPECT_EQ(completed.load(), MAX_RECORDED_GRAPHS_PER_RUN);
}

TEST(HbgGraphAsyncSubmit, FourDistinctGraphMissesDoNotInsertAnIntermediateCommit) {
    std::array<FakeBoundary, 4> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    fake.record_every_begin = true;
    fake.gate_four_prepares = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));

    uint32_t storage[4]{};
    uint32_t shape[] = {4};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    GraphTaskArgs args;
    args.add_input(boundary);

    int body_calls = 0;
    for (uint64_t graph_key = 0x1800; graph_key < 0x1804; ++graph_key) {
        ScopeGuard scope;
        const GraphSubmitResult result = rt_submit_graph_impl(graph_key, args, [&](const GraphTaskArgs &) {
            std::lock_guard<std::mutex> lock(fake.mutex);
            body_calls++;
        });
        EXPECT_TRUE(result.recording);
    }
    rt_graph_commit();
    framework_bind_orch_context(nullptr);

    EXPECT_EQ(fake.begin_calls, 4);
    EXPECT_EQ(fake.prepare_calls, 4);
    EXPECT_EQ(fake.four_prepare_overlaps, 4) << "all four recorders must enter before commit waits for any Graph";
    EXPECT_EQ(fake.end_calls, 4);
    EXPECT_EQ(fake.commit_calls, 1) << "only the explicit final commit may wait for the recorder pool";
    EXPECT_EQ(body_calls, 4);
}

TEST(HbgGraphAsyncSubmit, WorkerRecordsWhileMainSubmitsLaterGraphs) {
    std::array<FakeBoundary, 4> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));

    uint32_t storage[4]{};
    uint32_t shape[] = {4};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    GraphTaskArgs args;
    args.add_input(boundary);

    int body_calls = 0;
    const std::thread::id caller = std::this_thread::get_id();
    GraphSubmitResult first;
    {
        ScopeGuard scope;
        first = rt_submit_graph_impl(0x1715, args, [&](const GraphTaskArgs &) {
            // An explicit commit reached from a Graph body must not make the
            // recorder wait for its own in-flight job.
            rt_graph_commit();
            std::unique_lock<std::mutex> lock(fake.mutex);
            body_calls++;
            fake.record_entered = true;
            fake.record_thread = std::this_thread::get_id();
            fake.cv.notify_all();
            const bool saw_later_submit = fake.cv.wait_for(lock, kHandshakeTimeout, [&] {
                return fake.later_submit_entered;
            });
            fake.overlapped |= saw_later_submit;
        });
    }
    GraphSubmitResult second;
    {
        ScopeGuard scope;
        second = rt_submit_graph_impl(0x1715, args, [&](const GraphTaskArgs &) {
            ADD_FAILURE() << "a later submission for an in-flight Graph must not execute the body";
        });
    }
    rt_graph_commit();

    {
        std::lock_guard<std::mutex> lock(fake.mutex);
        fake.begin_calls = 0;
        fake.record_entered = false;
        fake.later_submit_entered = false;
        fake.overlapped = false;
    }
    {
        ScopeGuard scope;
        first = rt_submit_graph_impl(0x1715, args, [&](const GraphTaskArgs &) {
            rt_graph_commit();
            std::unique_lock<std::mutex> lock(fake.mutex);
            body_calls++;
            fake.record_entered = true;
            fake.record_thread = std::this_thread::get_id();
            fake.cv.notify_all();
            const bool saw_later_submit = fake.cv.wait_for(lock, kHandshakeTimeout, [&] {
                return fake.later_submit_entered;
            });
            fake.overlapped |= saw_later_submit;
        });
    }
    {
        ScopeGuard scope;
        second = rt_submit_graph_impl(0x1715, args, [&](const GraphTaskArgs &) {
            ADD_FAILURE() << "a later submission for an in-flight Graph must not execute the body";
        });
    }
    rt_graph_commit();

    framework_bind_orch_context(nullptr);
    EXPECT_TRUE(first.recording);
    EXPECT_FALSE(second.recording);
    EXPECT_EQ(fake.begin_calls, 2);
    EXPECT_EQ(body_calls, 2);
    EXPECT_EQ(fake.prepare_calls, 2);
    EXPECT_EQ(fake.prepare_overlaps, 2) << "main-thread Graph submission must not wait for worker graph_prepare";
    EXPECT_EQ(fake.prepare_handle, &fake) << "the recording thread must bind through the handle graph_begin returned";
    EXPECT_EQ(fake.end_calls, 2);
    EXPECT_EQ(fake.commit_calls, 4);
    EXPECT_EQ(fake.scope_begin_calls, 4);
    EXPECT_EQ(fake.scope_end_calls, 4);
    EXPECT_TRUE(fake.overlapped);
    EXPECT_NE(fake.record_thread, caller);
    EXPECT_EQ(fake.prepare_thread, fake.record_thread);
    EXPECT_EQ(fake.submit_thread, fake.record_thread);
}

// The recorded body runs on the worker after the caller's frame is free to end,
// so it must read a boundary the worker owns. GraphOwnedArgs is that copy; this
// pins both halves of its contract — the values survive, and the storage they
// live in is not the caller's.
TEST(HbgGraphAsyncSubmit, RecordingReadsAnOwnedCopyOfTheBoundary) {
    std::array<FakeBoundary, 4> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));

    uint32_t storage[8]{};
    uint32_t shape[] = {8};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    constexpr uint64_t kScalar = 0x5eed1715ULL;
    GraphTaskArgs args;
    args.add_input(boundary);
    args.add_scalar(kScalar);

    const void *caller_args_object = &args;
    const void *caller_tensor_storage = &args.tensor(0).ref();

    // This case is about the copy, not the overlap: release the gate that
    // fake_graph_prepare waits on so it returns immediately instead of sitting
    // out the handshake timeout no later submission is going to satisfy.
    fake.later_submit_entered = true;

    {
        ScopeGuard scope;
        (void)rt_submit_graph_impl(0x1719, args, [](const GraphTaskArgs &) {});
    }
    rt_graph_commit();
    framework_bind_orch_context(nullptr);

    ASSERT_TRUE(fake.prepare_saw_args);
    EXPECT_EQ(fake.recorded_tensor_count, args.tensor_count());
    EXPECT_EQ(fake.recorded_scalar_count, args.scalar_count());
    EXPECT_EQ(fake.recorded_tensor_addr, boundary.buffer.addr);
    EXPECT_EQ(fake.recorded_tensor_size, boundary.buffer.size);
    EXPECT_EQ(fake.recorded_ndims, boundary.ndims);
    EXPECT_EQ(fake.recorded_tag, TensorArgType::INPUT);
    EXPECT_EQ(fake.recorded_scalar, kScalar);

    EXPECT_NE(fake.recorded_args_object, caller_args_object) << "the worker must not read the caller's GraphTaskArgs";
    EXPECT_NE(fake.recorded_tensor_storage, caller_tensor_storage)
        << "the worker must not read simpler::hbg::Tensor storage the caller owns";
}

// A fatal reported inside a recorded body has to reach graph_end. graph_end is the
// only thing that transitions the in-flight entry out of RECORDING, and
// graph_commit's drain blocks on recording_cv until every entry has — with no
// timeout, on the bind thread. rt_graph_end used to short-circuit on is_fatal() and
// report success, which skipped the retire and hung that drain.
//
// The same case pins the other half: the wrapper must NOT follow a declined end with
// an abort. graph_end retires the entry it bound on every path that has one, so a
// caller-side abort is always a second one — and graph_commit frees a drained entry
// after releasing recording_mutex, so the second abort has nothing left to
// synchronize against and writes to freed memory.
//
// Neither half is reachable from a test that calls OrchestratorState::graph_end()
// directly: both live in the wrapper, which is why this case is here and not with the
// orchestrator's own graph tests.
TEST(HbgGraphAsyncSubmit, AFatalInsideARecordedBodyReachesGraphEndAndAbortsNothing) {
    std::array<FakeBoundary, 4> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));

    uint32_t storage[4]{};
    uint32_t shape[] = {4};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    GraphTaskArgs args;
    args.add_input(boundary);

    // No later submission to overlap with, so release the handshake gate rather than
    // letting fake_graph_prepare sit out a timeout nothing will satisfy.
    fake.later_submit_entered = true;

    int body_calls = 0;
    {
        ScopeGuard scope;
        (void)rt_submit_graph_impl(0x1722, args, [&](const GraphTaskArgs &) {
            body_calls++;
            // Stands in for the body's own rt_report_fatal: from the wrapper's side a
            // fatal is just is_fatal() turning true partway through the pass.
            fake.fatal.store(true, std::memory_order_release);
        });
    }
    // Drains the recorder pool through the ops table, as orchestration completion does.
    rt_graph_commit();
    framework_bind_orch_context(nullptr);

    EXPECT_EQ(body_calls, 1);
    EXPECT_EQ(fake.end_calls, 1) << "a fatal must not stop the recording pass from reaching graph_end";
    EXPECT_TRUE(fake.end_saw_fatal) << "graph_end has to observe the fatal — it is the retire point";
    EXPECT_EQ(fake.abort_calls.load(std::memory_order_acquire), 0)
        << "graph_end retires its own entry, so a caller-side abort would be a second one racing graph_commit's free";
}

namespace {

struct SubmitConfig : simpler::hbg::ConfigBase {
    explicit SubmitConfig(int v) :
        variant(v) {}

    int variant;

    uint64_t hash() const { return simpler::hbg::config_hash(variant); }
    bool operator==(const SubmitConfig &other) const { return variant == other.variant; }
};

void config_graph_body(const GraphTaskArgs & /*args*/, const SubmitConfig & /*config*/) {}
void default_graph_body(const GraphTaskArgs & /*args*/) {}

struct RecordingConfig : SubmitConfig {
    explicit RecordingConfig(int value) :
        SubmitConfig(value) {}
    RecordingConfig(const RecordingConfig &other) :
        SubmitConfig(other) {
        if (other.reject_copy || (other.reject_prepared_copy && as_fake(current_orch_context())->prepare_calls != 0)) {
            throw std::runtime_error("recording Config copy");
        }
    }
    bool operator==(const RecordingConfig &other) const { return variant == other.variant; }
    uint64_t hash() const { return SubmitConfig::hash(); }
    bool reject_copy{false};
    bool reject_prepared_copy{false};
    mutable bool cache_ready{false};
};

void read_recording_config(const GraphTaskArgs &, const RecordingConfig &config) {
    EXPECT_EQ(config.variant, 9);
    config.cache_ready = true;
    as_fake(current_orch_context())->config_body_calls++;
}

bool reject_after_taking_job(OrchContext *, const GraphTaskArgs &, void *job) {
    auto &record = *static_cast<std::function<void(const GraphTaskArgs &)> *>(job);
    auto discarded = std::move(record);
    EXPECT_TRUE(discarded);
    return false;
}

}  // namespace

TEST(HbgGraphAsyncSubmit, AHitNeedsNoRecordingCopyAndTheWorkerOwnsItsConfig) {
    FakeBoundary boundary;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = &boundary;
    fake.boundary_capacity = 1;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    GraphTaskArgs args;
    RecordingConfig config{9};
    {
        ScopeGuard scope;
        const auto first = rt_submit_configured_graph(0x9011, read_recording_config, args, config, std::nullopt);
        EXPECT_TRUE(first.recording);
        config.variant = 10;
        RecordingConfig same{9};
        same.reject_copy = true;
        EXPECT_NO_THROW({
            auto hit = rt_submit_configured_graph(0x9011, read_recording_config, args, same, std::nullopt);
            EXPECT_FALSE(hit.recording);
            EXPECT_FALSE(hit.has_error);
        });
    }
    rt_graph_commit();
    EXPECT_EQ(fake.prepare_overlaps, 1);
    EXPECT_EQ(fake.config_body_calls, 1);
    EXPECT_FALSE(config.cache_ready);
    EXPECT_EQ(fake.end_calls, 1);
    framework_finish_orch();
    framework_bind_orch_context(nullptr);
}

TEST(HbgGraphAsyncSubmit, InlineRecordingOwnsItsConfig) {
    for (bool reject : {false, true}) {
        SCOPED_TRACE(reject);
        OrchOps ops = kFakeOps;
        ops.graph_record_start = reject ? reject_after_taking_job : nullptr;
        FakeBoundary boundary;
        FakeRuntime fake{};
        fake.ops = &ops;
        fake.boundaries = &boundary;
        fake.boundary_capacity = 1;
        fake.later_submit_entered = true;  // Inline prepare cannot wait for a later submission.
        framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
        GraphTaskArgs args;
        RecordingConfig config{9};
        const auto result = rt_submit_configured_graph(0x9013, read_recording_config, args, config, std::nullopt);
        EXPECT_TRUE(result.recording);
        EXPECT_FALSE(result.has_error);
        EXPECT_FALSE(config.cache_ready);
        EXPECT_EQ(fake.prepare_calls, 1);
        EXPECT_EQ(fake.config_body_calls, 1);
        EXPECT_EQ(fake.end_calls, 1);
        EXPECT_EQ(fake.abort_calls.load(), 0);
        framework_finish_orch();
        framework_bind_orch_context(nullptr);
    }
}

TEST(HbgGraphAsyncSubmit, ThrowingInlineConfigCopyAbortsThePreparedRecording) {
    OrchOps ops = kFakeOps;
    ops.graph_record_start = reject_after_taking_job;
    FakeBoundary boundary;
    FakeRuntime fake{};
    fake.ops = &ops;
    fake.boundaries = &boundary;
    fake.boundary_capacity = 1;
    fake.later_submit_entered = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    GraphTaskArgs args;
    RecordingConfig config{9};
    config.reject_prepared_copy = true;
    EXPECT_THROW(
        rt_submit_configured_graph(0x9014, read_recording_config, args, config, std::nullopt), std::runtime_error
    );
    EXPECT_EQ(fake.prepare_calls, 1);
    EXPECT_EQ(fake.config_body_calls, 0);
    EXPECT_EQ(fake.end_calls, 0);
    EXPECT_EQ(fake.abort_calls.load(), 1);
    EXPECT_EQ(fake.abort_handle, &fake);
    framework_finish_orch();
    framework_bind_orch_context(nullptr);
}

TEST(HbgGraphAsyncSubmit, ThrowingJobCaptureAbortsTheAdmittedRecording) {
    FakeBoundary boundary;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = &boundary;
    fake.boundary_capacity = 1;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    GraphTaskArgs args;
    RecordingConfig config{9};
    const auto key = simpler::hbg::retain_config(0x9012, config);
    config.reject_copy = true;
    EXPECT_THROW(rt_submit_graph_impl(key, args, read_recording_config, std::nullopt, {}, config), std::runtime_error);
    EXPECT_EQ(fake.abort_calls.load(), 1);
    EXPECT_EQ(fake.abort_handle, &fake);
    EXPECT_EQ(fake.prepare_calls, 0);
    framework_finish_orch();
    framework_bind_orch_context(nullptr);
}

// Submitting with a Config retains it, and framework_finish_orch releases it. Those two
// together are what keeps the registry covering the same window as the host's Graph
// cache, which lives and dies inside one bind.
TEST(HbgGraphAsyncSubmit, SubmittingWithAConfigRetainsItUntilTheBindFinishes) {
    std::array<FakeBoundary, 4> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    fake.record_every_begin = true;
    // This case is about the registry, not the handshake: let fake_graph_prepare return
    // without waiting for a later submission that never comes.
    fake.later_submit_entered = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();

    uint32_t storage[8]{};
    uint32_t shape[] = {8};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    GraphTaskArgs args;
    args.add_input(boundary);

    {
        ScopeGuard scope;
        const uint64_t first_key =
            simpler::hbg::retain_config(rt_graph_function_id(&config_graph_body), SubmitConfig{1});
        (void)rt_submit_graph_impl(first_key, args, [](const GraphTaskArgs &record_args) {
            config_graph_body(record_args, SubmitConfig{1});
        });
        EXPECT_EQ(simpler::hbg::config_registry().size(), 1u) << "a submitted Config must be retained for the bind";

        // A second Graph with a different Config is a different key, so it takes its own
        // entry rather than being compared against the first.
        const uint64_t second_key =
            simpler::hbg::retain_config(rt_graph_function_id(&config_graph_body), SubmitConfig{2});
        (void)rt_submit_graph_impl(second_key, args, [](const GraphTaskArgs &record_args) {
            config_graph_body(record_args, SubmitConfig{2});
        });
        EXPECT_EQ(simpler::hbg::config_registry().size(), 2u);
    }
    rt_graph_commit();

    framework_finish_orch();
    EXPECT_TRUE(simpler::hbg::config_registry().empty()) << "the bind's teardown must release every retained Config";

    framework_bind_orch_context(nullptr);
}

// The two refusals a caller can trigger at this entry, exercised through the public
// wrapper rather than through the host layer below it.
//
// Going through rt_submit_graph is the whole point. The host-layer cases reach
// graph_begin directly, so they cannot see an entry-side guard at all -- and an entry
// that asserted instead of reporting would throw here in a debug build, which is the
// build cpput runs, while a release build reported the fatal. A refusal has to arrive
// the same way in both.
TEST(HbgGraphAsyncSubmit, ABoundaryCarryingAConstructionErrorIsRefusedAtTheEntry) {
    std::array<FakeBoundary, 2> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    fake.later_submit_entered = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();

    uint32_t storage[8]{};
    uint32_t shape[] = {8};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);

    // Past the scalar cap, which records the error rather than raising the count.
    GraphTaskArgs args;
    args.add_input(boundary);
    for (int32_t i = 0; i <= GRAPH_MAX_SCALAR_ARGS; ++i) {
        args.add_scalar(uint64_t{1});
    }
    ASSERT_TRUE(args.has_error());

    bool body_ran = false;
    GraphSubmitResult result{};
    {
        ScopeGuard scope;
        result = rt_submit_graph_impl(0x1740, args, [&](const GraphTaskArgs &) {
            body_ran = true;
        });
    }

    EXPECT_TRUE(result.has_error);
    EXPECT_FALSE(body_ran) << "a refused boundary records nothing";
    EXPECT_EQ(fake.fatal_code.load(), SIMPLER_ERROR_INVALID_ARGS);
    EXPECT_EQ(fake.begin_calls, 0) << "the entry refuses before it reaches graph_begin";

    framework_bind_orch_context(nullptr);
}

TEST(HbgGraphAsyncSubmit, ABoundaryPredecessorReachesAdmissionAndStaysOutsideRecording) {
    std::array<FakeBoundary, 2> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    fake.later_submit_entered = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();

    uint32_t storage[8]{};
    uint32_t shape[] = {8};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);

    // The outer predecessor is admission data, never a recorded-local task id.
    const std::array<TaskId, 1> deps{TaskId::make_global(3)};
    GraphTaskArgs args;
    args.add_input(boundary);
    args.set_dependencies(deps.data(), static_cast<uint32_t>(deps.size()));
    ASSERT_FALSE(args.has_error());
    ASSERT_EQ(args.explicit_dep_count(), 1U);
    ASSERT_TRUE(rt_graph_args_cacheable(args)) << "valid tensors and invocation predecessors are cacheable";

    bool body_ran = false;
    GraphSubmitResult result{};
    {
        ScopeGuard scope;
        result = rt_submit_graph_impl(0x1741, args, [&](const GraphTaskArgs &) {
            body_ran = true;
        });
        // Admission is asynchronous. Join the recorder through the same public
        // barrier an orchestration completion uses before inspecting its writes.
        rt_graph_commit();
    }

    EXPECT_FALSE(result.has_error);
    EXPECT_EQ(result.task_id, TaskId::make_global(1));
    EXPECT_TRUE(body_ran);
    EXPECT_EQ(fake.fatal_code.load(), 0);
    EXPECT_EQ(fake.begin_calls, 1);
    EXPECT_EQ(fake.begin_explicit_dep_count, 1U);
    EXPECT_EQ(fake.begin_first_explicit_dep, deps[0]);
    EXPECT_EQ(boundaries[0].params.explicit_dep_count(), 0U)
        << "the recorded body must not retain the borrowed outer predecessor";

    framework_bind_orch_context(nullptr);
}

// A submission onto an already-fatal runtime is a failed submission, so it answers like
// one. It reports nothing of its own: `has_error` promises a latched fatal, and the one
// that short-circuited the call is it -- which is why this case pins that the code was not
// overwritten and that report_fatal was never called again.
//
// The value matters because a caller cannot tell a submission apart from a no-op by
// task_id alone: an invalid id arrives on both. Reporting no error here also carried the
// call past rt_submit_graph_impl's early return into its phase bookkeeping, recording a
// span for a submission that never happened.
TEST(HbgGraphAsyncSubmit, ASubmissionOntoAnAlreadyFatalRuntimeFailsRatherThanNoOps) {
    std::array<FakeBoundary, 2> boundaries;
    FakeRuntime fake{};
    fake.ops = &kFakeOps;
    fake.boundaries = boundaries.data();
    fake.boundary_capacity = static_cast<int32_t>(boundaries.size());
    fake.later_submit_entered = true;
    framework_bind_orch_context(reinterpret_cast<OrchContext *>(&fake));
    simpler::hbg::config_registry().clear();

    uint32_t storage[8]{};
    uint32_t shape[] = {8};
    simpler::hbg::Tensor boundary = simpler::hbg::make_tensor_external(storage, shape, 1);
    GraphTaskArgs args;
    args.add_input(boundary);
    ASSERT_TRUE(rt_graph_args_cacheable(args)) << "the boundary itself is valid";

    // Someone else's fatal, latched before this submission runs.
    fake.fatal_code.store(SIMPLER_ERROR_SCHEDULER_TIMEOUT, std::memory_order_release);
    fake.fatal.store(true, std::memory_order_release);
    const int reports_before = fake.report_fatal_calls.load();

    bool body_ran = false;
    GraphSubmitResult result{};
    {
        ScopeGuard scope;
        result = rt_submit_graph_impl(0x1742, args, [&](const GraphTaskArgs &) {
            body_ran = true;
        });
    }

    EXPECT_TRUE(result.has_error) << "an already-latched fatal still means this submission failed";
    EXPECT_FALSE(body_ran);
    EXPECT_EQ(fake.begin_calls, 0);
    EXPECT_EQ(fake.report_fatal_calls.load(), reports_before) << "the latched fatal is the report; this adds none";
    EXPECT_EQ(fake.fatal_code.load(), SIMPLER_ERROR_SCHEDULER_TIMEOUT) << "the first fatal's code survives";

    framework_bind_orch_context(nullptr);
}

TEST(HbgGraphAsyncSubmit, ConcurrentShutdownClosesAdmissionAndJoinsWorkers) {
    GraphAsyncRecordingState pool;
    ASSERT_TRUE(pool.prewarm());
    GraphTaskArgs args;
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    ASSERT_TRUE(pool.start(args, [&](const GraphTaskArgs &) {
        EXPECT_NE(recorder_recording(), nullptr);
        entered.set_value();
        released.wait();
        pool.wait();
    }));
    entered.get_future().wait();
    auto first = std::async(std::launch::async, [&] {
        pool.shutdown();
    });
    const auto deadline = std::chrono::steady_clock::now() + kHandshakeTimeout;
    bool closed = false;
    while (std::chrono::steady_clock::now() < deadline) {
        if (!pool.prewarm()) {
            closed = true;
            break;
        }
    }
    auto second = std::async(std::launch::async, [&] {
        pool.shutdown();
    });
    EXPECT_TRUE(closed);
    EXPECT_FALSE(pool.start(args, [](const GraphTaskArgs &) {}));
    release.set_value();
    first.get();
    second.get();
    EXPECT_FALSE(pool.prewarm());
    EXPECT_EQ(recorder_recording(), nullptr);
}

struct GraphAsyncRecordingStateTestPeer {
    static size_t owner_pending_count_locked(const GraphAsyncRecordingState &pool, const void *owner) {
        for (const auto &entry : pool.pending_by_owner_) {
            if (entry.owner == owner) return entry.count;
        }
        return 0;
    }

    static size_t owner_pending_count(GraphAsyncRecordingState &pool, const void *owner) {
        std::scoped_lock lock(pool.mutex_);
        return owner_pending_count_locked(pool, owner);
    }

    static size_t pending_owner_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.pending_by_owner_.size();
    }

    static std::vector<const void *> pending_owners_snapshot(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        std::vector<const void *> owners;
        owners.reserve(pool.pending_by_owner_.size());
        for (const auto &entry : pool.pending_by_owner_) {
            owners.push_back(entry.owner);
        }
        return owners;
    }

    static size_t active_jobs(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.active_jobs_;
    }

    static size_t job_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.job_count_;
    }

    static bool is_stopped(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.stopped_;
    }

    static size_t wait_blocking_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.test_wait_blocking_count_;
    }

    static size_t shutdown_leader_draining_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.test_shutdown_leader_draining_count_;
    }

    static size_t shutdown_follower_waiting_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.test_shutdown_follower_waiting_count_;
    }

    static void set_fail_worker_creation(GraphAsyncRecordingState &pool, bool fail) {
        std::scoped_lock lock(pool.mutex_);
        pool.test_fail_worker_creation_ = fail;
    }

    static bool
    wait_for_waiters_blocked(GraphAsyncRecordingState &pool, size_t expected, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.test_wait_blocking_count_ == expected;
        });
    }

    static bool wait_for_wait_rechecked_without_owners(GraphAsyncRecordingState &pool, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.pending_by_owner_.empty() && pool.test_wait_blocking_count_ == 1 &&
                   pool.test_last_wait_false_pending_owners_ == size_t{0};
        });
    }

    static bool wait_for_owner_pending(
        GraphAsyncRecordingState &pool, const void *owner, size_t expected, std::chrono::seconds timeout
    ) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return owner_pending_count_locked(pool, owner) == expected;
        });
    }

    static bool wait_for_shutdown_leader_draining(GraphAsyncRecordingState &pool, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.stopping_ && pool.test_shutdown_leader_draining_count_ == 1;
        });
    }

    static bool
    wait_for_shutdown_followers_waiting(GraphAsyncRecordingState &pool, size_t expected, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.test_shutdown_follower_waiting_count_ == expected;
        });
    }

    static constexpr size_t prewarmed_worker_count() { return GraphAsyncRecordingState::kPrewarmedWorkerCount; }

    static size_t worker_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.workers_.size();
    }

    static size_t ready_workers(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.ready_workers_;
    }

    static size_t prewarm_waiting_count(GraphAsyncRecordingState &pool) {
        std::scoped_lock lock(pool.mutex_);
        return pool.test_prewarm_waiting_count_;
    }

    static void delay_storage_init_for_worker(GraphAsyncRecordingState &pool, size_t worker_index) {
        std::scoped_lock lock(pool.mutex_);
        pool.test_delay_storage_init_worker_ = worker_index;
        pool.test_delayed_worker_in_storage_init_ = false;
        pool.test_release_delayed_worker_ = false;
        pool.test_delayed_worker_storage_ok_ = true;
    }

    static void release_delayed_storage_init(GraphAsyncRecordingState &pool, bool storage_ok) {
        {
            std::scoped_lock lock(pool.mutex_);
            pool.test_delayed_worker_storage_ok_ = storage_ok;
            pool.test_release_delayed_worker_ = true;
        }
        pool.test_observer_cv_.notify_all();
    }

    static bool wait_for_delayed_worker_in_storage_init(GraphAsyncRecordingState &pool, std::chrono::seconds timeout) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.test_delayed_worker_in_storage_init_;
        });
    }

    static bool wait_for_prewarm_blocked(
        GraphAsyncRecordingState &pool, size_t expected_ready, size_t expected_workers, std::chrono::seconds timeout
    ) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        return pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.test_prewarm_waiting_count_ == 1 && pool.ready_workers_ == expected_ready &&
                   pool.workers_.size() == expected_workers &&
                   pool.test_last_prewarm_false_ready_workers_ == expected_ready &&
                   pool.test_last_prewarm_false_worker_count_ == expected_workers;
        });
    }

    static bool wait_for_prewarm_rechecked(
        GraphAsyncRecordingState &pool, size_t expected_ready, size_t expected_workers, std::chrono::seconds timeout
    ) {
        std::unique_lock<std::mutex> lock(pool.mutex_);
        const bool settled = pool.test_observer_cv_.wait_for(lock, timeout, [&]() {
            return pool.test_prewarm_waiting_count_ == 0 ||
                   (pool.ready_workers_ == expected_ready && pool.workers_.size() == expected_workers &&
                    pool.test_last_prewarm_false_ready_workers_ == expected_ready &&
                    pool.test_last_prewarm_false_worker_count_ == expected_workers);
        });
        return settled && pool.test_prewarm_waiting_count_ == 1 && pool.ready_workers_ == expected_ready &&
               pool.workers_.size() == expected_workers &&
               pool.test_last_prewarm_false_ready_workers_ == expected_ready &&
               pool.test_last_prewarm_false_worker_count_ == expected_workers;
    }
};

TEST(HbgGraphAsyncSubmit, OwnerWaitReturnsWhenItsJobsDrainWhileAnotherOwnerIsActive) {
    // Declaration order guarantees reverse-order unwinding unblocks parked workers first,
    // joins async waiter futures next, and shuts down the pool before destroying captured state.
    GraphTaskArgs args;
    int owner_a = 0;
    int owner_b = 0;

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    int a_entered = 0;
    int b_entered = 0;
    int null_entered = 0;
    bool release_a = false;
    bool release_b1 = false;
    bool release_b2 = false;
    bool release_null = false;
    std::atomic<int> a_completed{0};
    std::atomic<int> b_completed{0};
    std::atomic<int> null_completed{0};
    std::atomic<int> a_destroyed{0};
    std::atomic<int> b_destroyed{0};
    std::atomic<int> null_destroyed{0};
    std::atomic<bool> wait_b_returned{false};
    std::atomic<bool> wait_all_returned{false};

    struct TrackedClosure {
        explicit TrackedClosure(std::atomic<int> &counter) :
            destroyed(counter) {}
        ~TrackedClosure() { destroyed.fetch_add(1, std::memory_order_acq_rel); }
        std::atomic<int> &destroyed;
    };

    GraphAsyncRecordingState pool;
    std::future<void> wait_b;
    std::future<void> wait_all;
    struct ReleaseGuard {
        std::mutex &mutex;
        std::condition_variable &cv;
        bool &release_a;
        bool &release_b1;
        bool &release_b2;
        bool &release_null;
        ~ReleaseGuard() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                release_a = true;
                release_b1 = true;
                release_b2 = true;
                release_null = true;
            }
            cv.notify_all();
        }
    } guard{gate_mutex, gate_cv, release_a, release_b1, release_b2, release_null};

    ASSERT_TRUE(pool.prewarm());

    for (int i = 0; i < 2; ++i) {
        auto tracked = std::make_shared<TrackedClosure>(a_destroyed);
        ASSERT_TRUE(pool.start(
            args,
            [&, tracked = std::move(tracked)](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++a_entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return release_a;
                });
                a_completed.fetch_add(1, std::memory_order_acq_rel);
            },
            &owner_a
        ));
    }

    const std::array<bool *, 2> b_gates = {&release_b1, &release_b2};
    for (bool *gate : b_gates) {
        auto tracked = std::make_shared<TrackedClosure>(b_destroyed);
        ASSERT_TRUE(pool.start(
            args,
            [&, gate, tracked = std::move(tracked)](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++b_entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return *gate;
                });
                b_completed.fetch_add(1, std::memory_order_acq_rel);
            },
            &owner_b
        ));
    }

    {
        auto tracked = std::make_shared<TrackedClosure>(null_destroyed);
        ASSERT_TRUE(pool.start(
            args,
            [&, tracked = std::move(tracked)](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++null_entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return release_null;
                });
                null_completed.fetch_add(1, std::memory_order_acq_rel);
            },
            nullptr
        ));
    }

    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return a_entered == 2 && b_entered == 2 && null_entered == 1;
        }));
    }
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, &owner_a), 2U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, &owner_b), 2U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 2U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 5U);

    // Park wait(&owner_b) inside wait_cv_ before releasing either owner_b job so completion
    // cannot bypass wait_cv_ notification.
    wait_b = std::async(std::launch::async, [&]() {
        pool.wait(&owner_b);
        wait_b_returned.store(true, std::memory_order_release);
    });
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_waiters_blocked(pool, 1, kHandshakeTimeout));
    EXPECT_FALSE(wait_b_returned.load(std::memory_order_acquire));

    // Releasing only B1 destroys B1's closure and decrements owner_b to 1 without waking wait(&owner_b).
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_b1 = true;
    }
    gate_cv.notify_all();
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owner_b, 1, kHandshakeTimeout));
    EXPECT_EQ(b_completed.load(std::memory_order_acquire), 1);
    EXPECT_EQ(b_destroyed.load(std::memory_order_acquire), 1);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 4U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::wait_blocking_count(pool), 1U);
    EXPECT_FALSE(wait_b_returned.load(std::memory_order_acquire));
    EXPECT_EQ(wait_b.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    // Releasing B2 triggers owner_drained while owner_a and the ownerless job keep pool_idle false.
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_b2 = true;
    }
    gate_cv.notify_all();
    ASSERT_EQ(wait_b.wait_for(kHandshakeTimeout), std::future_status::ready)
        << "wait(owner_b) must wake via owner_drained while owner_a and ownerless jobs stay active";
    wait_b.get();
    EXPECT_TRUE(wait_b_returned.load(std::memory_order_acquire));
    EXPECT_EQ(b_completed.load(std::memory_order_acquire), 2);
    EXPECT_EQ(b_destroyed.load(std::memory_order_acquire), 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, &owner_b), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, &owner_a), 2U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 3U);
    EXPECT_EQ(a_completed.load(std::memory_order_acquire), 0);
    EXPECT_EQ(null_completed.load(std::memory_order_acquire), 0);

    // Park wait(nullptr) inside wait_cv_ while both owner_a and the ownerless job are active.
    wait_all = std::async(std::launch::async, [&]() {
        pool.wait(nullptr);
        wait_all_returned.store(true, std::memory_order_release);
    });
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_waiters_blocked(pool, 1, kHandshakeTimeout));
    EXPECT_FALSE(wait_all_returned.load(std::memory_order_acquire));

    // Drain owner_a first and wait until wait(nullptr) re-checks its predicate with zero named
    // owners remaining and re-parks on wait_cv_ while the ownerless job is still blocked.
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_a = true;
    }
    gate_cv.notify_all();
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owner_a, 0, kHandshakeTimeout));
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_wait_rechecked_without_owners(pool, kHandshakeTimeout));
    EXPECT_EQ(a_completed.load(std::memory_order_acquire), 2);
    EXPECT_EQ(a_destroyed.load(std::memory_order_acquire), 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 1U);
    EXPECT_EQ(null_completed.load(std::memory_order_acquire), 0);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::wait_blocking_count(pool), 1U);
    EXPECT_FALSE(wait_all_returned.load(std::memory_order_acquire));
    EXPECT_EQ(wait_all.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    // Releasing the ownerless job sets pool_idle true with owner_drained false, isolating pool_idle.
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_null = true;
    }
    gate_cv.notify_all();
    ASSERT_EQ(wait_all.wait_for(kHandshakeTimeout), std::future_status::ready)
        << "wait(nullptr) must wake via pool_idle when the final ownerless job finishes";
    wait_all.get();
    EXPECT_TRUE(wait_all_returned.load(std::memory_order_acquire));
    EXPECT_EQ(null_completed.load(std::memory_order_acquire), 1);
    EXPECT_EQ(null_destroyed.load(std::memory_order_acquire), 1);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::wait_blocking_count(pool), 0U);
}

TEST(HbgGraphAsyncSubmit, PendingOwnersGrowPastInitialCapacityAndSwapPopAcrossReuse) {
    GraphTaskArgs args;
    constexpr size_t kOwnerCount = 6;
    std::array<int, kOwnerCount> owners{};

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    int entered = 0;
    std::array<bool, kOwnerCount> release_owner{};
    bool release_owner1_second = false;
    bool release_null = false;
    std::array<std::atomic<int>, kOwnerCount> owner_done{};
    std::atomic<int> null_done{0};

    GraphAsyncRecordingState pool;
    struct ReleaseGuard {
        std::mutex &mutex;
        std::condition_variable &cv;
        std::array<bool, kOwnerCount> &release_owner;
        bool &release_owner1_second;
        bool &release_null;
        ~ReleaseGuard() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                release_owner.fill(true);
                release_owner1_second = true;
                release_null = true;
            }
            cv.notify_all();
        }
    } guard{gate_mutex, gate_cv, release_owner, release_owner1_second, release_null};

    ASSERT_TRUE(pool.prewarm());

    // Round 0: hold all 6 distinct owners simultaneously (exceeding kInitialOwnerCapacity == 4),
    // then force swap-and-pop of the tail owner into a middle slot before releasing the moved owner.
    for (size_t o = 0; o < kOwnerCount; ++o) {
        ASSERT_TRUE(pool.start(
            args,
            [&, o](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return release_owner[o];
                });
                owner_done[o].fetch_add(1, std::memory_order_acq_rel);
            },
            &owners[o]
        ));
    }
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return entered == static_cast<int>(kOwnerCount);
        }));
    }
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), kOwnerCount);
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[1], &owners[2], &owners[3], &owners[4], &owners[5]})
    );

    auto release_one = [&](size_t owner_index) {
        {
            std::lock_guard<std::mutex> lock(gate_mutex);
            release_owner[owner_index] = true;
        }
        gate_cv.notify_all();
    };

    // Removing middle slot 2 swaps tail owner 5 into index 2.
    release_one(2);
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[2], 0, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[1], &owners[5], &owners[3], &owners[4]})
    );
    pool.wait(&owners[2]);
    EXPECT_EQ(owner_done[2].load(std::memory_order_acquire), 1);

    // Removing the moved owner 5 (at index 2) swaps current tail owner 4 into index 2.
    release_one(5);
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[5], 0, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[1], &owners[4], &owners[3]})
    );
    pool.wait(&owners[5]);
    EXPECT_EQ(owner_done[5].load(std::memory_order_acquire), 1);

    // Removing tail owner 3 pops without swapping.
    release_one(3);
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[3], 0, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[1], &owners[4]})
    );

    // Removing head owner 0 swaps tail owner 4 into index 0.
    release_one(0);
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[0], 0, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[4], &owners[1]})
    );

    release_one(4);
    release_one(1);
    pool.wait(nullptr);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 0U);
    for (size_t o = 0; o < kOwnerCount; ++o) {
        EXPECT_EQ(owner_done[o].load(std::memory_order_acquire), 1);
    }

    // Round 1: reuse the emptied pending_by_owner_ vector with 6 owners, a duplicate owner
    // count (2 -> 1 -> 0), and an ownerless job all active concurrently.
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        entered = 0;
        release_owner.fill(false);
        release_owner1_second = false;
        release_null = false;
    }
    for (auto &counter : owner_done) {
        counter.store(0, std::memory_order_relaxed);
    }
    null_done.store(0, std::memory_order_relaxed);

    for (size_t o = 0; o < kOwnerCount; ++o) {
        ASSERT_TRUE(pool.start(
            args,
            [&, o](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return release_owner[o];
                });
                owner_done[o].fetch_add(1, std::memory_order_acq_rel);
            },
            &owners[o]
        ));
    }
    ASSERT_TRUE(pool.start(
        args,
        [&](const GraphTaskArgs &) {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ++entered;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&]() {
                return release_owner1_second;
            });
            owner_done[1].fetch_add(1, std::memory_order_acq_rel);
        },
        &owners[1]
    ));
    ASSERT_TRUE(pool.start(
        args,
        [&](const GraphTaskArgs &) {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ++entered;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&]() {
                return release_null;
            });
            null_done.fetch_add(1, std::memory_order_acq_rel);
        },
        nullptr
    ));
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return entered == static_cast<int>(kOwnerCount) + 2;
        }));
    }
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), kOwnerCount);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, &owners[1]), 2U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), kOwnerCount + 2U);

    // Finishing one of owner 1's two jobs decrements its count in place without erasing the slot.
    release_one(1);
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[1], 1, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[1], &owners[2], &owners[3], &owners[4], &owners[5]})
    );

    // Finishing owner 1's second job erases slot 1 via swap-and-pop of tail owner 5.
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_owner1_second = true;
    }
    gate_cv.notify_all();
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_owner_pending(pool, &owners[1], 0, kHandshakeTimeout));
    EXPECT_EQ(
        GraphAsyncRecordingStateTestPeer::pending_owners_snapshot(pool),
        (std::vector<const void *>{&owners[0], &owners[5], &owners[2], &owners[3], &owners[4]})
    );

    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_owner.fill(true);
        release_null = true;
    }
    gate_cv.notify_all();
    pool.wait(nullptr);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(pool), 0U);
    for (size_t o = 0; o < kOwnerCount; ++o) {
        EXPECT_EQ(owner_done[o].load(std::memory_order_acquire), o == 1 ? 2 : 1);
    }
    EXPECT_EQ(null_done.load(std::memory_order_acquire), 1);
}

TEST(HbgGraphAsyncSubmit, ConcurrentShutdownBlocksFollowersUntilWorkersJoin) {
    GraphTaskArgs args;
    std::array<int, 3> owners{};

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    int parked_entered = 0;
    bool release_parked = false;
    std::atomic<int> shutdown_phase_done{0};
    std::array<std::atomic<bool>, 3> closer_returned{};
    std::array<int, 3> completed_at_return{};
    std::array<bool, 3> stopped_at_return{};

    GraphAsyncRecordingState shutdown_pool;
    std::array<std::future<void>, 3> closers;
    struct ReleaseGuard {
        std::mutex &mutex;
        std::condition_variable &cv;
        bool &release;
        ~ReleaseGuard() {
            {
                std::lock_guard<std::mutex> lock(mutex);
                release = true;
            }
            cv.notify_all();
        }
    } guard{gate_mutex, gate_cv, release_parked};

    ASSERT_TRUE(shutdown_pool.prewarm());

    constexpr int kParkedJobs = static_cast<int>(MAX_RECORDED_GRAPHS_PER_RUN);
    constexpr int kExtraJobs = 4;
    for (int i = 0; i < kParkedJobs; ++i) {
        ASSERT_TRUE(shutdown_pool.start(
            args,
            [&](const GraphTaskArgs &) {
                std::unique_lock<std::mutex> lock(gate_mutex);
                ++parked_entered;
                gate_cv.notify_all();
                gate_cv.wait(lock, [&]() {
                    return release_parked;
                });
                shutdown_phase_done.fetch_add(1, std::memory_order_acq_rel);
            },
            &owners[0]
        ));
    }
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return parked_entered == kParkedJobs;
        }));
    }
    // Every worker slot is occupied, so these submissions stay queued until release.
    for (int i = 0; i < kExtraJobs; ++i) {
        ASSERT_TRUE(shutdown_pool.start(
            args,
            [&](const GraphTaskArgs &) {
                shutdown_phase_done.fetch_add(1, std::memory_order_acq_rel);
            },
            i % 2 == 0 ? &owners[1] : nullptr
        ));
    }
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(shutdown_pool), static_cast<size_t>(kParkedJobs));
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(shutdown_pool), static_cast<size_t>(kExtraJobs));

    // prewarm() stays idempotent after start() has grown the pool past kPrewarmedWorkerCount.
    ASSERT_TRUE(shutdown_pool.prewarm());

    // Start caller 0 first and observe it close admission and park on the drain wait.
    closers[0] = std::async(std::launch::async, [&]() {
        shutdown_pool.shutdown();
        completed_at_return[0] = shutdown_phase_done.load(std::memory_order_acquire);
        stopped_at_return[0] = GraphAsyncRecordingStateTestPeer::is_stopped(shutdown_pool);
        closer_returned[0].store(true, std::memory_order_release);
    });
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_shutdown_leader_draining(shutdown_pool, kHandshakeTimeout));
    EXPECT_FALSE(shutdown_pool.prewarm());
    EXPECT_FALSE(shutdown_pool.start(args, [](const GraphTaskArgs &) {}, &owners[2]));
    EXPECT_FALSE(GraphAsyncRecordingStateTestPeer::is_stopped(shutdown_pool));
    EXPECT_FALSE(closer_returned[0].load(std::memory_order_acquire));

    // Launch followers 1 and 2 and confirm both evaluate stopped_ == false under mutex_ and
    // enter wait_cv_ before releasing the parked workers.
    for (size_t i = 1; i < closers.size(); ++i) {
        closers[i] = std::async(std::launch::async, [&, i]() {
            shutdown_pool.shutdown();
            completed_at_return[i] = shutdown_phase_done.load(std::memory_order_acquire);
            stopped_at_return[i] = GraphAsyncRecordingStateTestPeer::is_stopped(shutdown_pool);
            closer_returned[i].store(true, std::memory_order_release);
        });
    }
    ASSERT_TRUE(
        GraphAsyncRecordingStateTestPeer::wait_for_shutdown_followers_waiting(shutdown_pool, 2, kHandshakeTimeout)
    );
    EXPECT_FALSE(GraphAsyncRecordingStateTestPeer::is_stopped(shutdown_pool));
    for (size_t i = 0; i < closers.size(); ++i) {
        EXPECT_FALSE(closer_returned[i].load(std::memory_order_acquire));
        EXPECT_EQ(closers[i].wait_for(std::chrono::seconds(0)), std::future_status::timeout);
    }

    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_parked = true;
    }
    gate_cv.notify_all();

    for (size_t i = 0; i < closers.size(); ++i) {
        ASSERT_EQ(closers[i].wait_for(kHandshakeTimeout), std::future_status::ready);
        closers[i].get();
        EXPECT_TRUE(closer_returned[i].load(std::memory_order_acquire));
        EXPECT_TRUE(stopped_at_return[i]);
        EXPECT_EQ(completed_at_return[i], kParkedJobs + kExtraJobs);
    }
    EXPECT_EQ(shutdown_phase_done.load(std::memory_order_acquire), kParkedJobs + kExtraJobs);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(shutdown_pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(shutdown_pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(shutdown_pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::shutdown_leader_draining_count(shutdown_pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::shutdown_follower_waiting_count(shutdown_pool), 0U);
}

TEST(HbgGraphAsyncSubmit, FirstWorkerCreationFailureRollsBackAndDestroysClosureOutsideMutex) {
    GraphTaskArgs args;
    int owner = 0;
    bool body_ran = false;
    int dtor_calls = 0;
    size_t owner_pending_in_dtor = 999;
    size_t job_count_in_dtor = 999;

    GraphAsyncRecordingState pool;
    GraphAsyncRecordingStateTestPeer::set_fail_worker_creation(pool, true);

    struct ReentrantProbe {
        ReentrantProbe(GraphAsyncRecordingState &p, const void *o, int &calls, size_t &owner_pending, size_t &jobs) :
            pool(p),
            owner(o),
            dtor_calls(calls),
            owner_pending_in_dtor(owner_pending),
            job_count_in_dtor(jobs) {}
        ReentrantProbe(const ReentrantProbe &) = delete;
        ReentrantProbe &operator=(const ReentrantProbe &) = delete;
        ~ReentrantProbe() {
            // Re-entering the pool from the rolled-back closure destructor requires mutex_
            // to have already been released before the closure is destroyed.
            owner_pending_in_dtor = GraphAsyncRecordingStateTestPeer::owner_pending_count(pool, owner);
            job_count_in_dtor = GraphAsyncRecordingStateTestPeer::job_count(pool);
            pool.wait(owner);
            ++dtor_calls;
        }
        GraphAsyncRecordingState &pool;
        const void *owner;
        int &dtor_calls;
        size_t &owner_pending_in_dtor;
        size_t &job_count_in_dtor;
    };

    {
        auto probe =
            std::make_shared<ReentrantProbe>(pool, &owner, dtor_calls, owner_pending_in_dtor, job_count_in_dtor);
        ASSERT_EQ(dtor_calls, 0);
        EXPECT_FALSE(pool.start(
            args,
            [probe = std::move(probe), &body_ran](const GraphTaskArgs &) {
                body_ran = true;
            },
            &owner
        ));
        EXPECT_EQ(dtor_calls, 1);
    }

    EXPECT_FALSE(body_ran);
    EXPECT_EQ(dtor_calls, 1);
    EXPECT_EQ(owner_pending_in_dtor, 0U);
    EXPECT_EQ(job_count_in_dtor, 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::pending_owner_count(pool), 0U);

    // Re-enabling worker creation confirms rollback left the pool usable.
    GraphAsyncRecordingStateTestPeer::set_fail_worker_creation(pool, false);
    std::atomic<bool> recovered_ran{false};
    ASSERT_TRUE(pool.start(
        args,
        [&](const GraphTaskArgs &) {
            recovered_ran.store(true, std::memory_order_release);
        },
        &owner
    ));
    pool.wait(&owner);
    EXPECT_TRUE(recovered_ran.load(std::memory_order_acquire));
    EXPECT_TRUE(pool.prewarm());
}

namespace {

void verify_prewarm_waits_for_delayed_worker(bool delayed_worker_storage_ok) {
    // Declaration order guarantees reverse-order unwinding releases the delayed
    // worker and parked jobs first, joins the prewarm future next, and shuts down
    // the pool before destroying captured state.
    GraphTaskArgs args;
    constexpr size_t kPrewarmedCount = GraphAsyncRecordingStateTestPeer::prewarmed_worker_count();

    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    size_t parked_entered = 0;
    bool release_parked = false;
    std::atomic<size_t> jobs_completed{0};
    std::atomic<bool> prewarm_returned{false};

    GraphAsyncRecordingState pool;
    std::future<bool> prewarm_future;
    struct ReleaseGuard {
        GraphAsyncRecordingState &pool;
        std::mutex &mutex;
        std::condition_variable &cv;
        bool &release_parked;
        ~ReleaseGuard() {
            GraphAsyncRecordingStateTestPeer::release_delayed_storage_init(pool, true);
            {
                std::lock_guard<std::mutex> lock(mutex);
                release_parked = true;
            }
            cv.notify_all();
        }
    } guard{pool, gate_mutex, gate_cv, release_parked};

    ASSERT_TRUE(pool.prewarm());
    ASSERT_EQ(GraphAsyncRecordingStateTestPeer::worker_count(pool), kPrewarmedCount);
    ASSERT_EQ(GraphAsyncRecordingStateTestPeer::ready_workers(pool), kPrewarmedCount);

    auto submit_parked_job = [&]() {
        return pool.start(args, [&](const GraphTaskArgs &) {
            std::unique_lock<std::mutex> lock(gate_mutex);
            ++parked_entered;
            gate_cv.notify_all();
            gate_cv.wait(lock, [&]() {
                return release_parked;
            });
            jobs_completed.fetch_add(1, std::memory_order_acq_rel);
        });
    };

    for (size_t i = 0; i < kPrewarmedCount; ++i) {
        ASSERT_TRUE(submit_parked_job());
    }
    {
        std::unique_lock<std::mutex> lock(gate_mutex);
        ASSERT_TRUE(gate_cv.wait_for(lock, kHandshakeTimeout, [&]() {
            return parked_entered == kPrewarmedCount;
        }));
    }
    ASSERT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), kPrewarmedCount);
    ASSERT_EQ(GraphAsyncRecordingStateTestPeer::job_count(pool), 0U);

    // Pause worker #9 (0-based index 8) inside storage initialization before it
    // updates storage_failed_ or ready_workers_.
    GraphAsyncRecordingStateTestPeer::delay_storage_init_for_worker(pool, kPrewarmedCount);
    ASSERT_TRUE(submit_parked_job());
    ASSERT_TRUE(GraphAsyncRecordingStateTestPeer::wait_for_delayed_worker_in_storage_init(pool, kHandshakeTimeout));
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::worker_count(pool), kPrewarmedCount + 1);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::ready_workers(pool), kPrewarmedCount);

    // Park prewarm() on wait_cv_ while worker #9 is still initializing.
    prewarm_future = std::async(std::launch::async, [&]() {
        const bool ok = pool.prewarm();
        prewarm_returned.store(true, std::memory_order_release);
        return ok;
    });
    ASSERT_TRUE(
        GraphAsyncRecordingStateTestPeer::wait_for_prewarm_blocked(
            pool, kPrewarmedCount, kPrewarmedCount + 1, kHandshakeTimeout
        )
    );
    EXPECT_FALSE(prewarm_returned.load(std::memory_order_acquire));

    // Create worker #10 and let it report ready first, advancing ready_workers_
    // to 9 while worker #9 is still initializing (workers_.size() == 10).
    ASSERT_TRUE(submit_parked_job());
    EXPECT_TRUE(
        GraphAsyncRecordingStateTestPeer::wait_for_prewarm_rechecked(
            pool, kPrewarmedCount + 1, kPrewarmedCount + 2, kHandshakeTimeout
        )
    ) << "prewarm() must stay blocked when a later worker reports ready before an earlier one";
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::ready_workers(pool), kPrewarmedCount + 1);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::worker_count(pool), kPrewarmedCount + 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::prewarm_waiting_count(pool), 1U);
    EXPECT_FALSE(prewarm_returned.load(std::memory_order_acquire));
    EXPECT_EQ(prewarm_future.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    // Release worker #9 and verify prewarm() returns only after it publishes its outcome.
    GraphAsyncRecordingStateTestPeer::release_delayed_storage_init(pool, delayed_worker_storage_ok);
    ASSERT_EQ(prewarm_future.wait_for(kHandshakeTimeout), std::future_status::ready);
    EXPECT_EQ(prewarm_future.get(), delayed_worker_storage_ok);
    EXPECT_TRUE(prewarm_returned.load(std::memory_order_acquire));
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::ready_workers(pool), kPrewarmedCount + 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::worker_count(pool), kPrewarmedCount + 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::prewarm_waiting_count(pool), 0U);
    EXPECT_EQ(pool.prewarm(), delayed_worker_storage_ok);

    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        release_parked = true;
    }
    gate_cv.notify_all();
    pool.wait();
    EXPECT_EQ(jobs_completed.load(std::memory_order_acquire), kPrewarmedCount + 2);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::active_jobs(pool), 0U);
    EXPECT_EQ(GraphAsyncRecordingStateTestPeer::job_count(pool), 0U);
}

}  // namespace

TEST(HbgGraphAsyncSubmit, PrewarmWaitsForDelayedWorkerWhenLaterWorkerReportsReadyFirst) {
    verify_prewarm_waits_for_delayed_worker(/*delayed_worker_storage_ok=*/true);
}

TEST(HbgGraphAsyncSubmit, PrewarmReportsStorageFailureFromDelayedWorkerWhenLaterWorkerReportsReadyFirst) {
    verify_prewarm_waits_for_delayed_worker(/*delayed_worker_storage_ok=*/false);
}
