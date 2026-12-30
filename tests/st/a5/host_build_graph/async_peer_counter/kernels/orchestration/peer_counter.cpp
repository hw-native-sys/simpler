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
#include <array>
#include <cstdint>
#include <stdexcept>
#include <poll.h>
#include <unistd.h>

#include "orchestration_api.h"
#include "../common.h"

using namespace peer_counter;

namespace {

// Host-only owning storage: CoreTaskArgs stores Tensor pointers, so each view
// must remain at a stable address until the corresponding submit has returned.
struct TaskViews {
    CoreTaskArgs args;
    std::array<Tensor, 5> views;
    uint32_t count = 0;

    TaskViews() = default;
    TaskViews(const TaskViews &) = delete;
    TaskViews &operator=(const TaskViews &) = delete;
};

void add_view(TaskViews &task, const ChipTaskArgs &args, uint32_t argument, uint32_t words, uint32_t offset = 0) {
    if (task.count >= task.views.size()) throw std::runtime_error("peer COUNTER task view capacity exceeded");
    const uint32_t shape[1]{words};
    const uint32_t offsets[1]{offset};
    task.views[task.count] = args.tensor(argument).ref().view(shape, offsets);
    task.args.add_no_dep(task.views[task.count]);
    ++task.count;
}

void add_diagnostic(TaskViews &task, const ChipTaskArgs &args, uint32_t row) {
    add_view(task, args, 5, kDiagnosticWords, row * kDiagnosticWords);
}

void submit_source(const ChipTaskArgs &args, int64_t context, int64_t epoch, int64_t tag, int64_t pressure) {
    TaskViews waiter;
    waiter.args.launch_spec.set_phase_anchor(true);
    waiter.args.launch_spec.set_may_defer(true);
    add_view(waiter, args, 4, kSignalWords);
    add_view(waiter, args, 3, kReadyWords);
    add_diagnostic(waiter, args, 2 * kMaxRows + 2);
    add_view(waiter, args, 7, kRegistrationWords);
    waiter.args.add_scalar(epoch);
    waiter.args.add_scalar(tag);
    const TaskId ready_waiter = rt_submit_aiv_task(0, waiter.args).task_id();

    TaskViews publisher;
    publisher.args.launch_spec.set_phase_anchor(true);
    add_view(publisher, args, 0, kMaxRows * kRowWords);
    add_view(publisher, args, 1, kMaxRows * kRowWords);
    add_view(publisher, args, 2, kMaxRows * kSignalWords);
    add_view(publisher, args, 3, kReadyWords);
    add_diagnostic(publisher, args, 2 * kMaxRows + 3);
    publisher.args.add_scalar(context);
    publisher.args.add_scalar(epoch);
    publisher.args.add_scalar(tag);
    publisher.args.add_scalar(static_cast<int64_t>(kMaxRows));
    publisher.args.add_scalar(pressure);
    publisher.args.set_dependencies(&ready_waiter, 1);
    rt_submit_aiv_task(3, publisher.args);
}

void submit_receiver(const ChipTaskArgs &args, int64_t context, int64_t epoch, int64_t tag, int64_t pressure) {
    const int64_t capacity = rt_available_cluster_count();
    const int64_t rows = pressure == 0 ? 1 : capacity + 1;
    if (capacity <= 0 || capacity > kMaxRows || rows > kMaxRows)
        throw std::runtime_error("peer COUNTER public Cube capacity exceeds fixture bounds");
    std::array<TaskId, kMaxRows> waiting;
    for (uint32_t row = 0; row < static_cast<uint32_t>(rows); ++row) {
        TaskViews waiter;
        waiter.args.launch_spec.set_phase_anchor(true);
        waiter.args.launch_spec.set_may_defer(true);
        add_view(waiter, args, 2, kSignalWords, row * kSignalWords);
        add_view(waiter, args, 1, kDataWords, row * kRowWords);
        add_diagnostic(waiter, args, row);
        add_view(waiter, args, 7, kRegistrationWords);
        waiter.args.add_scalar(epoch);
        waiter.args.add_scalar(tag);
        waiting[row] = rt_submit_aic_task(5, waiter.args).task_id();
    }

    // No waiter TaskDone dependency: the separate Vector checks only the test's
    // actual local registration counter while the main conditions stay pending.
    TaskViews gate;
    add_view(gate, args, 7, kRegistrationWords);
    add_diagnostic(gate, args, 2 * kMaxRows);
    gate.args.add_scalar(rows);
    gate.args.add_scalar(capacity);
    gate.args.add_scalar(epoch);
    gate.args.add_scalar(tag);
    const TaskId registration_gate = rt_submit_aiv_task(1, gate.args).task_id();

    TaskViews sender;
    sender.args.launch_spec.set_phase_anchor(true);
    add_view(sender, args, 3, kReadyWords);
    add_view(sender, args, 4, kSignalWords);
    add_diagnostic(sender, args, 2 * kMaxRows);
    add_diagnostic(sender, args, 2 * kMaxRows + 1);
    sender.args.add_scalar(context);
    sender.args.add_scalar(epoch);
    sender.args.add_scalar(tag);
    sender.args.add_scalar(static_cast<int64_t>(kMaxRows));
    sender.args.set_dependencies(&registration_gate, 1);
    const TaskId ready_sent = rt_submit_aiv_task(2, sender.args).task_id();

    // READY is a protocol prerequisite of every main payload. It releases the
    // remote publisher; each consumer must still observe its own deferred DONE.
    for (uint32_t row = 0; row < static_cast<uint32_t>(rows); ++row) {
        TaskViews consumer;
        add_view(consumer, args, 1, kDataWords, row * kRowWords);
        add_view(consumer, args, 2, kSignalWords, row * kSignalWords);
        add_view(consumer, args, 6, kDataWords, row * kRowWords);
        add_diagnostic(consumer, args, kMaxRows + row);
        consumer.args.add_scalar(epoch);
        consumer.args.add_scalar(tag);
        consumer.args.add_scalar(static_cast<int64_t>(row));
        consumer.args.add_scalar(INT64_C(0));
        const TaskId dependencies[]{waiting[row], ready_sent};
        consumer.args.set_dependencies(dependencies, 2);
        rt_submit_aiv_task(4, consumer.args);
    }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig
aicpu_orchestration_config(const ChipTaskArgs &args) {
    (void)args;
    return OrchestrationConfig{.expected_arg_count = 15};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const int64_t context = args.scalar<int64_t>(0), role = args.scalar<int64_t>(1);
    const int64_t epoch = args.scalar<int64_t>(2), tag = args.scalar<int64_t>(3);
    const int64_t pressure = args.scalar<int64_t>(4), maximum_rows = args.scalar<int64_t>(5);
    const auto release = args.scalar<int64_t>(6);
    if (!release) rt_set_outer_calendar_hash(simpler::hbg::config_hash(role, pressure));
    if (context == 0 || (role != 0 && role != 1) || epoch <= 0 || epoch > INT32_MAX || tag <= 0 || tag > kMaxTag ||
        (pressure != 0 && pressure != 1) || maximum_rows != kMaxRows)
        throw std::runtime_error("peer COUNTER requires the fixed two-rank tensor/scalar contract");
    SIMPLER_SCOPE() {
        if (role == 0) submit_source(args, context, epoch, tag, pressure);
        else submit_receiver(args, context, epoch, tag, pressure);
    }
    // A missing hash fails bind only after the caller observes the peer's registered wait.
    if (release) {
        pollfd gate{static_cast<int>(release - 1), POLLIN, 0};
        char signal;
        if (poll(&gate, 1, 15000) != 1 || read(gate.fd, &signal, 1) != 1)
            throw std::runtime_error("peer wait registration was not acknowledged");
    }
}
