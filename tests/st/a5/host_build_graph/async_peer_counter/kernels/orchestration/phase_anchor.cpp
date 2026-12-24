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
#include <initializer_list>

#include "orchestration_api.h"

namespace {
void publish(const GraphTaskArgs &args) {
    CoreTaskArgs task;
    task.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
    task.add_scalar(args.scalar(0), args.scalar(1), int64_t{1});
    rt_submit_aiv_task(0, task);
}
}  // namespace

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 4};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    const auto &signal = args.tensor(0).ref();
    const auto &result = args.tensor(1).ref();
    const auto context = args.scalar<int64_t>(0);
    const auto rank = args.scalar<int64_t>(1);

    CoreTaskArgs pre;
    pre.add_no_dep(signal, result);
    pre.add_scalar(context, rank, int64_t{0});
    const auto preceding = rt_submit_aiv_task(0, pre).task_id();

    GraphTaskArgs graph;
    graph.add_no_dep(signal, result);
    graph.add_scalar(context, rank);
    graph.set_dependencies(&preceding, 1);
    rt_submit_graph(&publish, graph, simpler::hbg::GraphSubmitOptions{0});

    CoreTaskArgs wait;
    wait.add_no_dep(signal, result);
    wait.add_scalar(context, rank, int64_t{2});
    // No local edge: only the remote Graph writes this rank's signal.
    wait.launch_spec.set_phase_anchor(true);
    rt_submit_aiv_task(0, wait);
}

namespace {
void submit_wave(const GraphTaskArgs &args) {
    const auto submit = [&](int64_t role, int32_t blocks, const TaskId *inputs, int32_t count) {
        CoreTaskArgs task;
        if (role != 0) {
            task.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
            task.add_scalar(args.scalar(0), args.scalar(1), role);
            task.launch_spec.set_phase_anchor(true);
        }
        task.launch_spec.set_block_num(blocks);
        if (count) task.set_dependencies(inputs, count);
        return rt_submit_aiv_task(role == 0 ? 2 : 0, task).task_id();
    };
    // Both ranks wait in one block of the full wave. The independent branch
    // publishes from two lanes so at least one can run before that block returns.
    const auto width = rt_available_aiv_count();
    const TaskId inputs[] = {submit(0, 1, nullptr, 0), submit(0, 1, nullptr, 0)};
    const auto wave = submit(2, width, inputs, 2);
    const TaskId join[] = {submit(0, 1, &wave, 1), submit(1, width - 1, inputs, 1)};
    CoreTaskArgs finish;
    finish.launch_spec.set_block_num(rt_available_cluster_count());
    finish.launch_spec.set_require_sync_start(true);
    finish.set_dependencies(join, 2);
    MixedKernels kernels;
    kernels.aic_kernel_id = 1;
    kernels.aiv0_kernel_id = kernels.aiv1_kernel_id = 2;
    rt_submit_task(kernels, finish);
}

void run_wave(const ChipTaskArgs &args, bool record_graph) {
    GraphTaskArgs wave;
    wave.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
    wave.add_scalar(args.scalar<int64_t>(0), args.scalar<int64_t>(1));
    if (record_graph) {
        rt_submit_graph(&submit_wave, wave, simpler::hbg::GraphSubmitOptions{0});
    } else {
        submit_wave(wave);
    }
}
}  // namespace

extern "C" __attribute__((visibility("default"))) void vector_wave_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    run_wave(args, false);
}

extern "C" __attribute__((visibility("default"))) void graph_wave_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    run_wave(args, true);
}

namespace {
constexpr MixedKernels vector_call{INVALID_KERNEL_ID, 2};
constexpr MixedKernels cube_call{1};
constexpr MixedKernels mix_call{1, 2, 2};
constexpr MixedKernels sender{INVALID_KERNEL_ID, 0};
constexpr MixedKernels cube_waiter{3};
constexpr MixedKernels mix_waiter{3, 2, 2};

struct PeerWaves {
    const ChipTaskArgs &args;
    TaskId operator()(MixedKernels kernels, int blocks, std::initializer_list<TaskId> deps, bool sync = false) const {
        CoreTaskArgs task;
        const bool waits = kernels.aic_kernel_id == cube_waiter.aic_kernel_id;
        if (waits || kernels.aiv0_kernel_id == sender.aiv0_kernel_id) {
            task.add_no_dep(args.tensor(0).ref(), args.tensor(1).ref());
            task.add_scalar(args.scalar<int64_t>(0), args.scalar<int64_t>(1), int64_t{waits ? 2 : 1});
            task.launch_spec.set_phase_anchor(true);
        }
        task.launch_spec.set_block_num(blocks);
        task.launch_spec.set_require_sync_start(sync);
        if (deps.size()) task.set_dependencies(deps.begin(), deps.size());
        return rt_submit_task(kernels, task).task_id();
    }
};
}  // namespace

extern "C" __attribute__((visibility("default"))) void cube_collect_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    const PeerWaves submit{args};
    const int n = rt_available_cluster_count();
    const auto t0 = submit(mix_call, n, {}, true);
    const auto t1 = submit(vector_call, 2 * n - 1, {t0});
    const auto t2 = submit(vector_call, 2, {t1});
    const auto t3 = submit(cube_waiter, 2, {t2});
    const auto t4 = submit(vector_call, 1, {t3});
    const auto t5 = submit(cube_call, 1, {t1});
    // Only t4 needs t3. The other Vectors must remain free to publish.
    const auto t6 = submit(sender, 1, {t2, t5});
    submit(mix_call, n, {t2, t4, t6});
}

extern "C" __attribute__((visibility("default"))) void cube_exit_entry(const ChipTaskArgs &args) {
    rt_set_outer_calendar_hash(0);
    const PeerWaves submit{args};
    const int n = rt_available_cluster_count();
    const int half = n / 2;
    const auto t0 = submit(mix_call, n, {}, true);
    const auto t1 = submit(mix_call, half, {t0}, true);
    const auto t2 = submit(vector_call, 2 * n - 1, {t1});
    const auto t3 = submit(vector_call, 2, {t2});
    const auto t4 = submit(mix_waiter, half, {t3});
    const auto t5 = submit(vector_call, half, {t4});
    submit(mix_call, n, {t5});
    // The independent t7 branch can publish without waiting for t4's Cube.
    const auto t7 = submit(cube_call, n - half, {t2});
    submit(sender, half, {t7, t3});
}
