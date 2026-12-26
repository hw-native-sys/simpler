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

#include "orchestration_api.h"

#include "../layout.h"

extern "C" __attribute__((visibility("default"))) OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return OrchestrationConfig{.expected_arg_count = 4};
}

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using namespace full_wave_test;
    const int32_t clusters = rt_available_cluster_count();
    const int32_t capacity = args.scalar<int32_t>(0);
    const auto scenario = static_cast<Scenario>(args.scalar<int32_t>(1));
    const int32_t waves = args.scalar<int32_t>(2);
    rt_set_outer_calendar_hash(simpler::hbg::config_hash(static_cast<int32_t>(scenario), waves));
    const bool handoff = scenario == Scenario::WindowHandoff;
    const bool mix_side = scenario == Scenario::MixWithSide;
    const bool vector = scenario == Scenario::Aiv;
    if (clusters < 2 || clusters > capacity) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "unexpected cluster count %d", clusters);
        return;
    }

    const auto &out = args.tensor(0).ref();
    TaskId side{};
    if (scenario == Scenario::AicFanin || handoff || mix_side) {
        CoreTaskArgs task;
        task.add_no_dep(out);
        task.add_scalar(kSideWave);
        task.add_scalar(clusters);
        task.add_scalar(capacity);
        task.add_scalar(1);
        task.add_scalar(static_cast<int32_t>(scenario));
        if (mix_side) {
            // An independent predicate keeps the Calendar in GM. All other lanes
            // have exactly one window of MIX calls on the cached run.
            CoreTaskPredicate gate{};
            gate.operand.tensor = &out;
            gate.operand.ndims = 1;
            gate.operand.indices[0] = 2 * kSlotWords;
            gate.op = PredicateOp::EQ;
            gate.target = -1;
            task.set_predicate(gate);
        }
        side = rt_submit_aiv_task(1, task).task_id();
    }

    TaskId previous{};
    for (int32_t wave = 0; wave < waves; ++wave) {
        const bool mix = scenario == Scenario::Mix || mix_side || (handoff && wave > kHandoffWaitWave);
        MixedKernels kernels;
        kernels.aic_kernel_id = vector ? INVALID_KERNEL_ID : 0;
        if (mix || vector) kernels.aiv0_kernel_id = 1;
        if (mix) kernels.aiv1_kernel_id = 1;
        const int32_t roles = mix ? kMixRoles : (vector ? kVectorRoles : 1);
        CoreTaskArgs task;
        task.add_no_dep(out);
        task.add_scalar(wave);
        task.add_scalar(clusters);
        task.add_scalar(capacity);
        task.add_scalar(roles);
        task.add_scalar(static_cast<int32_t>(scenario));
        task.launch_spec.set_block_num(vector ? rt_available_aiv_count() : clusters);
        task.launch_spec.set_require_sync_start(true);
        task.launch_spec.set_may_defer(scenario == Scenario::AicDefer && wave == 0);
        const TaskId fanin[] = {previous, side};
        if (wave > 0) {
            const bool needs_side =
                (scenario == Scenario::AicFanin && wave == 1) || (handoff && wave == kHandoffWaitWave);
            task.set_dependencies(fanin, needs_side ? 2 : 1);
        }
        previous = rt_submit_task(kernels, task).task_id();
        if (wave == 0 && scenario == Scenario::AicDefer) {
            CoreTaskArgs publisher;
            publisher.add_no_dep(out);
            publisher.add_scalar(previous.local_id());
            rt_submit_aiv_task(2, publisher);
        }
    }
}
