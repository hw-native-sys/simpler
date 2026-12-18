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
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 2}; }
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const auto device = uint32_t(rt_wse_device_id());
    const auto mode = args.scalar<unsigned>(0);
    const unsigned count = mode == 2 ? 8 : 1;
    auto submit = [&](unsigned stage, std::vector<WseBlockPlacement> placement, const TaskId *dependencies,
                      unsigned n) {
        CoreTaskArgs task;
        task.add_no_dep(args.tensor(0).ref());
        task.add_scalar(stage, count);
        task.set_dependencies(dependencies, n);
        task.launch_spec.set_block_num(placement.size());
        if (placement.size() > 1) task.launch_spec.set_require_sync_start(true);
        WseLaunchSpec launch;
        launch.placement = std::move(placement);
        for (unsigned id = 0; id < count; ++id)
            launch.group_ids.push_back(id);
        return rt_submit_wse_task(0, task, launch).task_id();
    };
    if (mode == 6) {
        rt_define_wse_group(0, {{device, 2, 0}, {device, 2, 1}});
        auto first = submit(0, {{2, {0, 1}}}, nullptr, 0);
        rt_define_wse_group(0, {{device, 2, 2}, {device, 2, 3}});
        submit(1, {{2, {2, 3}}}, &first, 1);
        return;
    }
    for (unsigned id = 0; id < count; ++id)
        rt_define_wse_group(id, {{device, 2, 0}, {device, 4, 0}, {device, 6, 0}, {device, 8, 0}});
    if (mode == 5) rt_define_wse_group(8, {{device, 2, 0}});
    auto left = submit(0, {{2, {0}}, {4, {0}}}, nullptr, 0);
    if (mode == 7) {
        // This would deadlock if the first task were released before admission.
        submit(0, {{6, {0}}, {8, {0}}}, &left, 1);
        return;
    }
    TaskId ready[] = {left, submit(0, {{6, {0}}, {8, {0}}}, nullptr, 0)};
    if (mode == 1 || mode == 4) {
        rt_define_wse_group(0, {{device, 10, 1}, {device, 12, 1}});
        submit(1, {{10, {mode == 4 ? 2u : 1u}}, {12, {1}}}, ready, 2);
    } else if (mode == 3) {
        submit(1, {{2, {0}}, {4, {0}}, {6, {0}}, {8, {0}}}, ready, 2);
    }
}
