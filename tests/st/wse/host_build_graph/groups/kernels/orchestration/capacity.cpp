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
    auto submit = [&](uint32_t first, uint32_t count, uint32_t a, uint32_t b, const TaskId *after = nullptr) {
        CoreTaskArgs task;
        // Each PE owns its Core's marker. Only the explicit dependency orders slot reuse.
        task.add_no_dep(args.tensor(0).ref());
        task.add_scalar(first, count);
        if (after) task.set_dependencies(after, 1);
        task.launch_spec.set_block_num(2);
        WseLaunchSpec launch;
        launch.placement = {{a, {2}}, {b, {2}}};
        for (uint32_t id = first; id < first + count; ++id) {
            rt_define_wse_group(id, {{a, 2}, {b, 2}});
            launch.group_ids.push_back(id);
        }
        return rt_submit_wse_task(0, task, launch).task_id();
    };
    const auto mode = args.scalar<unsigned>(0);
    if (mode == 1) {
        submit(0, 16, 0, 1);
        submit(16, 1, 2, 3);
        return;
    }
    if (mode == 2) {
        submit(64, 8, 59, 60);
        submit(0, 1, 89, 90);
        return;
    }
    if (mode == 3) {
        submit(0, 1, 0, 1);
        submit(0, 1, 36, 37);
        return;
    }
    if (mode == 4) {
        submit(64, 1, 29, 30);
        submit(65, 1, 59, 60);
        submit(66, 1, 89, 90);
        return;
    }
    const auto local = submit(0, 16, 0, 1);
    submit(16, 16, 37, 38);
    submit(32, 16, 72, 73);
    submit(48, 16, 112, 113);
    const auto cross = submit(64, 8, 59, 60);
    submit(0, 1, 2, 3, &local);
    submit(WSE_GROUP_COUNT - 1, 1, 89, 90, &cross);
}
