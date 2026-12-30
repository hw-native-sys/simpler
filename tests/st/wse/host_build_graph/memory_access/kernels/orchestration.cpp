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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    CoreTaskArgs ss;
    ss.add_input(args.tensor(0).ref());
    ss.add_output(args.tensor(1).ref(), args.tensor(4).ref());
    const TaskId produced = rt_submit_wse_task(0, ss, {.placement = {{2, {2}}}}).task_id();

    CoreTaskArgs group;
    CoreTaskArgs left, right;
    left.add_input(args.tensor(1).ref());
    left.add_output(args.tensor(2).ref());
    right.add_input(args.tensor(4).ref());
    right.add_output(args.tensor(3).ref());
    group.set_dependencies(&produced, 1);
    group.launch_spec.set_block_num(2);
    group.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(1, group, {.placement = {{2, {2}}, {6, {3}}}, .block_args = {&left, &right}});
}
