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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(6);
    rt_define_wse_group(0, {{1, 0}, {0, 0}});
    CoreTaskArgs peer;
    peer.add_scalar(-1);
    const auto remote = rt_submit_wse_task(0, peer, {.placement = {{1}}, .group_ids = {0}}).task_id();

    // C can reuse B after its send. Reusing A would make the barrier wait
    // for the first send, which itself waits for the remote member to exit.
    const uint32_t shape[]{512};
    const TensorCreateInfo info(shape, 1, DataType::UINT8);
    TaskId previous;
    for (int i = 0; i < 3; ++i) {
        const auto output = rt_wse_tensor(0, info);
        CoreTaskArgs write, send;
        write.add_input(args.tensor(i).ref(), args.tensor(i).ref());
        write.add_output(output);
        write.add_scalar(0, i == 2 ? 2 : 0);
        WseLaunchSpec launch{.placement = {{0}}};
        if (i == 2) {
            write.set_dependencies(&previous, 1);
            launch.group_ids = {0};
        }
        rt_submit_wse_task(1, write, launch);
        send.add_input(output);
        send.add_output(args.tensor(3 + i).ref());
        if (!i) send.set_dependencies(&remote, 1);
        previous = rt_submit_wse_task(3, send, {.placement = {{0}}}).task_id();
    }
    if (args.scalar<int32_t>(0)) {
        const auto packet = rt_wse_tensor(2, info, DepMode::DATA_DRIVEN);
        const auto copy = rt_wse_tensor(2, info);
        CoreTaskArgs publish, read;
        publish.add_input(args.tensor(0).ref());
        publish.add_output(packet);
        publish.add_scalar(0, 0);
        rt_submit_wse_task(2, publish, {.placement = {{0}}});
        read.add_input(packet);
        read.add_output(copy);
        rt_submit_wse_task(3, read, {.placement = {{2}}});
    }
}
