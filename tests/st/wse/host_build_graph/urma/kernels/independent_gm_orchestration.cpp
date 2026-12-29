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

namespace {
constexpr uint64_t OFFSET = 65536;
void submit(
    const simpler::hbg::Tensor &tensor, bool output, uint64_t peer, uint32_t rank, uint32_t action, uint64_t local_l2
) {
    CoreTaskArgs task;
    if (output) task.add_output(tensor);
    else task.add_input(tensor);
    task.add_scalar(peer);
    task.add_scalar(rank);
    task.add_scalar(action);
    task.add_scalar(local_l2);
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(output ? 1 : 0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 5}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t rank = args.scalar(0), mode = args.scalar(1), shape[] = {16};
    const uint64_t peer = args.scalar(2), local_l2 = args.scalar(3);
    const auto local = rt_global_tensor(rt_wse_device_id(), OFFSET, shape, 1, DataType::UINT32);
    if (rt_is_fatal()) return;
    if (rank == 0) {
        if (mode == 2) submit(local, true, peer, 1, 0, local_l2);  // Output-only producer, then a local consumer.
        if (mode == 3) {
            const auto unrelated = rt_global_tensor(rt_wse_device_id(), 2 * OFFSET, shape, 1, DataType::UINT32);
            submit(unrelated, false, peer, 1, 0, local_l2);  // Constructing the source alone proves no role.
        } else {
            submit(local, false, peer, 1, mode == 0 ? 1 : 0, local_l2);
        }
    } else {
        submit(local, true, peer, 0, mode == 0 ? 0 : 2, local_l2);
    }
}
