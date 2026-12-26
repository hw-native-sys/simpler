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
#include "wse/urma_types.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 4}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    const uint32_t device = rt_wse_device_id(), base = device / 4 * 4;
    rt_define_wse_domain_group(0, {{base, 2, 0}, {base + 1, 2, 0}, {base + 2, 2, 0}, {base + 3, 2, 0}});
    const auto &pool = args.tensor(0).ref();
    const auto &notice = args.tensor(1).ref();
    if (device == base + 3) {
        rt_wse_register_urma_window(
            {2, 1, 1, wse::UrmaAccess::ReadWrite, pool.buffer.addr + pool.start_offset * sizeof(uint32_t),
             pool.nbytes(), wse::UrmaMemory::Global}
        );
        rt_wse_register_urma_window(
            {2, 2, 1, wse::UrmaAccess::Notify, notice.buffer.addr + notice.start_offset * sizeof(uint32_t),
             notice.nbytes()}
        );
    }
    CoreTaskArgs task;
    task.add_inout(pool, notice);
    task.add_scalar(args.scalar(0));
    task.add_scalar(args.scalar(1));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.placement = {{2, {0}}}, .group_ids = {0}});
}
