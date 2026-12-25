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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using wse::UrmaAccess;
    using wse::UrmaMemory;
    const uint32_t device = rt_wse_device_id(), peer = args.scalar<uint32_t>(0);
    if (device != peer) {
        for (unsigned i = 0; i < 5; ++i) {
            const auto &tensor = args.tensor(i).ref();
            const auto address = tensor.buffer.addr + tensor.start_offset * sizeof(uint32_t);
            const auto memory = (i == 1 || i == 3) ? UrmaMemory::Global : UrmaMemory::Sram;
            const auto access = i < 2 ? UrmaAccess::Read : (i < 4 ? UrmaAccess::Write : UrmaAccess::Notify);
            rt_wse_register_urma_window({2, i + 1, 1, access, address, tensor.nbytes(), memory});
        }
    }
    CoreTaskArgs task;
    task.add_inout(
        args.tensor(0).ref(), args.tensor(1).ref(), args.tensor(2).ref(), args.tensor(3).ref(), args.tensor(4).ref()
    );
    task.add_scalar(device);
    task.add_scalar(peer);
    task.add_scalar(args.scalar(1));
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
