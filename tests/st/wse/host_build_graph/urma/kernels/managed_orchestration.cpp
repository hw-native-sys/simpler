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

enum class Case : uint32_t {
    Valid,
    WriteInput,
    UpdateInput,
    NotifyInput,
    NotifyPool,
    Overrun,
    ReadOutput,
    UpdateOutput,
    WriteOutput
};

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 7}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    using wse::UrmaAccess;
    using wse::UrmaMemory;
    rt_wse_bind_sram(4);
    if (rt_is_fatal()) return;
    const uint32_t device = rt_wse_device_id(), peer = args.scalar<uint32_t>(0);
    const auto mode = static_cast<Case>(args.scalar<uint32_t>(1));
    const auto address = [&](unsigned i) {
        const auto &t = args.tensor(i).ref();
        return t.buffer.addr + t.start_offset;
    };
    if (device < peer) {
        rt_wse_register_urma_window({2, 1, 1, UrmaAccess::Read, address(0), 32, UrmaMemory::Global});
    } else {
        auto access = UrmaAccess::Write;
        if (mode == Case::ReadOutput) access = UrmaAccess::Read;
        if (mode == Case::UpdateInput || mode == Case::UpdateOutput) access = UrmaAccess::ReadWrite;
        const auto dst = mode == Case::WriteInput || mode == Case::UpdateInput ? address(0) : address(2);
        const auto notice = mode == Case::NotifyPool ? address(4) : address(mode == Case::NotifyInput ? 1 : 3);
        rt_wse_register_urma_window({2, 1, 1, access, dst, mode == Case::Overrun ? 36u : 32u, UrmaMemory::Global});
        rt_wse_register_urma_window({2, 2, 1, UrmaAccess::Notify, notice, 4});
    }
    CoreTaskArgs task;
    task.add_input(args.tensor(0).ref(), args.tensor(1).ref());
    if (mode >= Case::ReadOutput) task.add_output(args.tensor(2).ref());
    else task.add_inout(args.tensor(2).ref());
    task.add_inout(args.tensor(3).ref());
    task.add_scalar(device);
    task.add_scalar(peer);
    task.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, task, {.thread_num = 1, .placement = {{2, {0}}}});
}
