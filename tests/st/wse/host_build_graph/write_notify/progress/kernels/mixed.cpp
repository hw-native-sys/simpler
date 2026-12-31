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
#include "handoff.h"
#include <cstring>

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 6}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(5);
    rt_define_wse_group(0, {{6, 0}, {2, 0}});
    const uint32_t bytes[]{72};
    auto scratch = rt_wse_tensor(2, TensorCreateInfo(bytes, 1, DataType::UINT8));
    if (rt_is_fatal()) return;
    CoreTaskArgs transfer, group, publish;
    transfer.add_input(args.tensor(0).ref());
    transfer.add_output(args.tensor(1).ref());
    const auto copied = rt_submit_wse_task(1, transfer, {.placement = {{6}}}).task_id();

    group.launch_spec.set_block_num(2);
    group.add_input(args.tensor(0).ref());
    group.add_output(scratch);
    // The graph binds the scratch root after orchestration. Its descriptors
    // carry offsets relative to that root until the final address is available.
    const auto &source = args.tensor(0).ref();
    const auto from = source.buffer.addr + source.start_offset - rt_wse_local_sram(6).base;
    const auto device = rt_wse_device_id();
    Handoff table{
        {0, {{{device, 6}, {device, 2}}}},
        rt_wse_local_sram(2).base,
        {1, static_cast<uint32_t>(from), 0, 64, 64},
        {64, 64}
    };
    for (unsigned rank = 0; rank < 2; ++rank) {
        const auto &slot = args.tensor(3 + rank).ref();
        table.group.local_rank = rank;
        if (slot.nbytes() < sizeof(table)) throw std::invalid_argument("Short handoff table");
        std::memcpy(reinterpret_cast<void *>(slot.buffer.addr + slot.start_offset), &table, sizeof(table));
        group.add_input(slot);
    }
    group.add_scalar(args.scalar<uint32_t>(0));
    group.add_scalar(args.scalar<uint32_t>(1));
    rt_submit_wse_task(0, group, {.placement = {{6}, {2}}, .group_ids = {0}});

    publish.add_input(scratch);
    publish.set_dependencies(&copied, 1);
    publish.add_output(args.tensor(2).ref());
    rt_submit_wse_task(1, publish, {.placement = {{2}}});
}
