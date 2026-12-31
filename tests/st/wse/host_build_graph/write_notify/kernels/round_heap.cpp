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

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 8}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(5);
    const auto &source = args.tensor(0).ref(), &readback = args.tensor(2).ref(), &remote = args.tensor(3).ref();
    enum class Mode : uint32_t { Local, RemoteAfterCopy, RemoteUnordered };
    const auto mode = static_cast<Mode>(args.scalar<uint32_t>(0));
    const uint32_t core = mode == Mode::Local ? 0 : 2;
    const uint32_t half = 512, bytes = 1152;
    const TensorCreateInfo info(&half, 1, DataType::UINT8);
    const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    const auto copy = [](const auto &src, const auto &dst) {
        CoreTaskArgs op;
        op.add_input(src);
        op.add_output(dst);
        return rt_submit_wse_task(0, op, {.placement = {{0}}}).task_id();
    };
    // A remote rewrite can follow the first read via a separate local copy.
    TaskId middle{};
    for (uint32_t pos : {0u, half}) {
        CoreTaskArgs load;
        const auto input = source.slice(0, pos, pos + half);
        load.add_input(input);
        load.add_output(packet);
        load.add_scalar(0, 0);
        if (pos && mode == Mode::RemoteAfterCopy) load.set_dependencies(&middle, 1);
        rt_submit_wse_task(1, load, {.placement = {{core}}});
        copy(packet, readback.slice(0, pos, pos + half));
        if (!pos && mode != Mode::Local) middle = copy(args.tensor(1).ref(), args.tensor(4).ref());
    }
    const auto tmp = rt_wse_tensor(0, TensorCreateInfo(&bytes, 1, DataType::UINT8));
    copy(readback, tmp.slice(0, 0, 1024));
    for (uint32_t pos : {0u, half}) {
        const auto slot = rt_wse_tensor(0, info);
        copy(tmp.slice(0, pos, pos + half), slot);
        copy(slot, remote.slice(0, pos, pos + half));
    }
}
