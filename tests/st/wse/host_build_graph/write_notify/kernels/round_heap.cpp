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
    enum class Mode : uint32_t { Local, RemoteAfterCopy, RemoteUnordered, CopyAfterRead, WriterUnordered };
    const auto mode = static_cast<Mode>(args.scalar<uint32_t>(0));
    const uint32_t core = mode == Mode::Local ? 0 : 2;
    const bool writer_side = mode == Mode::CopyAfterRead || mode == Mode::WriterUnordered;
    const uint32_t work_core = writer_side ? core : 0;
    const uint32_t half = 512, bytes = 1152;
    const TensorCreateInfo info(&half, 1, DataType::UINT8);
    const auto packet = rt_wse_tensor(0, info, DepMode::DATA_DRIVEN);
    const auto copy = [](uint32_t src_core, const auto &src, const auto &dst, const TaskId *wait = nullptr) {
        CoreTaskArgs op;
        op.add_input(src);
        op.add_output(dst);
        if (wait) op.set_dependencies(wait, 1);
        return rt_submit_wse_task(0, op, {.placement = {{src_core}}}).task_id();
    };
    // Put the intermediate copy on either end of the cross-Core completion edge.
    TaskId before_rewrite{}, reader{};
    for (uint32_t pos : {0u, half}) {
        CoreTaskArgs load;
        const auto input = source.slice(0, pos, pos + half);
        load.add_input(input);
        load.add_output(packet);
        load.add_scalar(0, 0);
        if (pos && (writer_side || mode == Mode::RemoteAfterCopy)) load.set_dependencies(&before_rewrite, 1);
        const auto writer = rt_submit_wse_task(1, load, {.placement = {{core}}}).task_id();
        reader = copy(0, packet, readback.slice(0, pos, pos + half));
        if (!pos && mode != Mode::Local) {
            const auto middle = copy(
                work_core, args.tensor(1).ref(), args.tensor(4).ref(), mode == Mode::CopyAfterRead ? &reader : nullptr
            );
            before_rewrite = writer_side ? writer : middle;
        }
    }
    const auto tmp = rt_wse_tensor(work_core, TensorCreateInfo(&bytes, 1, DataType::UINT8));
    copy(work_core, writer_side ? source : readback, tmp.slice(0, 0, 1024), writer_side ? &reader : nullptr);
    for (uint32_t pos : {0u, half}) {
        const auto slot = rt_wse_tensor(work_core, info);
        copy(work_core, tmp.slice(0, pos, pos + half), slot);
        copy(work_core, slot, remote.slice(0, pos, pos + half));
    }
}
