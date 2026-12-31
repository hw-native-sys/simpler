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
#include <vector>
#include "orchestration_api.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {.expected_arg_count = 9}; }

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &args) {
    rt_wse_bind_sram(5);
    const bool rounds = args.scalar<uint32_t>(0);
    enum class Path : uint32_t { Reader, Either, Both };
    const auto path = static_cast<Path>(args.scalar<uint32_t>(1));
    const auto &src = args.tensor(0).ref(), &aux = args.tensor(1).ref();
    const auto &out = args.tensor(3).ref(), &other = args.tensor(4).ref();
    const uint32_t half = 512, full = 1024;
    const TensorCreateInfo packet(&half, 1, DataType::UINT8), buffer(&full, 1, DataType::UINT8);
    const auto x = rt_wse_tensor(0, packet, DepMode::DATA_DRIVEN);
    const auto a = rounds ? rt_wse_tensor(2, packet, DepMode::DATA_DRIVEN) : rt_wse_tensor(2, buffer);
    const auto copy = [](uint32_t core, const auto &from, const auto &to, bool notify,
                         const std::vector<TaskId> &deps = {}) {
        CoreTaskArgs op;
        op.add_input(from);
        op.add_output(to);
        if (notify) op.add_scalar(0, 0);
        if (!deps.empty()) op.set_dependencies(deps.data(), deps.size());
        return rt_submit_wse_task(notify ? 1 : 0, op, {.placement = {{core}}}).task_id();
    };

    const auto first = copy(2, src.slice(0, 0, half), x, true);
    const auto read = copy(0, x, out.slice(0, 0, half), false);
    const auto relay = [&] {
        return copy(0, aux.slice(0, 0, half), out.slice(0, full, full + half), false);
    };
    std::vector<TaskId> deps;
    if (path == Path::Either) deps.push_back(read);
    if (path == Path::Both) deps.push_back(relay());
    copy(2, rounds ? args.tensor(2).ref() : src.slice(0, 0, full), a, rounds, deps);
    std::vector<TaskId> rewrite{first};
    if (path != Path::Both) rewrite.push_back(relay());
    copy(2, src.slice(0, half, full), x, true, rewrite);
    const auto last = copy(0, x, out.slice(0, half, full), false);
    const auto gate = copy(0, aux.slice(0, half, full), out.slice(0, full + half, 2 * full), false, {last});

    // T8 must stay before T7 to share the slot or to precede the rewrite on Core 0.
    if (rounds) {
        const auto next = copy(2, src.slice(0, full, 2 * full), other.slice(0, full, 2 * full), false, {gate});
        copy(2, a, other.slice(0, 0, half), false);
        copy(0, aux.slice(0, 0, half), a, true, {next});
        copy(2, a, other.slice(0, half, full), false);
    } else {
        const auto b = rt_wse_tensor(2, buffer);
        copy(2, src.slice(0, full, 2 * full), b, false, {gate});
        copy(2, a, other.slice(0, 0, full), false);
        copy(2, b, other.slice(0, full, 2 * full), false);
    }
}
