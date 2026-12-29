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
#pragma once
#include "history_layout.h"
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include <vector>

namespace dsv41::mla_prolog {
inline void preflight_context(
    const std::array<Tensor, 80> &c, const std::array<Tensor, 40> &hidden, const std::array<Tensor, 120> &workspace,
    const std::array<unsigned, 120> &placement
) {
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned r = 0; r < 120; ++r) {
        const auto core = placement[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("duplicate history Core");
        seen[core] = true;
        const auto local = rt_wse_local_sram(core);
        orchestration::workspace_offset(
            local, r < 80 ? c[r] : hidden[r - 80], workspace[r], r < 80 ? 1024 : 2048, sizeof(HistoryScratch),
            alignof(HistoryScratch)
        );
    }
}

inline void deliver_context(
    const std::array<Tensor, 80> &c, const std::array<Tensor, 40> &hidden, const std::array<Tensor, 120> &workspace,
    const std::array<unsigned, 120> &placement
) {
    std::vector<CoreTaskArgs> blocks(120);
    std::vector<Tensor> sources(120), outputs(120);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    wse::CollectiveGroup<120> group{};
    const auto offset = [&](unsigned r, const Tensor &view) {
        return static_cast<uint32_t>(view.buffer.addr + view.start_offset - rt_wse_local_sram(placement[r]).base);
    };
    for (unsigned r = 0; r < 120; ++r)
        group.members[r] = {rt_wse_device_id(), placement[r]};
    for (unsigned r = 0; r < 120; ++r) {
        auto &state = *reinterpret_cast<HistoryScratch *>(workspace[r].buffer.addr + workspace[r].start_offset);
        group.local_rank = r;
        state.group = group;
        const auto dest = r < 80 ? r / 2 : r - 80;
        outputs[r] = hidden[dest];
        // Two disjoint 1024-byte halves. Only the receiving Block publishes the complete output.
        if (r < 80) {
            sources[r] = c[r];
            state.send = {
                80 + dest, offset(r, sources[r]), offset(80 + dest, outputs[r]) + (r % 2) * 1024, 1024,
                offset(80 + dest, workspace[80 + dest])
            };
            state.receive = {0, 0};
            outputs[r] = outputs[r].slice(0, (r % 2) * 1024, (r % 2 + 1) * 1024);
        } else {
            sources[r] = c[2 * dest];
            state.receive = {offset(r, workspace[r]), 2048};
        }
        sources[r].manual_dep = r >= 80;
        outputs[r].manual_dep = r < 80;
        blocks[r].add_input(sources[r]);
        blocks[r].add_output(outputs[r]);
        blocks[r].add_inout(workspace[r]);
        launch.placement.emplace_back(placement[r]);
        launch.block_args.push_back(&blocks[r]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(231, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit history delivery");
}
}  // namespace dsv41::mla_prolog
