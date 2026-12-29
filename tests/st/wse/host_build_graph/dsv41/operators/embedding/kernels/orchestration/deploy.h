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
#include <array>
#include <vector>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"

namespace dsv41::embedding {
using Shards = std::array<Tensor, 120>;
using Cores = std::array<unsigned, 120>;
inline void preflight(
    const Shards &table, const Shards &workspace, const Shards &x, const Shards &mix, const Cores &cores, unsigned n,
    const std::array<unsigned, 8> &ids
) {
    if (!n || n > 8) throw std::invalid_argument("invalid valid row count");
    for (unsigned row = 0; row < n; ++row)
        if (ids[row] >= vocab::Size) throw std::invalid_argument("invalid embedding ID");
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned r = 0; r < 120; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid embedding placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        const unsigned bytes = (vocab::boundary(r + 1) - vocab::boundary(r)) * 10240;
        orchestration::workspace_offset(window, table[r], workspace[r], bytes, sizeof(Workspace), alignof(Workspace));
        orchestration::workspace_offset(window, x[r], workspace[r], 4096, sizeof(Workspace), alignof(Workspace));
        orchestration::workspace_offset(window, mix[r], workspace[r], 128, sizeof(Workspace), alignof(Workspace));
        orchestration::workspace_offset(window, table[r], x[r], bytes, 4096, 2);
        orchestration::workspace_offset(window, table[r], mix[r], bytes, 128, 4);
        orchestration::workspace_offset(window, x[r], mix[r], 4096, 128, 4);
    }
}
inline void deploy(
    const Shards &table, const Shards &workspace, const Shards &x, const Shards &mix, const Cores &cores, unsigned n,
    const std::array<unsigned, 8> &ids
) {
    std::vector<CoreTaskArgs> blocks(120);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    wse::CollectiveGroup<120> group{};
    std::array<unsigned, 80> destinations{};
    for (unsigned r = 0; r < 120; ++r) {
        group.members[r] = {rt_wse_device_id(), cores[r]};
        if (r < 80)
            destinations[r] = workspace[r].buffer.addr + workspace[r].start_offset - rt_wse_local_sram(cores[r]).base;
    }
    for (unsigned r = 0; r < 120; ++r) {
        auto &state = *reinterpret_cast<Workspace *>(workspace[r].buffer.addr + workspace[r].start_offset);
        group.local_rank = r;
        state.group = group;
        state.source = table[r].buffer.addr + table[r].start_offset - rt_wse_local_sram(cores[r]).base;
        state.valid = n;
        std::copy_n(ids.begin(), n, state.ids);
        std::copy(destinations.begin(), destinations.end(), state.destinations);
        blocks[r].add_input(table[r]);
        blocks[r].add_inout(workspace[r]);
        blocks[r].add_output(x[r]);
        blocks[r].add_output(mix[r]);
        spec.placement.emplace_back(cores[r]);
        spec.block_args.push_back(&blocks[r]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(120);
    rt_submit_wse_task(233, invocation, spec);
    if (rt_is_fatal()) throw std::runtime_error("embedding submission failed");
}
}  // namespace dsv41::embedding
