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

namespace dsv41::projection {
using Shards = std::array<Tensor, 80>;
using Cores = std::array<unsigned, 80>;
inline void preflight(
    const Shards &features, const Shards &weights, const Shards &gamma, const Shards &c, const Shards &workspace,
    const Cores &cores, unsigned n
) {
    if (!n || n > 8) throw std::invalid_argument("invalid valid row count");
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned r = 0; r < 80; ++r) {
        const auto core = cores[r];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid projection placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        for (const auto *input : {&features[r], &weights[r], &gamma[r]}) {
            const auto bytes = input == &features[r] ? 8 * Width * 2 : input == &weights[r] ? 64 * Width * 2 : 128;
            orchestration::workspace_offset(window, *input, workspace[r], bytes, sizeof(Workspace), alignof(Workspace));
            orchestration::workspace_offset(window, *input, c[r], bytes, 1024, 2);
        }
        orchestration::workspace_offset(window, c[r], workspace[r], 1024, sizeof(Workspace), alignof(Workspace));
    }
}
inline void deploy(
    const Shards &features, const Shards &weights, const Shards &gamma, const Shards &c, const Shards &workspace,
    const Cores &cores, unsigned n
) {
    std::vector<CoreTaskArgs> blocks(80);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    std::array<orchestration::Placement, Ranks> members{};
    std::array<uint8_t *, Ranks> frames{};
    for (unsigned r = 0; r < 80; ++r) {
        auto address = workspace[r].buffer.addr + workspace[r].start_offset;
        frames[r] = reinterpret_cast<uint8_t *>(address);
        members[r] = {rt_wse_device_id(), cores[r], static_cast<uint32_t>(address - rt_wse_local_sram(cores[r]).base)};
        blocks[r].add_input(features[r]);
        blocks[r].add_input(weights[r]);
        blocks[r].add_input(gamma[r]);
        blocks[r].add_output(c[r]);
        blocks[r].add_inout(workspace[r]);
        spec.placement.emplace_back(cores[r]);
        spec.block_args.push_back(&blocks[r]);
    }
    orchestration::prepare_tables<Ranks>(
        members, frames, offsetof(Workspace, group), offsetof(Workspace, ready), sizeof(Workspace), buffer
    );
    for (auto *frame : frames)
        reinterpret_cast<Workspace *>(frame)->valid = n;
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(80);
    rt_submit_wse_task(236, invocation, spec);
    if (rt_is_fatal()) throw std::runtime_error("projection submission failed");
}
}  // namespace dsv41::projection
