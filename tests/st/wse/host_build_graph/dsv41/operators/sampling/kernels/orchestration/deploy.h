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

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"

namespace dsv41::sampling {
using Shards = std::array<Tensor, Ranks>;
using Cores = std::array<unsigned, Ranks>;

inline void preflight(const Shards &scores, const Tensor &result, const Shards &workspace, const Cores &cores) {
    std::array<bool, PhysicalCoreCount> seen{};
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        const auto core = cores[rank];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid Sampling placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        if (scores[rank].ndims != 1 || workspace[rank].ndims != 1 || scores[rank].manual_dep ||
            workspace[rank].manual_dep || workspace[rank].nbytes() != 10 * 1024 ||
            (!rank && (result.ndims != 1 || result.manual_dep)))
            throw std::invalid_argument("invalid Sampling views");
        const auto bytes = vocab::score_bytes(rank);
        orchestration::workspace_offset(
            window, scores[rank], workspace[rank], bytes, sizeof(Workspace), alignof(Workspace)
        );
        if (!rank) {
            orchestration::workspace_offset(
                window, result, workspace[rank], sizeof(Result), sizeof(Workspace), alignof(Result)
            );
            orchestration::workspace_offset(window, result, scores[rank], sizeof(Result), bytes, alignof(Result));
        }
    }
}

inline void deploy(const Shards &scores, const Tensor &result, const Shards &workspace, const Cores &cores) {
    Tables tables{};
    std::array<Workspace *, Ranks> frames{};
    Shards state{}, output{};
    std::vector<CoreTaskArgs> blocks(Ranks);
    WseLaunchSpec launch;
    launch.thread_num = PeCount;
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        const auto core = cores[rank];
        const auto window = rt_wse_local_sram(core);
        const auto &frame = workspace[rank];
        const auto address = frame.buffer.addr + frame.start_offset;
        frames[rank] = reinterpret_cast<Workspace *>(address);
        auto at = [offset = static_cast<uint32_t>(address - window.base)](uint32_t field) {
            return offset + field;
        };
        tables.group.members[rank] = {rt_wse_device_id(), core};
        tables.scores[rank] = {at(offsetof(Workspace, local)),         sizeof(Workspace::local),
                               at(offsetof(Workspace, maximum)),       sizeof(Workspace::maximum),
                               at(offsetof(Workspace, score_scratch)), Scores.scratch_bytes,
                               at(offsetof(Workspace, score_counts)),  Scores.counter_count};
        const uint32_t destination = rank ? 0 : result.buffer.addr + result.start_offset - window.base;
        tables.ids[rank] = {
            at(offsetof(Workspace, candidates)),
            sizeof(Workspace::candidates),
            destination,
            rank ? 0u : static_cast<unsigned>(sizeof(Result::predictions)),
            at(offsetof(Workspace, id_scratch)),
            Ids.scratch_bytes,
            at(offsetof(Workspace, id_counts)),
            Ids.counter_count
        };
        // The reduce writes final predictions only on rank 0. Other ranks produce
        // their private candidate vector in the same output argument slot.
        constexpr auto ids = offsetof(Workspace, candidates);
        state[rank] = frame.slice(0, 0, rank ? ids : sizeof(Workspace));
        output[rank] = rank ? frame.slice(0, ids, ids + sizeof(Workspace::candidates)) : result;
        blocks[rank].add_input(scores[rank]);
        blocks[rank].add_inout(state[rank]);
        blocks[rank].add_output(output[rank]);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[rank]);
    }
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        tables.group.local_rank = rank;
        frames[rank]->tables = tables;
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Ranks);
    rt_submit_wse_task(254, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("Sampling submission failed");
}
}  // namespace dsv41::sampling
