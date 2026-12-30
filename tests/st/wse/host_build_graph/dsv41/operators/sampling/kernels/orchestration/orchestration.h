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
#include <stdexcept>
#include "orchestration_api.h"
#include "layout.h"

// ── Business Types ────────────────────

namespace dsv41::sampling {
using Shards = std::array<Tensor, Ranks>;
using Cores = std::array<unsigned, Ranks>;

// ── Business Orchestration ────────────

inline void preflight(const Shards &scores, const Tensor &result, const Shards &workspace, const Cores &cores) {
    std::array<bool, 144> seen{};
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        const auto core = cores[rank];
        if (core >= seen.size() || seen[core]) throw std::invalid_argument("invalid Sampling placement");
        seen[core] = true;
        const auto window = rt_wse_local_sram(core);
        if (scores[rank].ndims != 1 || workspace[rank].ndims != 1 || scores[rank].manual_dep ||
            workspace[rank].manual_dep || workspace[rank].nbytes() != 10 * 1024 ||
            (!rank && (result.ndims != 1 || result.manual_dep)))
            throw std::invalid_argument("invalid Sampling views");

        auto checked = [&](const Tensor &view, unsigned bytes, unsigned alignment) {
            const auto address = view.buffer.addr + view.start_offset;
            if (view.dtype != DataType::UINT8 || !view.is_device_memory() || !view.is_contiguous ||
                address < view.buffer.addr || view.nbytes() != bytes || address < window.base || bytes > window.bytes ||
                address - window.base > window.bytes - bytes || address % alignment ||
                (address - window.base) % alignment)
                throw std::invalid_argument("invalid sampling SRAM shard");
            return address;
        };

        const auto bytes = vocab::score_bytes(rank);
        const auto source = checked(scores[rank], bytes, alignof(Workspace));
        const auto state = checked(workspace[rank], 10240, alignof(Workspace));
        if (source < state + 10240 && state < source + bytes)
            throw std::invalid_argument("sampling state overlaps scores");
        if (!rank) {
            const auto output = checked(result, sizeof(Result), alignof(Result));
            if ((output < source + bytes && source < output + sizeof(Result)) ||
                (output < state + 10240 && state < output + sizeof(Result)))
                throw std::invalid_argument("sampling result overlaps scores or state");
        }
    }
}

// ── Leaf Tasks ────────────────────────

inline void
bind_collectives(Tables &tables, unsigned rank, unsigned core, uint32_t offset, const Tensor &result, uint64_t base);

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
        bind_collectives(tables, rank, core, address - window.base, result, window.base);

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
    // Each frame receives the complete ordered group before K254 may read it.
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        tables.group.local_rank = rank;
        frames[rank]->tables = tables;
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Ranks);
    rt_submit_wse_task(254, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("Sampling submission failed");
}

// The FP32 MAX allreduce precedes the INT32 MIN reduction to vocabulary rank zero.
inline void
bind_collectives(Tables &tables, unsigned rank, unsigned core, uint32_t offset, const Tensor &result, uint64_t base) {
    auto at = [offset](uint32_t field) {
        return offset + field;
    };
    tables.group.members[rank] = {rt_wse_device_id(), core};
    tables.scores[rank] = {at(offsetof(Workspace, local)),         sizeof(Workspace::local),
                           at(offsetof(Workspace, maximum)),       sizeof(Workspace::maximum),
                           at(offsetof(Workspace, score_scratch)), Scores.scratch_bytes,
                           at(offsetof(Workspace, score_counts)),  Scores.counter_count};
    const uint32_t destination = rank ? 0 : result.buffer.addr + result.start_offset - base;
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
}
}  // namespace dsv41::sampling
