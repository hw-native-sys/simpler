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
#include "head_layout.h"

namespace dsv41::hc_head {
using HiddenShards = std::array<Tensor, HiddenRanks>;
using VocabShards = std::array<Tensor, VocabRanks>;

inline void deploy(
    const HiddenShards &x, const HiddenShards &pre, const HiddenShards &gamma, const HiddenShards &h,
    const HiddenShards &z, const VocabShards &replicas, const VocabShards &workspace,
    const std::array<unsigned, VocabRanks> &cores, unsigned valid_rows
) {
    Tables<HiddenRanks> square{};
    Tables<VocabRanks> replica{};
    HiddenShards stats{};
    VocabShards distribution{}, inputs{};
    std::vector<CoreTaskArgs> mix(HiddenRanks), distribute(VocabRanks);
    WseLaunchSpec hc, gather;
    hc.thread_num = gather.thread_num = 4;
    for (unsigned rank = 0; rank < VocabRanks; ++rank) {
        const auto core = cores[rank];
        const auto window = rt_wse_local_sram(core);
        const auto &frame = workspace[rank];
        const uint32_t start = frame.buffer.addr + frame.start_offset - window.base;
        const uint32_t scatter = start + sizeof(Statistics);
        const uint32_t source = rank < HiddenRanks ? z[rank].buffer.addr + z[rank].start_offset - window.base : 0;
        replica.group.members[rank] = {rt_wse_device_id(), core};
        replica.buffers[rank] = {
            source,
            Hidden[rank].bytes,
            static_cast<uint32_t>(scatter + offsetof(Distribution, packed)),
            sizeof(Distribution::packed),
            0,
            0,
            static_cast<uint32_t>(scatter + offsetof(Distribution, replica_counts)),
            Replica.counter_count
        };
        // All blocks have the same arity. Receive-only ranks have no Z shard,
        // so expose their read-only collective table separately from the scratch.
        constexpr unsigned table = sizeof(Statistics) + offsetof(Distribution, replica);
        constexpr unsigned end = table + sizeof(Distribution::replica);
        inputs[rank] = rank < HiddenRanks ? z[rank] : frame.slice(0, table, end);
        distribution[rank] = frame.slice(0, sizeof(Statistics), rank < HiddenRanks ? end : table);
        distribute[rank].add_input(inputs[rank]);
        distribute[rank].add_inout(distribution[rank]);
        distribute[rank].add_output(replicas[rank]);
        gather.placement.emplace_back(core);
        gather.block_args.push_back(&distribute[rank]);

        if (rank >= HiddenRanks) continue;
        square.group.members[rank] = replica.group.members[rank];
        square.buffers[rank] = {
            static_cast<uint32_t>(start + offsetof(Statistics, partial)),
            sizeof(Statistics::partial),
            static_cast<uint32_t>(start + offsetof(Statistics, contributions)),
            sizeof(Statistics::contributions),
            0,
            0,
            static_cast<uint32_t>(start + offsetof(Statistics, square_counts)),
            Stats.counter_count
        };
        stats[rank] = frame.slice(0, 0, sizeof(Statistics));
        mix[rank].add_input(x[rank], pre[rank], gamma[rank]);
        mix[rank].add_output(h[rank], z[rank]);
        mix[rank].add_inout(stats[rank]);
        mix[rank].add_scalar(valid_rows);
        hc.placement.emplace_back(core);
        hc.block_args.push_back(&mix[rank]);
    }
    for (unsigned rank = 0; rank < VocabRanks; ++rank) {
        const auto &frame = workspace[rank];
        const auto address = frame.buffer.addr + frame.start_offset;
        replica.group.local_rank = rank;
        reinterpret_cast<Distribution *>(address + sizeof(Statistics))->replica = replica;
        if (rank < HiddenRanks) {
            square.group.local_rank = rank;
            reinterpret_cast<Statistics *>(address)->square = square;
        }
    }
    CoreTaskArgs norm, publish;
    norm.launch_spec.set_block_num(HiddenRanks);
    rt_submit_wse_task(253, norm, hc);
    if (rt_is_fatal()) throw std::runtime_error("HC Head submission failed");
    publish.launch_spec.set_block_num(VocabRanks);
    rt_submit_wse_task(255, publish, gather);
    if (rt_is_fatal()) throw std::runtime_error("HC distribution submission failed");
}
}  // namespace dsv41::hc_head
