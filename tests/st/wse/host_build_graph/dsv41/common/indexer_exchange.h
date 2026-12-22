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
#include <stdexcept>
#include <vector>

#include "core_placement.h"
#include "orchestration/composition.h"

namespace dsv41::indexer_exchange {
inline void submit(const ChipTaskArgs &args) {
    if (args.scalar_count() != 12 + 4 * CoreListWords)
        throw std::invalid_argument("invalid Indexer exchange placement");
    const unsigned group = args.scalar<unsigned>(1), fields = args.scalar<unsigned>(2);
    const unsigned mask = args.scalar<unsigned>(3);
    if (group >= 8 || (fields != 2 && fields != 3)) throw std::invalid_argument("invalid Indexer exchange record");

    std::vector<wse::GroupEndpoint> members;
    std::array<CoreTaskArgs, 30> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    unsigned cursor = 0;
    for (unsigned child = 0; child < 4; ++child) {
        const unsigned device = args.scalar<unsigned>(4 + child), count = args.scalar<unsigned>(8 + child);
        if (count > blocks.size()) throw std::invalid_argument("too many Indexer exchange Blocks");
        const CoreList cores(args, 12 + child * CoreListWords);
        for (unsigned i = 0; i < count; ++i) {
            const auto core = cores.core_at(i);
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            if (device != rt_wse_device_id()) continue;
            uint64_t table = 0, bytes = 0;
            if (mask & (1u << i)) {
                if (cursor >= args.tensor_count()) throw std::invalid_argument("missing exchange table");
                const auto &view = args.tensor(cursor++).ref();
                if (view.dtype != DataType::UINT8 || !view.nbytes() || view.nbytes() % (fields * 40))
                    throw std::invalid_argument("invalid exchange directory length");
                table = view.buffer.addr + view.start_offset;
                bytes = view.nbytes();
            }
            blocks[i].add_scalar(table, bytes, fields, group, device, core);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&blocks[i]);
        }
    }
    if (cursor != args.tensor_count() || mask >> launch.block_args.size())
        throw std::invalid_argument("exchange table mask differs from the active receivers");
    if (launch.block_args.empty()) return;
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.block_args.size());
    invocation.launch_spec.set_require_sync_start(launch.block_args.size() > 1);
    orchestration::submit(args.scalar<unsigned>(0), invocation, launch);
}

inline orchestration::Tasks
deploy(orchestration::Composition &graph, const ChipTaskArgs &args, const orchestration::Tasks &ready = {}) {
    if (!args.scalar_count()) {
        if (args.tensor_count()) throw std::invalid_argument("exchange has no placement");
        return ready;
    }
    return graph.call(args, submit, ready);
}
}  // namespace dsv41::indexer_exchange
