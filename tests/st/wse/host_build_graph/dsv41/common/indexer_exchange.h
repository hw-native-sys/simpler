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
    if (args.scalar_count() != 8) throw std::invalid_argument("invalid Indexer exchange placement");
    const unsigned group = args.scalar<unsigned>(1), fields = args.scalar<unsigned>(2);
    const unsigned mask = args.scalar<unsigned>(3);
    if (mask >> 30 || group >= 8 || (fields != 2 && fields != 3))
        throw std::invalid_argument("invalid Indexer exchange record");

    std::vector<wse::GroupEndpoint> members;
    std::array<CoreTaskArgs, 30> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned child = 0; child < 4; ++child) {
        const unsigned device = args.scalar<unsigned>(4 + child);
        for (unsigned core = 0; core < 30; ++core)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
    }
    std::array<Tensor, 30> plans;
    unsigned cursor = 30;
    for (unsigned core = 0; core < 30; ++core) {
        const auto &plan = args.tensor(core).ref();
        if (plan.dtype != DataType::UINT8 || plan.nbytes() < 128)
            throw std::invalid_argument("invalid exchange plan length");
        plans[core] = plan;
        plans[core].manual_dep = true;
        blocks[core].add_input(plans[core]);
        uint64_t copies = 0, copy_count = 0;
        if (mask & (1u << core)) {
            if (cursor >= unsigned(args.tensor_count())) throw std::invalid_argument("missing local copy table");
            const auto &view = args.tensor(cursor++).ref();
            if (view.dtype != DataType::UINT8 || !view.nbytes() || view.nbytes() % 24)
                throw std::invalid_argument("invalid local copy table length");
            copies = view.buffer.addr + view.start_offset;
            copy_count = view.nbytes() / 24;
        }
        blocks[core].add_scalar(copies, copy_count, group, core);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[core]);
    }
    if (cursor != unsigned(args.tensor_count()))
        throw std::invalid_argument("exchange local copy mask differs from active receivers");
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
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
