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

#include <stdexcept>
#include <vector>

#include "core_map.h"
#include "orchestration/composition.h"

namespace dsv41::indexer_exchange {

inline void submit(const ChipTaskArgs &args) {
    constexpr unsigned Cores = 144;
    constexpr unsigned HeaderWords = 4 + (Cores + 63) / 64;
    if (args.scalar_count() < HeaderWords) throw std::invalid_argument("missing Indexer exchange placement");
    const unsigned group = args.scalar<unsigned>(1), fields = args.scalar<unsigned>(2);
    const unsigned count = args.scalar<unsigned>(3);
    if (group >= WSE_GROUP_COUNT || (fields != 2 && fields != 3) || !count || count > Cores ||
        unsigned(args.scalar_count()) != HeaderWords + (count + 7) / 8)
        throw std::invalid_argument("invalid Indexer exchange placement");
    const unsigned last_receiver_word = 4 + count / 64;
    if (args.scalar<uint64_t>(last_receiver_word) >> (count % 64))
        throw std::invalid_argument("exchange table mask exceeds the active receivers");
    for (unsigned word = last_receiver_word + 1; word < HeaderWords; ++word) {
        if (args.scalar<uint64_t>(word))
            throw std::invalid_argument("exchange table mask exceeds the active receivers");
    }

    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    unsigned cursor = 0;
    for (unsigned i = 0; i < count; ++i) {
        const auto core = physical_core_id(args, HeaderWords, i, i);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        uint64_t table = 0, bytes = 0;
        if (args.scalar<uint64_t>(4 + i / 64) & (uint64_t{1} << (i % 64))) {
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
    if (cursor != args.tensor_count()) throw std::invalid_argument("exchange table mask differs from its receivers");
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(count > 1);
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
