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

#include "../incore/layout.h"
#include "orchestration_api.h"

namespace {
using namespace dsv41_cache;
constexpr unsigned PrepareEntry = 20;
constexpr unsigned GatherEntry = 120;
}  // namespace

extern "C" OrchestrationConfig prepare_cache_shard_config(const ChipTaskArgs &) {
    return {.expected_arg_count = ProducerCores + 2};
}

extern "C" void prepare_cache_shard(const ChipTaskArgs &args) {
    const auto device = args.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(ProducerCores);
    WseLaunchSpec spec;
    spec.thread_num = PeCount;
    for (unsigned index = 0; index < ProducerCores; ++index) {
        const unsigned token = Devices * (index / ShardsPerToken) + device;
        const unsigned chunk = index % ShardsPerToken;
        blocks[index].add_inout(args.tensor(index).ref(), args.tensor(ProducerCores).ref());
        blocks[index].add_scalar(token * ShardsPerToken + chunk);
        spec.placement.emplace_back(producer_core(index));
        spec.block_args.push_back(&blocks[index]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(ProducerCores);
    rt_submit_wse_task(PrepareEntry, invocation, spec);
}

extern "C" OrchestrationConfig gather_segments_config(const ChipTaskArgs &) {
    return {.expected_arg_count = ReceiverCores + 2};
}

extern "C" void gather_segments(const ChipTaskArgs &args) {
    std::vector<CoreTaskArgs> blocks(ReceiverCores);
    WseLaunchSpec spec;
    spec.thread_num = PeCount;
    for (unsigned index = 0; index < ReceiverCores; ++index) {
        blocks[index].add_inout(args.tensor(index).ref());
        blocks[index].add_input(args.tensor(ReceiverCores).ref(), args.tensor(ReceiverCores + 1).ref());
        spec.placement.emplace_back(receiver_core(index));
        spec.block_args.push_back(&blocks[index]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(ReceiverCores);
    rt_submit_wse_task(GatherEntry, invocation, spec);
}
