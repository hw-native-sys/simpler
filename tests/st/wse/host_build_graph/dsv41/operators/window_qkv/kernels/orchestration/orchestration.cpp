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
using namespace window_qkv;
constexpr unsigned QueryEntry = 17;
constexpr unsigned ProjectKvEntry = 18;
constexpr unsigned SumKvEntry = 19;
constexpr unsigned GatherKvEntry = 20;
constexpr unsigned QueryCores = QueryOwners / Devices;
constexpr unsigned KvCores = KvOwners / Devices;
constexpr unsigned ReduceCores = ReduceOwners / Devices;

void submit(unsigned entry, std::vector<CoreTaskArgs> &blocks) {
    WseLaunchSpec spec;
    spec.thread_num = PeCount;
    for (unsigned core = 0; core < blocks.size(); ++core) {
        spec.placement.emplace_back(core);
        spec.block_args.push_back(&blocks[core]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    rt_submit_wse_task(entry, invocation, spec);
}
}  // namespace

extern "C" OrchestrationConfig project_window_q_config(const ChipTaskArgs &) {
    return {.expected_arg_count = QueryCores};
}

extern "C" void project_window_q(const ChipTaskArgs &args) {
    std::vector<CoreTaskArgs> blocks(QueryCores);
    for (unsigned core = 0; core < QueryCores; ++core)
        blocks[core].add_inout(args.tensor(core).ref());
    submit(QueryEntry, blocks);
}

extern "C" OrchestrationConfig project_window_kv_config(const ChipTaskArgs &) {
    return {.expected_arg_count = KvCores + 2};
}

extern "C" void project_window_kv(const ChipTaskArgs &args) {
    const auto device = args.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(KvCores);
    for (unsigned core = 0; core < KvCores; ++core) {
        blocks[core].add_inout(args.tensor(core).ref(), args.tensor(KvCores).ref());
        blocks[core].add_scalar(Devices * core + device);
    }
    submit(ProjectKvEntry, blocks);
}

extern "C" OrchestrationConfig sum_window_kv_config(const ChipTaskArgs &) {
    return {.expected_arg_count = 3};
}

extern "C" void sum_window_kv(const ChipTaskArgs &args) {
    const auto device = args.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(ReduceCores);
    for (unsigned core = 0; core < ReduceCores; ++core) {
        blocks[core].add_input(args.tensor(0).ref());
        blocks[core].add_inout(args.tensor(1).ref());
        blocks[core].add_scalar(Devices * core + device);
    }
    submit(SumKvEntry, blocks);
}

extern "C" OrchestrationConfig gather_window_kv_config(const ChipTaskArgs &) {
    return {.expected_arg_count = KvCores + 1};
}

extern "C" void gather_window_kv(const ChipTaskArgs &args) {
    std::vector<CoreTaskArgs> blocks(KvCores);
    for (unsigned core = 0; core < KvCores; ++core) {
        blocks[core].add_inout(args.tensor(core).ref());
        blocks[core].add_input(args.tensor(KvCores).ref());
    }
    submit(GatherKvEntry, blocks);
}
