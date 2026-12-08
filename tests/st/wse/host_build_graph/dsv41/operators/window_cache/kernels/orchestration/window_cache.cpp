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
#include "../../../../common/group_mapping.h"
#include "orchestration_api.h"
#include "placement.h"
#include <vector>
namespace {
void launch(const ChipTaskArgs &args, unsigned stage) {
    const unsigned end = stage == 20 ? 112 : stage == 120 ? 119 : 120;
    const auto device = dsv41::logical_device_id();
    if (stage == 120)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned owner = 0; owner < 119; ++owner)
                if (placement[owner].device == device) members.push_back({device, placement[owner].core, pe});
            dsv41::define_group(pe, members);
        }
    unsigned count = 0;
    for (unsigned owner = 0; owner < end; ++owner)
        count += placement[owner].device == device;
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec spec;
    spec.thread_num = 4;
    if (stage == 120) spec.group_ids = {0, 1, 2, 3};
    unsigned ordinal = 0;
    for (unsigned owner = 0; owner < end; ++owner)
        if (placement[owner].device == device) {
            blocks[ordinal].add_inout(args.tensor(placement[owner].core).ref());
            blocks[ordinal].add_inout(args.tensor(30).ref());
            if (stage != 22) blocks[ordinal].add_input(args.tensor(31 + placement[owner].core).ref());
            blocks[ordinal].add_scalar(owner);
            if (stage == 120) blocks[ordinal].add_scalar(args.scalar<uint32_t>(0));
            spec.placement.emplace_back(placement[owner].core);
            spec.block_args.push_back(&blocks[ordinal]);
            ++ordinal;
        }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task(stage, invocation, spec);
}
}  // namespace
extern "C" OrchestrationConfig prepare_cache_config(const ChipTaskArgs &) { return {.expected_arg_count = 61}; }
extern "C" OrchestrationConfig gather_cache_config(const ChipTaskArgs &) { return {.expected_arg_count = 62}; }
extern "C" OrchestrationConfig publish_cache_config(const ChipTaskArgs &) { return {.expected_arg_count = 31}; }
extern "C" void prepare_cache_shard(const ChipTaskArgs &args) { launch(args, 20); }
extern "C" void gather_segments(const ChipTaskArgs &args) { launch(args, 120); }
extern "C" void publish_cache_slots(const ChipTaskArgs &args) { launch(args, 22); }
