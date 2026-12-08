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
#include <vector>
namespace {
void front(const ChipTaskArgs &args, unsigned stage) {
    const unsigned device = dsv41::logical_device_id(), count = stage == 17 ? 20 : 30;
    const unsigned part = args.scalar<uint32_t>(0);
    if (part >= (stage == 16 ? 6 : stage == 17 ? 2 : 3)) throw std::invalid_argument("layer front communication phase");
    if (stage == 16 || stage == 17 || stage == 18)
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            const unsigned total = stage == 16 || stage == 17 ? 80 : 40;
            for (unsigned r = 0; r < total; ++r) {
                const unsigned logical = stage == 18 ? 80 + r : r;
                if (logical % 4 == device) members.push_back({device, logical / 4, pe});
            }
            dsv41::define_group(pe, members);
            if (stage == 16) {
                members.clear();
                for (unsigned n = 0; n < 120; ++n) {
                    unsigned r = n < 40 ? 80 + n : n - 40;
                    if (r % 4 == device) members.push_back({device, r / 4, pe});
                }
                dsv41::define_group(4 + pe, members);
            }
        }
    std::vector<CoreTaskArgs> blocks(count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = stage == 16 ? std::vector<uint32_t>{0, 1, 2, 3, 4, 5, 6, 7} : std::vector<uint32_t>{0, 1, 2, 3};
    for (unsigned c = 0; c < count; ++c) {
        blocks[c].add_inout(args.tensor(c).ref(), args.tensor(30).ref());
        if (stage == 16) blocks[c].add_inout(args.tensor(31).ref());
        blocks[c].add_scalar(4 * c + device);
        launch.placement.emplace_back(c);
        launch.block_args.push_back(&blocks[c]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    rt_submit_wse_task((stage == 16 ? 32 : stage == 17 ? 48 : 64) + part, invocation, launch);
}
}  // namespace
extern "C" OrchestrationConfig hc_qa_config(const ChipTaskArgs &) { return {.expected_arg_count = 33}; }
extern "C" OrchestrationConfig window_q_config(const ChipTaskArgs &) { return {.expected_arg_count = 32}; }
extern "C" OrchestrationConfig window_kv_config(const ChipTaskArgs &) { return {.expected_arg_count = 32}; }
extern "C" void hc_qa(const ChipTaskArgs &a) { front(a, 16); }
extern "C" void window_q(const ChipTaskArgs &a) { front(a, 17); }
extern "C" void window_kv(const ChipTaskArgs &a) { front(a, 18); }
