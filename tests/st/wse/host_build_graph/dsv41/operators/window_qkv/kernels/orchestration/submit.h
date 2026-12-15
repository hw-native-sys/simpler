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
#include "../../../../common/core_placement.h"
#include <stdexcept>
#include <vector>

namespace window_qkv {
constexpr unsigned QueryCores = 16;
constexpr unsigned KvCores = 10;

inline unsigned core_count(unsigned mode) {
    switch (mode) {
    case 17:
    case 137:
        return QueryCores;
    case 18:
        return KvCores;
    default:
        throw std::invalid_argument("unknown window QKV mode");
    }
}

inline unsigned tensor_count(unsigned mode) {
    const unsigned count = core_count(mode);
    return mode == 18 ? 2 * count + 2 : count;
}

inline void submit(
    const ChipTaskArgs &args, unsigned tensor_base, unsigned child, unsigned phase, unsigned mode,
    const dsv41::CoreList &cores
) {
    const unsigned count = core_count(mode);
    const auto device = rt_wse_device_id();
    const bool kv = mode == 18;
    if (child >= 4 || (kv ? phase > 2 : phase != 0))
        throw std::invalid_argument("invalid window QKV placement or phase");

    const bool collective = kv && phase != 0;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (collective) {
        for (unsigned pe = 0; pe < 4; ++pe) {
            std::vector<wse::GroupMember> members;
            for (unsigned local = 0; local < count; ++local)
                members.push_back({device, cores.core_at(local), pe});
            rt_define_wse_group(pe, members);
        }
        launch.group_ids = {0, 1, 2, 3};
    }

    CoreTaskArgs blocks[QueryCores];
    for (unsigned local = 0; local < count; ++local) {
        if (kv) {
            blocks[local].add_inout(args.tensor(tensor_base + 2 * local).ref());
            blocks[local].add_input(args.tensor(tensor_base + 2 * count).ref());
            blocks[local].add_inout(args.tensor(tensor_base + 2 * local + 1).ref());
            blocks[local].add_inout(args.tensor(tensor_base + 2 * count + 1).ref());
            blocks[local].add_scalar(4 * local + child, phase, device);
        } else {
            blocks[local].add_inout(args.tensor(tensor_base + local).ref());
        }
        launch.placement.emplace_back(cores.core_at(local));
        launch.block_args.push_back(&blocks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    if (collective) invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(mode, invocation, launch);
}
}  // namespace window_qkv
