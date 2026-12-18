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
#include <initializer_list>
#include <stdexcept>
#include <vector>

namespace window_qkv_collective {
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

constexpr unsigned DeviceCount = 4;
constexpr unsigned PlacementWords = 2 * DeviceCount;

// The shared entry adds only the common scalar prefix to tensor_count().
// Include the KV-only (device, packed cores) pairs in its total argument count.
inline unsigned tensor_count(unsigned mode) {
    const unsigned count = core_count(mode);
    return mode == 18 ? 2 * count + PlacementWords : count;
}

inline void submit(
    const ChipTaskArgs &args, unsigned tensor_base, unsigned child, unsigned group_size, unsigned mode,
    const dsv41::CoreList &cores, std::initializer_list<unsigned> group_ids = {0}
) {
    const unsigned count = core_count(mode);
    const auto device = rt_wse_device_id();
    const bool kv = mode == 18;
    const bool collective = group_size != 0;
    if (child >= DeviceCount || (collective && (!kv || (group_size != KvCores && group_size != DeviceCount * KvCores))))
        throw std::invalid_argument("invalid window QKV placement or group size");

    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (collective) {
        constexpr unsigned placement = 3 + dsv41::CoreListWords;
        static_assert(KvCores <= 12);
        std::vector<wse::GroupMember> members;
        for (unsigned local = 0; local < count; ++local) {
            for (unsigned peer = 0; peer < DeviceCount; ++peer) {
                if (group_size == KvCores && peer != child) continue;
                const auto id = args.scalar<unsigned>(placement + 2 * peer);
                const auto row = args.scalar<uint64_t>(placement + 2 * peer + 1);
                const auto core = static_cast<unsigned>((row >> (5 * local)) & 31);
                if (peer == child && (id != device || core != cores.core_at(local)))
                    throw std::invalid_argument("KV group does not match physical placement");
                members.push_back({id, core, 0});
            }
        }
        for (auto id : group_ids) {
            rt_define_wse_group(id, members);
            launch.group_ids.push_back(id);
        }
    }

    CoreTaskArgs blocks[QueryCores];
    for (unsigned local = 0; local < count; ++local) {
        if (kv) {
            blocks[local].add_inout(args.tensor(tensor_base + 2 * local).ref());
            blocks[local].add_inout(args.tensor(tensor_base + 2 * local + 1).ref());
            blocks[local].add_scalar(group_size);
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
}  // namespace window_qkv_collective

// Keep the original Window QKV entry point unchanged.
namespace window_qkv = window_qkv_collective;
