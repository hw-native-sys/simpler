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
#include "deploy.h"
#include "../../../../common/core_map.h"

namespace dsv41::engram {
inline constexpr unsigned directory(unsigned rank) { return (rank < 4 ? 80 : 4) * 40; }
}  // namespace dsv41::engram

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    constexpr unsigned Owners = 80, Shard = 4096;
    if ((root.tensor_count() != Owners && root.tensor_count() != 2 * Owners) || root.scalar_count() != 12)
        throw std::invalid_argument("invalid standalone Engram arguments");
    const auto device = rt_wse_device_id();
    const auto observe = root.scalar<unsigned>(0);
    const auto external_x = root.scalar<unsigned>(1);
    if (external_x != (root.tensor_count() == 2 * Owners)) throw std::invalid_argument("invalid Engram x mode");
    std::vector<CoreTaskArgs> blocks(Owners);
    std::vector<std::array<Tensor, 4>> views(Owners);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {0};
    for (unsigned rank = 0; rank < Owners; ++rank) {
        const auto &frame = root.tensor(rank).ref();
        if (frame.nbytes() <= Shard || frame.nbytes() > UINT32_MAX)
            throw std::invalid_argument("invalid standalone Engram Frame");
        const auto directory = dsv41::engram::directory(rank);
        const auto extra = external_x ? Shard : 2 * Shard;
        if (frame.nbytes() <= directory + extra) throw std::invalid_argument("invalid Engram Frame extent");
        const uint32_t arena = frame.nbytes() - directory - extra;
        const auto core = dsv41::physical_core_id(root, 2, rank, dsv41::interleaved_owner(rank));
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[rank];
        v[0] = frame.slice(0, 0, arena);
        v[1] = external_x ? root.tensor(Owners + rank).ref() : frame.slice(0, arena + Shard, arena + 2 * Shard);
        v[2] = frame.slice(0, frame.nbytes() - directory, frame.nbytes());
        v[3] = frame.slice(0, arena, arena + Shard);
        for (auto &tensor : v)
            tensor.manual_dep = true;
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1], v[2]);
        block.add_inout(v[3]);
        block.add_scalar(0u, rank, device, observe);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    dsv41::orchestration::define_group(0, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Owners);
    invocation.launch_spec.set_require_sync_start(true);
    dsv41::orchestration::submit(104, invocation, launch);
}
