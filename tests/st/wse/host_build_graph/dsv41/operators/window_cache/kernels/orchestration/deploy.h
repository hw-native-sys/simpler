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
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::window_cache {
inline constexpr unsigned Tensors = 92, Scalars = 7 + 4 * CoreListWords;
inline constexpr unsigned Kernel = 20, ReplicaKernel = 221;
inline void validate(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0);
    if (args.scalar_count() != Scalars || args.tensor_count() != Tensors || child >= 4 ||
        args.scalar<unsigned>(2) >= 8 || args.scalar<unsigned>(3 + child) != rt_wse_device_id())
        __builtin_trap();
}
inline bool receiver(unsigned core) { return core % 3 != 2; }
inline Tensor view(const ChipTaskArgs &args, unsigned index) {
    auto tensor = args.tensor(index).ref();
    tensor.manual_dep = true;
    return tensor;
}
inline void deploy_prepare(const ChipTaskArgs &args) {
    validate(args);
    const unsigned child = args.scalar<unsigned>(0);
    const CoreList placement(args, 7 + child * CoreListWords);
    std::array<std::array<Tensor, 4>, 8> views;
    std::array<CoreTaskArgs, 8> computation;
    WseLaunchSpec prepare;
    prepare.thread_num = 4;
    for (unsigned local = 0; local < 8; ++local) {
        const unsigned rank = 4 * local + child, core = placement.core_at(local);
        auto &v = views[local];
        for (unsigned i = 0; i < 3; ++i)
            v[i] = view(args, 28 + i * 8 + local);
        v[3] = view(args, local);
        computation[local].add_input(v[0], v[1], v[2]);
        computation[local].add_inout(v[3]);
        computation[local].add_scalar(rank, args.scalar<uint32_t>(1));
        prepare.placement.emplace_back(core);
        prepare.block_args.push_back(&computation[local]);
    }
    CoreTaskArgs compute;
    compute.launch_spec.set_block_num(8);
    orchestration::submit(Kernel, compute, prepare);
}
inline void deploy_replicas(const ChipTaskArgs &args) {
    validate(args);
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(2);
    std::array<std::array<Tensor, 3>, 30> frames;
    std::vector<wse::GroupEndpoint> members;
    for (unsigned owner = 0; owner < 120; ++owner)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({args.scalar<unsigned>(3 + owner / 30), owner % 30, pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 30> replicas;
    WseLaunchSpec gather;
    gather.thread_num = 4;
    gather.group_ids = {group};
    for (unsigned core = 0; core < 30; ++core) {
        auto &task = replicas[core];
        const unsigned index = 2 * (core / 3) + (core % 3 == 1);
        auto &v = frames[core];
        v[0] = view(args, 8 + index);
        v[1] = view(args, 52 + index);
        v[2] = view(args, 72 + index);
        task.add_inout(v[0]);
        task.add_input(v[1], v[2]);
        task.add_scalar(group, receiver(core));
        gather.placement.emplace_back(core);
        gather.block_args.push_back(&task);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(30);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(ReplicaKernel, invocation, gather);
}
inline void deploy(const ChipTaskArgs &args) {
    deploy_prepare(args);
    deploy_replicas(args);
}
}  // namespace dsv41::window_cache
