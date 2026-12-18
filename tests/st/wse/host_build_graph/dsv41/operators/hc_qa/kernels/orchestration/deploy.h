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

namespace dsv41::hc_qa {
inline constexpr unsigned Windows = 30, Fields = 8, GroupIdScalar = 7 + 4 * CoreListWords, Scalars = GroupIdScalar + 1;
inline constexpr unsigned Projection = 1, Norm = 201;

// Native tensors: 30 physical windows, complete operands in OPERANDS order,
// one shared endpoint table. Distributed operands contribute 20 local replicas.
inline unsigned field_base(unsigned field, unsigned mask) {
    unsigned offset = Windows;
    for (unsigned previous = 0; previous < field; ++previous)
        offset += mask & (1u << previous) ? 20 : 1;
    return offset;
}
inline unsigned tensor_count(unsigned mask) { return field_base(Fields, mask) + 1; }

template <unsigned Kernel>
inline void submit(const ChipTaskArgs &args) {
    const auto child = args.scalar<unsigned>(0), mask = args.scalar<unsigned>(2);
    if (child >= 4 || (mask & ~255u) || args.scalar_count() != Scalars || args.tensor_count() != tensor_count(mask))
        __builtin_trap();
    const CoreList cores(args, 7 + CoreListWords * child);
    if (args.scalar<unsigned>(3 + child) != rt_wse_device_id()) __builtin_trap();
    const auto group_id = args.scalar<unsigned>(GroupIdScalar);
    if (group_id >= 8) __builtin_trap();
    std::vector<wse::GroupMember> members;
    for (unsigned rank = 0; rank < 80; ++rank) {
        const unsigned owner = rank % 4, local = rank / 4;
        const CoreList row(args, 7 + CoreListWords * owner);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({args.scalar<unsigned>(3 + owner), row.core_at(local), pe});
    }
    orchestration::define_group(group_id, members, true);
    auto table = args.tensor(tensor_count(mask) - 1).ref();
    table.manual_dep = true;
    constexpr unsigned first = Kernel == Norm ? 0 : 4;
    std::array<std::array<Tensor, 5>, 20> views;
    std::array<CoreTaskArgs, 20> blocks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group_id};
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned rank = 4 * local + child, core = cores.core_at(local);
        auto &v = views[local];
        for (unsigned field = first; field < first + 4; ++field) {
            auto &view = v[field - first];
            view = args.tensor(field_base(field, mask) + (mask & (1u << field) ? local : 0)).ref();
            if (!(mask & (1u << field))) {
                if (field == 0) view = view.slice(2, 64 * rank, 64 * (rank + 1), 1, true);
                if (field == 2) view = view.slice(1, 64 * rank, 64 * (rank + 1), 1, true);
                if (field == 3) view = view.slice(0, 64 * rank, 64 * (rank + 1), 1, true);
                if (field == 6) view = view.slice(1, 64 * rank, 64 * (rank + 1), 1, true);
                if (field == 7) view = view.slice(1, 2 * rank, 2 * (rank + 1), 1, true);
            }
            view.manual_dep = true;
            blocks[local].add_input(view);
        }
        v[4] = args.tensor(core).ref();
        v[4].manual_dep = true;
        auto &task = blocks[local];
        task.add_inout(v[4]);
        if constexpr (Kernel == Norm) task.add_inout(table);
        else task.add_input(table);
        task.add_scalar(rank, rt_wse_device_id(), group_id);
        if constexpr (Kernel == Norm) task.add_scalar(args.scalar<uint32_t>(1));
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&task);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
inline void deploy_norm(const ChipTaskArgs &args) { submit<Norm>(args); }
inline void deploy_projection(const ChipTaskArgs &args) { submit<Projection>(args); }
inline void deploy(const ChipTaskArgs &args) {
    deploy_norm(args);
    deploy_projection(args);
}
}  // namespace dsv41::hc_qa
