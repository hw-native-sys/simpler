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

namespace dsv41::window_qkv {
inline constexpr unsigned Windows = 120, Inputs = 8, KvBase = 7 + 4 * CoreListWords;
inline constexpr unsigned MaskScalar = KvBase + 4 * CoreListWords, Scalars = MaskScalar + 1;
inline constexpr unsigned QueryKernel = 17, CompensatedKernel = 137, KvKernel = 18;
inline constexpr uint64_t Hidden = 696640, Sum = 767360, ArenaBytes = 785792;
inline unsigned field_base(unsigned field, unsigned mask) {
    unsigned base = Windows;
    for (unsigned previous = 0; previous < field; ++previous)
        base += mask & (1u << previous) ? 30 : 1;
    return base;
}
inline unsigned tensor_count(unsigned mask) { return field_base(Inputs, mask); }
inline Tensor input(const ChipTaskArgs &args, unsigned field, unsigned core) {
    const unsigned mask = args.scalar<unsigned>(MaskScalar);
    auto result = args.tensor(field_base(field, mask) + (mask & (1u << field) ? core : 0)).ref();
    result.manual_dep = true;
    return result;
}
inline void deploy_query(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.tensor_count() != tensor_count(args.scalar<unsigned>(MaskScalar)) ||
        args.scalar_count() != Scalars || args.scalar<unsigned>(3 + child) != rt_wse_device_id())
        __builtin_trap();
    const CoreList query(args, 7 + CoreListWords * child);
    std::array<std::array<Tensor, 6>, 16> q;
    std::array<CoreTaskArgs, 16> q_compute;
    WseLaunchSpec q_launch;
    q_launch.thread_num = 4;
    for (unsigned local = 0; local < 16; ++local) {
        const unsigned rank = 4 * local + child;
        auto &v = q[local];
        v[0] = input(args, 0, query.core_at(local));
        v[1] = input(args, 1, query.core_at(local));
        v[2] = input(args, 2, query.core_at(local)).slice(1, 512 * rank, 512 * (rank + 1), 1, true);
        v[3] = input(args, 3, query.core_at(local)).slice(0, 512 * rank, 512 * (rank + 1), 1, true);
        v[4] = input(args, 4, query.core_at(local));
        v[5] = args.tensor(30 * child + query.core_at(local)).ref().slice(0, 0, Hidden, 1, true);
        v[5].manual_dep = true;
        for (unsigned field = 0; field < 5; ++field)
            q_compute[local].add_input(v[field]);
        q_compute[local].add_inout(v[5]);
        q_launch.placement.emplace_back(query.core_at(local));
        q_launch.block_args.push_back(&q_compute[local]);
    }
    CoreTaskArgs project_q;
    project_q.launch_spec.set_block_num(16);
    orchestration::submit(args.scalar<unsigned>(2) ? CompensatedKernel : QueryKernel, project_q, q_launch);
}
inline void deploy_kv(const ChipTaskArgs &args) {
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.tensor_count() != tensor_count(args.scalar<unsigned>(MaskScalar)) ||
        args.scalar_count() != Scalars || args.scalar<unsigned>(3 + child) != rt_wse_device_id())
        __builtin_trap();
    const CoreList kv(args, KvBase + CoreListWords * child);
    std::vector<wse::GroupMember> members;
    for (unsigned rank = 0; rank < 40; ++rank) {
        const unsigned owner = rank % 4, local = rank / 4;
        // KV placement is common to all four Devices in this entry contract.
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back(
                {args.scalar<unsigned>(3 + owner), CoreList(args, KvBase + CoreListWords * owner).core_at(local), pe}
            );
    }
    orchestration::define_group(group, members, true);
    std::array<std::array<Tensor, 5>, 10> k;
    WseLaunchSpec k_launch;
    k_launch.thread_num = 4;
    for (unsigned local = 0; local < 10; ++local) {
        const unsigned rank = 4 * local + child;
        auto &v = k[local];
        v[0] = input(args, 5, kv.core_at(local));
        if (!(args.scalar<unsigned>(MaskScalar) & (1u << 5))) v[0] = v[0].slice(0, 2 * rank, 2 * (rank + 1), 1, true);
        v[1] = input(args, 6, kv.core_at(local)).slice(0, 128 * rank, 128 * (rank + 1), 1, true);
        v[2] = input(args, 7, kv.core_at(local)).slice(1, 4 * rank, 4 * (rank + 1), 1, true);
        v[3] = input(args, 4, kv.core_at(local));
        v[4] = args.tensor(30 * child + kv.core_at(local)).ref().slice(0, Hidden, ArenaBytes, 1, true);
        v[4].manual_dep = true;
        k_launch.placement.emplace_back(kv.core_at(local));
    }
    // Each directory task admits 20 partial-sum views within the Core argument limit.
    std::array<Tensor, 10> tables;
    for (unsigned local = 0; local < 10; ++local)
        tables[local] =
            args.tensor(30 * child + kv.core_at(local)).ref().slice(0, ArenaBytes, ArenaBytes + 1600, 1, true);
    std::array<Tensor, 40> source_partials;
    for (unsigned rank = 0; rank < 40; ++rank) {
        source_partials[rank] =
            args.tensor(30 * (rank % 4) + CoreList(args, KvBase + CoreListWords * (rank % 4)).core_at(rank / 4))
                .ref()
                .slice(0, Sum, Sum + 16384, 1, true);
        source_partials[rank].manual_dep = true;
    }
    for (unsigned first = 0; first < 40; first += 20) {
        std::array<CoreTaskArgs, 10> directories;
        uint64_t children = 0, core_words[2] = {};
        for (unsigned offset = 0; offset < 20; ++offset) {
            const unsigned rank = first + offset;
            children |= uint64_t(rank % 4) << (2 * offset);
            core_words[offset / 12] |= uint64_t(CoreList(args, KvBase + CoreListWords * (rank % 4)).core_at(rank / 4))
                                       << (5 * (offset % 12));
        }
        k_launch.block_args.clear();
        for (unsigned local = 0; local < 10; ++local) {
            directories[local].add_inout(tables[local]);
            for (unsigned offset = 0; offset < 20; ++offset)
                directories[local].add_input(source_partials[first + offset]);
            directories[local].add_scalar(first, 20u, children);
            for (unsigned device = 0; device < 4; ++device)
                directories[local].add_scalar(args.scalar<unsigned>(3 + device));
            directories[local].add_scalar(core_words[0], core_words[1]);
            k_launch.block_args.push_back(&directories[local]);
        }
        CoreTaskArgs directory;
        directory.launch_spec.set_block_num(10);
        orchestration::submit(219, directory, k_launch);
    }
    std::array<CoreTaskArgs, 10> tasks;
    k_launch.block_args.clear();
    k_launch.group_ids = {group};
    for (unsigned local = 0; local < 10; ++local) {
        for (unsigned field = 0; field < 4; ++field)
            tasks[local].add_input(k[local][field]);
        tasks[local].add_inout(k[local][4]);
        tasks[local].add_input(tables[local]);
        tasks[local].add_scalar(4 * local + child, rt_wse_device_id(), group);
        k_launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(10);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(KvKernel, invocation, k_launch);
}
inline void deploy(const ChipTaskArgs &args) {
    deploy_query(args);
    deploy_kv(args);
}
}  // namespace dsv41::window_qkv
