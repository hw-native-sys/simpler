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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include <array>
#include <vector>

namespace dsv41::window_qkv {
inline constexpr unsigned Frames = 104, QueryBytes = 696640, KvBytes = 89152, QueryKernel = 17, CompensatedKernel = 137,
                          KvKernel = 18;

template <class Args>
inline orchestration::Tasks deploy_phase(
    orchestration::Composition &graph, const Args &root, bool query, const orchestration::Tasks &incoming = {}
) {
    return graph.call(
        root,
        [&](const ChipTaskArgs &) {
            const auto device = rt_wse_device_id();
            if (unsigned(root.tensor_count()) != Frames ||
                (unsigned(root.scalar_count()) != 2 && unsigned(root.scalar_count()) != 15))
                throw std::invalid_argument("invalid QKV root arguments");
            const unsigned group = root.template scalar<unsigned>(0), mode = root.template scalar<unsigned>(1);
            if (group >= WSE_GROUP_COUNT || mode > 1) throw std::invalid_argument("invalid direct QKV Group or mode");
            std::vector<CoreTaskArgs> qb(64), kvb(40);
            std::vector<Tensor> queries(64), keys(40), tables(40);
            std::vector<wse::GroupEndpoint> members;
            WseLaunchSpec q_launch, kv_launch;
            q_launch.thread_num = kv_launch.thread_num = 4;
            kv_launch.group_ids = {group};
            for (unsigned rank = 0; rank < 64; ++rank) {
                queries[rank] = root.tensor(rank).ref().slice(0, 0, QueryBytes);
                queries[rank].manual_dep = true;
                qb[rank].add_inout(queries[rank]);
                q_launch.placement.emplace_back(physical_core_id(root, 2, rank, interleaved_owner(rank)));
                q_launch.block_args.push_back(&qb[rank]);
            }
            for (unsigned rank = 0; rank < 40; ++rank) {
                const unsigned root_rank = 64 + rank;
                const auto length = rank < 32 ? KvBytes : KvBytes - 2048;
                const auto core =
                    physical_core_id(root, 2, root_rank, region_owner(rank % ReticleCount, 20 + rank / ReticleCount));
                for (unsigned pe = 0; pe < 4; ++pe)
                    members.push_back({device, core, pe});
                keys[rank] = root.tensor(root_rank).ref().slice(0, 0, length);
                tables[rank] = root.tensor(root_rank).ref().slice(0, length, length + 1600);
                keys[rank].manual_dep = tables[rank].manual_dep = true;
                kvb[rank].add_inout(keys[rank]);
                kvb[rank].add_input(tables[rank]);
                kvb[rank].add_scalar(rank, device, group);
                kv_launch.placement.emplace_back(core);
                kv_launch.block_args.push_back(&kvb[rank]);
            }
            CoreTaskArgs q_args, kv_args;
            q_args.launch_spec.set_block_num(qb.size());
            kv_args.launch_spec.set_block_num(kvb.size());
            kv_args.launch_spec.set_require_sync_start(true);
            orchestration::define_group(group, members, true);
            if (query) orchestration::submit(mode ? CompensatedKernel : QueryKernel, q_args, q_launch);
            else orchestration::submit(KvKernel, kv_args, kv_launch);
        },
        incoming
    );
}

}  // namespace dsv41::window_qkv
