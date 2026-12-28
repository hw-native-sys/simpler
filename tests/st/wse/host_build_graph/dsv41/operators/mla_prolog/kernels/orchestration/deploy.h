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
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../hc_qa/kernels/orchestration/deploy.h"
#include "../../../qa_norm/kernels/orchestration/deploy.h"
#include "../../../window_qkv/kernels/orchestration/deploy.h"
#include "../../../window_cache/kernels/orchestration/deploy.h"
#include <array>
#include <vector>
namespace dsv41::mla_prolog {
// Standalone launches supply packed targets followed by peer tables. The
// backbone supplies only the tables and passes the new tensors to its readers.
inline void deliver(const ChipTaskArgs &args, unsigned kernel, std::vector<Tensor> &outputs) {
    const bool hidden = kernel == 229, qr = kernel == 226;
    const unsigned receivers = hidden ? 40 : qr ? 64 : 80;
    const unsigned count = hidden ? 40 : qr ? 80 : 120;
    const bool managed = args.tensor_count() == receivers;
    if ((!managed && args.tensor_count() != 2 * receivers) ||
        (args.scalar_count() != 1 && args.scalar_count() != 1 + core_words(count)))
        throw std::invalid_argument("invalid MLA delivery arguments");
    const auto group = args.scalar<unsigned>(0);
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid MLA delivery Group");
    const auto device = rt_wse_device_id();
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(count);
    std::vector<Tensor> tables(count), external;
    // Blocks borrow these views until submit. Only packed targets and barrier slots need them.
    external.reserve(managed ? count - receivers : count);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    if (managed) outputs.resize(receivers);
    for (unsigned b = 0; b < count; ++b) {
        const unsigned shard = hidden ? b % 4 : b / (count / 4);
        const unsigned local = hidden ? 20 + b / 4 : b % (count / 4);
        const auto core = physical_core_id(args, 1, b, region_owner(shard, local));
        const unsigned owner = qr ? 4 * local + shard : region_owner(shard, local);
        // The third column in each attention group and the last four QA
        // Cores per reticle only participate in the Group barrier.
        const bool writes = hidden || (qr ? owner < 64 : local % 3 != 2);
        const unsigned rank = hidden ? b : qr ? owner % 64 : 4 * (2 * (local / 3) + (local % 3 == 1)) + shard;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &block = blocks[b];
        auto &table = tables[b];
        table = args.tensor((managed ? 0 : receivers) + rank).ref();
        table.manual_dep = true;
        if (!managed) {
            auto &dst = external.emplace_back(args.tensor(rank).ref());
            dst.manual_dep = true;
            block.add_inout(dst);
        } else if (writes) {
            const uint32_t bytes[]{hidden ? 2048u : 10560u}, shape[]{32, 512};
            const auto info = hidden || qr ? TensorCreateInfo(bytes, 1, DataType::UINT8) :
                                             TensorCreateInfo(shape, 2, DataType::BFLOAT16);
            outputs[rank] = rt_wse_tensor(core, info);
            if (rt_is_fatal()) throw std::runtime_error("MLA input allocation failed");
            block.add_output(outputs[rank]);
        } else {
            // Barrier-only members require the same signature but never write a destination.
            const uint32_t one = 1;
            auto &stub = external.emplace_back(
                simpler::hbg::make_tensor_external(
                    reinterpret_cast<void *>(table.buffer.addr), &one, 1, qr ? DataType::UINT8 : DataType::BFLOAT16,
                    true
                )
            );
            block.add_input(stub);
        }
        block.add_input(table);
        if (!hidden) block.add_scalar(owner);
        block.add_scalar(group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(count);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(kernel, invocation, launch);
}

inline void deploy_hidden(const ChipTaskArgs &args, std::vector<Tensor> &hidden) { deliver(args, 229, hidden); }
inline void deploy_qr(const ChipTaskArgs &args, std::vector<Tensor> &qr) { deliver(args, 226, qr); }
inline void deploy_query(const ChipTaskArgs &args, std::vector<Tensor> &query) { deliver(args, 216, query); }

struct Arguments {
    const ChipTaskArgs &hc, &qa, &qkv, &cache, &hidden, &qr, &query;
};
inline auto deploy(
    orchestration::Composition &graph, const Arguments &args, const orchestration::Tasks &dependencies = {},
    const std::array<Tensor, 80> *x = nullptr, const std::array<Tensor, 80> *pre_mix = nullptr,
    void (*replicas)(const ChipTaskArgs &) = window_cache::deploy_replicas
) {
    std::vector<Tensor> hidden, qr, query;
    const auto norm = graph.call(
        args.hc,
        [=](const ChipTaskArgs &hc) {
            hc_qa::deploy_phase(hc, true, x, pre_mix);
        },
        dependencies
    );
    const auto delivered = graph.call(args.hidden, deploy_hidden, norm, hidden);
    // K1 reads local CUBE_A/CUBE_AS from K201 and does not consume the gathered Hidden.
    const auto front = graph.call(args.hc, hc_qa::deploy_projection, norm);
    const auto qa_tasks = graph.call(args.qa, qa_norm::deploy, front);
    const auto kv = graph.call(args.qkv, window_qkv::project_kv, delivered, hidden);
    const auto cache_prepared = graph.call(args.cache, window_cache::deploy_compute, kv);
    const auto qr_tasks = graph.call(args.qr, deploy_qr, qa_tasks, qr);
    const auto q = graph.call(args.qkv, window_qkv::project_query, qr_tasks, qr);
    const auto query_tasks = graph.call(args.query, deploy_query, q, query);
    const auto window = graph.call(args.cache, replicas, cache_prepared);
    return std::pair{orchestration::joined(query_tasks, window), std::move(query)};
}
}  // namespace dsv41::mla_prolog
