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
#include "../../../../common/orchestration/composition.h"
#include "layout.h"
#include "../../../../common/core_placement.h"
#include <array>
#include <vector>

namespace dsv41::sparse_attn {
inline constexpr unsigned Kernel = 134, BindKernel = 232, Scalars = 3 + 4 * CoreListWords;
inline constexpr unsigned BoundScalars = 6 + 4 * CoreListWords;
inline constexpr unsigned BoundArgs = 20 * sparse_attn_layout::FIELDS + BoundScalars;
inline unsigned source_count(unsigned mask, unsigned bit) { return mask & (1u << bit) ? 80 : 1; }
inline unsigned tensor_count(unsigned mask) { return 85 + source_count(mask, 0) + source_count(mask, 1); }
inline Tensor typed_view(const Tensor &bytes, DataType dtype, const uint32_t *shape, unsigned dimensions) {
    auto view = simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(bytes.buffer.addr + bytes.start_offset), shape, dimensions, dtype, true, bytes.version,
        bytes.address_space
    );
    view.owner_task_id = bytes.owner_task_id;
    view.manual_dep = true;
    return view;
}
using AttentionFields = std::array<std::array<Tensor, sparse_attn_layout::FIELDS>, 20>;
inline void submit_attention(
    AttentionFields &fields, const std::array<std::array<unsigned, 20>, 4> &cores,
    const std::array<unsigned, 4> &devices, unsigned child, unsigned group
) {
    std::vector<wse::GroupMember> members;
    for (unsigned device = 0; device < 4; ++device)
        for (unsigned local = 0; local < 20; ++local)
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({devices[device], cores[device][local], pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 20> tasks;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned local = 0; local < 20; ++local) {
        for (auto &view : fields[local])
            view.manual_dep = true;
        tasks[local].add_inout(fields[local][0]);
        for (unsigned field = 1; field < sparse_attn_layout::FIELDS; ++field)
            tasks[local].add_input(fields[local][field]);
        tasks[local].add_scalar(local % 5, group);
        for (unsigned lane = 0; lane < 5; ++lane) {
            const auto &peer = fields[5 * (local / 5) + lane][0];
            tasks[local].add_scalar(peer.buffer.addr + peer.start_offset);
        }
        launch.placement.emplace_back(cores[child][local]);
        launch.block_args.push_back(&tasks[local]);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(20);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
inline void deploy_bound(const ChipTaskArgs &args) {
    if (args.tensor_count() != 20 * sparse_attn_layout::FIELDS || args.scalar_count() != BoundScalars) __builtin_trap();
    const unsigned child = args.scalar<unsigned>(0), group = args.scalar<unsigned>(1);
    if (child >= 4 || group >= 8 || args.scalar<unsigned>(2 + child) != rt_wse_device_id()) __builtin_trap();
    std::array<unsigned, 4> devices;
    std::array<std::array<unsigned, 20>, 4> cores;
    for (unsigned device = 0; device < 4; ++device) {
        devices[device] = args.scalar<unsigned>(2 + device);
        const CoreList row(args, 6 + CoreListWords * device);
        for (unsigned local = 0; local < 20; ++local)
            cores[device][local] = row.core_at(local);
    }
    AttentionFields fields;
    for (unsigned local = 0; local < 20; ++local)
        for (unsigned field = 0; field < sparse_attn_layout::FIELDS; ++field)
            fields[local][field] = args.tensor(local * sparse_attn_layout::FIELDS + field).ref();
    submit_attention(fields, cores, devices, child, group);
}
inline unsigned device_id(const ChipTaskArgs &args, unsigned child) {
    return unsigned(args.scalar<uint64_t>(1 + child / 2) >> (32 * (child % 2)));
}
inline void deploy(const ChipTaskArgs &args) {
    const unsigned flags = args.scalar<unsigned>(0);
    const unsigned child = flags & 3u, group = (flags >> 2) & 7u, mask = (flags >> 5) & 3u;
    if (args.tensor_count() != tensor_count(mask) || args.scalar_count() != Scalars ||
        device_id(args, child) != rt_wse_device_id())
        __builtin_trap();
    const unsigned query_base = 80, window_base = 80 + source_count(mask, 0), sink_index = tensor_count(mask) - 5;
    const bool chained = flags & 128u;
    const unsigned cache_rows = flags & 256u ? args.tensor(sink_index + 2).ref().shapes[0] : 0;
    std::array<Tensor, 3> extra;
    for (unsigned index = 0; index < 3; ++index) {
        extra[index] = args.tensor(sink_index + 2 + index).ref();
        extra[index].manual_dep = true;
    }
    std::array<std::array<Tensor, 7>, 20> views;
    std::array<CoreTaskArgs, 20> binding;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned local = 0; local < 20; ++local) {
        const unsigned logical_group = local / 5, lane = local % 5;
        const unsigned token = 2 * child + logical_group / 2, half = logical_group % 2;
        const unsigned rank = 20 * child + local;
        const unsigned begin = cache_rows ? 128 * (lane ? lane - 1 : 0) : 25 * lane + (lane < 3 ? lane : 3);
        const unsigned count = cache_rows ? 128 : lane < 3 ? 26 : 25;
        auto &v = views[local];
        v[0] = args.tensor(20 * child + local).ref();
        v[1] = args.tensor(query_base + (mask & 1 ? rank : 0)).ref();
        if (!(mask & 1)) v[1] = v[1].slice(0, token, token + 1, 1, true).slice(1, 32 * half, 32 * (half + 1), 1, true);
        v[2] = args.tensor(sink_index).ref().slice(0, 32 * half, 32 * (half + 1), 1, true);
        v[3] = args.tensor(sink_index + (cache_rows && lane ? 4 : 1))
                   .ref()
                   .slice(0, token, token + 1, 1, true)
                   .slice(1, begin, begin + count, 1, true);
        v[4] = args.tensor(window_base + (mask & 2 ? rank : 0)).ref();
        v[5] = v[0].slice(
            0, sparse_attn_layout::WORKSPACE_BYTES,
            sparse_attn_layout::WORKSPACE_BYTES + sparse_attn_layout::QUERY_BYTES, 1, true
        );
        v[6] = v[0].slice(
            0, sparse_attn_layout::WORKSPACE_BYTES + sparse_attn_layout::QUERY_BYTES,
            sparse_attn_layout::WORKSPACE_BYTES + sparse_attn_layout::QUERY_BYTES + 128, 1, true
        );
        const uint32_t query_shape[] = {chained ? 32u : 64u, 512}, sink_shape[] = {32};
        v[5] = typed_view(v[5], DataType::BFLOAT16, query_shape, 2);
        v[6] = typed_view(v[6], DataType::FLOAT32, sink_shape, 1);
        for (auto &tensor : v)
            tensor.manual_dep = true;
        binding[local].add_input(v[1], v[2], v[3]);
        binding[local].add_input(extra[0], extra[1], extra[2]);
        binding[local].add_inout(v[0]);
        binding[local].add_scalar(count, chained, cache_rows, lane);
        launch.placement.emplace_back(CoreList(args, 3 + CoreListWords * child).core_at(local));
        launch.block_args.push_back(&binding[local]);
    }
    CoreTaskArgs bind;
    bind.launch_spec.set_block_num(20);
    orchestration::submit(BindKernel, bind, launch);
    std::array<unsigned, 4> devices;
    std::array<std::array<unsigned, 20>, 4> cores;
    for (unsigned device = 0; device < 4; ++device) {
        devices[device] = device_id(args, device);
        for (unsigned local = 0; local < 20; ++local)
            cores[device][local] = CoreList(args, 3 + CoreListWords * device).core_at(local);
    }
    AttentionFields fields;
    for (unsigned local = 0; local < 20; ++local) {
        auto &v = views[local];
        auto positions = v[0].slice(
            0, sparse_attn_layout::WORKSPACE_BYTES + sparse_attn_layout::QUERY_BYTES + 128,
            sparse_attn_layout::WORKSPACE_BYTES + sparse_attn_layout::QUERY_BYTES + 128 + 512, 1, true
        );
        const uint32_t shape[] = {128};
        positions = typed_view(positions, DataType::INT32, shape, 1);
        fields[local] = {v[0], v[5], v[6], positions, v[4], extra[0], v[4], positions, v[4], positions, positions};
    }
    submit_attention(fields, cores, devices, child, group);
}
}  // namespace dsv41::sparse_attn

namespace dsv41::sparse_attn {
inline orchestration::Tasks deploy(
    orchestration::Composition &graph, const ChipTaskArgs &storage, const ChipTaskArgs &query,
    const ChipTaskArgs &window, const orchestration::Tasks &dependencies = {}
) {
    ChipTaskArgs args;
    std::array<Tensor, 245> views;
    unsigned index = 0;
    for (unsigned field = 0; field < 80; ++field) {
        views[index] = storage.tensor(field).ref();
        args.add_inout(views[index++]);
    }
    for (const auto *source : {&query, &window}) {
        for (unsigned rank = 0; rank < (source->tensor_count() == 1 ? 1u : 80u); ++rank) {
            const unsigned group = rank / 5, lane = rank % 5, token = group / 2, half = group % 2;
            // The MLA directory follows FA_GROUPS, independent of the consuming Block's physical Core.
            const unsigned owner = 30 * (token / 2) + 6 * lane + 3 * (token % 2) + half;
            views[index] = source->tensor(source->tensor_count() == 1 ? 0 : owner).ref();
            args.add_input(views[index++]);
        }
    }
    for (unsigned field = 80; field < 85; ++field) {
        views[index] = storage.tensor(field).ref();
        args.add_input(views[index++]);
    }
    for (unsigned scalar = 0; scalar < Scalars; ++scalar)
        args.add_scalar(storage.scalar<uint64_t>(scalar));
    return graph.call(args, static_cast<void (*)(const ChipTaskArgs &)>(deploy), dependencies);
}
}  // namespace dsv41::sparse_attn
