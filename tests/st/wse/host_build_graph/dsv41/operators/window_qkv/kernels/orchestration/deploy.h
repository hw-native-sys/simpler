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
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"
#include <array>
#include <vector>

namespace dsv41::window_qkv {
inline constexpr unsigned QueryKernel = 17, CompensatedKernel = 137, KvKernel = 18;

inline void validate(const ChipTaskArgs &root) {
    if (root.tensor_count() != 104 || root.scalar_count() != 15 || root.scalar<unsigned>(0) >= WSE_GROUP_COUNT ||
        root.scalar<unsigned>(1) > 1)
        throw std::invalid_argument("invalid QKV root arguments");
}

inline void project_query(const ChipTaskArgs &root, const std::vector<Tensor> &delivered) {
    validate(root);
    std::vector<CoreTaskArgs> blocks(64);
    std::vector<Tensor> queries(64), packed(delivered.empty() ? 64 : 0);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 64; ++rank) {
        const auto &frame = root.tensor(rank).ref();
        if (delivered.empty()) packed[rank] = frame.slice(0, 0, layout::WQ, 1, true);
        const auto &input = delivered.empty() ? packed[rank] : delivered.at(rank);
        queries[rank] = !delivered.empty() ? frame : frame.slice(0, layout::WQ, frame.nbytes());
        if (input.nbytes() != layout::WQ || queries[rank].nbytes() != layout::QUERY + 8192 - layout::WQ)
            throw std::invalid_argument("invalid Q frame split");
        queries[rank].manual_dep = true;
        blocks[rank].add_inout(queries[rank]);
        blocks[rank].add_input(input);
        launch.placement.emplace_back(physical_core_id(root, 2, rank, interleaved_owner(rank)));
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    orchestration::submit(root.scalar<unsigned>(1) ? CompensatedKernel : QueryKernel, args, launch);
}

inline void deploy_query(const ChipTaskArgs &root) { project_query(root, {}); }
inline void submit_kv(const ChipTaskArgs &root, const std::vector<Tensor> &delivered, bool history) {
    const unsigned first = history ? 0 : 64, placement = history ? 1 : 2;
    const auto device = rt_wse_device_id();
    const auto group = root.scalar<unsigned>(0);
    std::vector<CoreTaskArgs> blocks(40);
    std::vector<Tensor> keys(40), packed(delivered.empty() ? 40 : 0);
    std::array<orchestration::Placement, 40> placements{};
    std::array<uint8_t *, 40> frames{};
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < 40; ++rank) {
        const auto core = physical_core_id(
            root, placement, first + rank, region_owner(rank % ReticleCount, 20 + rank / ReticleCount)
        );
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        const auto &frame = root.tensor(first + rank).ref();
        // K231 writes the packed History prefix. Track its dependency on the same view.
        if (delivered.empty()) packed[rank] = frame.slice(0, 0, layout::KV_CODES, 1, !history);
        const auto &input = delivered.empty() ? packed[rank] : delivered.at(rank);
        keys[rank] = !delivered.empty() ? frame : frame.slice(0, layout::KV_CODES, frame.nbytes());
        const uint32_t kv_body = (rank < 32 ? layout::KV_BYTES : layout::KV_ROTATION) - layout::KV_CODES;
        if (input.nbytes() != layout::KV_CODES || keys[rank].nbytes() != kv_body + layout::KV_WORKSPACE_BYTES)
            throw std::invalid_argument("invalid KV frame split");
        const auto &key = keys[rank];
        const auto win = rt_wse_local_sram(core);
        const auto addr = key.buffer.addr + key.start_offset;
        const auto offset =
            orchestration::frame_offset(win.base, win.bytes, addr, key.nbytes(), kv_body + layout::KV_REQUIRED, 64);
        placements[rank] = {device, core, static_cast<uint32_t>(offset + kv_body)};
        frames[rank] = reinterpret_cast<uint8_t *>(addr + kv_body);
        keys[rank].manual_dep = true;
        blocks[rank].add_inout(keys[rank]);
        blocks[rank].add_input(input);
        blocks[rank].add_scalar(rank, device, group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&blocks[rank]);
    }
    CoreTaskArgs args;
    args.launch_spec.set_block_num(blocks.size());
    args.launch_spec.set_require_sync_start(true);
    {
        wse::CollectiveGroup<40> grp{};
        std::array<wse::CollectiveBuffer, 40> bufs{};
        bool need_init = false;
        for (unsigned rank = 0; rank < 40; ++rank) {
            const uint32_t kv_body = (rank < 32 ? layout::KV_BYTES : layout::KV_ROTATION) - layout::KV_CODES;
            const auto comm_off = placements[rank].offset;
            const auto base_off = comm_off - kv_body;
            const auto win = rt_wse_local_sram(placements[rank].core);
            grp.members[rank] = {device, placements[rank].core};
            bufs[rank] = {
                base_off + static_cast<uint32_t>(layout::KV_SUM - layout::KV_CODES),
                layout::KV_PAYLOAD,
                comm_off + layout::KV_DST,
                layout::KV_PAYLOAD,
                comm_off + layout::KV_SCRATCH,
                layout::KV_REDUCE_REQ.scratch_bytes,
                comm_off + layout::KV_NOTIFY,
                layout::KV_REDUCE_REQ.counter_count
            };
            if (!wse::detail::valid_buffers(bufs[rank], win.bytes, false))
                throw std::invalid_argument("invalid KV AllReduce buffer");
            if (!frames[rank][layout::KV_READY]) {
                need_init = true;
                std::memset(frames[rank] + layout::KV_NOTIFY, 0, layout::KV_NOTIFY_BYTES);
            }
        }
        if (need_init) {
            for (unsigned rank = 0; rank < 40; ++rank) {
                if (frames[rank][layout::KV_READY]) continue;
                grp.local_rank = rank;
                auto &tbl = *reinterpret_cast<layout::Table<40> *>(frames[rank] + layout::KV_TABLE);
                tbl.group = grp;
                tbl.buffers = bufs;
                frames[rank][layout::KV_READY] = 1;
            }
        }
    }
    orchestration::define_group(group, members, true);
    orchestration::submit(KvKernel, args, launch);
}

inline void project_kv(const ChipTaskArgs &root, const std::vector<Tensor> &delivered) {
    validate(root);
    submit_kv(root, delivered, false);
}

inline void deploy_kv(const ChipTaskArgs &root) { project_kv(root, {}); }

inline void deploy_context_kv(const ChipTaskArgs &root) {
    if (root.tensor_count() != 40 || root.scalar_count() != 6 || root.scalar<unsigned>(0) >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid history KV arguments");
    submit_kv(root, {}, true);
}
}  // namespace dsv41::window_qkv
