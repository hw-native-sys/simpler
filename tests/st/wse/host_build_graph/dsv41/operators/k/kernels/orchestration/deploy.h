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

#include <array>
#include <cstring>
#include "../../../../common/orchestration/collective_plan.h"
#include "layout.h"
#include <stdexcept>
#include <vector>

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::k {
inline constexpr unsigned Kernel = 132;
template <class Args>
inline void submit_post(const Args &args) {
    const auto count = unsigned(args.scalar_count());
    if (args.tensor_count() != 10 || (count != 1 && count != 2))
        throw std::invalid_argument("invalid K postprocess arguments");
    const auto core = physical_core_id(args, 1, 0, 0);
    CoreTaskArgs block, invocation;
    for (unsigned i = 0; i < 5; ++i)
        block.add_input(args.tensor(i).ref());
    for (unsigned i = 5; i < 10; ++i)
        block.add_inout(args.tensor(i).ref());
    block.add_scalar(args.template scalar<unsigned>(0));
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.placement.emplace_back(core);
    launch.block_args.push_back(&block);
    invocation.launch_spec.set_block_num(1);
    orchestration::submit(0, invocation, launch);
}

template <class Args>
inline void submit_pipeline(const Args &args) {
    const auto count = unsigned(args.scalar_count());
    if ((count != 9 && count != 10) || args.template scalar<unsigned>(0) != 8)
        throw std::invalid_argument("invalid K pipeline arity");
    const unsigned rows = args.template scalar<unsigned>(1), mode = args.template scalar<unsigned>(2),
                   owner = args.template scalar<unsigned>(3);
    const auto group = args.template scalar<unsigned>(4), kernel = args.template scalar<unsigned>(5),
               cache = args.template scalar<unsigned>(6);
    const auto delay = args.template scalar<uint64_t>(8);
    if (delay > 16777216 || (delay && !cache) || !rows || rows > 8 || owner >= 8 || mode > 2 || group >= 8 ||
        cache > 1 || args.template scalar<uint64_t>(7) > 131072 - rows ||
        args.tensor_count() != unsigned(16 + 24 * cache) || (cache && ((rows != 4 && rows != 8) || kernel != Kernel)))
        throw std::invalid_argument("invalid K pipeline placement or writeback");
    const auto device = rt_wse_device_id();
    auto core_at_rank = [&](unsigned rank) {
        return physical_core_id(args, 9, rank, rank);
    };
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 8; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core_at_rank(rank), pe});
    orchestration::define_group(group, members, true);
    std::array<CoreTaskArgs, 8> blocks;
    std::array<std::array<simpler::hbg::Tensor, 2>, 8> fields;
    std::array<uint8_t *, 8> frame_ptrs{};
    std::array<uint32_t, 8> frame_offs{};
    std::array<Layout, 8> hdrs{};
    WseLaunchSpec launch;
    launch.group_ids = {group};
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 8; ++rank) {
        auto &b = blocks[rank];
        auto &v = fields[rank];
        for (unsigned i = 0; i < 2; ++i) {
            v[i] = args.tensor(2 * rank + i).ref();
            v[i].manual_dep = true;
        }
        if (v[0].dtype != DataType::UINT8 || v[1].dtype != DataType::BFLOAT16 || v[1].nbytes() != 16384)
            throw std::invalid_argument("invalid K workspace or padded input");
        const auto core = core_at_rank(rank);
        const auto win = rt_wse_local_sram(core);
        const uint64_t addr = v[0].buffer.addr + v[0].start_offset;
        frame_offs[rank] = orchestration::frame_offset(win.base, win.bytes, addr, v[0].nbytes(), sizeof(Layout), 64);
        frame_ptrs[rank] = reinterpret_cast<uint8_t *>(addr);
        std::memcpy(&hdrs[rank], frame_ptrs[rank], sizeof(Layout));
        b.add_inout(v[0]);
        b.add_input(v[1]);
        b.add_scalar(rank, owner, rows, mode, device, group, cache);
        for (unsigned i = 0; i < 3; ++i) {
            uint64_t base = 0;
            if (cache) {
                const auto &target = args.tensor(16 + 3 * rank + i).ref();
                constexpr unsigned widths[3] = {64, 4, 544};
                if (target.dtype != DataType::UINT8 || target.ndims != 2 || !target.shapes[0] ||
                    target.shapes[1] != widths[i])
                    throw std::invalid_argument("invalid K cache destination");
                base = target.buffer.addr + target.start_offset;
            }
            b.add_scalar(base);
        }
        b.add_scalar(delay);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&b);
    }
    std::array<size_t, 8> order{};
    for (size_t lr = 0; lr < 8; ++lr)
        order[lr] = lr == 0 ? owner : (lr <= owner ? lr - 1 : lr);
    std::array<orchestration::Placement, 8> ordered{};
    std::array<Table<8> *, 8> gather_dests{};
    std::array<Table<8> *, 8> bcast_dests{};
    bool need_init = false;
    for (size_t lr = 0; lr < 8; ++lr) {
        const size_t r = order[lr];
        ordered[lr] = {device, core_at_rank(r), frame_offs[r]};
        auto *tables = reinterpret_cast<CollectiveTables *>(frame_ptrs[r] + hdrs[r].lanes);
        if (!tables->ready[0]) {
            need_init = true;
            std::memset(frame_ptrs[r] + hdrs[r].lanes + LanesBytes, 0, 64);
            gather_dests[lr] = &tables->gather;
            bcast_dests[lr] = &tables->bcast;
        }
    }
    if (need_init) {
        wse::CollectiveGroup<8> group{};
        std::array<wse::CollectiveBuffer, 8> gather_bufs{}, bcast_bufs{};
        const uint32_t payload = rows * 512u;
        const uint32_t bcast_bytes = rows * 68u;
        for (size_t lr = 0; lr < 8; ++lr) {
            const size_t r = order[lr];
            const auto &m = ordered[lr];
            const auto win = rt_wse_local_sram(m.core);
            group.members[lr] = {m.device, m.core};
            const auto greq = wse::gather_requirements(8, lr, payload);
            const uint32_t src_off = m.offset + hdrs[r].partial;
            const uint32_t comm_off = m.offset + hdrs[r].comm;
            const uint32_t notify_off = m.offset + hdrs[r].lanes + LanesBytes;
            gather_bufs[lr] = {
                src_off,
                payload,
                lr == 0 ? comm_off : 0u,
                lr == 0 ? 8u * payload : 0u,
                lr == 0 ? 0u : comm_off,
                greq.scratch_bytes,
                greq.counter_count ? notify_off : 0u,
                greq.counter_count
            };
            if (!wse::detail::valid_buffers(gather_bufs[lr], win.bytes, false))
                throw std::invalid_argument("invalid K gather buffer");
            if (cache) {
                const auto breq = wse::broadcast_requirements(8, lr, bcast_bytes);
                const uint32_t rec_off = m.offset + hdrs[r].records;
                bcast_bufs[lr] = {
                    lr == 0 ? rec_off : 0u,
                    lr == 0 ? bcast_bytes : 0u,
                    lr == 0 ? comm_off + 5u * payload : rec_off,
                    bcast_bytes,
                    0u,
                    0u,
                    breq.counter_count ? notify_off + 32u : 0u,
                    breq.counter_count
                };
                if (!wse::detail::valid_buffers(bcast_bufs[lr], win.bytes, false))
                    throw std::invalid_argument("invalid K broadcast buffer");
            }
        }
        for (size_t lr = 0; lr < 8; ++lr) {
            const size_t r = order[lr];
            if (!gather_dests[lr]) continue;
            group.local_rank = static_cast<uint32_t>(lr);
            gather_dests[lr]->group = group;
            gather_dests[lr]->buffers = gather_bufs;
            if (cache) {
                bcast_dests[lr]->group = group;
                bcast_dests[lr]->buffers = bcast_bufs;
            }
            reinterpret_cast<CollectiveTables *>(frame_ptrs[r] + hdrs[r].lanes)->ready[0] = 1;
        }
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(kernel, invocation, launch);
}

template <class Args>
inline orchestration::Tasks
deploy(orchestration::Composition &graph, const Args &args, const orchestration::Tasks &incoming = {}, bool = false) {
    if (args.tensor_count() == 10)
        return graph.call(
            args,
            [&](const Args &bound) {
                submit_post(bound);
            },
            incoming
        );
    return graph.call(
        args,
        [&](const Args &bound) {
            submit_pipeline(bound);
        },
        incoming
    );
}
}  // namespace dsv41::k
