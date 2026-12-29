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

#include "../../../../common/index_scan_tile.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include <wse/collective.h>
#include "tensor.h"
#include "intrinsic.h"

namespace {
template <class T>
T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
}  // namespace

extern "C" void retrieval_scan_and_select(int64_t *args) {
    using namespace dsv41::retrieval;
    const unsigned pe = get_pe_id();
    const uint64_t groups = static_cast<uint64_t>(args[Fields]);
    if ((groups & 0xC0000000u) == 0xC0000000u) {
        auto block = wse::init_block_group(args);
        auto *srv = reinterpret_cast<ServerArena *>(args[Fields + 1]);
        index_scan_tile::serve_cache_readers(args, srv, pe, block);
        if (!pe && srv->fa_recv_bytes)
            wse::alltoallv(args, srv->fa_recv_pair, nullptr, 0, {srv->fa_recv_notify_offset, srv->fa_recv_bytes});
        pipe_sync();
        return;
    }
    if (groups & 0x80000000u) {
        if (!pe) {
            const uint32_t src_core = static_cast<uint32_t>((groups >> 8) & 0xffu);
            const uint32_t dst_core = static_cast<uint32_t>((groups >> 16) & 0xffu);
            const uint32_t device = static_cast<uint32_t>(groups >> 32);
            const uint64_t packed = static_cast<uint64_t>(args[Fields + 1]);
            const uint32_t notify_off = static_cast<uint32_t>(packed & 0xffffffffu);
            const uint32_t bytes = static_cast<uint32_t>(packed >> 32);
            wse::CollectiveGroup<2> pair{1u, {{{device, src_core}, {device, dst_core}}}};
            wse::alltoallv(args, pair, nullptr, 0, {notify_off, bytes});
        }
        pipe_sync();
        return;
    }
    if (groups & 0x40000000u) {
        auto block = wse::init_block_group(args);
        auto *srv = reinterpret_cast<ServerArena *>(args[Fields + 1]);
        index_scan_tile::serve_cache_readers(args, srv, pe, block);
        pipe_sync();
        return;
    }
    auto block = wse::init_block_group(args);
    auto *comm = reinterpret_cast<CommArena *>(args[Fields + 1]);
    auto *frame = scan_tensor<uint8_t>(args[0]);
    const auto &member = *reinterpret_cast<const Participant *>(frame);
    const auto roles = member.roles;
    auto group = wse::init_group(args, groups & 255);
    const auto layer = groups >> 8;
    if (layer) {
        if (layer != LayerGroup && layer != DirectLayerGroup) __builtin_trap();
        // Publish the K update on child 0 and drain every query/weight receiver.
        pipe_sync();
        wse::init_group(args, layer).sync();
    }
    const Plan *plan = nullptr;
    if (roles & (Role::Active | Role::Root | Role::Merge | Role::C1 | Role::Observe | Role::FaReplica))
        plan = reinterpret_cast<const Plan *>(frame);
    const auto *candidates = roles & Role::Rescan ? scan_tensor<uint32_t>(args[4]) : nullptr;
    index_scan_tile::announce_remote_panels(args, comm, plan, candidates, pe);
    index_scan_tile::serve_cache_readers(
        args, reinterpret_cast<ServerArena *>(comm->config.server_arena_addr), pe, block
    );
    if (plan && plan->capacity) {
        auto call = [&](auto capacity) {
            index_scan_tile::run<decltype(capacity)::value>(
                args, comm, *plan, frame, scan_tensor<uint8_t>(args[1]), scan_tensor<__bf16>(args[2]),
                scan_tensor<uint32_t>(args[3]), candidates, pe, block, group
            );
        };
        switch (plan->capacity) {
        case 128:
            call(std::integral_constant<int, 128>{});
            break;
        case 1024:
            call(std::integral_constant<int, 1024>{});
            break;
        case 8192:
            call(std::integral_constant<int, 8192>{});
            break;
        case 16384:
            call(std::integral_constant<int, 16384>{});
            break;
        default:
            __builtin_trap();
        }
    } else {
        if (roles & Role::Gather) {
            pipe_sync();
            group.sync();
            pipe_sync();
            group.sync();
        }
        if ((roles & Role::Merge) && !pe) {
            if (!plan || plan->count) __builtin_trap();
            index_scan_tile::result(*plan, frame)[0] = 0;
            if (roles & Role::Candidates) index_scan_tile::result(*plan, frame, true)[0] = 0;
        }
    }
    if (roles & Role::Return) {
        pipe_sync();
        group.sync();
        if (!pe && comm->config.has_return) {
            const auto &cfg = comm->config;
            if (roles & Role::Merge) {
                wse::AllToAllVSend send{
                    1, cfg.return_src_offset, cfg.return_dst_offset, cfg.return_bytes, cfg.return_notify_offset
                };
                wse::alltoallv(args, cfg.return_pair, &send, 1, {0, 0});
            } else if (roles & Role::Root) {
                wse::alltoallv(args, cfg.return_pair, nullptr, 0, {cfg.return_notify_offset, cfg.return_bytes});
            }
        }
        pipe_sync();
        group.sync();
    }
    if (roles & Role::C1) {
        pipe_sync();
        group.sync();
        if (!pe && comm->config.has_c1) {
            const auto &c1 = comm->c1();
            if (c1.fa_count == 10) wse::broadcast(args, c1.fa10.group, c1.fa10.buffers, c1.fa_bytes);
            else if (c1.fa_count == 11) wse::broadcast(args, c1.fa11.group, c1.fa11.buffers, c1.fa_bytes);
            if (c1.pool_bytes) wse::broadcast(args, c1.pool.group, c1.pool.buffers, c1.pool_bytes);
        }
        pipe_sync();
        group.sync();
    } else if (comm->config.has_c2_fa) {
        pipe_sync();
        group.sync();
        if (!pe) {
            const auto &c2 = comm->c2_fa();
            if (c2.self_bytes) wse::detail::tile_copy(c2.self_dst_addr, c2.self_src_addr, c2.self_bytes);
            for (uint32_t i = 0; i < c2.send_count; ++i)
                wse::alltoallv(args, c2.sends[i].pair, &c2.sends[i].send, 1, {0, 0});
            if (c2.recv_bytes) wse::alltoallv(args, c2.recv_pair, nullptr, 0, {c2.recv_notify_offset, c2.recv_bytes});
        }
        pipe_sync();
        group.sync();
    }
    pipe_sync();
    // Empty stripes participate too. Do not release the cross-chip cache readers early.
    if (layer) wse::init_group(args, layer).sync();
}

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        retrieval_scan_and_select(args);
    });
}
