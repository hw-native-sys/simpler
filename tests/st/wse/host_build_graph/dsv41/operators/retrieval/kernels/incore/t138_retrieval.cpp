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

#include "kernel.h"

namespace dsv41::retrieval::c2 {
inline void run(int64_t *args) {
    const unsigned pe = get_pe_id();
    const unsigned groups = args[ScanFields];
    const uint64_t control = args[ScanFields + 1];
    const bool active = control >> 32;
    const unsigned comm_offset = static_cast<unsigned>(control);
    const auto block = wse::init_block_group(args);
    const auto group = wse::init_group(args, groups & 255);
    const unsigned layer = groups >> 8;
    if (layer != DirectLayerGroup) __builtin_trap();
    pipe_sync();
    wse::init_group(args, layer).sync();

    auto *frame = field<uint8_t>(args, 0);
    const auto roles = active ? reinterpret_cast<Participant *>(frame)->roles : *field<uint32_t>(args, 0);
    const bool local = roles & LocalCache, root = roles & Root, replica = roles & FaReplica;
    ServerArena *server = nullptr;
    CommArena *comm = nullptr;
    if (active) {
        comm = local ? (root ? reinterpret_cast<CommArena *>(frame + comm_offset) : field<CommArena>(args, 6)) :
                       field<CommArena>(args, 4);
        index_scan_tile::announce_remote_panels(args, comm, reinterpret_cast<Plan *>(frame), nullptr, pe);
        if (comm->config.server_arena_addr)
            server = replica ? reinterpret_cast<ServerArena *>(reinterpret_cast<uint8_t *>(comm) + CommLeafBytes) :
                               field<ServerArena>(args, 7);
    } else if (local) {
        server = field<ServerArena>(args, 2);
    } else if (*field<uint32_t>(args, 1) || *field<uint64_t>(args, 2) || !*field<uint32_t>(args, 3)) __builtin_trap();
    index_scan_tile::serve_cache_readers(args, server, pe, block);
    if (active) {
        const auto &p = *reinterpret_cast<Plan *>(frame);
        if (p.capacity == 128) select<128>(args, comm, p, frame, pe, block, group);
        else if (p.capacity == 8192) select<8192>(args, comm, p, frame, pe, block, group);
        else __builtin_trap();
    }
    pipe_sync();
    group.sync();
    if (!pe) {
        if (!active) {
            if (!replica && *field<uint32_t>(args, 7) != (groups & 255) - 8) __builtin_trap();
            const auto *recv = field<uint32_t>(args, 5);
            const auto *self = field<uint32_t>(args, 6);
            if (*self || *field<uint32_t>(args, 4)) __builtin_trap();
            if (recv[0]) {
                const auto *pair = field<wse::CollectiveGroup<2>>(args, 6);
                pair = reinterpret_cast<const wse::CollectiveGroup<2> *>(
                    reinterpret_cast<const uint8_t *>(pair) + offsetof(C2FaArena, recv_pair) -
                    offsetof(C2FaArena, self_bytes)
                );
                wse::alltoallv(args, *pair, nullptr, 0, {recv[1], recv[0]});
            }
        } else if (!local && !root && !replica) {
            if (*field<uint32_t>(args, 6) || *field<uint32_t>(args, 7) || field<uint32_t>(args, 7)[2]) __builtin_trap();
        } else {
            const auto &c2 = (local || root) ? comm->c2_fa() : *field<C2FaArena>(args, 6);
            if (c2.self_bytes) wse::detail::tile_copy(c2.self_dst_addr, c2.self_src_addr, c2.self_bytes);
            for (uint32_t i = 0; i < c2.send_count; ++i)
                wse::alltoallv(args, c2.sends[i].pair, &c2.sends[i].send, 1, {0, 0});
            if (c2.recv_bytes) wse::alltoallv(args, c2.recv_pair, nullptr, 0, {c2.recv_notify_offset, c2.recv_bytes});
        }
    }
    pipe_sync();
    group.sync();
    pipe_sync();
    wse::init_group(args, groups >> 8).sync();
}
}  // namespace dsv41::retrieval::c2

namespace dsv41::retrieval::c1 {
using c2::field;
inline void run(int64_t *args) {
    const auto pe = get_pe_id();
    const uint64_t groups = args[ScanFields], control = args[ScanFields + 1];
    const auto mask = static_cast<unsigned>(control >> 32) & 255;
    auto block = wse::init_block_group(args);
    auto group = wse::init_group(args, groups & 255);
    if (groups >> 8) {
        if ((groups >> 8) != DirectLayerGroup) __builtin_trap();
        pipe_sync();
        wse::init_group(args, groups >> 8).sync();
    }
    auto *frame = field<uint8_t>(args, 0);
    auto *comm = reinterpret_cast<CommArena *>(frame + static_cast<unsigned>(control));
    Plan p{};
    if (mask) {
        unsigned offset = 0;
        for (unsigned i = 1; i < 8; ++i)
            if (mask & (1u << i)) {
                const unsigned end = (mask >> (i + 1)) ? offset + 4 : 128;
                __builtin_memcpy(reinterpret_cast<uint8_t *>(&p) + offset, field<uint8_t>(args, i), end - offset);
                offset = end;
            }
    } else p = *reinterpret_cast<Plan *>(frame);
    const auto roles = p.member.roles;
    const auto *candidates = roles & Rescan ? field<uint32_t>(args, 6) : nullptr;
    index_scan_tile::announce_remote_panels(args, comm, &p, candidates, pe);
    index_scan_tile::serve_cache_readers(
        args, reinterpret_cast<ServerArena *>(comm->config.server_arena_addr), pe, block
    );
    if (p.capacity) {
        auto select = [&](auto size) {
            index_scan_tile::run<decltype(size)::value>(
                args, comm, p, frame, p.rows ? field<uint8_t>(args, 1) : nullptr,
                p.rows ? field<__bf16>(args, 2) : nullptr, p.rows ? field<uint32_t>(args, 3) : nullptr, candidates, pe,
                block, group, roles & LocalCache ? field<uint8_t>(args, 4) : nullptr,
                roles & LocalCache ? field<uint8_t>(args, 5) : nullptr,
                roles & Merge ? (roles & Return ? reinterpret_cast<int32_t *>(frame + p.header) :
                                                  field<int32_t>(args, roles & C1 ? 7 : 6)) :
                                nullptr,
                roles & Candidates ?
                    (roles & C1 ? field<int32_t>(args, 6) : reinterpret_cast<int32_t *>(frame + p.block_output)) :
                    nullptr
            );
        };
        switch (p.capacity) {
        case 128:
            select(std::integral_constant<int, 128>{});
            break;
        case 1024:
            select(std::integral_constant<int, 1024>{});
            break;
        case 8192:
            select(std::integral_constant<int, 8192>{});
            break;
        case 16384:
            select(std::integral_constant<int, 16384>{});
            break;
        default:
            __builtin_trap();
        }
    } else if (roles & Gather) {
        pipe_sync();
        group.sync();
        pipe_sync();
        group.sync();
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
    if (groups >> 8) wse::init_group(args, groups >> 8).sync();
}
}  // namespace dsv41::retrieval::c1
namespace dsv41::retrieval {
inline void external(int64_t *args) {
    const unsigned flags = args[ScanFields], pe = get_pe_id();
    const bool server = flags & 1;
    if (server)
        index_scan_tile::serve_cache_readers(args, c2::field<ServerArena>(args, 0), pe, wse::init_block_group(args));
    if ((flags & 2) && !pe) {
        const unsigned first = server ? 4 : 1;
        uint32_t state[9]{};
        for (unsigned i = first; i < 8; ++i) {
            const auto off = i - first;
            __builtin_memcpy(state + off, c2::field<uint8_t>(args, i), 4 * (i == 7 ? 9 - off : 1));
        }
        const auto &pair = *reinterpret_cast<const wse::CollectiveGroup<2> *>(state + 2);
        wse::alltoallv(args, pair, nullptr, 0, {state[7], state[8]});
    }
    pipe_sync();
}
}  // namespace dsv41::retrieval
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        if (uint64_t(args[dsv41::retrieval::ScanFields + 1]) == (1ull << 62)) dsv41::retrieval::external(args);
        else if (uint64_t(args[dsv41::retrieval::ScanFields + 1]) >> 63) dsv41::retrieval::c1::run(args);
        else dsv41::retrieval::c2::run(args);
    });
}
