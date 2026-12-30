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
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

#include "layout.h"
#include "../../../../../operators/indexer_k/kernels/orchestration/orchestration.h"

namespace dsv41::compressor_writeback {
// ── Business Types ────────────────────
using simpler::hbg::Tensor;
inline constexpr unsigned Kernel = 62, Group = 4;

template <size_t N>
inline void
write_table(uint8_t *, const wse::CollectiveGroup<N> &, uint32_t, const std::array<wse::CollectiveBuffer, N> &);

inline unsigned replica(uint64_t cores, unsigned physical) {
    for (unsigned i = 0; i < 8; ++i)
        if (((cores >> (8 * i)) & 255) == physical) return i;
    throw std::invalid_argument("unknown cache replica");
}

// ── Business Orchestration ────────────

struct Writeback {
    static constexpr unsigned Count = 120;
    static constexpr unsigned PageWords = 2;
    std::vector<CoreTaskArgs> blocks{Count};
    std::vector<std::array<Tensor, Fields>> views{Count};
    std::vector<indexer_k::ReplicaViews> slices{Count};
    WseLaunchSpec launch;
};

inline void prepare_writeback(
    Writeback &task, const indexer_k::Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar,
    const Tensor &records, uint64_t replicas, unsigned rows, unsigned first, unsigned record_core
) {
    constexpr unsigned Count = Writeback::Count;
    if (tensor + Count > unsigned(args.tensor_count()) || scalar + Writeback::PageWords > unsigned(args.scalar_count()))
        throw std::invalid_argument("short cache writeback");
    const auto split = args.scalar<uint64_t>(scalar++), combined = args.scalar<uint64_t>(scalar++);
    const uint32_t split_pages[] = {uint32_t(split), uint32_t(split >> 32)};
    const uint32_t packed_pages[] = {uint32_t(combined), uint32_t(combined >> 32)};
    const uint32_t pub_bytes = rows * 68;
    auto &[blocks, views, slices, launch] = task;
    std::vector<Tensor> frames(Count);
    std::array<uint8_t *, Count> ws_ptrs{};
    std::array<uint32_t, Count> ws_offs{}, table_bytes{};
    std::array<WritebackHeader, Count> headers{};
    std::vector<wse::GroupMember> members;
    std::vector<unsigned> pub_order;
    launch.thread_num = 4;
    launch.group_ids = {Group};

    const auto rank = [](unsigned core) {
        if (core >= Count) throw std::invalid_argument("invalid cache site");
        return core;
    };
    const auto pub_owner_rank = rank(record_core);
    const auto source = rt_wse_local_sram(record_core);
    const auto pub_src_off = indexer_k::frame_offset(
        source.base, source.bytes, indexer_k::address(records, DataType::UINT8, pub_bytes), pub_bytes, pub_bytes, 1
    );
    headers[pub_owner_rank].is_source = 1;
    pub_order.push_back(pub_owner_rank);
    for (unsigned i = 0; i < 8; ++i) {
        const unsigned site = (replicas >> (8 * i)) & 255;
        const unsigned r = rank(site);
        if (headers[r].is_writer) throw std::invalid_argument("duplicate cache writer");
        headers[r].is_writer = 1;
        const auto base = 3 * i;
        slices[r] = indexer_k::replica_views(
            args.tensor(base).ref(), args.tensor(base + 1).ref(), args.tensor(base + 2).ref(), split_pages,
            packed_pages, first, rows
        );
        const auto win = rt_wse_local_sram(site);
        for (const auto &view : slices[r])
            indexer_k::frame_offset(
                win.base, win.bytes, indexer_k::address(view, DataType::UINT8, view.nbytes()), view.nbytes(),
                view.nbytes(), 1
            );
    }
    for (unsigned r = 0; r < Count; ++r) {
        frames[r] = args.tensor(tensor++).ref();
        const auto win = rt_wse_local_sram(r);
        const auto ws = indexer_k::address(frames[r], DataType::UINT8, FrameBytes);
        ws_ptrs[r] = reinterpret_cast<uint8_t *>(ws);
        ws_offs[r] = indexer_k::frame_offset(win.base, win.bytes, ws, frames[r].nbytes(), FrameBytes, 64);
        std::memset(ws_ptrs[r], 0, PubDstOff);
        if (headers[r].is_writer && r != pub_owner_rank) pub_order.push_back(r);
    }
    auto install_pub = [&](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        wse::CollectiveGroup<N> p_grp{};
        std::array<wse::CollectiveBuffer, N> p_bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = pub_order[i];
            p_grp.members[i] = {r};
            const auto req = wse::broadcast_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), pub_bytes);
            p_bufs[i] = {
                i ? 0u : pub_src_off,
                i ? 0u : pub_bytes,
                ws_offs[r] + PubDstOff,
                pub_bytes,
                0u,
                0u,
                req.counter_count ? ws_offs[r] + PubNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(p_bufs[i], rt_wse_local_sram(r).bytes, false))
                throw std::invalid_argument("invalid cache publish broadcast buffer");
        }
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = pub_order[i];
            headers[r].pub_count = static_cast<uint32_t>(N);
            table_bytes[r] = ((sizeof(p_grp) + 3u) & ~3u) + sizeof(p_bufs);
            static_assert(((sizeof(p_grp) + 3u) & ~3u) + sizeof(p_bufs) <= PubDstOff - PubTblOff);
            write_table(ws_ptrs[r] + PubTblOff, p_grp, static_cast<uint32_t>(i), p_bufs);
        }
    };
    if (pub_order.size() == 8) install_pub(std::integral_constant<size_t, 8>{});
    else install_pub(std::integral_constant<size_t, 9>{});

    for (unsigned r = 0; r < Count; ++r) {
        const auto &hdr = headers[r];
        std::memcpy(ws_ptrs[r], &hdr, sizeof(hdr));
        auto &block = blocks[r];
        auto &v = views[r];
        // All ranks read the complete header. Each active rank consumes a
        // broadcast table, a destination and either a source or a counter.
        const unsigned parts = Fields - 8 * hdr.is_writer - 3 * unsigned(hdr.pub_count != 0);
        for (unsigned i = 0; i < parts; ++i) {
            v[i] = frames[r].slice(0, i * sizeof(hdr) / parts, (i + 1) * sizeof(hdr) / parts);
            block.add_input(v[i]);
        }
        if (hdr.pub_count) {
            v[parts] = frames[r].slice(0, PubTblOff, PubTblOff + table_bytes[r]);
            block.add_input(v[parts]);
            if (!hdr.is_source) {
                v[parts + 1] = frames[r].slice(0, PubNotifyOff, PubNotifyOff + wse::collective_counter_bytes(1));
                block.add_inout(v[parts + 1]);
            }
            v[parts + 2] = frames[r].slice(0, PubDstOff, PubDstOff + pub_bytes);
            block.add_inout(v[parts + 2]);
            if (hdr.is_source) block.add_input(records);
        }
        if (hdr.is_writer)
            for (auto &slice : slices[r])
                block.add_output(slice);
        block.add_scalar(rows, parts);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({r, pe});
        launch.placement.emplace_back(r);
        launch.block_args.push_back(&block);
    }
    graph(Group, members, true);
}

// ── Leaf Tasks ────────────────────────
template <size_t N>
inline void write_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base_group, uint32_t rank,
    const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base_group;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

}  // namespace dsv41::compressor_writeback
