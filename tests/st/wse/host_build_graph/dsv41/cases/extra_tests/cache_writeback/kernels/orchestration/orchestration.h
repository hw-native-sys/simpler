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
#include "../../../../../operators/k/kernels/orchestration/orchestration.h"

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

// Each probe observes the final row on every split and combined replica before the next batch writes.
inline k::Tasks orchestrate(
    const k::Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, const k::Tasks &incoming,
    unsigned frame, uint64_t replicas, unsigned count
) {
    const unsigned start = scalar, begin = tensor;
    if (start + 7 > unsigned(args.scalar_count())) throw std::invalid_argument("short cache probe");
    constexpr unsigned Count = 120, PhysicalCount = 144;
    const auto device = rt_wse_device_id();
    const unsigned rows = args.scalar<unsigned>(start + 0), first = args.scalar<unsigned>(start + 1);
    const auto split = args.scalar<uint64_t>(start + 2), combined = args.scalar<uint64_t>(start + 3);
    const auto probe = args.scalar<unsigned>(start + 4), writers = rows ? 8u : 0u;
    const auto record_core = args.scalar<unsigned>(start + 5);
    const auto replica_cores = args.scalar<uint64_t>(start + 6);
    scalar += 7 + writers;
    const unsigned fields = 1;
    tensor += fields + Count;
    if (first >= 128 || (rows != 0 && rows != 4 && rows != 8) || writers != (rows ? 8u : 0u) ||
        tensor > unsigned(args.tensor_count()) || scalar > unsigned(args.scalar_count()) || probe >= PhysicalCount)
        throw std::invalid_argument("invalid direct cache exchange");
    std::array<unsigned, PhysicalCount> ordinal{};
    std::array<bool, PhysicalCount> local{};
    for (unsigned i = 0; i < writers; ++i) {
        const auto entry = args.scalar<unsigned>(start + 7 + i), core = entry & 255;
        if (core >= PhysicalCount || ordinal[core] || entry >> 9) throw std::invalid_argument("invalid cache writer");
        ordinal[core] = i + 1;
        local[core] = entry >> 8;
    }
    const auto sram_off = [](unsigned c, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(c);
        return k::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(Count);
    std::vector<Tensor> frames(Count);
    std::array<int, PhysicalCount> core_to_rank;
    core_to_rank.fill(-1);
    std::array<unsigned, Count> cores{};
    std::array<uint8_t *, Count> ws_ptrs{};
    std::array<uint32_t, Count> ws_offs{};
    std::array<WritebackHeader, Count> headers{};
    std::vector<unsigned> writer_ranks;
    unsigned probe_rank = Count;
    unsigned pub_owner_rank = Count;
    uint32_t pub_src_off = 0;
    uint32_t pub_bytes = rows * 68u;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {Group};
    for (unsigned owner = 0; owner < Count; ++owner) {
        const auto core = cores[owner] = 36 * (owner / 30) + owner % 30;
        core_to_rank[core] = static_cast<int>(owner);
        frames[owner] = args.tensor(begin + fields + owner).ref();
        frames[owner].manual_dep = true;
        const auto win = rt_wse_local_sram(core);
        const auto ws = frames[owner].buffer.addr + frames[owner].start_offset;
        if (frames[owner].nbytes() < FrameBytes) throw std::invalid_argument("invalid cache workspace");
        ws_ptrs[owner] = reinterpret_cast<uint8_t *>(ws);
        ws_offs[owner] = k::frame_offset(win.base, win.bytes, ws, frames[owner].nbytes(), FrameBytes, 64);
        std::memset(ws_ptrs[owner], 0, PubDstOff);
        if (core == probe) probe_rank = owner;
        if (ordinal[core]) writer_ranks.push_back(owner);
    }
    if (probe_rank >= Count) throw std::invalid_argument("cache probe outside 120 owners");
    if (writers && writer_ranks.size() != writers) throw std::invalid_argument("missing cache writer");

    std::array<std::vector<PackSlice>, Count> pack_slices;
    std::array<uint32_t, 16> slot_src_rank{};
    uint32_t probe_out_off = 0;
    for (unsigned owner = 0; owner < Count; ++owner) {
        const auto core = cores[owner];
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        unsigned next = 0;
        const bool writer = ordinal[core] != 0;
        const bool remote = writer && !local[core];
        const bool observe = core == probe;
        if (writer && observe && ordinal[core] != writers)
            throw std::invalid_argument("the observer writer must follow the other writers");
        auto resolve = [&](unsigned bytes, TensorArgType) {
            const auto slot = next++;
            const auto &v = args.tensor(slot).ref();
            if (v.dtype != DataType::UINT8 || v.nbytes() != bytes || !v.is_contiguous)
                throw std::invalid_argument("cache exchange field has a wrong extent or direction");
            return v.buffer.addr + v.start_offset;
        };
        const auto page = [](uint64_t pages, unsigned position) {
            return uint64_t(uint32_t(pages >> (32 * (position / 128)))) * 128 + position % 128;
        };
        uint64_t source = 0, codes = 0, scales = 0, packed = 0;
        if (writer) {
            next = 3 * replica(replicas, core);
            const auto &work = args.tensor(frame).ref();
            auto base = k::address(work, DataType::UINT8, work.nbytes());
            const auto off = reinterpret_cast<const k::Layout *>(base)->records;
            if (off > work.nbytes() || pub_bytes > work.nbytes() - off)
                throw std::invalid_argument("invalid K record extent");
            source = base + off;
            if (record_core >= PhysicalCount || core_to_rank[record_core] < 0 || remote == (core == record_core))
                throw std::invalid_argument("cache record source mismatch");
            if (remote) {
                pub_owner_rank = core_to_rank[record_core];
                pub_src_off = sram_off(record_core, source, pub_bytes);
                source = reinterpret_cast<uint64_t>(ws_ptrs[owner]) + PubDstOff;
            }
            const auto &k = args.tensor(next).ref();
            const auto &s = args.tensor(next + 1).ref();
            const auto &c = args.tensor(next + 2).ref();
            if (k.ndims != 2 || s.ndims != 2 || c.ndims != 2 || k.shapes[1] != 64 || s.shapes[1] != 4 ||
                c.shapes[1] != 544 || k.shapes[0] != s.shapes[0])
                throw std::invalid_argument("cache exchange requires split and grouped records");
            for (unsigned t = first; t < first + rows; ++t)
                if (page(split, t) >= k.shapes[0] || page(combined, t) / 8 >= c.shapes[0])
                    throw std::invalid_argument("cache exchange exceeds its mapped page");
            codes = resolve(k.shapes[0] * 64, TensorArgType::INOUT);
            scales = resolve(s.shapes[0] * 4, TensorArgType::INOUT);
            packed = resolve(c.shapes[0] * 544, TensorArgType::INOUT);
        }
        if (observe) {
            const auto split_slot = page(split, first + count - 1);
            const auto combined_slot = page(combined, first + count - 1);
            for (unsigned i = 0; i < 32; ++i) {
                const unsigned bytes = i % 2 ? 4 : 64;

                const unsigned site = (replica_cores >> (8 * (i / 4))) & 255;
                if (site >= PhysicalCount || core_to_rank[site] < 0) throw std::invalid_argument("invalid probe site");
                const unsigned r = core_to_rank[site];
                const unsigned field = i % 4;
                const auto &root = args.tensor(3 * replica(replicas, site) + std::min(2u, field)).ref();
                auto offset = field < 2 ?
                                  bytes * split_slot :
                                  544 * (combined_slot / 8) + (field == 3 ? 512 : 0) + bytes * (combined_slot % 8);
                if (offset + bytes > root.nbytes()) throw std::invalid_argument("probe exceeds cache map");
                const auto src = k::address(root, DataType::UINT8, root.nbytes()) + offset;
                pack_slices[r].push_back({sram_off(site, src, bytes), bytes});
                if (i % 2 == 0) slot_src_rank[i / 2] = r;
                else if (slot_src_rank[i / 2] != r)
                    throw std::invalid_argument("probe code/scale pair spans distinct Cores");
            }
            next = begin;
            probe_out_off = sram_off(core, resolve(16 * 68, TensorArgType::INOUT), 16 * 68);
        }
        auto &block = blocks[owner];
        block.add_inout(frames[owner]);
        block.add_scalar(rows, first, split, combined, source, codes, scales, packed);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    // Stage 1: wse::broadcast(8 or 9, rows * 68 B) when remote writers need the K owner's records.
    if (rows && pub_owner_rank < Count) {
        std::vector<unsigned> pub_order;
        pub_order.push_back(pub_owner_rank);
        for (unsigned r : writer_ranks)
            if (r != pub_owner_rank) pub_order.push_back(r);
        if (pub_order.size() != 8 && pub_order.size() != 9)
            throw std::invalid_argument("unexpected cache publish group size");
        auto install_pub = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> p_grp{};
            std::array<wse::CollectiveBuffer, N> p_bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = pub_order[i];
                p_grp.members[i] = {device, cores[r]};
                const auto req =
                    wse::broadcast_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), pub_bytes);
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
                if (!wse::detail::valid_buffers(p_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                    throw std::invalid_argument("invalid cache publish broadcast buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned r = pub_order[i];
                headers[r].pub_count = static_cast<uint32_t>(N);
                headers[r].pub_bytes = pub_bytes;
                write_table(ws_ptrs[r] + PubTblOff, p_grp, static_cast<uint32_t>(i), p_bufs);
            }
        };
        if (pub_order.size() == 8) install_pub(std::integral_constant<size_t, 8>{});
        else install_pub(std::integral_constant<size_t, 9>{});
    }

    // Stage 2: local pack to 136 B -> wse::gather(8 or 9, 136 B) to probe Core.
    std::vector<unsigned> probe_src_ranks;
    for (unsigned r = 0; r < Count; ++r) {
        if (pack_slices[r].empty()) continue;
        if (pack_slices[r].size() != 4) throw std::invalid_argument("expected 4 probe slices (136 B) per writer");
        uint32_t sum = 0;
        for (const auto &s : pack_slices[r])
            sum += s.bytes;
        if (sum != ProbeBytes) throw std::invalid_argument("unexpected probe packed slice size");
        probe_src_ranks.push_back(r);
    }
    std::vector<unsigned> gather_order;
    gather_order.push_back(probe_rank);
    for (unsigned r : probe_src_ranks)
        if (r != probe_rank) gather_order.push_back(r);
    if (gather_order.size() != 8 && gather_order.size() != 9)
        throw std::invalid_argument("unexpected cache probe gather group size");
    auto install_gather = [&](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        wse::CollectiveGroup<N> g_grp{};
        std::array<wse::CollectiveBuffer, N> g_bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = gather_order[i];
            g_grp.members[i] = {device, cores[r]};
            const auto req = wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), ProbeBytes);
            g_bufs[i] = {
                ws_offs[r] + ProbeSrcOff,
                ProbeBytes,
                i ? 0u : ws_offs[r] + ProbeDstOff,
                i ? 0u : static_cast<uint32_t>(N) * ProbeBytes,
                req.scratch_bytes ? ws_offs[r] + GatherScratchOff : 0u,
                req.scratch_bytes,
                req.counter_count ? ws_offs[r] + ProbeNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(g_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid cache probe gather buffer");
        }
        std::array<uint8_t, 32> perm{};
        std::array<uint32_t, Count> rank_to_pos{};
        for (size_t i = 0; i < N; ++i)
            rank_to_pos[gather_order[i]] = static_cast<uint32_t>(i);
        std::array<uint32_t, Count> seen_pair{};
        for (unsigned slot = 0; slot < 16; ++slot) {
            const unsigned r = slot_src_rank[slot];
            const unsigned pos = rank_to_pos[r];
            const unsigned half = seen_pair[r]++;
            if (half >= 2) throw std::invalid_argument("probe writer exceeded 2 records");
            perm[slot] = static_cast<uint8_t>(pos * 2u + half);
        }
        std::memcpy(ws_ptrs[probe_rank] + ProbePermOff, perm.data(), perm.size());
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = gather_order[i];
            headers[r].gather_count = static_cast<uint32_t>(N);
            headers[r].is_probe = (i == 0) ? 1u : 0u;
            headers[r].probe_out_off = (i == 0) ? probe_out_off : 0u;
            if (!pack_slices[r].empty()) {
                headers[r].is_packer = 1u;
                PackSlice meta[4];
                for (unsigned j = 0; j < 4; ++j)
                    meta[j] = pack_slices[r][j];
                std::memcpy(ws_ptrs[r] + PackMetaOff, meta, sizeof(meta));
            }
            write_table(ws_ptrs[r] + GatherTblOff, g_grp, static_cast<uint32_t>(i), g_bufs);
        }
    };
    if (gather_order.size() == 8) install_gather(std::integral_constant<size_t, 8>{});
    else install_gather(std::integral_constant<size_t, 9>{});

    for (unsigned r = 0; r < Count; ++r) {
        // Store ws_offs[r] in reserved[0] so the kernel derives local_base from orchestration args.
        headers[r].reserved[0] = ws_offs[r];
        std::memcpy(ws_ptrs[r] + HeaderOff, &headers[r], sizeof(headers[r]));
    }
    graph(Group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Count);
    invocation.launch_spec.set_require_sync_start(true);
    invocation.set_dependencies(incoming.data(), incoming.size());
    auto task = rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("cache probe submission failed");
    return {task.task_id()};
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
