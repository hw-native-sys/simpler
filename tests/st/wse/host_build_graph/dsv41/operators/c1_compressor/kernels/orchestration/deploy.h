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

#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/peer_binding.h"
#include "layout.h"

namespace dsv41::c1_compressor {
inline constexpr unsigned Kernel = 60, Blocks = 80, Header = 5, Scalars = Header + core_words(Blocks);

struct PeerSend {
    uint32_t dst_core, src_off, dst_off, bytes, notify_off;
};
struct InputPhase {
    uint32_t device, local_core;
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

inline uint64_t activation(const Tensor &tensor) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == 40) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 8 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline void deploy(const ChipTaskArgs &args, uint64_t home = 0) {
    if (args.scalar_count() != Header && args.scalar_count() != Scalars)
        throw std::invalid_argument("invalid C1 scalars");
    const auto group = args.scalar<unsigned>(0);
    const auto mode = args.scalar<unsigned>(1), batches = args.scalar<unsigned>(2);
    const auto prefix_lo = args.scalar<uint64_t>(3), prefix_hi = args.scalar<uint64_t>(4);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > unsigned(Mode::Cache))
        throw std::invalid_argument("invalid C1 header");

    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    const unsigned prefix_begin = Blocks * (1 + batches);
    const unsigned pool_index = prefix_begin + prefix_count;
    const bool has_home_tensor = !home && (prefix_lo | prefix_hi);
    if (unsigned(args.tensor_count()) < pool_index + has_home_tensor)
        throw std::invalid_argument("invalid C1 tensor count");

    if (has_home_tensor) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C1 main pool");
        home = pool.buffer.addr + pool.start_offset;
    }

    bool mixed = false;
    for (unsigned rank = 0; rank < Blocks; ++rank)
        mixed |= args.tensor(2 * rank + 1).ref().dtype == DataType::UINT8;
    const auto has_bit = [](uint64_t lo, uint64_t hi, unsigned rank) {
        return rank < 64 ? ((lo >> rank) & 1ull) != 0 : ((hi >> (rank - 64)) & 1ull) != 0;
    };

    const auto device = rt_wse_device_id();
    std::array<std::array<Tensor, 2>, Blocks> fields;
    std::vector<CoreTaskArgs> blocks(PhysicalCoreCount);
    unsigned next_block = Blocks;
    std::array<bool, PhysicalCoreCount> seen{};
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<uint64_t, Blocks> bases{}, prefixes{};
    std::array<unsigned, Blocks> cores{};
    wse::CollectiveGroup<Blocks> cohort_group{};
    unsigned next_prefix = prefix_begin;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(args, Header, rank, interleaved_owner(rank));
        if (core >= PhysicalCoreCount || seen[core]) throw std::invalid_argument("repeated C1 Core");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cohort_group.members[rank] = {device, core};
        auto &[workspace, input] = fields[rank];
        workspace = args.tensor(2 * rank).ref();
        input = args.tensor(2 * rank + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid C1 workspace");
        const auto x = activation(input);
        if (mixed && input.dtype == DataType::BFLOAT16) {
            constexpr uint32_t size = 1024;
            constexpr uint64_t stride = 1;
            input.copy(
                simpler::hbg::make_tensor_strided(reinterpret_cast<void *>(x), &size, &stride, 1, DataType::UINT8)
            );
        }
        workspace.manual_dep = input.manual_dep = true;
        const auto following = batches == 2 ? activation(args.tensor(2 * Blocks + rank).ref()) : 0;
        const bool has_prefix = has_bit(prefix_lo, prefix_hi, rank);
        const uint64_t prefix = has_prefix ? destination(args.tensor(next_prefix++).ref()) : 0;
        bases[rank] = workspace.buffer.addr + workspace.start_offset;
        cores[rank] = core;
        prefixes[rank] = prefix;
        const bool writes_pool = has_prefix;
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_scalar(rank, device, group, mode, batches, following, prefix, writes_pool ? home : 0);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    auto layout = [&](unsigned r) -> const Layout & {
        return *reinterpret_cast<const Layout *>(bases[r]);
    };
    auto addr_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    constexpr unsigned MaxExtSends = 2;
    std::array<std::vector<PeerSend>, PhysicalCoreCount> ext_sends;
    std::array<uint64_t, PhysicalCoreCount> ext_src_addr{};
    std::array<unsigned, 8> row_owners{};
    row_owners.fill(Blocks);
    for (unsigned r = 0; r < Blocks; ++r) {
        const auto row = layout(r).row;
        if (row == Missing) continue;
        if (row >= 8 || row_owners[row] != Blocks) throw std::invalid_argument("invalid C1 row owner");
        row_owners[row] = r;
    }
    if (mode == unsigned(Mode::Cache)) {
        for (unsigned row = 0; row < 8; ++row)
            if (row_owners[row] >= Blocks) throw std::invalid_argument("missing C1 cache row owner");
    }
    for (unsigned b = 0; b < batches; ++b) {
        std::array<InputPhase, Blocks> in_phases{};
        std::array<std::vector<PeerSend>, Blocks> in_sends;
        wse::CollectiveGroup<Blocks> ar_grp = cohort_group;
        std::array<wse::CollectiveBuffer, Blocks> ar_bufs{};
        for (unsigned dst = 0; dst < Blocks; ++dst) {
            const auto &l = layout(dst);
            const auto base = bases[dst];
            const auto core = cores[dst];
            const auto win = rt_wse_local_sram(core);
            const auto ws = base + l.exchange + b * BatchStride;
            if (uint64_t(l.exchange) + (b + 1) * BatchStride > fields[dst][0].nbytes())
                throw std::invalid_argument("C1 exchange exceeds workspace");
            std::memset(reinterpret_cast<void *>(ws), 0, 64);
            std::memset(reinterpret_cast<void *>(ws + ReduceNotifyOff), 0, 128);
            std::memset(reinterpret_cast<void *>(ws + ColNotifyOff), 0, 64);
            in_phases[dst].device = device;
            in_phases[dst].local_core = core;
            if (l.gathers & (1u << b)) {
                const auto &x = args.tensor(b ? 2 * Blocks + dst : 2 * dst + 1).ref();
                const auto &src = *reinterpret_cast<const peer::Endpoint *>(activation(x));
                if (src.extent != 1024 || src.device_id != device || src.core_id >= PhysicalCoreCount)
                    throw std::invalid_argument("invalid C1 hidden input");
                const uint32_t src_off = addr_off(src.core_id, src.sram, 1024);
                const uint32_t dst_off = addr_off(core, base + l.scratch + 1024 * b, 1024);
                const uint32_t notify_off = addr_off(core, ws, 8);
                if (src.core_id == core) throw std::invalid_argument("C1 gather source unexpectedly local");
                in_phases[dst].has_recv = 1;
                in_phases[dst].recv_bytes = 1024;
                in_phases[dst].recv_src_core = src.core_id;
                in_phases[dst].recv_notify_off = notify_off;
                if (core_to_rank[src.core_id] >= 0) {
                    in_sends[core_to_rank[src.core_id]].push_back({core, src_off, dst_off, 1024, notify_off});
                } else {
                    if (ext_sends[src.core_id].size() >= MaxExtSends)
                        throw std::invalid_argument("C1 external sender exceeds scalar send capacity");
                    ext_sends[src.core_id].push_back({core, src_off, dst_off, 1024, notify_off});
                    if (!ext_src_addr[src.core_id]) ext_src_addr[src.core_id] = src.sram;
                }
            }
            const uint32_t ws_off = addr_off(core, ws, BatchStride);
            ar_bufs[dst] = {
                addr_off(core, base + l.partial[b], ReducePayload),
                ReducePayload,
                ws_off + ReduceDstOff,
                ReducePayload,
                ws_off + ReduceScratchOff,
                ReduceReq.scratch_bytes,
                ws_off + ReduceNotifyOff,
                ReduceReq.counter_count
            };
            if (!wse::detail::valid_buffers(ar_bufs[dst], win.bytes, false))
                throw std::invalid_argument("invalid C1 AllReduce buffer");
        }
        for (unsigned r = 0; r < Blocks; ++r) {
            const auto ws = bases[r] + layout(r).exchange + b * BatchStride;
            in_phases[r].send_count = static_cast<uint32_t>(in_sends[r].size());
            const size_t needed = sizeof(InputPhase) + in_sends[r].size() * sizeof(PeerSend);
            if (needed > ReduceTblOff - InputPlanOff) throw std::invalid_argument("C1 input phase exceeds capacity");
            auto *dst_ptr = reinterpret_cast<uint8_t *>(ws + InputPlanOff);
            std::memcpy(dst_ptr, &in_phases[r], sizeof(InputPhase));
            if (!in_sends[r].empty())
                std::memcpy(dst_ptr + sizeof(InputPhase), in_sends[r].data(), in_sends[r].size() * sizeof(PeerSend));
            ar_grp.local_rank = r;
            auto &tbl = *reinterpret_cast<Table<Blocks> *>(ws + ReduceTblOff);
            tbl.group = ar_grp;
            tbl.buffers = ar_bufs;
        }
        if (mode == unsigned(Mode::Cache)) {
            wse::CollectiveGroup<8> col_grp{};
            std::array<wse::CollectiveBuffer, 8> col_bufs{};
            for (unsigned row = 0; row < 8; ++row) {
                const unsigned owner = row_owners[row];
                const auto &l = layout(owner);
                const auto base = bases[owner];
                const auto core = cores[owner];
                const auto ws = base + l.exchange + b * BatchStride;
                const auto target =
                    b ? reinterpret_cast<const peer::Endpoint *>(base + l.next_prefix)->sram : prefixes[owner];
                col_grp.members[row] = {device, core};
                const auto req = wse::alltoall_requirements(8, row, 128);
                col_bufs[row] = {
                    addr_off(core, base + l.result[b], 1024),
                    1024u,
                    addr_off(core, target, 1024),
                    1024u,
                    0u,
                    0u,
                    req.counter_count ? addr_off(core, ws + ColNotifyOff, 8) : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(col_bufs[row], rt_wse_local_sram(core).bytes, false))
                    throw std::invalid_argument("invalid C1 cache alltoall buffer");
            }
            for (unsigned row = 0; row < 8; ++row) {
                const unsigned owner = row_owners[row];
                const auto ws = bases[owner] + layout(owner).exchange + b * BatchStride;
                col_grp.local_rank = row;
                auto &tbl = *reinterpret_cast<Table<8> *>(ws + ColTblOff);
                tbl.group = col_grp;
                tbl.buffers = col_bufs;
            }
        }
    }

    std::array<Tensor, PhysicalCoreCount> ext_src_views{};
    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (seen[sc] || ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many C1 blocks");
        auto &sender = blocks[next_block++];
        auto &src_view = ext_src_views[sc];
        src_view = fields[0][1];
        src_view.buffer.addr = ext_src_addr[sc];
        src_view.buffer.size = 1024u;
        src_view.start_offset = 0;
        src_view.ndims = 1;
        src_view.shapes[0] = 1024u;
        src_view.strides[0] = 1;
        src_view.is_contiguous = true;
        src_view.manual_dep = true;
        sender.add_inout(fields[0][0]);
        sender.add_input(src_view);
        const unsigned count = static_cast<unsigned>(ext_sends[sc].size());
        sender.add_scalar(uint64_t(Blocks), uint64_t(device) | (uint64_t(sc & 0xffu) << 32), uint64_t(count));
        for (unsigned i = 0; i < MaxExtSends; ++i) {
            if (i < count) {
                const auto &s = ext_sends[sc][i];
                sender.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                sender.add_scalar(0ull, 0ull);
            }
        }
        sender.add_scalar(0ull);
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&sender);
    }

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::c1_compressor
