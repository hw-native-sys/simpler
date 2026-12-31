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

#include <functional>
#include "layout.h"
#include <array>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "../../../../common/communication/indexer_exchange.h"

namespace dsv41::indexer_head_weights {

// ── Business Types ────────────────────
using simpler::hbg::Tensor;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupMember> &, bool)>;
struct Fields {
    std::array<Tensor, Ranks> models, workspace, norm;
    std::array<unsigned, Ranks> cores;
    unsigned home, group, kernel;
    bool projection;
    Tensor result;
};
inline void reduce(const Groups &graph, const Fields &f);
inline Fields decode(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar);

// ── Business Orchestration ────────────
template <class Index>
inline void project(const Groups &graph, const Index &index) {
    Fields f{};
    f.projection = true;
    f.group = 3;
    f.kernel = 131;
    f.result = index.result;
    for (unsigned r = 0; r < Ranks; ++r) {
        unsigned o = 30 * (r % 4) + r / 4;
        if (o == index.w_owner) f.home = r;
        f.cores[r] = 30 * (r % 4) + r / 4;
        f.models[r] = index.models[o].slice(0, 0, 4096);
        f.workspace[r] = index.workspace[o].slice(0, 0, WorkspaceBytes + Payload * (1 + (o == index.w_owner)));
        f.norm[r] = index.norm[r];
    }
    reduce(graph, f);
}

inline void orchestrate(const Groups &graph, const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar) {
    if (scalar >= root.scalar_count()) throw std::invalid_argument("missing W exchange flag");
    const bool transfer = root.scalar<unsigned>(scalar++) != 0;
    auto f = decode(root, tensor, scalar);
    if (transfer)
        indexer_exchange::submit(root, tensor, scalar, {}, std::vector<Tensor>(f.norm.begin(), f.norm.end()), 5);
    reduce(graph, f);
}

// ── Field Decoding ────────────────────
inline Fields decode(const ChipTaskArgs &root, unsigned &tensor, unsigned &scalar) {
    if (scalar + 14 > root.scalar_count()) throw std::invalid_argument("short W placement");
    Fields f{};
    f.kernel = root.scalar<unsigned>(scalar++);
    f.group = root.scalar<unsigned>(scalar++);
    f.home = root.scalar<unsigned>(scalar++);
    f.projection = root.scalar<unsigned>(scalar++) != 0;
    if (f.home >= Ranks || f.group >= 8 || tensor + (2 + f.projection) * Ranks + 1 > root.tensor_count())
        throw std::invalid_argument("invalid W arguments");
    std::array<bool, 120> seen{};
    for (unsigned r = 0; r < Ranks; ++r) {
        unsigned k = (root.scalar<uint64_t>(scalar + r / 8) >> (8 * (r % 8))) & 255;
        if (k >= seen.size() || seen[k]) throw std::invalid_argument("invalid W rank");
        seen[k] = true;
        f.cores[r] = k;
        auto read = [&](unsigned bytes, DataType dtype) {
            auto v = root.tensor(tensor++).ref();
            if (v.nbytes() != bytes || v.dtype != dtype || !v.is_contiguous)
                throw std::invalid_argument("invalid W field");
            return v;
        };
        f.workspace[r] = read(WorkspaceBytes + Payload * ((r == f.home) + f.projection), DataType::UINT8);
        f.norm[r] = read(Payload, f.projection ? DataType::BFLOAT16 : DataType::FLOAT32);
        if (f.projection) f.models[r] = read(4096, DataType::UINT8);
    }
    scalar += 10;
    f.result = root.tensor(tensor++).ref();
    if (f.result.dtype != DataType::UINT8 || !f.result.is_contiguous || f.result.nbytes() != 512)
        throw std::invalid_argument("invalid W result");
    return f;
}

// ── Leaf Tasks ────────────────────────

inline uint32_t
field_offset(uint64_t base, uint64_t capacity, uint64_t addr, uint64_t bytes, uint32_t need, uint32_t align) {
    if (bytes < need || addr < base || bytes > capacity || addr - base > capacity - bytes || addr % align)
        throw std::invalid_argument("W field outside expected local SRAM");
    return addr - base;
}
struct RankPlacement {
    uint32_t core, offset;
};
struct ReductionPlan {
    std::array<RankPlacement, Ranks> rank_places{};
    std::array<uint32_t, Ranks> src_offs{};
    std::array<uint8_t *, Ranks> ws_ptrs{};

    uint32_t owner_dst_off = 0;

    void prepare(unsigned owner);
};

inline void reduce(const Groups &graph, const Fields &f) {
    const unsigned group = f.group, owner = f.home;
    std::vector<wse::GroupMember> members;
    indexer_exchange::Launch plan(f.kernel, Ranks);
    ReductionPlan reduction;
    auto &launch = plan.launch;
    launch.group_ids = {group};

    // Reduction ranks interleave regions. Group 3 sorts the four PEs per core by core and PE.
    // The collective numbers the owner first and keeps the other ranks in their original order.
    for (unsigned rank = 0; rank < Ranks; ++rank) {
        const auto core = f.cores[rank];
        const bool home = rank == owner;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({core, pe});
        const auto &ws = f.workspace[rank];
        const unsigned local = home ? 0 : rank + (rank < owner);
        const auto req = wse::reduce_requirements<float>(Ranks, local, Payload);
        auto &op = plan.operands[rank];
        op.input(ws.slice(0, TableOff, TableOff + sizeof(Table<Ranks>)));
        op.input(f.norm[rank]);
        if (f.projection) {
            op.input(f.models[rank]);
            op.output(ws.slice(0, WorkspaceBytes, WorkspaceBytes + Payload));
        }
        if (home) {
            const unsigned at = WorkspaceBytes + Payload * f.projection;
            op.output(ws.slice(0, at, at + Payload));
            op.output(f.result);
        }
        op.output(ws.slice(0, ScratchOff, ScratchOff + req.scratch_bytes));
        if (req.counter_count)
            op.counter(ws.slice(0, NotifyOff, NotifyOff + wse::collective_counter_bytes(req.counter_count)));
        const auto win = rt_wse_local_sram(core);
        for (const auto &field : op.fields) {
            const auto &view = field.view;
            field_offset(
                win.base, win.bytes, view.buffer.addr + view.start_offset * get_element_size(view.dtype), view.nbytes(),
                view.nbytes(), 4
            );
        }
        if (f.norm[rank].nbytes() != Payload || (home && f.result.nbytes() != 512))
            throw std::invalid_argument("invalid W inputs");
        const auto addr = ws.buffer.addr + ws.start_offset;
        const auto offset = field_offset(win.base, win.bytes, addr, ws.nbytes(), WorkspaceBytes, 64);
        reduction.rank_places[rank] = {core, offset};
        reduction.ws_ptrs[rank] = reinterpret_cast<uint8_t *>(addr);
        reduction.src_offs[rank] =
            f.projection ?
                offset + WorkspaceBytes :
                field_offset(
                    win.base, win.bytes, f.norm[rank].buffer.addr + f.norm[rank].start_offset * 4, Payload, Payload, 4
                );
        if (home) reduction.owner_dst_off = offset + WorkspaceBytes + Payload * f.projection;
        const auto fragments = op.partition(8);
        auto &task = plan.blocks[rank];
        op.bind(task);
        task.add_scalar(unsigned(home) + 2u * f.projection + (uint64_t(fragments) << 32), group);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&task);
    }

    // Install the reduction tables before synchronized launch. PE zero reduces after the block barrier.
    reduction.prepare(owner);
    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(Ranks);
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(plan.kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("weights reduction submission failed");
}

// The owner leads the reduction. Clear counters and publish tables only on uninitialized ranks.
inline void ReductionPlan::prepare(unsigned owner) {
    std::array<size_t, Ranks> order{};
    for (size_t lr = 0; lr < Ranks; ++lr)
        order[lr] = lr == 0 ? owner : (lr <= owner ? lr - 1 : lr);
    std::array<RankPlacement, Ranks> ordered{};
    std::array<Table<Ranks> *, Ranks> table_dests{};
    bool need_init = false;
    for (size_t lr = 0; lr < Ranks; ++lr) {
        const size_t r = order[lr];
        ordered[lr] = rank_places[r];
        if (ws_ptrs[r] && !ws_ptrs[r][ReadyOff]) {
            need_init = true;
            std::memset(ws_ptrs[r] + NotifyOff, 0, NotifyBytes);
            table_dests[lr] = reinterpret_cast<Table<Ranks> *>(ws_ptrs[r] + TableOff);
        }
    }
    if (need_init) {
        wse::CollectiveGroup<Ranks> group{};
        std::array<wse::CollectiveBuffer, Ranks> bufs{};
        for (size_t lr = 0; lr < Ranks; ++lr) {
            const size_t r = order[lr];
            const auto &m = ordered[lr];
            const auto req = wse::reduce_requirements<float>(Ranks, lr, Payload);
            group.members[lr] = {m.core};
            bufs[lr] = {
                src_offs[r],
                Payload,
                lr == 0 ? owner_dst_off : 0u,
                lr == 0 ? Payload : 0u,
                req.scratch_bytes ? m.offset + ScratchOff : 0u,
                req.scratch_bytes,
                req.counter_count ? m.offset + NotifyOff : 0u,
                req.counter_count
            };
            const auto win = rt_wse_local_sram(m.core);
            if (!wse::detail::valid_buffers(bufs[lr], win.bytes, false))
                throw std::invalid_argument("invalid weights collective buffer");
        }
        for (size_t lr = 0; lr < Ranks; ++lr) {
            const size_t r = order[lr];
            if (!table_dests[lr]) continue;
            group.local_rank = static_cast<uint32_t>(lr);
            table_dests[lr]->group = group;
            table_dests[lr]->buffers = bufs;
            ws_ptrs[r][ReadyOff] = 1;
        }
    }
}

}  // namespace dsv41::indexer_head_weights
