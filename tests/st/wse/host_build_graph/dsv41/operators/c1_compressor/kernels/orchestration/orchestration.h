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
#include <functional>
#include "orchestration_api.h"
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

#include "layout.h"
#include "../../../k/kernels/orchestration/orchestration.h"

// ── Business Types ────────────────────

namespace dsv41::c1_compressor {
using simpler::hbg::Tensor;
using Tasks = std::vector<TaskId>;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

constexpr unsigned interleaved_owner(unsigned rank) { return 30 * (rank % 4) + rank / 4; }
constexpr unsigned physical_core_id(unsigned owner) { return 36 * (owner / 30) + owner % 30; }
inline constexpr unsigned Kernel = 60, Blocks = 80;

struct C1Inputs : k::KeyInputs {
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> norm;
    std::array<Tensor, 8> rotation, main_pages;
    Tensor pool;
    unsigned start;
    const ChipTaskArgs *root;
};

inline unsigned weight_bytes(unsigned o, unsigned transform = 0);
inline unsigned workspace_bytes(unsigned o, unsigned transform = 0);
inline Tasks submit_compress(const Groups &graph, const Tasks &ready, const C1Inputs &f);

// ── Business Orchestration ────────────

// L20 supplies the normalization predecessor. K60 produces the GM rows and eight K.X prefixes.
inline Tasks orchestrate_compress(const Groups &graph, const C1Inputs &f, const Tasks &norm) {
    return submit_compress(graph, norm, f);
}

// K132 depends only on compression here. L20 joins this task with Indexer Post before Scan.
inline Tasks orchestrate_key(const Groups &graph, const C1Inputs &f, const Tasks &compressed) {
    // Each K slice ends at its own segment boundary, after any workspace alignment gap.
    std::array<Tensor, 8> work, weights;
    for (unsigned o = 0; o < 8; ++o) {
        auto end = workspace_bytes(o, f.transform);
        work[o] = f.workspace[o].slice(0, end - k::workspace_bytes(o, 8, f.transform), end, 1, true);
        end = weight_bytes(o, f.transform);
        weights[o] = f.models[o].slice(0, end - k::weight_bytes(o, f.transform), end, 1, true);
    }
    return k::submit_key(graph, compressed, f, work, weights, f.start, 8);
}

// ── Field Decoding ────────────────────

inline unsigned decode_fields(C1Inputs &f, const ChipTaskArgs &root, unsigned first, unsigned start) {
    f.root = &root;
    f.start = start;
    for (auto &t : f.rotation)
        t = root.tensor(first++).ref();
    f.sine = root.tensor(first++).ref();
    f.cosine = root.tensor(first++).ref();
    for (auto *col : {&f.x, &f.split_k, &f.split_s, &f.combined_k, &f.split_pages, &f.combined_pages, &f.main_pages})
        for (auto &t : *col)
            t = root.tensor(first++).ref();
    return first;
}

template <class Row>
inline void bind_graph(C1Inputs &f, const Row &row) {
    f.root = &row.root;
    f.start = row.start;
    if constexpr (!Row::rotated_wo) f.transform = row.transform;
    k::bind_graph(f, row);
    for (unsigned o = 0; o < 120; ++o) {
        if (o % 30 >= 20) continue;
        const unsigned core = physical_core_id(o);
        f.models[o] = row.model("cache", core);
        f.workspace[o] = row.workspace("cache", core);
    }
    for (unsigned r = 0; r < 8; ++r) {
        f.rotation[r] = row("C1.rotation", r);
        f.main_pages[r] = row("Cache.main_pages", r);
    }
    f.sine = row("C1.sin", 0);
    f.cosine = row("C1.cos", 0);
}

inline unsigned compress_weights(unsigned o) { return o % 30 < 20 ? 65536 + (o < 8 ? 2048 : 0) : 0; }
inline unsigned compress_workspace(unsigned o) { return o % 30 < 20 ? 90176 + (o < 8 ? 1152 : 0) : 0; }
inline unsigned weight_bytes(unsigned o, unsigned transform) {
    return compress_weights(o) + k::weight_bytes(o, transform);
}
inline unsigned workspace_bytes(unsigned o, unsigned transform) {
    return compress_workspace(o) + k::workspace_bytes(o, 8, transform);
}

// ── Leaf Tasks ────────────────────────

struct PeerSend {
    uint32_t dst_core, src_off, dst_off, bytes, notify_off;
};
struct InputPhase {
    uint32_t device, local_core;
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

inline Tasks submit_compress(const Groups &graph, const Tasks &ready, const C1Inputs &f) {
    constexpr unsigned group = 3, mode = unsigned(Mode::Cache), batches = 1;
    const auto device = rt_wse_device_id();
    std::array<std::array<Tensor, 3>, Blocks> fields;
    std::array<CoreTaskArgs, Blocks> blocks;
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    std::array<uint64_t, Blocks> bases{}, prefixes{};
    std::array<unsigned, Blocks> cores{};
    wse::CollectiveGroup<Blocks> cohort_group{};

    // Each rank projects one local HC shard. The first eight physical cores also own one normalized row.
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto o = interleaved_owner(rank), core = physical_core_id(o);
        cores[rank] = core;
        cohort_group.members[rank] = {device, core};
        auto &[workspace, input, weights] = fields[rank];
        workspace = f.workspace[o].slice(0, 0, compress_workspace(o), 1, true);
        weights = f.models[o].slice(0, 0, compress_weights(o), 1, true);
        input = f.norm[rank];
        workspace.manual_dep = input.manual_dep = weights.manual_dep = true;
        const auto base = k::address(workspace, DataType::UINT8, compress_workspace(o));
        bases[rank] = base;
        const auto win = rt_wse_local_sram(core);
        k::frame_offset(win.base, win.bytes, k::address(input, DataType::UINT8, 1024), 1024, 1024, 1);
        Layout l{};
        l.partial[0] = 64;
        l.exchange = 64 + ReducePayload;
        l.row = o < 8 ? o : Missing;
        uint64_t rotation = 0, home = 0;
        if (o < 8) {
            l.result[0] = l.exchange + BatchStride;
            l.rotated = l.result[0] + 1024;
            const auto &table = f.main_pages[o];
            const unsigned pos = f.start + o;
            const unsigned pages = f.pool.nbytes() / (320 * 128);
            if (pos / 128 >= pages) throw std::invalid_argument("short C1 main page map");
            const auto page = k::stage::page_word(table, o == 6 ? DataType::UINT8 : DataType::UINT32, pages, pos);
            l.slots[0] = 128 * page + pos % 128;
            rotation = k::address(f.rotation[o], DataType::FLOAT32, 256);
            home = k::address(f.pool, DataType::UINT8, pages * 320 * 128);
            prefixes[rank] = k::address(f.x[o], DataType::BFLOAT16, 16384);
        }
        std::memcpy(reinterpret_cast<void *>(base), &l, sizeof(l));
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_input(weights);
        block.add_scalar(rank, rotation, group, mode, batches, 0ull, prefixes[rank], home);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    // Reduce all 80 partials before the row owners transpose eight 128-byte K shards.
    auto layout = [&](unsigned r) -> const Layout & {
        return *reinterpret_cast<const Layout *>(bases[r]);
    };
    auto addr_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return k::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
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
                const auto target = prefixes[owner];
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

    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("cache submission failed");
    return {task.task_id()};
}
inline uint64_t activation(const Tensor &tensor) { return k::address(tensor, DataType::BFLOAT16, 1024); }

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 8 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline Tasks orchestrate(
    const Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, const Tasks &ready,
    const std::vector<Tensor> &prefix_views = {}
) {
    constexpr unsigned Header = 5, PhysicalCoreCount = 144;
    if (scalar + Header + 10 > unsigned(args.scalar_count())) throw std::invalid_argument("short compressor header");
    uint64_t home = 0;
    const unsigned first = scalar;
    const auto group = args.scalar<unsigned>(scalar++), mode = args.scalar<unsigned>(scalar++),
               batches = args.scalar<unsigned>(scalar++);
    const auto prefix_lo = args.scalar<uint64_t>(scalar++), prefix_hi = args.scalar<uint64_t>(scalar++);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > unsigned(Mode::Cache))
        throw std::invalid_argument("invalid C1 header");

    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    const unsigned begin = tensor;
    const unsigned prefix_begin = begin + Blocks * (2 + batches);
    const unsigned placement = first + Header;
    auto core_at = [&](unsigned batch, unsigned rank) {
        return unsigned((args.scalar<uint64_t>(placement + batch * 10 + rank / 8) >> (8 * (rank % 8))) & 255);
    };
    scalar = placement + 10 * (1 + batches);
    if (scalar > unsigned(args.scalar_count())) throw std::invalid_argument("short compressor placement");
    if (prefix_views.size() != prefix_count * batches) throw std::invalid_argument("incomplete K prefix list");
    const unsigned pool_index = prefix_begin;
    const bool has_home_tensor = !home && (prefix_lo | prefix_hi);
    if (unsigned(args.tensor_count()) < pool_index + has_home_tensor)
        throw std::invalid_argument("invalid C1 tensor count");

    tensor = pool_index + has_home_tensor;
    if (has_home_tensor) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C1 main pool");
        home = pool.buffer.addr + pool.start_offset;
    }

    const auto has_bit = [](uint64_t lo, uint64_t hi, unsigned rank) {
        return rank < 64 ? ((lo >> rank) & 1ull) != 0 : ((hi >> (rank - 64)) & 1ull) != 0;
    };

    const auto device = rt_wse_device_id();
    std::array<std::array<Tensor, 3>, Blocks> fields;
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
    unsigned next_prefix = 0;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = core_at(0, rank);
        if (core >= PhysicalCoreCount || seen[core]) throw std::invalid_argument("repeated C1 Core");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cohort_group.members[rank] = {device, core};
        auto &[workspace, input, weights] = fields[rank];
        workspace = args.tensor(begin + 3 * rank).ref();
        input = args.tensor(begin + 3 * rank + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid C1 workspace");
        activation(input);
        weights = args.tensor(begin + 3 * rank + 2).ref();
        weights.manual_dep = workspace.manual_dep = input.manual_dep = true;
        const auto following = batches == 2 ? activation(args.tensor(begin + 3 * Blocks + rank).ref()) : 0;
        const bool has_prefix = has_bit(prefix_lo, prefix_hi, rank);
        const uint64_t prefix = has_prefix ? destination(prefix_views.at(next_prefix++)) : 0;
        bases[rank] = workspace.buffer.addr + workspace.start_offset;
        cores[rank] = core;
        prefixes[rank] = prefix;
        const bool writes_pool = has_prefix;
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_input(weights);
        const auto &layout = *reinterpret_cast<const Layout *>(bases[rank]);
        k::address(weights, DataType::UINT8, 65536 + (layout.gamma ? 2048 : 0));
        block.add_scalar(
            rank, layout.rotation ? bases[rank] + layout.rotation : 0, group, mode, batches, following, prefix,
            writes_pool ? home : 0
        );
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
        return k::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    constexpr unsigned MaxExtSends = 2;
    std::array<std::vector<PeerSend>, PhysicalCoreCount> ext_sends;
    std::array<Tensor, PhysicalCoreCount> ext_src_views{};
    std::array<Tensor, PhysicalCoreCount> receive_slots{}, receive_plans{};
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
                const auto &x = args.tensor(begin + (b ? 3 * Blocks + dst : 3 * dst + 1)).ref();
                const unsigned sc = core_at(b + 1, dst);
                if (sc >= PhysicalCoreCount || sc == core) throw std::invalid_argument("invalid remote activation");
                const uint32_t src_off = addr_off(sc, activation(x), 1024);
                const uint32_t dst_off = addr_off(core, base + l.scratch + 1024 * b, 1024);
                const uint32_t notify_off = addr_off(core, ws, 8);
                if (sc == core) throw std::invalid_argument("C1 gather source unexpectedly local");
                in_phases[dst].has_recv = 1;
                in_phases[dst].recv_bytes = 1024;
                in_phases[dst].recv_src_core = sc;
                in_phases[dst].recv_notify_off = notify_off;
                if (core_to_rank[sc] >= 0) {
                    in_sends[core_to_rank[sc]].push_back({core, src_off, dst_off, 1024, notify_off});
                } else {
                    if (ext_sends[sc].size() >= MaxExtSends)
                        throw std::invalid_argument("C1 external sender exceeds scalar send capacity");
                    ext_sends[sc].push_back({core, src_off, dst_off, 1024, notify_off});
                    // The first ordered send carries the actual remote destination and the receiver's
                    // control view. Both byte offsets are relative to the same receiver allocation.
                    if (ext_sends[sc].size() == 1) {
                        ext_src_views[sc] = x;
                        const auto at = l.scratch + 1024 * b;
                        const auto control = ws - base + InputPlanOff;
                        receive_slots[sc] = fields[dst][0].slice(0, at, at + 1024, 1, true);
                        receive_plans[sc] = fields[dst][0].slice(0, control, control + sizeof(InputPhase), 1, true);
                    }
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
                const auto target = b ? destination(prefix_views.at(
                                            prefix_count + std::count_if(
                                                               prefixes.begin(), prefixes.begin() + owner,
                                                               [](auto p) {
                                                                   return p != 0;
                                                               }
                                                           )
                                        )) :
                                        prefixes[owner];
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

    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (seen[sc] || ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many C1 blocks");
        auto &sender = blocks[next_block++];
        auto &src_view = ext_src_views[sc];
        src_view.manual_dep = true;
        sender.add_inout(receive_slots[sc]);
        sender.add_input(src_view);
        sender.add_input(receive_plans[sc]);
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

    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    invocation.set_dependencies(ready.data(), ready.size());
    auto task = rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("compressor submission failed");
    return {task.task_id()};
}
}  // namespace dsv41::c1_compressor
