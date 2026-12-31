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

namespace dsv41::c2_compressor {
using simpler::hbg::Tensor;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

constexpr unsigned interleaved_owner(unsigned rank) { return 30 * (rank % 4) + rank / 4; }
constexpr unsigned physical_core_id(unsigned owner) { return 36 * (owner / 30) + owner % 30; }
inline constexpr unsigned Kernel = 61, Blocks = 80;

struct C2Inputs : k::KeyInputs {
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> norm;
    std::array<Tensor, 8> kg;
    DataType kg_type = DataType::FLOAT32;
    std::array<Tensor, 4> rotation, main_pages;
    Tensor pool, carry;
    bool long_context;
    unsigned start;
};

inline unsigned weight_bytes(unsigned o, bool large);
inline unsigned workspace_bytes(unsigned o, bool large);
inline TaskId submit_compress(const Groups &graph, const C2Inputs &f);

// ── Business Orchestration ────────────

// Only eight of the 80 U8 Blocks write BF16 K.X prefixes through the collective plan.
// The same completion publishes the GM rows before K132 exposes the split replicas.
inline void orchestrate(const Groups &graph, const C2Inputs &f) {
    const auto compressed = submit_compress(graph, f);
    // Each K slice ends at its own segment boundary, after any workspace alignment gap.
    std::array<Tensor, 8> work, weights;
    for (unsigned o = 0; o < 8; ++o) {
        auto end = workspace_bytes(o, f.long_context);
        work[o] = f.workspace[o].slice(0, end - k::workspace_bytes(o), end);
        end = weight_bytes(o, f.long_context);
        weights[o] = f.models[o].slice(0, end - k::weight_bytes(o), end);
    }
    k::submit_key(graph, compressed, f, work, weights, f.start);
}

// ── Field Decoding ────────────────────

// The layer supplies the first cache root. Return the first slot beyond the four main page tables.
inline unsigned
decode_fields(C2Inputs &f, const ChipTaskArgs &root, unsigned first, bool large, unsigned index_start = 1) {
    f.long_context = large;
    f.start = large ? 65532 : index_start / 2;
    auto next = [&]() {
        return root.tensor(first++).ref();
    };
    // Convert physical column order to pool role order and interleaved KG rank order.
    for (unsigned i = 0; i < 4; ++i)
        f.rotation[large ? (i + 3) % 4 : i] = next();
    if (!large) f.carry = next();
    for (unsigned i = 0; i < 8; ++i)
        f.kg[i / 2 + 4 * (i % 2)] = next();
    f.sine = next();
    f.cosine = next();
    f.records = next();
    for (auto *column : {&f.x, &f.split_k, &f.split_s, &f.combined_k, &f.split_pages, &f.combined_pages})
        for (auto &t : *column)
            t = next();
    for (auto &t : f.main_pages)
        t = next();
    return first;
}

inline unsigned pool_number(unsigned o, bool large) {
    if (o >= 2 && o <= 4) return o - 2;
    return o == (large ? 0u : 5u) ? 3 : Missing;
}
inline unsigned compress_weights(unsigned o, bool large) {
    return o % 30 >= 20 ? 0 : 131072 + (pool_number(o, large) != Missing ? 2048 : 0);
}
inline unsigned compress_workspace(unsigned o, bool large) {
    return o % 30 >= 20 ? 0 : 188480 - (o % 30 < 2 ? ReducePayload : 0) + (pool_number(o, large) != Missing ? 1024 : 0);
}
inline unsigned weight_bytes(unsigned o, bool large) { return compress_weights(o, large) + k::weight_bytes(o); }
inline unsigned workspace_bytes(unsigned o, bool large) {
    const auto size = compress_workspace(o, large);
    return o < 8 ? ((size + 127) & ~127u) + k::workspace_bytes(o) : size;
}

template <class Row>
inline void bind_graph(C2Inputs &f, const Row &row, const std::array<Tensor, 8> &local) {
    f.start = row.start / 2;
    f.kg_type = DataType::UINT8;
    f.long_context = !(row.start & 1);
    f.key_kernel = k::kernel_id(true);
    k::bind_graph(f, row);
    for (unsigned o = 0; o < 120; ++o) {
        if (o % 30 >= 20) continue;
        const unsigned core = physical_core_id(o);
        f.models[o] = row.model("cache", core);
        const auto storage = o < 8 ? local[o] : row.workspace("cache", core);
        const auto size = workspace_bytes(o, f.long_context);
        auto cursor = (size + 127) & ~127u;
        const auto rank = 4 * (o % 30) + o / 30;
        const auto required = cursor + (rank < 8 ? ReducePayload : 0) + (o == 0 ? 272 : 0);
        if (storage.dtype != DataType::UINT8 || !storage.is_contiguous || storage.nbytes() < required)
            throw std::invalid_argument("short C2 cache workspace");
        f.workspace[o] = storage.slice(0, 0, size);
        if (rank < 8) {
            // KG is an indirect FP32 reduction address, never a retyped Tensor argument.
            f.kg[rank] = storage.slice(0, cursor, cursor + ReducePayload);
            cursor += ReducePayload;
        }
        if (!o) f.records = storage.slice(0, cursor, cursor + 272);
    }
    for (unsigned r = 0; r < 4; ++r) {
        f.rotation[r] = row("C2.rotation", r == 3 && f.long_context ? 0 : r + 2);
        f.main_pages[r] = row("Cache.main_pages", r);
    }
    if (!f.long_context) f.carry = row("C2.carry", 2);
    if constexpr (Row::raw_index_angles) k::prepare_angles(f, f.rotation, row("K.rotation_workspace", 0));
    else {
        f.sine = row("C2.sin", 0);
        f.cosine = row("C2.cos", 0);
    }
}

// ── Leaf Tasks ────────────────────────

struct StridedSend {
    uint32_t dst_core, src_off, dst_off, notify_off;
    uint32_t count, stride, bytes;
};
struct InputPhase {
    uint32_t device, local_core;
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

namespace stage {
struct Exchange {
    std::array<uint64_t, Blocks> bases{}, kg{};
    std::array<unsigned, Blocks> cores{};
    std::array<unsigned, 4> pool_owners{};
    std::array<unsigned, 8> latent_owners{};
    wse::CollectiveGroup<Blocks> cohort_group{};

    const Layout &layout(unsigned rank) const { return *reinterpret_cast<const Layout *>(bases[rank]); }
    void install_reduce() const;
    void install_gather(unsigned device) const;
    void install_scatter(unsigned device, std::array<CommHeader, Blocks> &comm_hdrs) const;
};
}  // namespace stage

inline TaskId submit_compress(const Groups &graph, const C2Inputs &f) {
    constexpr unsigned group = 3;
    const bool large = f.long_context;
    const unsigned start = f.start;
    const auto device = rt_wse_device_id();
    std::array<std::array<Tensor, 3>, Blocks> fields;
    std::vector<CoreTaskArgs> blocks(Blocks);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    stage::Exchange exchange;
    auto &[bases, kg, cores, pool_owners, latent_owners, cohort_group] = exchange;

    // State, pool and latent roles overlap. Preserve the interleaved rank order for all four PEs.
    constexpr unsigned reducers[2][8] = {{29, 62, 61, 63, 60, 31, 28, 30}, {28, 27, 56, 59, 24, 58, 25, 26}};
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const unsigned o = interleaved_owner(rank), core = physical_core_id(o);
        cores[rank] = core;
        cohort_group.members[rank] = {device, core};

        auto &[workspace, input, weights] = fields[rank];
        workspace = f.workspace[o].slice(0, 0, compress_workspace(o, large));
        input = f.norm[rank];
        weights = f.models[o].slice(0, 0, compress_weights(o, large));
        const auto base = k::address(workspace, DataType::UINT8, compress_workspace(o, large));
        bases[rank] = base;
        const auto win = rt_wse_local_sram(core);
        k::frame_offset(win.base, win.bytes, k::address(input, DataType::UINT8, 1024), 1024, 1024, 1);

        // State ranks use external KG roots. Other projections follow the 64-byte header.
        Layout l{};
        l.state = rank < 8 ? rank : Missing;
        l.reducer = rank < 8 ? reducers[large][rank] : Missing;
        l.latent = o < 8 ? o : Missing;
        l.pool = pool_number(o, large);
        l.exchange = rank < 8 ? 64 : 64 + ReducePayload;
        kg[rank] = rank < 8 ? k::address(f.kg[rank], f.kg_type, ReducePayload) : base + 64;
        uint64_t prefix = 0, rotation = 0, home = 0, carry = 0;
        if (o < 8) {
            latent_owners[o] = rank;
            prefix = k::address(f.x[o], DataType::BFLOAT16, 16384);
        }
        // Only pool roles select GM rows. The odd first pair also consumes carry.
        if (l.pool != Missing) {
            pool_owners[l.pool] = rank;
            l.rotated = l.exchange + ExchangeBytes;
            l.normalized = l.rotated + 128;
            rotation = k::address(f.rotation[l.pool], DataType::FLOAT32, 256);
            if (!large && !l.pool) carry = k::address(f.carry, DataType::FLOAT32, 4096);
            const auto &table = f.main_pages[l.pool];
            const auto pos = start + l.pool;
            const auto pages = k::address(table, DataType::UINT32, table.nbytes());
            if (pos / 128 >= table.nbytes() / 4) throw std::invalid_argument("short main page table");
            const auto page = reinterpret_cast<const uint32_t *>(pages)[pos / 128];
            if (page >= f.pool.nbytes() / (128 * 320)) throw std::invalid_argument("invalid main page");
            l.slots[0] = 128 * page + pos % 128;
            home = k::address(f.pool, DataType::UINT8, f.pool.nbytes());
        }
        std::memcpy(reinterpret_cast<void *>(base), &l, sizeof(l));

        // Inactive roles receive zero scalar addresses in the same nine slots.
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_input(weights);
        block.add_scalar(rank, group, !large, prefix, home, rank < 8 ? kg[rank] : 0, rotation, carry, 0ull);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    // Validate each local window before clearing per-run inputs and counters.
    std::array<CommHeader, Blocks> comm_hdrs{};
    for (unsigned r = 0; r < Blocks; ++r) {
        (void)rt_wse_local_sram(cores[r]);
        const auto ws = bases[r] + exchange.layout(r).exchange;
        if (uint64_t(exchange.layout(r).exchange) + ExchangeBytes > fields[r][0].nbytes())
            throw std::invalid_argument("C2 exchange exceeds workspace");
        std::memset(reinterpret_cast<void *>(ws), 0, 2 * InputBatchStride);
        std::memset(reinterpret_cast<void *>(ws + ReduceNotifyOff), 0, 128);
        std::memset(reinterpret_cast<void *>(ws + GatherNotifyOff), 0, 64);
        std::memset(reinterpret_cast<void *>(ws + ScatterNotifyOff), 0, 64);
        comm_hdrs[r].device = device;
        comm_hdrs[r].local_core = cores[r];
        comm_hdrs[r].is_pool0 = (r == pool_owners[0]) ? 1u : 0u;
        comm_hdrs[r].has_latent = (exchange.layout(r).latent != Missing) ? 1u : 0u;
        comm_hdrs[r].run_phase4_mask = 1;
    }

    exchange.install_reduce();
    exchange.install_gather(device);
    exchange.install_scatter(device, comm_hdrs);

    // Scatter positions must be installed before the root can transpose the four gathered rows.
    for (unsigned r = 0; r < Blocks; ++r)
        std::memcpy(
            reinterpret_cast<uint8_t *>(bases[r] + exchange.layout(r).exchange + HeaderOff), &comm_hdrs[r],
            sizeof(CommHeader)
        );

    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    auto task = rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("cache submission failed");
    return task.task_id();
}

namespace stage {
inline uint32_t addr_off(unsigned core, uint64_t addr, uint32_t bytes) {
    const auto win = rt_wse_local_sram(core);
    return k::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
}

// All 80 members reduce 32768 bytes in rank order, including the eight external projections.
inline void Exchange::install_reduce() const {
    wse::CollectiveGroup<Blocks> ar_grp = cohort_group;
    std::array<wse::CollectiveBuffer, Blocks> ar_bufs{};
    for (unsigned r = 0; r < Blocks; ++r) {
        const auto win = rt_wse_local_sram(cores[r]);
        const uint32_t ws_off = addr_off(cores[r], bases[r] + layout(r).exchange, ExchangeBytes);
        ar_bufs[r] = {
            addr_off(cores[r], kg[r], ReducePayload),
            ReducePayload,
            ws_off + ArDstOff,
            ReducePayload,
            ws_off + ArScratchOff,
            ReduceReq.scratch_bytes,
            ws_off + ReduceNotifyOff,
            ReduceReq.counter_count
        };
        if (!wse::detail::valid_buffers(ar_bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid C2 AllReduce buffer");
    }
    for (unsigned r = 0; r < Blocks; ++r) {
        ar_grp.local_rank = r;
        auto &tbl = *reinterpret_cast<Table<Blocks> *>(bases[r] + layout(r).exchange + ReduceTblOff);
        tbl.group = ar_grp;
        tbl.buffers = ar_bufs;
    }
}

// Pool role zero receives four 1024-byte inputs in role order.
inline void Exchange::install_gather(unsigned device) const {
    wse::CollectiveGroup<4> g_grp{};
    std::array<wse::CollectiveBuffer, 4> g_bufs{};
    for (unsigned p = 0; p < 4; ++p) {
        const unsigned r = pool_owners[p];
        const uint32_t ws_off = addr_off(cores[r], bases[r] + layout(r).exchange, ExchangeBytes);
        const auto req = wse::gather_requirements(4, p, 1024);
        g_grp.members[p] = {device, cores[r]};
        g_bufs[p] = {
            ws_off + PoolPackOff,
            1024u,
            p ? 0u : ws_off + GatherDstOff,
            p ? 0u : 4096u,
            req.scratch_bytes ? ws_off + GatherScratchOff : 0u,
            req.scratch_bytes,
            req.counter_count ? ws_off + GatherNotifyOff : 0u,
            req.counter_count
        };
        if (!wse::detail::valid_buffers(g_bufs[p], rt_wse_local_sram(cores[r]).bytes, false))
            throw std::invalid_argument("invalid C2 phase4 gather buffer");
    }
    for (unsigned p = 0; p < 4; ++p) {
        const unsigned r = pool_owners[p];
        g_grp.local_rank = p;
        auto &tbl = *reinterpret_cast<Table<4> *>(bases[r] + layout(r).exchange + GatherTblOff);
        tbl.group = g_grp;
        tbl.buffers = g_bufs;
    }
}

// The transpose uses root-first scatter positions. Each latent owner receives 512 bytes.
inline void Exchange::install_scatter(unsigned device, std::array<CommHeader, Blocks> &comm_hdrs) const {
    const unsigned root = pool_owners[0];
    std::vector<unsigned> order;
    order.push_back(root);
    for (unsigned s = 0; s < 8; ++s)
        if (latent_owners[s] != root) order.push_back(latent_owners[s]);
    for (unsigned s = 0; s < 8; ++s) {
        for (size_t pos = 0; pos < order.size(); ++pos) {
            if (order[pos] == latent_owners[s]) {
                comm_hdrs[root].scatter_pos[s] = static_cast<uint8_t>(pos);
                break;
            }
        }
    }
    auto install_sc = [&](auto tag) {
        constexpr size_t N = decltype(tag)::value;
        wse::CollectiveGroup<N> sc_grp{};
        std::array<wse::CollectiveBuffer, N> sc_bufs{};
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            const uint32_t ws_off = addr_off(cores[r], bases[r] + layout(r).exchange, ExchangeBytes);
            const auto req = wse::scatter_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), 512);
            sc_grp.members[i] = {device, cores[r]};
            sc_bufs[i] = {
                i ? 0u : ws_off + ScatterSrcOff,
                i ? 0u : static_cast<uint32_t>(N) * 512u,
                ws_off + ScatterDstOff,
                512u,
                req.scratch_bytes ? ws_off + ScatterScratchOff : 0u,
                req.scratch_bytes,
                req.counter_count ? ws_off + ScatterNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(sc_bufs[i], rt_wse_local_sram(cores[r]).bytes, false))
                throw std::invalid_argument("invalid C2 phase4 scatter buffer");
        }
        for (size_t i = 0; i < N; ++i) {
            const unsigned r = order[i];
            comm_hdrs[r].scatter_n = static_cast<uint32_t>(N);
            sc_grp.local_rank = static_cast<uint32_t>(i);
            auto &tbl = *reinterpret_cast<Table<N> *>(bases[r] + layout(r).exchange + ScatterTblOff);
            tbl.group = sc_grp;
            tbl.buffers = sc_bufs;
        }
    };
    if (order.size() == 8) install_sc(std::integral_constant<size_t, 8>{});
    else if (order.size() == 9) install_sc(std::integral_constant<size_t, 9>{});
    else throw std::invalid_argument("unexpected C2 scatter group size");
}
}  // namespace stage
inline uint64_t activation(const Tensor &tensor) { return k::address(tensor, DataType::BFLOAT16, 1024); }

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 4 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline TaskId submit_direct(
    const Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar,
    const std::vector<Tensor> &prefix_views = {}
) {
    constexpr unsigned Header = 7, PhysicalCoreCount = 144;
    if (scalar + Header + 10 > unsigned(args.scalar_count())) throw std::invalid_argument("short compressor header");
    uint64_t home = 0;
    const unsigned first = scalar;
    const auto group = args.scalar<unsigned>(scalar++), mode = args.scalar<unsigned>(scalar++),
               batches = args.scalar<unsigned>(scalar++);
    const auto prefix_lo = args.scalar<uint64_t>(scalar++), prefix_hi = args.scalar<uint64_t>(scalar++);
    const auto writer_lo = args.scalar<uint64_t>(scalar++), writer_hi = args.scalar<uint64_t>(scalar++);
    if (writer_hi >> 16) throw std::invalid_argument("invalid C2 writer mask");

    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > 131072 - 8 * batches)
        throw std::invalid_argument("invalid C2 header");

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
    const bool has_home_tensor = !home && (writer_lo | writer_hi);
    if (unsigned(args.tensor_count()) < pool_index + has_home_tensor)
        throw std::invalid_argument("invalid C2 tensor count");

    tensor = pool_index + has_home_tensor;
    if (has_home_tensor) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C2 main pool");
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
    std::array<unsigned, 64> owners;
    owners.fill(Missing);
    wse::CollectiveGroup<Blocks> cohort_group{};
    unsigned next_prefix = 0;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = core_at(0, rank);
        if (core >= PhysicalCoreCount || seen[core]) throw std::invalid_argument("repeated C2 Core");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cohort_group.members[rank] = {device, core};
        auto &[workspace, input, weights] = fields[rank];
        workspace = args.tensor(begin + 3 * rank).ref();
        input = args.tensor(begin + 3 * rank + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid C2 workspace");
        activation(input);
        weights = args.tensor(begin + 3 * rank + 2).ref();
        const auto following = batches == 2 ? activation(args.tensor(begin + 3 * Blocks + rank).ref()) : 0;
        const bool has_prefix = has_bit(prefix_lo, prefix_hi, rank);
        const uint64_t prefix = has_prefix ? destination(prefix_views.at(next_prefix++)) : 0;
        bases[rank] = workspace.buffer.addr + workspace.start_offset;
        cores[rank] = core;
        prefixes[rank] = prefix;
        const auto &l = *reinterpret_cast<const Layout *>(bases[rank]);
        if (l.reducer != Missing) {
            if (l.reducer >= 64 || owners[l.reducer] != Missing) throw std::invalid_argument("invalid C2 reducer");
            owners[l.reducer] = rank;
        }
        const bool writes_pool = has_bit(writer_lo, writer_hi, rank);
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_input(weights);
        k::address(weights, DataType::UINT8, 131072 + (l.pool != Missing ? 2048 : 0));
        const auto second =
            has_prefix && batches == 2 ? destination(prefix_views.at(next_prefix - 1 + prefix_count)) : 0;
        block.add_scalar(rank, group, mode & 1, prefix, writes_pool ? home : 0, following, second, 0ull, batches);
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
    std::array<unsigned, 4> pool_owners{};
    std::array<unsigned, 8> latent_owners{};
    pool_owners.fill(Blocks);
    latent_owners.fill(Blocks);
    for (unsigned r = 0; r < Blocks; ++r) {
        const auto &l = layout(r);
        if (l.pool != Missing) {
            if (l.pool >= 4 || pool_owners[l.pool] != Blocks) throw std::invalid_argument("invalid C2 pool owner");
            pool_owners[l.pool] = r;
        }
        if (l.latent != Missing) {
            if (l.latent >= 8 || latent_owners[l.latent] != Blocks)
                throw std::invalid_argument("invalid C2 latent owner");
            latent_owners[l.latent] = r;
        }
    }
    for (unsigned p = 0; p < 4; ++p)
        if (pool_owners[p] >= Blocks) throw std::invalid_argument("missing C2 pool owner");
    for (unsigned s = 0; s < 8; ++s)
        if (latent_owners[s] >= Blocks) throw std::invalid_argument("missing C2 latent owner");

    bool any_prefix = false;
    for (unsigned r = 0; r < Blocks; ++r)
        any_prefix |= prefixes[r] != 0;

    std::array<CommHeader, Blocks> comm_hdrs{};
    for (unsigned r = 0; r < Blocks; ++r) {
        const auto win = rt_wse_local_sram(cores[r]);
        const auto ws = bases[r] + layout(r).exchange;
        if (uint64_t(layout(r).exchange) + ExchangeBytes > fields[r][0].nbytes())
            throw std::invalid_argument("C2 exchange exceeds workspace");
        std::memset(reinterpret_cast<void *>(ws), 0, 2 * InputBatchStride);
        std::memset(reinterpret_cast<void *>(ws + ReduceNotifyOff), 0, 128);
        std::memset(reinterpret_cast<void *>(ws + GatherNotifyOff), 0, 64);
        std::memset(reinterpret_cast<void *>(ws + ScatterNotifyOff), 0, 64);
        comm_hdrs[r].device = device;
        comm_hdrs[r].local_core = cores[r];
        comm_hdrs[r].is_pool0 = (r == pool_owners[0]) ? 1u : 0u;
        comm_hdrs[r].has_latent = (layout(r).latent != Missing) ? 1u : 0u;
        comm_hdrs[r].run_phase4_mask = (batches == 2 ? (any_prefix ? 3u : 2u) : 1u);
        (void)win;
    }

    stage::Exchange exchange;
    exchange.bases = bases;
    exchange.cores = cores;
    exchange.pool_owners = pool_owners;
    exchange.latent_owners = latent_owners;
    exchange.cohort_group = cohort_group;
    for (unsigned r = 0; r < Blocks; ++r)
        exchange.kg[r] = bases[r] + Partial;
    exchange.install_reduce();
    exchange.install_gather(device);
    exchange.install_scatter(device, comm_hdrs);

    for (unsigned r = 0; r < Blocks; ++r)
        std::memcpy(
            reinterpret_cast<uint8_t *>(bases[r] + layout(r).exchange + HeaderOff), &comm_hdrs[r], sizeof(CommHeader)
        );

    constexpr unsigned MaxExtSends = 2;
    std::array<std::vector<StridedSend>, PhysicalCoreCount> ext_sends;
    std::array<Tensor, PhysicalCoreCount> ext_src_views{};
    std::array<Tensor, PhysicalCoreCount> receive_slots{}, receive_plans{};

    for (unsigned b = 0; b < batches; ++b) {
        std::array<InputPhase, Blocks> in_phases{};
        std::array<std::vector<StridedSend>, Blocks> in_sends;
        for (unsigned dst = 0; dst < Blocks; ++dst) {
            const auto &l = layout(dst);
            const auto base = bases[dst];
            const auto core = cores[dst];
            const auto ws = base + l.exchange + b * InputBatchStride;
            in_phases[dst].device = device;
            in_phases[dst].local_core = core;
            if (l.flags & (1u << b)) {
                const auto &x = args.tensor(begin + (b ? 3 * Blocks + dst : 3 * dst + 1)).ref();
                const unsigned sc = core_at(b + 1, dst);
                if (sc >= PhysicalCoreCount || sc == core) throw std::invalid_argument("invalid remote activation");
                const uint32_t src_off = addr_off(sc, activation(x), 1024);
                const uint32_t dst_off = addr_off(core, base + ((l.flags >> 2) & 16383) * 64 + 1024 * b, 1024);
                const uint32_t notify_off = addr_off(core, ws, 8);
                StridedSend send{
                    core, src_off, dst_off, notify_off, 1u, 1024u, 1024u,
                };
                in_phases[dst].has_recv = 1;
                in_phases[dst].recv_bytes = 1024;
                in_phases[dst].recv_src_core = sc;
                in_phases[dst].recv_notify_off = notify_off;
                if (core_to_rank[sc] >= 0) {
                    in_sends[core_to_rank[sc]].push_back(send);
                } else {
                    if (ext_sends[sc].size() >= MaxExtSends)
                        throw std::invalid_argument("C2 external sender exceeds scalar send capacity");
                    ext_sends[sc].push_back(send);
                    // The first ordered send carries the actual remote destination and the receiver's
                    // control view. Both byte offsets are relative to the same receiver allocation.
                    if (ext_sends[sc].size() == 1) {
                        ext_src_views[sc] = x;
                        const auto at = ((l.flags >> 2) & 16383) * 64 + 1024 * b;
                        const auto control = ws - base + InputPlanOff;
                        receive_slots[sc] = fields[dst][0].slice(0, at, at + 1024);
                        receive_plans[sc] = fields[dst][0].slice(0, control, control + sizeof(InputPhase));
                    }
                }
            }
        }
        for (unsigned r = 0; r < Blocks; ++r) {
            const auto ws = bases[r] + layout(r).exchange + b * InputBatchStride;
            in_phases[r].send_count = static_cast<uint32_t>(in_sends[r].size());
            const size_t needed = sizeof(InputPhase) + in_sends[r].size() * sizeof(StridedSend);
            if (needed > InputBatchStride - InputPlanOff)
                throw std::invalid_argument("C2 input phase exceeds capacity");
            auto *dst_ptr = reinterpret_cast<uint8_t *>(ws + InputPlanOff);
            std::memcpy(dst_ptr, &in_phases[r], sizeof(InputPhase));
            if (!in_sends[r].empty())
                std::memcpy(dst_ptr + sizeof(InputPhase), in_sends[r].data(), in_sends[r].size() * sizeof(StridedSend));
        }
    }

    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (seen[sc] || ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many C2 blocks");
        auto &sender = blocks[next_block++];
        auto &src_view = ext_src_views[sc];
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
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.count) << 40),
                    uint64_t(s.stride) | (uint64_t(s.bytes) << 32)
                );
            } else {
                sender.add_scalar(0ull, 0ull, 0ull);
            }
        }
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&sender);
    }

    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    auto task = rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("compressor submission failed");
    return task.task_id();
}
}  // namespace dsv41::c2_compressor
