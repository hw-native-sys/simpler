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
#include <map>
#include "orchestration_api.h"
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

#include "layout.h"
#include "../../../indexer_k/kernels/orchestration/orchestration.h"

// ── Business Types ────────────────────

namespace dsv41::c1_compressor {
using simpler::hbg::Tensor;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupMember> &, bool)>;

constexpr unsigned interleaved_owner(unsigned rank) { return 30 * (rank % 4) + rank / 4; }
constexpr unsigned physical_core_id(unsigned owner) { return 30 * (owner / 30) + owner % 30; }
inline constexpr unsigned Kernel = 60, Blocks = 80;

struct C1Inputs : indexer_k::KeyInputs {
    std::array<Tensor, 120> models, workspace;
    std::array<Tensor, 80> norm;
    std::array<Tensor, 8> rotation, main_pages;
    Tensor pool;
    unsigned start;
};

inline unsigned weight_bytes(unsigned o, unsigned transform = 0);
inline unsigned workspace_bytes(unsigned o, unsigned transform = 0);

inline void submit_compress(const Groups &graph, const C1Inputs &f);

// ── Business Orchestration ────────────

// The eight published K.X prefixes share their roots with the padded projection inputs.
inline void orchestrate(const Groups &graph, const C1Inputs &f) {
    submit_compress(graph, f);
    // Each K slice ends at its own segment boundary, after any workspace alignment gap.
    std::array<Tensor, 8> work, weights;
    for (unsigned o = 0; o < 8; ++o) {
        auto end = workspace_bytes(o, f.transform);
        work[o] = f.workspace[o].slice(0, end - indexer_k::workspace_bytes(o, 8, f.transform), end);
        end = weight_bytes(o, f.transform);
        weights[o] = f.models[o].slice(0, end - indexer_k::weight_bytes(o, f.transform), end);
    }
    indexer_k::submit_key(graph, f, work, weights, f.start, 8);
}

// ── Field Decoding ────────────────────

inline unsigned decode_fields(C1Inputs &f, const ChipTaskArgs &root, unsigned first, unsigned start) {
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
    f.start = row.start;
    if constexpr (!Row::rotated_wo) f.transform = row.transform;
    indexer_k::bind_graph(f, row);
    for (unsigned o = 0; o < 120; ++o) {
        if (o % 30 >= 20) continue;
        const unsigned core = physical_core_id(o);
        f.models[o] = row.model("cache", core);
        const auto storage = row.workspace("cache", core);
        const auto size = workspace_bytes(o, f.transform);
        if (storage.nbytes() < size) throw std::invalid_argument("short C1 cache workspace");
        f.workspace[o] = storage.slice(0, 0, size);
    }
    for (unsigned r = 0; r < 8; ++r) {
        f.rotation[r] = row("C1.rotation", r);
        f.main_pages[r] = row("Cache.main_pages", r);
    }
    if constexpr (Row::raw_index_angles) indexer_k::prepare_angles(f, f.rotation, row("K.rotation_workspace", 0));
    else {
        f.sine = row("C1.sin", 0);
        f.cosine = row("C1.cos", 0);
    }
}

inline unsigned compress_weights(unsigned o) { return o % 30 < 20 ? 65536 + (o < 8 ? 2048 : 0) : 0; }
inline unsigned compress_workspace(unsigned o) { return o % 30 < 20 ? 90176 + (o < 8 ? 1152 : 0) : 0; }
inline unsigned weight_bytes(unsigned o, unsigned transform) {
    return compress_weights(o) + indexer_k::weight_bytes(o, transform);
}
inline unsigned workspace_bytes(unsigned o, unsigned transform) {
    return compress_workspace(o) + indexer_k::workspace_bytes(o, 8, transform);
}

// ── Leaf Tasks ────────────────────────

struct PeerSend {
    uint32_t dst_core, src_off, dst_off, bytes, notify_off;
};
struct InputPhase {
    uint32_t local_core;
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

inline constexpr unsigned PhysicalCoreCount = 120;

struct ProjectionShard {
    Tensor workspace, weights;
    std::array<Tensor, 2> input, prefix;
    // Layer rotations are separate Views. Cache writeback stores them inline at layout.rotation.
    const Tensor *rotation = nullptr;
    unsigned core;
    std::array<unsigned, 2> source_cores{};
    Layout layout{};

    uint64_t base() const { return workspace.buffer.addr + workspace.start_offset; }
};
using Shards = std::array<ProjectionShard, Blocks>;

struct ExternalSender {
    std::vector<PeerSend> sends;
    std::array<Tensor, 2> sources, slots;
    Tensor plan;
    indexer_k::CompressionViews views;
    CoreTaskArgs args;
};

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 8 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline void
submit_compress(Shards &shards, const Tensor *pool, Mode mode, unsigned batches, const Groups &graph, unsigned group) {
    indexer_k::CompressionSources<Blocks, PhysicalCoreCount> sources;
    std::array<indexer_k::CompressionViews, Blocks> views;
    std::array<CoreTaskArgs, Blocks> blocks;
    std::array<int, PhysicalCoreCount> core_to_rank;
    core_to_rank.fill(-1);
    std::vector<wse::GroupMember> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    members.reserve(Blocks * launch.thread_num);
    launch.group_ids = {group};
    wse::CollectiveGroup<Blocks> cohort_group{};
    std::array<unsigned, 8> row_owners{};
    row_owners.fill(Blocks);
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        auto &shard = shards[rank];
        const auto core = shard.core;
        if (core >= PhysicalCoreCount || core_to_rank[core] >= 0) throw std::invalid_argument("repeated C1 Core");
        core_to_rank[core] = static_cast<int>(rank);
        cohort_group.members[rank] = {core};
        const auto &layout = shard.layout;
        const auto row = layout.row;
        if (row != Missing) {
            if (row >= 8 || row_owners[row] != Blocks) throw std::invalid_argument("invalid C1 row owner");
            row_owners[row] = rank;
        }
        const bool writer = mode == Mode::Cache && row != Missing;
        const bool gamma = mode != Mode::Project && row != Missing;
        indexer_k::address(shard.weights, DataType::UINT8, 65536 + (gamma ? 2048 : 0));
        uint64_t rotation = 0;
        if (writer)
            rotation = shard.rotation ? indexer_k::address(*shard.rotation, DataType::FLOAT32, 256) :
                                        shard.base() + layout.rotation;
        if (batches == 2) indexer_k::CompressionViews::activation(shard.input[1]);
        std::array<const Tensor *, 2> inputs{&shard.input[0], batches == 2 ? &shard.input[1] : nullptr};
        const auto address_only = sources.select(
            rank, layout.gathers, inputs,
            [&](unsigned b, unsigned r) {
                return b ? shards[r].source_cores[b - 1] : shards[r].core;
            },
            [&](unsigned b, unsigned r) -> const Tensor & {
                return shards[r].input[b];
            }
        );
        auto &block = blocks[rank];
        views[rank].bind(
            block, shard.workspace, shard.weights, *inputs[0], inputs[1], writer ? &shard.prefix[0] : nullptr,
            writer && batches == 2 ? &shard.prefix[1] : nullptr, writer ? pool : nullptr, layout.slots, address_only
        );
        block.add_scalar(rank, rotation, group, unsigned(mode), batches, 0u, 0u);
        for (unsigned pe = 0; pe < launch.thread_num; ++pe)
            members.push_back({core, pe});
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }

    auto addr_off = [&](unsigned core, uint64_t addr, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        return indexer_k::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    constexpr unsigned MaxExtSends = 2;
    std::map<unsigned, ExternalSender> external;
    if (mode == Mode::Cache) {
        for (unsigned row = 0; row < 8; ++row)
            if (row_owners[row] >= Blocks) throw std::invalid_argument("missing C1 cache row owner");
    }
    for (unsigned b = 0; b < batches; ++b) {
        std::array<InputPhase, Blocks> in_phases{};
        std::array<std::vector<PeerSend>, Blocks> in_sends;
        wse::CollectiveGroup<Blocks> ar_grp = cohort_group;
        std::array<wse::CollectiveBuffer, Blocks> ar_bufs{};
        for (unsigned dst = 0; dst < Blocks; ++dst) {
            const auto &shard = shards[dst];
            const auto &l = shard.layout;
            const auto base = shard.base();
            const auto core = shard.core;
            const auto win = rt_wse_local_sram(core);
            const auto ws = base + l.exchange + b * BatchStride;
            if (uint64_t(l.exchange) + (b + 1) * BatchStride > shard.workspace.nbytes())
                throw std::invalid_argument("C1 exchange exceeds workspace");
            std::memset(reinterpret_cast<void *>(ws), 0, 64);
            std::memset(reinterpret_cast<void *>(ws + ReduceNotifyOff), 0, 128);
            std::memset(reinterpret_cast<void *>(ws + ColNotifyOff), 0, 64);
            in_phases[dst].local_core = core;
            if (l.gathers & (1u << b)) {
                const auto &x = shard.input[b];
                const unsigned sc = shard.source_cores[b];
                if (sc >= PhysicalCoreCount || sc == core) throw std::invalid_argument("invalid remote activation");
                const uint32_t src_off = addr_off(sc, indexer_k::CompressionViews::activation(x), 1024);
                const uint32_t dst_off = addr_off(core, base + l.scratch + 1024 * b, 1024);
                const uint32_t notify_off = addr_off(core, ws, 8);
                in_phases[dst].has_recv = 1;
                in_phases[dst].recv_bytes = 1024;
                in_phases[dst].recv_src_core = sc;
                in_phases[dst].recv_notify_off = notify_off;
                if (core_to_rank[sc] >= 0) {
                    in_sends[core_to_rank[sc]].push_back({core, src_off, dst_off, 1024, notify_off});
                } else {
                    auto &sender = external[sc];
                    if (sender.sends.size() >= MaxExtSends)
                        throw std::invalid_argument("C1 external sender exceeds scalar send capacity");
                    sender.sends.push_back({core, src_off, dst_off, 1024, notify_off});
                    const auto index = sender.sends.size() - 1;
                    sender.sources[index] = x;
                    if (x.dtype == DataType::BFLOAT16) {
                        const auto at = l.scratch + 1024ull * b;
                        sender.slots[index] = indexer_k::CompressionViews::receiver_slice(shard.workspace, at, 1024);
                        if (!index)
                            sender.plan = indexer_k::CompressionViews::receiver_slice(
                                shard.workspace, ws - base + InputPlanOff, sizeof(InputPhase)
                            );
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
            const auto ws = shards[r].base() + shards[r].layout.exchange + b * BatchStride;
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
        if (mode == Mode::Cache) {
            wse::CollectiveGroup<8> col_grp{};
            std::array<wse::CollectiveBuffer, 8> col_bufs{};
            for (unsigned row = 0; row < 8; ++row) {
                const unsigned owner = row_owners[row];
                const auto &l = shards[owner].layout;
                const auto base = shards[owner].base();
                const auto core = shards[owner].core;
                const auto ws = base + l.exchange + b * BatchStride;
                const auto &prefix = shards[owner].prefix[b];
                const auto target = prefix.dtype == DataType::UINT8 ?
                                        indexer_k::address(prefix, DataType::UINT8, 1024) :
                                        destination(prefix);
                col_grp.members[row] = {core};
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
                const auto ws = shards[owner].base() + shards[owner].layout.exchange + b * BatchStride;
                col_grp.local_rank = row;
                auto &tbl = *reinterpret_cast<Table<8> *>(ws + ColTblOff);
                tbl.group = col_grp;
                tbl.buffers = col_bufs;
            }
        }
    }

    for (auto &[sc, sender] : external) {
        auto &args = sender.args;
        const unsigned count = static_cast<unsigned>(sender.sends.size());
        sender.views.bind_sender(args, sender.plan, sender.sources, sender.slots, count);
        args.add_scalar(uint64_t(Blocks), uint64_t(sc & 0xffu) << 32, uint64_t(count));
        for (unsigned i = 0; i < MaxExtSends; ++i) {
            if (i < count) {
                const auto &s = sender.sends[i];
                args.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                args.add_scalar(0ull, 0ull);
            }
        }
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&args);
    }

    graph(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(Kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("compressor submission failed");
}

inline void submit_compress(const Groups &graph, const C1Inputs &f) {
    Shards shards;
    const unsigned pages = f.pool.nbytes() / (320 * 128);
    indexer_k::address(f.pool, DataType::UINT8, pages * 320 * 128);
    // Each rank projects one local HC shard. The first eight physical cores also own one normalized row.
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto o = interleaved_owner(rank), core = physical_core_id(o);
        auto &shard = shards[rank];
        shard.core = core;
        shard.workspace = f.workspace[o].slice(0, 0, compress_workspace(o));
        shard.weights = f.models[o].slice(0, 0, compress_weights(o));
        shard.input[0] = f.norm[rank];
        const auto base = indexer_k::address(shard.workspace, DataType::UINT8, compress_workspace(o));
        const auto win = rt_wse_local_sram(core);
        indexer_k::frame_offset(
            win.base, win.bytes, indexer_k::address(shard.input[0], DataType::UINT8, 1024), 1024, 1024, 1
        );
        auto &l = shard.layout;
        l.partial[0] = 64;
        l.exchange = 64 + ReducePayload;
        l.row = o < 8 ? o : Missing;
        if (o < 8) {
            l.result[0] = l.exchange + BatchStride;
            l.rotated = l.result[0] + 1024;
            const auto &table = f.main_pages[o];
            const unsigned pos = f.start + o;
            if (pos / 128 >= pages) throw std::invalid_argument("short C1 main page map");
            const auto page =
                indexer_k::stage::page_word(table, o == 6 ? DataType::UINT8 : DataType::UINT32, pages, pos);
            l.slots[0] = 128 * page + pos % 128;
            shard.rotation = &f.rotation[o];
            indexer_k::address(f.x[o], DataType::UINT8, 16384);
            shard.prefix[0] = f.x[o].slice(0, 0, 1024);
        }
        std::memcpy(reinterpret_cast<void *>(base), &l, sizeof(l));
    }
    submit_compress(shards, &f.pool, Mode::Cache, 1, graph, 3);
}

inline void submit_direct(
    const Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar,
    const std::vector<Tensor> &prefix_views = {}
) {
    constexpr unsigned Header = 5;
    if (scalar + Header + 10 > unsigned(args.scalar_count())) throw std::invalid_argument("short compressor header");
    const unsigned first = scalar;
    const auto group = args.scalar<unsigned>(scalar++), mode = args.scalar<unsigned>(scalar++),
               batches = args.scalar<unsigned>(scalar++);
    const auto prefix_lo = args.scalar<uint64_t>(scalar++), prefix_hi = args.scalar<uint64_t>(scalar++);
    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > unsigned(Mode::Cache))
        throw std::invalid_argument("invalid C1 header");

    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    const unsigned begin = tensor;
    const unsigned pool_index = begin + Blocks * (2 + batches);
    const unsigned placement = first + Header;
    auto core_at = [&](unsigned batch, unsigned rank) {
        return unsigned((args.scalar<uint64_t>(placement + batch * 10 + rank / 8) >> (8 * (rank % 8))) & 255);
    };
    scalar = placement + 10 * (1 + batches);
    if (scalar > unsigned(args.scalar_count())) throw std::invalid_argument("short compressor placement");
    if (prefix_views.size() != prefix_count * batches) throw std::invalid_argument("incomplete K prefix list");
    const bool cache = mode == unsigned(Mode::Cache);
    if (prefix_count != (cache ? 8u : 0u)) throw std::invalid_argument("invalid C1 prefix count");
    if (unsigned(args.tensor_count()) < pool_index + cache) throw std::invalid_argument("invalid C1 tensor count");

    tensor = pool_index + cache;
    const Tensor *home = nullptr;
    if (cache) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C1 main pool");
        home = &pool;
    }

    const auto has_bit = [](uint64_t lo, uint64_t hi, unsigned rank) {
        return rank < 64 ? ((lo >> rank) & 1ull) != 0 : ((hi >> (rank - 64)) & 1ull) != 0;
    };

    Shards shards;
    unsigned next_prefix = 0;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        auto &shard = shards[rank];
        shard.core = core_at(0, rank);
        shard.workspace = args.tensor(begin + 3 * rank).ref();
        shard.input[0] = args.tensor(begin + 3 * rank + 1).ref();
        shard.weights = args.tensor(begin + 3 * rank + 2).ref();
        if (shard.workspace.dtype != DataType::UINT8 || !shard.workspace.is_contiguous ||
            shard.workspace.nbytes() < sizeof(Layout))
            throw std::invalid_argument("invalid C1 workspace");
        std::memcpy(&shard.layout, reinterpret_cast<const void *>(shard.base()), sizeof(Layout));
        indexer_k::CompressionViews::activation(shard.input[0]);
        if (batches == 2) shard.input[1] = args.tensor(begin + 3 * Blocks + rank).ref();
        const bool has_prefix = has_bit(prefix_lo, prefix_hi, rank);
        if (has_prefix != (cache && shard.layout.row != Missing))
            throw std::invalid_argument("C1 prefix does not match row owner");
        for (unsigned b = 0; b < batches; ++b) {
            shard.source_cores[b] = core_at(b + 1, rank);
            if (bool(shard.layout.gathers & (1u << b)) != (shard.source_cores[b] != shard.core))
                throw std::invalid_argument("inconsistent C1 activation placement");
            if (has_prefix) shard.prefix[b] = prefix_views[b * prefix_count + next_prefix];
        }
        if (has_prefix) ++next_prefix;
    }
    submit_compress(shards, home, static_cast<Mode>(mode), batches, graph, group);
}
}  // namespace dsv41::c1_compressor
