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

namespace dsv41::c2_compressor {
inline constexpr unsigned Kernel = 61, Blocks = 80, Header = 7, Scalars = Header + core_words(Blocks);

struct StridedSend {
    uint32_t dst_core, src_off, dst_off, notify_off;
    uint32_t count, stride, bytes;
};
struct InputPhase {
    uint32_t device, local_core;
    uint32_t has_recv, recv_bytes, recv_src_core, recv_notify_off, send_count;
};

inline uint64_t activation(const Tensor &tensor) {
    const auto dtype = tensor.dtype;
    if (!tensor.is_contiguous ||
        !((dtype == DataType::UINT8 && tensor.nbytes() == 320) ||
          (dtype == DataType::BFLOAT16 && tensor.ndims == 2 && tensor.shapes[0] == 8 && tensor.shapes[1] == 64)))
        throw std::invalid_argument("invalid direct compressor activation");
    return tensor.buffer.addr + tensor.start_offset * get_element_size(dtype);
}

inline uint64_t destination(const Tensor &tensor) {
    if (!tensor.is_contiguous || tensor.dtype != DataType::BFLOAT16 || tensor.ndims != 2 || tensor.shapes[0] != 4 ||
        tensor.shapes[1] != 64)
        throw std::invalid_argument("invalid direct compressor destination");
    return tensor.buffer.addr + tensor.start_offset * sizeof(uint16_t);
}

inline void deploy(const ChipTaskArgs &args, uint64_t home = 0) {
    if (args.scalar_count() != Header && args.scalar_count() != Scalars)
        throw std::invalid_argument("invalid C2 scalars");
    const auto group = args.scalar<unsigned>(0);
    const auto mode = args.scalar<unsigned>(1), batches = args.scalar<unsigned>(2);
    const auto prefix_lo = args.scalar<uint64_t>(3), prefix_hi = args.scalar<uint64_t>(4);
    const auto writer_lo = args.scalar<uint64_t>(5), writer_hi = args.scalar<uint64_t>(6);
    if (writer_hi >> 16) throw std::invalid_argument("invalid C2 writer mask");

    if (group >= WSE_GROUP_COUNT || batches == 0 || batches > 2 || prefix_hi >> 16 || mode > 131072 - 8 * batches)
        throw std::invalid_argument("invalid C2 header");

    const unsigned prefix_count = __builtin_popcountll(prefix_lo) + __builtin_popcountll(prefix_hi);
    const unsigned prefix_begin = Blocks * (1 + batches);
    const unsigned pool_index = prefix_begin + prefix_count;
    const bool has_home_tensor = !home && (writer_lo | writer_hi);
    if (unsigned(args.tensor_count()) < pool_index + has_home_tensor)
        throw std::invalid_argument("invalid C2 tensor count");

    if (has_home_tensor) {
        const auto &pool = args.tensor(pool_index).ref();
        if (pool.dtype != DataType::UINT8 || pool.ndims != 2 || pool.shapes[1] != 320 || !pool.is_contiguous)
            throw std::invalid_argument("invalid C2 main pool");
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
    std::array<unsigned, 64> owners;
    owners.fill(Missing);
    wse::CollectiveGroup<Blocks> cohort_group{};
    unsigned next_prefix = prefix_begin;
    for (unsigned rank = 0; rank < Blocks; ++rank) {
        const auto core = physical_core_id(args, Header, rank, interleaved_owner(rank));
        if (core >= PhysicalCoreCount || seen[core]) throw std::invalid_argument("repeated C2 Core");
        seen[core] = true;
        core_to_rank[core] = static_cast<int>(rank);
        cohort_group.members[rank] = {device, core};
        auto &[workspace, input] = fields[rank];
        workspace = args.tensor(2 * rank).ref();
        input = args.tensor(2 * rank + 1).ref();
        if (workspace.dtype != DataType::UINT8 || !workspace.is_contiguous)
            throw std::invalid_argument("invalid C2 workspace");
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
        const auto &l = *reinterpret_cast<const Layout *>(bases[rank]);
        if (l.reducer != Missing) {
            if (l.reducer >= 64 || owners[l.reducer] != Missing) throw std::invalid_argument("invalid C2 reducer");
            owners[l.reducer] = rank;
        }
        const bool writes_pool = has_bit(writer_lo, writer_hi, rank);
        auto &block = blocks[rank];
        block.add_inout(workspace);
        block.add_input(input);
        block.add_scalar(rank, device, group, mode, batches, following, prefix, writes_pool ? home : 0, 0ull);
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

    // Shared 80-rank AllReduce<float>(32768 B) table.
    {
        wse::CollectiveGroup<Blocks> ar_grp = cohort_group;
        std::array<wse::CollectiveBuffer, Blocks> ar_bufs{};
        for (unsigned r = 0; r < Blocks; ++r) {
            const auto win = rt_wse_local_sram(cores[r]);
            const uint32_t ws_off = addr_off(cores[r], bases[r] + layout(r).exchange, ExchangeBytes);
            ar_bufs[r] = {
                addr_off(cores[r], bases[r] + Partial, ReducePayload),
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

    // Phase 4: gather(4, 1024 B) -> transpose -> scatter(8 or 9, 512 B).
    {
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

    for (unsigned r = 0; r < Blocks; ++r)
        std::memcpy(
            reinterpret_cast<uint8_t *>(bases[r] + layout(r).exchange + HeaderOff), &comm_hdrs[r], sizeof(CommHeader)
        );

    constexpr unsigned MaxExtSends = 2;
    std::array<std::vector<StridedSend>, PhysicalCoreCount> ext_sends;
    std::array<uint64_t, PhysicalCoreCount> ext_src_addr{};
    std::array<uint32_t, PhysicalCoreCount> ext_src_bytes{};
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
                const auto &x = args.tensor(b ? 2 * Blocks + dst : 2 * dst + 1).ref();
                const auto *src = reinterpret_cast<const peer::Endpoint *>(activation(x));
                const unsigned sc = src[0].core_id;
                if (sc >= PhysicalCoreCount || sc == core) throw std::invalid_argument("invalid C2 hidden source Core");
                uint64_t stride = 128;
                for (unsigned j = 0; j < 8; ++j) {
                    if (src[j].extent != 128 || src[j].device_id != device || src[j].core_id != sc)
                        throw std::invalid_argument("invalid C2 hidden input");
                    if (j == 1) {
                        if (src[1].sram < src[0].sram) throw std::invalid_argument("non-monotonic C2 hidden input");
                        stride = src[1].sram - src[0].sram;
                    } else if (j > 1 && src[j].sram - src[j - 1].sram != stride) {
                        throw std::invalid_argument("non-uniform C2 hidden input stride");
                    }
                }
                const uint32_t dst_off = addr_off(core, base + ((l.flags >> 2) & 16383) * 64 + 1024 * b, 1024);
                const uint32_t notify_off = addr_off(core, ws, 8);
                const bool contiguous = stride == 128;
                const uint32_t total_span = contiguous ? 1024u : static_cast<uint32_t>(7 * stride + 128);
                const uint32_t src_off = addr_off(sc, src[0].sram, total_span);
                StridedSend send{
                    core,
                    src_off,
                    dst_off,
                    notify_off,
                    contiguous ? 1u : 8u,
                    contiguous ? 1024u : static_cast<uint32_t>(stride),
                    contiguous ? 1024u : 128u,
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
                    if (!ext_src_addr[sc]) {
                        ext_src_addr[sc] = src[0].sram;
                        ext_src_bytes[sc] = 128u;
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

    std::array<Tensor, PhysicalCoreCount> ext_src_views{};
    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (seen[sc] || ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many C2 blocks");
        auto &sender = blocks[next_block++];
        auto &src_view = ext_src_views[sc];
        src_view = fields[0][1];
        src_view.buffer.addr = ext_src_addr[sc];
        src_view.buffer.size = ext_src_bytes[sc];
        src_view.start_offset = 0;
        src_view.ndims = 1;
        src_view.shapes[0] = ext_src_bytes[sc];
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

    orchestration::define_group(group, members, true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(Kernel, invocation, launch);
}
}  // namespace dsv41::c2_compressor
