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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"
#include "layout.h"
#include <array>
#include <cstring>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

namespace dsv41::window_cache {
inline constexpr unsigned Tensors = 408, Kernel = 20, ReplicaKernel = 221;
inline bool receiver(unsigned core) { return core % 3 != 2; }
inline Tensor view(const ChipTaskArgs &args, unsigned index) {
    auto tensor = args.tensor(index).ref();
    tensor.manual_dep = true;
    return tensor;
}

inline void validate(const ChipTaskArgs &args) {
    if (args.tensor_count() != Tensors || args.scalar_count() != 22 || args.scalar<unsigned>(21) == 0 ||
        args.scalar<unsigned>(21) > 8 || args.scalar<unsigned>(1) >= WSE_GROUP_COUNT)
        throw std::invalid_argument("invalid Window Cache arguments");
}

inline void deploy_compute(const ChipTaskArgs &args) {
    validate(args);
    std::vector<CoreTaskArgs> computation(32);
    std::vector<std::array<Tensor, 4>> compute_views(32);
    WseLaunchSpec prepare;
    prepare.thread_num = 4;
    for (unsigned index = 0; index < 32; ++index) {
        const unsigned reticle = index / 8, local = index % 8, rank = 4 * local + reticle;
        auto &v = compute_views[rank];
        for (unsigned i = 0; i < 3; ++i)
            v[i] = window_cache::view(args, 232 + i * 32 + index);
        v[3] = window_cache::view(args, index);
        auto &op = computation[rank];
        op.add_input(v[0], v[1], v[2]);
        op.add_inout(v[3]);
        op.add_scalar(rank, args.scalar<uint32_t>(0), args.scalar<unsigned>(21));
        const auto core = physical_core_id(args, 17, index, region_owner(reticle, 20 + local));
        prepare.placement.emplace_back(core);
        prepare.block_args.push_back(&op);
    }
    CoreTaskArgs compute;
    compute.launch_spec.set_block_num(computation.size());
    orchestration::submit(Kernel, compute, prepare);
}

template <size_t N>
inline void write_table(
    uint8_t *dst, const wse::CollectiveGroup<N> &base, uint32_t rank, const std::array<wse::CollectiveBuffer, N> &bufs
) {
    auto grp = base;
    grp.local_rank = rank;
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    std::memcpy(dst, &grp, sizeof(grp));
    std::memcpy(dst + BufOff, bufs.data(), sizeof(bufs));
}

inline void prepare_exchange(const ChipTaskArgs &args) {
    validate(args);
    namespace L = layout;
    const auto device = rt_wse_device_id();
    std::array<unsigned, 120> cores{};
    std::array<uint8_t *, 120> ws_ptrs{};
    std::array<uint32_t, 120> ws_offs{};
    std::array<L::Header, 120> headers{};
    std::array<int, PhysicalCoreCount> core_to_slot;
    core_to_slot.fill(-1);
    for (unsigned slot = 0; slot < 120; ++slot) {
        const auto core = cores[slot] = physical_core_id(args, 2, slot, slot);
        if (core >= PhysicalCoreCount || core_to_slot[core] >= 0)
            throw std::invalid_argument("duplicate Window Cache Core");
        core_to_slot[core] = static_cast<int>(slot);
        const auto &ws_t = args.tensor(112 + slot).ref();
        if (ws_t.dtype != DataType::UINT8 || !ws_t.is_contiguous || ws_t.nbytes() < L::WorkspaceBytes)
            throw std::invalid_argument("missing cache staging area");
        const auto win = rt_wse_local_sram(core);
        const auto ws = ws_t.buffer.addr + ws_t.start_offset;
        ws_ptrs[slot] = reinterpret_cast<uint8_t *>(ws);
        ws_offs[slot] = orchestration::frame_offset(win.base, win.bytes, ws, ws_t.nbytes(), L::WorkspaceBytes, 64);
        if (receiver(slot % LogicalCoresPerRegion)) {
            const auto index = (slot / LogicalCoresPerRegion) * 20 + 2 * ((slot % LogicalCoresPerRegion) / 3) +
                               ((slot % LogicalCoresPerRegion) % 3 == 1);
            const auto &window = args.tensor(32 + index).ref();
            const auto &slots = args.tensor(328 + index).ref();
            if (window.dtype != DataType::UINT8 || !window.is_contiguous || window.nbytes() != 256 * 544 ||
                slots.dtype != DataType::UINT32 || !slots.is_contiguous || slots.nbytes() != 32)
                throw std::invalid_argument("invalid Window Cache receiver buffers");
            const auto base = orchestration::frame_offset(
                win.base, win.bytes, window.buffer.addr + window.start_offset, window.nbytes(), 256 * 544, 4
            );
            const auto table = orchestration::frame_offset(
                win.base, win.bytes, slots.buffer.addr + 4 * slots.start_offset, slots.nbytes(), 32, 4
            );
            if (wse::detail::overlaps(ws_offs[slot], ws_t.nbytes(), base, window.nbytes()) ||
                wse::detail::overlaps(ws_offs[slot], ws_t.nbytes(), table, slots.nbytes()) ||
                wse::detail::overlaps(base, window.nbytes(), table, slots.nbytes()))
                throw std::invalid_argument("overlapping Window Cache receive buffers");
        }
        std::memset(ws_ptrs[slot] + L::DummySrcOff, 0, L::ShardBytes);
    }

    std::array<unsigned, 4> rep_slots{};
    for (unsigned ret = 0; ret < 4; ++ret) {
        std::array<unsigned, 8> writer_slots{};
        std::array<uint32_t, 8> shard_offs{};
        for (unsigned local = 0; local < 8; ++local) {
            const unsigned index = ret * 8 + local;
            const auto src = physical_core_id(args, 17, index, region_owner(ret, 20 + local));
            const int src_slot = src < PhysicalCoreCount ? core_to_slot[src] : -1;
            if (src_slot < 0) throw std::invalid_argument("Window Cache sender outside 120 owners");
            const auto &shard = args.tensor(index).ref();
            if (shard.dtype != DataType::UINT8 || !shard.is_contiguous || shard.nbytes() != L::ShardBytes)
                throw std::invalid_argument("invalid cache shard");
            writer_slots[local] = static_cast<unsigned>(src_slot);
            const auto win = rt_wse_local_sram(src);
            shard_offs[local] = orchestration::frame_offset(
                win.base, win.bytes, shard.buffer.addr + shard.start_offset, L::ShardBytes, L::ShardBytes, 1
            );
            if (wse::detail::overlaps(
                    shard_offs[local], L::ShardBytes, ws_offs[src_slot], args.tensor(112 + src_slot).ref().nbytes()
                ))
                throw std::invalid_argument("invalid Window Cache shard");
        }
        unsigned rep = 120;
        for (unsigned local = 0; local < 8; ++local) {
            const unsigned s = writer_slots[local];
            if (s / LogicalCoresPerRegion == ret && receiver(s % LogicalCoresPerRegion)) {
                rep = s;
                break;
            }
        }
        if (rep == 120) {
            for (unsigned local_s = 0; local_s < LogicalCoresPerRegion; ++local_s) {
                if (receiver(local_s)) {
                    rep = ret * LogicalCoresPerRegion + local_s;
                    break;
                }
            }
        }
        rep_slots[ret] = rep;
        headers[rep].is_rep = 1u;
        headers[rep].rep_ret = ret;

        std::vector<unsigned> order;
        std::vector<uint32_t> src_off_vec;
        auto find_writer = [&](unsigned s) -> int {
            for (unsigned local = 0; local < 8; ++local)
                if (writer_slots[local] == s) return static_cast<int>(local);
            return -1;
        };
        const int rep_writer = find_writer(rep);
        order.push_back(rep);
        src_off_vec.push_back(rep_writer >= 0 ? shard_offs[rep_writer] : ws_offs[rep] + L::DummySrcOff);
        for (unsigned local = 0; local < 8; ++local) {
            if (writer_slots[local] == rep) continue;
            order.push_back(writer_slots[local]);
            src_off_vec.push_back(shard_offs[local]);
        }
        if (order.size() != 8 && order.size() != 9) throw std::invalid_argument("unexpected cache gather size");
        for (unsigned local = 0; local < 8; ++local) {
            for (size_t pos = 0; pos < order.size(); ++pos) {
                if (order[pos] == writer_slots[local]) {
                    headers[rep].gather_perm[ret][local] = static_cast<uint8_t>(pos);
                    break;
                }
            }
        }
        auto install_gather = [&](auto tag) {
            constexpr size_t N = decltype(tag)::value;
            wse::CollectiveGroup<N> grp{};
            std::array<wse::CollectiveBuffer, N> bufs{};
            for (size_t i = 0; i < N; ++i) {
                const unsigned s = order[i];
                grp.members[i] = {device, cores[s]};
                const auto req =
                    wse::gather_requirements(static_cast<uint32_t>(N), static_cast<uint32_t>(i), L::ShardBytes);
                bufs[i] = {
                    src_off_vec[i],
                    L::ShardBytes,
                    i ? 0u : ws_offs[s] + L::GatherDstOff,
                    i ? 0u : static_cast<uint32_t>(N) * L::ShardBytes,
                    req.scratch_bytes ? ws_offs[s] + L::GatherScratchOff : 0u,
                    req.scratch_bytes,
                    req.counter_count ? ws_offs[s] + L::NotifyOff + ret * L::GatherNotifyStride : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bufs[i], rt_wse_local_sram(cores[s]).bytes, false))
                    throw std::invalid_argument("invalid Window Cache gather buffer");
            }
            for (size_t i = 0; i < N; ++i) {
                const unsigned s = order[i];
                headers[s].gather_mask |= 1u << ret;
                headers[s].gather_n[ret] = static_cast<uint32_t>(N);
                write_table(
                    ws_ptrs[s] + L::GatherTblBaseOff + ret * L::GatherTblStride, grp, static_cast<uint32_t>(i), bufs
                );
            }
        };
        if (order.size() == 8) install_gather(std::integral_constant<size_t, 8>{});
        else install_gather(std::integral_constant<size_t, 9>{});
    }

    // Stage 2: 4-representative AllGather(1088 B -> 4352 B).
    {
        wse::CollectiveGroup<4> ag_grp{};
        std::array<wse::CollectiveBuffer, 4> ag_bufs{};
        for (size_t r = 0; r < 4; ++r) {
            const unsigned s = rep_slots[r];
            ag_grp.members[r] = {device, cores[s]};
            const auto req = wse::allgather_requirements(4, static_cast<uint32_t>(r), L::ReticleBytes);
            ag_bufs[r] = {
                ws_offs[s] + L::RetBufOff,
                L::ReticleBytes,
                ws_offs[s] + L::AgDstOff,
                L::FullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[s] + L::AgNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(ag_bufs[r], rt_wse_local_sram(cores[s]).bytes, false))
                throw std::invalid_argument("invalid Window Cache allgather buffer");
        }
        for (size_t r = 0; r < 4; ++r)
            write_table(ws_ptrs[rep_slots[r]] + L::AgTblOff, ag_grp, static_cast<uint32_t>(r), ag_bufs);
    }

    // Stage 3: 4 per-reticle Broadcast(20, 4352 B) from rep_slots[ret] to the 20 receivers in that reticle.
    for (unsigned ret = 0; ret < 4; ++ret) {
        std::array<unsigned, 20> b_order{};
        b_order[0] = rep_slots[ret];
        size_t next = 1;
        for (unsigned local_s = 0; local_s < LogicalCoresPerRegion; ++local_s) {
            const unsigned s = ret * LogicalCoresPerRegion + local_s;
            if (!receiver(local_s) || s == rep_slots[ret]) continue;
            b_order[next++] = s;
        }
        if (next != 20) throw std::invalid_argument("unexpected Window Cache broadcast size");
        wse::CollectiveGroup<20> b_grp{};
        std::array<wse::CollectiveBuffer, 20> b_bufs{};
        for (size_t i = 0; i < 20; ++i) {
            const unsigned s = b_order[i];
            b_grp.members[i] = {device, cores[s]};
            const auto req = wse::broadcast_requirements(20, static_cast<uint32_t>(i), L::FullBytes);
            b_bufs[i] = {
                i ? 0u : ws_offs[s] + L::BcastSrcOff,
                i ? 0u : L::FullBytes,
                ws_offs[s] + L::BcastDstOff,
                L::FullBytes,
                0u,
                0u,
                req.counter_count ? ws_offs[s] + L::BcastNotifyOff : 0u,
                req.counter_count
            };
            if (!wse::detail::valid_buffers(b_bufs[i], rt_wse_local_sram(cores[s]).bytes, false))
                throw std::invalid_argument("invalid Window Cache broadcast buffer");
        }
        for (size_t i = 0; i < 20; ++i)
            write_table(ws_ptrs[b_order[i]] + L::BcastTblOff, b_grp, static_cast<uint32_t>(i), b_bufs);
    }

    for (unsigned slot = 0; slot < 120; ++slot) {
        const unsigned local = slot % LogicalCoresPerRegion;
        headers[slot].is_recv = receiver(local) ? 1u : 0u;
        std::memcpy(ws_ptrs[slot] + L::HeaderOff, &headers[slot], sizeof(L::Header));
    }
}

inline void submit_replicas(const ChipTaskArgs &args) {
    validate(args);
    const auto device = rt_wse_device_id();
    const auto group = args.scalar<unsigned>(1);
    const auto valid_rows = args.scalar<unsigned>(21);
    std::vector<CoreTaskArgs> replicas(120);
    std::vector<std::array<Tensor, 3>> views(120);
    std::vector<wse::GroupEndpoint> members;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned slot = 0; slot < 120; ++slot) {
        const unsigned reticle = slot / LogicalCoresPerRegion, local = slot % LogicalCoresPerRegion;
        const auto core = physical_core_id(args, 2, slot, slot);
        const unsigned receiver_idx = reticle * 20 + 2 * (local / 3) + (local % 3 == 1);
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});
        auto &v = views[slot];
        v[0] = window_cache::view(args, 32 + receiver_idx);
        v[1] = window_cache::view(args, 328 + receiver_idx);
        v[2] = window_cache::view(args, 112 + slot);
        auto &op = replicas[slot];
        op.add_inout(v[0]);
        op.add_input(v[1]);
        op.add_inout(v[2]);
        op.add_scalar(group, window_cache::receiver(local) ? 1u : 0u, valid_rows);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&op);
    }
    CoreTaskArgs replicate;
    replicate.launch_spec.set_block_num(replicas.size());
    replicate.launch_spec.set_require_sync_start(true);
    orchestration::define_group(group, members, true);
    orchestration::submit(ReplicaKernel, replicate, launch);
}

inline void deploy_replicas(const ChipTaskArgs &args) {
    prepare_exchange(args);
    submit_replicas(args);
}
}  // namespace dsv41::window_cache
