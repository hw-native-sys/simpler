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
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_requirements.h>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/collective_plan.h"
#include "../../../../common/orchestration/composition.h"

namespace dsv41::wo_input {
#include "layout.h"

inline void deploy(const ChipTaskArgs &root) {
    const auto device = rt_wse_device_id();
    if (unsigned(root.tensor_count()) < 192 ||
        (unsigned(root.scalar_count()) != 4 && unsigned(root.scalar_count()) != 12))
        throw std::invalid_argument("invalid WO input root arguments");
    const unsigned group = root.scalar<unsigned>(0);
    const unsigned attention = root.scalar<unsigned>(1);
    const unsigned local_flag = root.scalar<unsigned>(2);
    const uint64_t remote_mask = root.scalar<uint64_t>(3);
    if (unsigned(root.tensor_count()) != 192 + attention || (attention != 0 && attention != 1 && attention != 16) ||
        group >= WSE_GROUP_COUNT || local_flag > 1)
        throw std::invalid_argument("invalid WO input attention or flag arguments");
    const bool explicit_placement = unsigned(root.scalar_count()) == 12;
    const bool local_packets = local_flag != 0;
    const bool has_exchange = (attention != 0) || (remote_mask != 0);
    if (local_packets && (attention != 16 || remote_mask != 0))
        throw std::invalid_argument("local WO packet groups require 16 attention roots and local rotation");

    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    constexpr unsigned MaxExtSends = 6;
    constexpr unsigned Owners = 64;

    std::array<std::vector<wse::GroupEndpoint>, 4> members;
    std::vector<CoreTaskArgs> blocks(PhysicalCoreCount);
    unsigned next_block = Owners;
    std::vector<std::array<Tensor, 11>> views(Owners);
    std::array<orchestration::Placement, Owners> placement{};
    std::array<uint8_t *, Owners> frames{};
    std::array<uint32_t, Owners> io_offs{};
    std::array<unsigned, Owners> cores{};
    std::array<unsigned, Owners> ranks{};
    std::array<int, PhysicalCoreCount> core_to_idx;
    core_to_idx.fill(-1);
    std::array<std::vector<ScalarSend>, PhysicalCoreCount> ext_sends;
    std::array<layout::ExchangeHeader, Owners> headers{};
    std::array<std::vector<wse::AllToAllVSend>, Owners> rot_sends, attn_sends;
    std::array<uint32_t, Owners> rot_expected{}, attn_expected{};

    WseLaunchSpec launch;
    launch.thread_num = 4;
    if (group + (local_packets ? 3 : 0) >= WSE_GROUP_COUNT) throw std::invalid_argument("invalid WO packet Group IDs");
    for (unsigned i = 0; i < (local_packets ? 4u : 1u); ++i)
        launch.group_ids.push_back(group + i);

    auto source_core = [&](const Tensor &source) {
        const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
        for (unsigned candidate = 0; candidate < PhysicalCoreCount; ++candidate) {
            const auto source_window = rt_wse_local_sram(candidate);
            if (address >= source_window.base && address - source_window.base < source_window.bytes) return candidate;
        }
        throw std::invalid_argument("WO input source is outside local SRAM");
    };
    auto tensor_off = [&](unsigned core, const Tensor &t, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        return orchestration::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    };
    auto add_ext = [&](unsigned src_core, ScalarSend send) {
        if (ext_sends[src_core].size() >= MaxExtSends)
            throw std::invalid_argument("WO input external sender exceeds CORE_MAX_SCALAR_ARGS scalar send capacity");
        ext_sends[src_core].push_back(send);
    };
    auto check_disjoint = [](const std::array<std::vector<wse::AllToAllVSend>, Owners> &lists,
                             const std::array<uint32_t, Owners> &expected, const char *label) {
        struct Range {
            uint32_t begin, end;
        };
        std::array<std::vector<Range>, Owners> writes;
        std::array<uint64_t, Owners> received{};
        for (unsigned s = 0; s < Owners; ++s) {
            for (const auto &e : lists[s]) {
                if (e.dst_rank >= Owners || !e.bytes) throw std::invalid_argument(label);
                const Range r{e.dst_offset, e.dst_offset + e.bytes};
                for (const auto &prev : writes[e.dst_rank]) {
                    if (r.begin < prev.end && prev.begin < r.end)
                        throw std::invalid_argument(std::string(label) + ": overlapping destination intervals");
                }
                writes[e.dst_rank].push_back(r);
                if (e.dst_rank != s) received[e.dst_rank] += e.bytes;
            }
        }
        for (unsigned d = 0; d < Owners; ++d) {
            if (received[d] != expected[d])
                throw std::invalid_argument(std::string(label) + ": incoming byte count mismatch");
        }
    };

    const unsigned placement_word = explicit_placement ? 4 : unsigned(root.scalar_count());
    for (unsigned index = 0; index < Owners; ++index) {
        const unsigned reticle = index / 16, block = index % 16;
        const unsigned rank = (block / 8) * 32 + reticle * 8 + block % 8;
        const unsigned cohort = local_packets ? reticle : 0;
        const auto core = physical_core_id(root, placement_word, index, region_owner(reticle, block));
        if (core >= PhysicalCoreCount || core_to_idx[core] >= 0) throw std::invalid_argument("duplicate WO input Core");
        core_to_idx[core] = static_cast<int>(index);
        cores[index] = core;
        ranks[index] = rank;
        for (unsigned pe = 0; pe < 4; ++pe)
            members[cohort].push_back({device, core, pe});
        auto &v = views[index];
        v[0] = root.tensor(index).ref();
        v[1] = root.tensor(Owners + index).ref();
        const auto window = rt_wse_local_sram(core);
        const auto offset =
            orchestration::workspace_offset(window, v[0], v[1], layout::IO_BYTES, layout::REQUIRED, layout::ALIGNMENT);
        const auto io_addr = v[0].buffer.addr + v[0].start_offset;
        io_offs[index] =
            orchestration::frame_offset(window.base, window.bytes, io_addr, layout::IO_BYTES, layout::IO_BYTES, 1);
        placement[index] = {device, core, offset};
        frames[index] = reinterpret_cast<uint8_t *>(window.base + offset);
        std::memset(frames[index] + layout::EXCHANGE, 0, 64);
        v[2] = root.tensor(128 + index).ref();
        for (unsigned source = 0; source < 8; ++source) {
            const unsigned head_root = 2 * source + rank / 32;
            if (attention) {
                auto root_view = root.tensor(192 + (attention == 1 ? 0 : head_root)).ref();
                if (attention == 1) {
                    const uint32_t shape[] = {32, 512};
                    root_view = root_view.slice(0, head_root, head_root + 1).reshape(shape, 2, true);
                }
                v[3 + source] = root_view.slice(0, rank % 32, rank % 32 + 1, 1, true);
            } else {
                const uint32_t shape[] = {1, 512};
                const auto row = io_addr + layout::HEADS + 1024 * source;
                v[3 + source] = simpler::hbg::make_tensor_external(
                    reinterpret_cast<void *>(row), shape, 2, DataType::BFLOAT16, true, v[0].version, v[0].address_space
                );
                v[3 + source].owner_task_id = v[0].owner_task_id;
            }
        }
        for (auto &view : v)
            view.manual_dep = true;
    }

    orchestration::prepare_tables<layout::RANKS>(
        placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
    );

    wse::CollectiveGroup<Owners> base_group{};
    for (unsigned i = 0; i < Owners; ++i)
        base_group.members[i] = {device, cores[i]};

    // Rotation delivery: single source uses 1-hop (if external) + wse::broadcast<64>;
    // multiple sources use 1-hop per unique external source + 64-rank wse::alltoallv.
    if (remote_mask) {
        struct RotSource {
            unsigned src_core;
            uint64_t src_addr;
            uint32_t src_off;
            unsigned relay_idx;
            bool external;
            std::vector<unsigned> targets;
        };
        std::vector<RotSource> sources;
        for (unsigned i = 0; i < Owners; ++i) {
            const auto &t = views[i][2];
            if (t.nbytes() != 2048) throw std::invalid_argument("invalid WO rotation source");
            const unsigned sc = source_core(t);
            const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
            size_t found = sources.size();
            for (size_t k = 0; k < sources.size(); ++k) {
                if (sources[k].src_core == sc && sources[k].src_addr == addr) {
                    found = k;
                    break;
                }
            }
            if (found == sources.size()) {
                const bool ext = core_to_idx[sc] < 0;
                const unsigned relay = ext ? i : static_cast<unsigned>(core_to_idx[sc]);
                sources.push_back({sc, addr, tensor_off(sc, t, 2048), relay, ext, {}});
            }
            if ((remote_mask >> i) & 1ull) sources[found].targets.push_back(i);
        }
        if (sources.size() == 1) {
            const auto &rs = sources[0];
            const unsigned root_idx = rs.relay_idx;
            uint32_t root_src_off = rs.src_off;
            if (rs.external) {
                const uint32_t stage_off = placement[root_idx].offset + layout::EXCHANGE + layout::ROT_STAGE;
                const uint32_t hop_notify = placement[root_idx].offset + layout::EXCHANGE + layout::ROT_HOP_NOTIFY;
                add_ext(rs.src_core, {rs.src_off, stage_off, hop_notify, cores[root_idx], 2048});
                headers[root_idx].flags |= 1u;
                headers[root_idx].rot_hop_src_core = rs.src_core;
                root_src_off = stage_off;
            }
            wse::CollectiveGroup<Owners> bcast_group{};
            std::array<wse::CollectiveBuffer, Owners> bcast_bufs{};
            bcast_group.members[0] = {device, cores[root_idx]};
            unsigned pos = 1;
            std::array<unsigned, Owners> order{};
            order[0] = root_idx;
            for (unsigned i = 0; i < Owners; ++i) {
                if (i == root_idx) continue;
                bcast_group.members[pos] = {device, cores[i]};
                order[pos++] = i;
            }
            for (unsigned r = 0; r < Owners; ++r) {
                const unsigned idx = order[r];
                const auto req = wse::broadcast_requirements(Owners, r, 2048);
                bcast_bufs[r] = {
                    r ? 0u : root_src_off,
                    r ? 0u : 2048u,
                    placement[idx].offset + layout::ROTATION,
                    2048u,
                    0u,
                    0u,
                    req.counter_count ? placement[idx].offset + layout::EXCHANGE + layout::ROT_BCAST_NOTIFY : 0u,
                    req.counter_count
                };
                if (!wse::detail::valid_buffers(bcast_bufs[r], rt_wse_local_sram(cores[idx]).bytes, false))
                    throw std::invalid_argument("invalid WO rotation broadcast buffer");
            }
            for (unsigned r = 0; r < Owners; ++r) {
                const unsigned idx = order[r];
                bcast_group.local_rank = r;
                auto *dst = frames[idx] + layout::EXCHANGE + layout::ROT_TABLE;
                std::memcpy(dst, &bcast_group, sizeof(bcast_group));
                std::memcpy(dst + sizeof(bcast_group), bcast_bufs.data(), sizeof(bcast_bufs));
                headers[idx].rot_mode = 1u;
            }
        } else {
            for (const auto &rs : sources) {
                uint32_t relay_src_off = rs.src_off;
                if (rs.external) {
                    const uint32_t stage_off = placement[rs.relay_idx].offset + layout::EXCHANGE + layout::ROT_STAGE;
                    const uint32_t hop_notify =
                        placement[rs.relay_idx].offset + layout::EXCHANGE + layout::ROT_HOP_NOTIFY;
                    add_ext(rs.src_core, {rs.src_off, stage_off, hop_notify, cores[rs.relay_idx], 2048});
                    headers[rs.relay_idx].flags |= 1u;
                    headers[rs.relay_idx].rot_hop_src_core = rs.src_core;
                    relay_src_off = stage_off;
                }
                for (unsigned dst : rs.targets) {
                    const uint32_t dst_off = placement[dst].offset + layout::ROTATION;
                    const uint32_t notify_off = placement[dst].offset + layout::EXCHANGE + layout::ROT_BCAST_NOTIFY;
                    rot_sends[rs.relay_idx].push_back({dst, relay_src_off, dst_off, 2048u, notify_off});
                    if (dst != rs.relay_idx) rot_expected[dst] += 2048u;
                }
            }
            check_disjoint(rot_sends, rot_expected, "WO rotation alltoallv");
            for (unsigned idx = 0; idx < Owners; ++idx) {
                headers[idx].rot_mode = 2u;
                headers[idx].rot_send_count = static_cast<uint32_t>(rot_sends[idx].size());
                if (!rot_sends[idx].empty()) {
                    std::memcpy(
                        frames[idx] + layout::EXCHANGE + layout::ROT_SENDS, rot_sends[idx].data(),
                        rot_sends[idx].size() * sizeof(wse::AllToAllVSend)
                    );
                }
            }
        }
    }

    // Attention delivery: 1-hop external heads into relay's GATHERED (for 16 roots)
    // or REQUIRED (for single full source), then 64-rank wse::alltoallv to all 64 compute cores.
    if (attention == 16) {
        for (unsigned h = 0; h < 16; ++h) {
            const auto &t = root.tensor(192 + h).ref();
            if (t.nbytes() != 32768) throw std::invalid_argument("invalid WO attention root");
            const unsigned sc = source_core(t);
            const uint32_t src_off = tensor_off(sc, t, 32768);
            const bool ext = core_to_idx[sc] < 0;
            unsigned relay = ext ? h : static_cast<unsigned>(core_to_idx[sc]);
            uint32_t relay_src_off = src_off;
            if (ext) {
                if (local_packets)
                    throw std::invalid_argument("local WO packet groups cannot relay external attention roots");
                const uint32_t stage_off = placement[relay].offset + layout::GATHERED;
                const uint32_t hop_notify = placement[relay].offset + layout::EXCHANGE + layout::ATTN_HOP_NOTIFY;
                add_ext(sc, {src_off, stage_off, hop_notify, cores[relay], 32768u});
                headers[relay].flags |= 2u;
                headers[relay].attn_hop_bytes = 32768u;
                headers[relay].attn_hop_src_core = sc;
                relay_src_off = stage_off;
            }
            const unsigned source = h / 2, half = h % 2;
            for (unsigned idx = 0; idx < Owners; ++idx) {
                if (ranks[idx] / 32 != half) continue;
                const unsigned row = ranks[idx] % 32;
                const uint32_t dst_off = io_offs[idx] + layout::HEADS + source * 1024u;
                const uint32_t notify_off = placement[idx].offset + layout::EXCHANGE + layout::ATTN_DIST_NOTIFY;
                attn_sends[relay].push_back({idx, relay_src_off + row * 1024u, dst_off, 1024u, notify_off});
                if (idx != relay) attn_expected[idx] += 1024u;
            }
        }
    } else if (attention == 1) {
        const auto &t = root.tensor(192).ref();
        if (t.nbytes() != 524288) throw std::invalid_argument("invalid WO full attention source");
        const unsigned sc = source_core(t);
        const uint32_t src_off = tensor_off(sc, t, 524288);
        const bool ext = core_to_idx[sc] < 0;
        const unsigned relay = ext ? 0u : static_cast<unsigned>(core_to_idx[sc]);
        uint32_t relay_src_off = src_off;
        if (ext) {
            if (views[relay][1].nbytes() < layout::REQUIRED + 524288)
                throw std::invalid_argument(
                    "WO input attention==1 external source requires 524288 B landing space in compute core 0 workspace"
                );
            const uint32_t stage_off = placement[relay].offset + layout::REQUIRED;
            const uint32_t hop_notify = placement[relay].offset + layout::EXCHANGE + layout::ATTN_HOP_NOTIFY;
            add_ext(sc, {src_off, stage_off, hop_notify, cores[relay], 524288u});
            headers[relay].flags |= 2u;
            headers[relay].attn_hop_bytes = 524288u;
            headers[relay].attn_hop_src_core = sc;
            relay_src_off = stage_off;
        }
        for (unsigned idx = 0; idx < Owners; ++idx) {
            const unsigned half = ranks[idx] / 32, row = ranks[idx] % 32;
            for (unsigned source = 0; source < 8; ++source) {
                const unsigned h = 2 * source + half;
                const uint32_t dst_off = io_offs[idx] + layout::HEADS + source * 1024u;
                const uint32_t notify_off = placement[idx].offset + layout::EXCHANGE + layout::ATTN_DIST_NOTIFY;
                attn_sends[relay].push_back({idx, relay_src_off + (h * 32u + row) * 1024u, dst_off, 1024u, notify_off});
                if (idx != relay) attn_expected[idx] += 1024u;
            }
        }
    }
    if (attention) {
        check_disjoint(attn_sends, attn_expected, "WO attention alltoallv");
        bool any_attn_hop = false;
        for (unsigned idx = 0; idx < Owners; ++idx)
            any_attn_hop |= (headers[idx].flags & 2u) != 0;
        for (unsigned idx = 0; idx < Owners; ++idx) {
            if (attn_sends[idx].size() > 512) throw std::invalid_argument("WO attention send table overflow");
            headers[idx].flags |= 4u | (any_attn_hop ? 8u : 0u);
            headers[idx].attn_dist_bytes = attn_expected[idx];
            headers[idx].attn_send_count = static_cast<uint32_t>(attn_sends[idx].size());
            if (!attn_sends[idx].empty()) {
                std::memcpy(
                    frames[idx] + layout::EXCHANGE + layout::ATTN_SENDS, attn_sends[idx].data(),
                    attn_sends[idx].size() * sizeof(wse::AllToAllVSend)
                );
            }
        }
    }

    for (unsigned index = 0; index < Owners; ++index) {
        headers[index].device = device;
        headers[index].local_core = cores[index];
        headers[index].ex_off = placement[index].offset + layout::EXCHANGE;
        base_group.local_rank = index;
        std::memcpy(frames[index] + layout::EXCHANGE + layout::ATTN_GROUP, &base_group, sizeof(base_group));
        std::memcpy(frames[index] + layout::EXCHANGE + layout::ROT_META, &headers[index], sizeof(headers[index]));
        const unsigned cohort = local_packets ? index / 16 : 0;
        auto &v = views[index];
        blocks[index].add_inout(v[0]);
        blocks[index].add_inout(v[1]);
        for (unsigned field = 2; field < v.size(); ++field)
            blocks[index].add_input(v[field]);
        blocks[index].add_scalar(group + cohort);
        blocks[index].add_scalar(
            ((remote_mask >> index) & 1u) | (attention ? 2u : 0u) | (has_exchange ? 4u : 0u) |
            (rot_expected[index] << 8)
        );
        // Reuse remaining scalar slots with zeros for uniform block arity.
        for (unsigned i = 0; i < 2 * MaxExtSends; ++i)
            blocks[index].add_scalar(0ull);
        launch.placement.emplace_back(cores[index]);
        launch.block_args.push_back(&blocks[index]);
    }

    for (unsigned sc = 0; sc < PhysicalCoreCount; ++sc) {
        if (ext_sends[sc].empty()) continue;
        if (next_block >= blocks.size()) throw std::invalid_argument("too many WO Input blocks");
        auto &sender = blocks[next_block++];
        sender.add_inout(views[0][0]);
        sender.add_inout(views[0][1]);
        for (unsigned field = 2; field < 11; ++field)
            sender.add_input(views[0][field]);
        const unsigned count = static_cast<unsigned>(ext_sends[sc].size());
        sender.add_scalar(uint64_t(group) | (uint64_t(sc & 0xffu) << 8) | (uint64_t(device) << 16));
        sender.add_scalar(8u | (count << 8));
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
        launch.placement.emplace_back(sc);
        launch.block_args.push_back(&sender);
    }

    for (unsigned i = 0; i < launch.group_ids.size(); ++i)
        orchestration::define_group(launch.group_ids[i], members[i], true);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(launch.placement.size());
    invocation.launch_spec.set_require_sync_start(true);
    orchestration::submit(26, invocation, launch);
}
}  // namespace dsv41::wo_input
