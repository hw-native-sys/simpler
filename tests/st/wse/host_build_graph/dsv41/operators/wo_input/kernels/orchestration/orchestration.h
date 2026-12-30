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
#include "orchestration_api.h"
#include <functional>
#include <tuple>
#include <wse/collective_group.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_requirements.h>

// ── Business Types ────────────────────

namespace dsv41::wo_input {
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using Tasks = std::vector<TaskId>;

struct Placement {
    uint32_t device, core, offset;
    auto key() const { return std::tie(device, core); }
};

// Both operands must be contiguous, disjoint views of the executing Core's SRAM.
inline uint32_t frame_offset(
    uint64_t window, uint64_t capacity, uint64_t address, uint64_t size, uint32_t required, uint32_t alignment
) {
    if (size < required)
        throw std::invalid_argument(
            "Operator workspace too small: required " + std::to_string(required) + " bytes, available " +
            std::to_string(size) + " bytes"
        );
    if (!alignment || address < window || size > capacity || address - window > capacity - size ||
        address - window > UINT32_MAX - required || address % alignment || (address - window) % alignment)
        throw std::invalid_argument("Invalid collective frame extent or alignment");
    return static_cast<uint32_t>(address - window);
}

template <class Window, class Tensor>
inline uint32_t workspace_offset(
    const Window &window, const Tensor &io, const Tensor &workspace, unsigned io_bytes, unsigned required,
    unsigned alignment
) {
    auto offset = [&](const Tensor &t, unsigned bytes) {
        const auto address = t.buffer.addr + t.start_offset;
        if (address < t.buffer.addr || !t.is_contiguous || t.dtype != decltype(t.dtype)::UINT8 ||
            t.address_space != decltype(t.address_space)::DEVICE)
            throw std::invalid_argument("Invalid operator SRAM tensor");
        return frame_offset(window.base, window.bytes, address, t.nbytes(), bytes, alignment);
    };
    if (io.nbytes() != io_bytes) throw std::invalid_argument("Invalid operator I/O size");
    const auto input = offset(io, io_bytes);
    const auto start = offset(workspace, required);
    if (start < uint64_t(input) + io_bytes && input < uint64_t(start) + workspace.nbytes())
        throw std::invalid_argument("Operator workspace overlaps I/O");
    return start;
}

// Each contiguous set of Ranks placements defines an independent collective.
template <size_t Ranks, size_t N, class Buffer>
inline void prepare_tables(
    const std::array<Placement, N> &members, const std::array<uint8_t *, N> &frames, unsigned table_offset,
    unsigned ready_offset, unsigned required, Buffer buffer
) {
    static_assert(N % Ranks == 0);
    using Group = wse::CollectiveGroup<Ranks>;
    using Buffers = std::array<wse::CollectiveBuffer, Ranks>;
    if (ready_offset >= table_offset || table_offset > required || table_offset % alignof(Group) ||
        sizeof(Group) + sizeof(Buffers) > required - table_offset)
        throw std::invalid_argument("Invalid collective table extent");
    for (size_t first = 0; first < N; first += Ranks) {
        Group group{};
        Buffers buffers{};
        bool built = false;
        for (size_t owner = first; owner < first + Ranks; ++owner) {
            auto *frame = frames[owner];
            // Only local frames are mapped here. A new deployment resets the first byte.
            if (!frame || frame[ready_offset]) continue;
            if (!built) {
                for (size_t rank = 0; rank < Ranks; ++rank) {
                    const auto &member = members[first + rank];
                    for (const auto &other : members)
                        if (&member != &other && member.key() == other.key())
                            throw std::invalid_argument("Duplicate collective Core");
                    group.members[rank] = {member.device, member.core};
                    buffers[rank] = buffer(member.offset);
                    if (!wse::detail::valid_buffers(buffers[rank], uint64_t(member.offset) + required, false))
                        throw std::invalid_argument("Invalid collective buffer layout");
                }
                built = true;
            }
            group.local_rank = owner - first;
            std::memset(frame, 0, required);
            std::memcpy(frame + table_offset, &group, sizeof(group));
            std::memcpy(frame + table_offset + sizeof(group), buffers.data(), sizeof(buffers));
            frame[ready_offset] = 1;
        }
    }
}

#include "layout.h"
namespace stage {

struct Inputs {
    std::array<Tensor, 64> io, workspace, rotation;
    std::vector<Tensor> fa;
    std::array<unsigned, 64> cores;
    unsigned group;
    bool local_packets;
    uint64_t remote_mask;
};

template <size_t N>
inline void split_sources(CoreTaskArgs &block, std::array<Tensor, N> &views, const std::vector<Tensor> &sources);

// ── Leaf Tasks ────────────────────────

class PackTask {
public:
    explicit PackTask(const Inputs &inputs) :
        in(inputs),
        blocks(144),
        sender_views(144),
        views(Owners) {}

    TaskId submit(const Groups &graph, const Tasks &ready) {
        core_to_idx.fill(-1);

        launch.thread_num = 4;
        if (group + (local_packets ? 3 : 0) >= WSE_GROUP_COUNT)
            throw std::invalid_argument("invalid WO packet Group IDs");
        for (unsigned i = 0; i < (local_packets ? 4u : 1u); ++i)
            launch.group_ids.push_back(group + i);

        // Each manual input is either preloaded or covered by the FA predecessor.
        bind_owners();

        dsv41::wo_input::prepare_tables<layout::RANKS>(
            placement, frames, layout::TABLE, layout::READY, layout::REQUIRED, layout::buffer
        );

        wse::CollectiveGroup<Owners> base_group{};
        for (unsigned i = 0; i < Owners; ++i)
            base_group.members[i] = {device, cores[i]};

        // Rotation relays are queued before attention relays on each external source.
        plan_rotation();
        plan_attention();

        // Owners and external senders share the 11-tensor, 14-scalar signature.
        bind_blocks(base_group);
        bind_senders();

        // The group starts together. Packed records remain live through WO projection.
        for (unsigned i = 0; i < launch.group_ids.size(); ++i)
            graph(launch.group_ids[i], members[i], true);
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(launch.placement.size());
        invocation.launch_spec.set_require_sync_start(true);
        invocation.set_dependencies(ready.data(), ready.size());
        const auto result = rt_submit_wse_task(26, invocation, launch);
        if (rt_is_fatal()) throw std::runtime_error("tail submission failed");
        return result.task_id();
    }

private:
    const Inputs &in;
    const uint32_t device = rt_wse_device_id();
    const unsigned attention = static_cast<unsigned>(in.fa.size()), group = in.group;
    const bool local_packets = in.local_packets;
    const uint64_t remote_mask = in.remote_mask;
    const bool has_exchange = attention != 0 || remote_mask != 0;
    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    static constexpr unsigned MaxExtSends = 6;
    static constexpr unsigned Owners = 64;

    std::array<std::vector<wse::GroupEndpoint>, 4> members;
    std::vector<CoreTaskArgs> blocks;
    std::vector<std::array<Tensor, 11>> sender_views;
    unsigned next_block = Owners;
    std::vector<std::array<Tensor, 11>> views;
    std::array<dsv41::wo_input::Placement, Owners> placement{};
    std::array<uint8_t *, Owners> frames{};
    std::array<uint32_t, Owners> io_offs{};
    std::array<unsigned, Owners> cores{};
    std::array<unsigned, Owners> ranks{};
    std::array<int, 144> core_to_idx;

    std::array<std::vector<ScalarSend>, 144> ext_sends;
    std::array<layout::ExchangeHeader, Owners> headers{};
    std::array<std::vector<wse::AllToAllVSend>, Owners> rot_sends, attn_sends;
    std::array<uint32_t, Owners> rot_expected{}, attn_expected{};

    WseLaunchSpec launch;

    void bind_owners() {
        for (unsigned index = 0; index < Owners; ++index) {
            const unsigned reticle = index / 16, block = index % 16;
            const unsigned rank = (block / 8) * 32 + reticle * 8 + block % 8;
            const unsigned cohort = local_packets ? reticle : 0;
            const auto core = in.cores[index];
            if (core >= 144 || core_to_idx[core] >= 0) throw std::invalid_argument("duplicate WO input Core");
            core_to_idx[core] = static_cast<int>(index);
            cores[index] = core;
            ranks[index] = rank;
            for (unsigned pe = 0; pe < 4; ++pe)
                members[cohort].push_back({device, core, pe});
            auto &v = views[index];
            v[0] = in.io[index];
            v[1] = in.workspace[index];
            const auto window = rt_wse_local_sram(core);
            const auto offset = dsv41::wo_input::workspace_offset(
                window, v[0], v[1], layout::IO_BYTES, layout::REQUIRED, layout::ALIGNMENT
            );
            const auto io_addr = v[0].buffer.addr + v[0].start_offset;
            io_offs[index] = dsv41::wo_input::frame_offset(
                window.base, window.bytes, io_addr, layout::IO_BYTES, layout::IO_BYTES, 1
            );
            placement[index] = {device, core, offset};
            frames[index] = reinterpret_cast<uint8_t *>(window.base + offset);
            std::memset(frames[index] + layout::EXCHANGE, 0, 64);
            v[2] = in.rotation[index];
            for (unsigned source = 0; source < 8; ++source) {
                const unsigned head_root = 2 * source + rank / 32;
                if (attention) {
                    const auto &root_view = in.fa[attention == 1 ? 0 : head_root];
                    const unsigned row = (attention == 1 ? 32 * head_root : 0) + rank % 32;
                    if (root_view.dtype != DataType::UINT8 || root_view.ndims != 1 || !root_view.is_contiguous ||
                        root_view.nbytes() != (attention == 1 ? 524288u : 32768u))
                        throw std::invalid_argument("WO FA byte record");
                    v[3 + source] = root_view.slice(0, 1024 * row, 1024 * (row + 1));
                } else {
                    v[3 + source] = v[0].slice(0, 1024 * source, 1024 * (source + 1));
                }
            }
            if (!attention) v[0] = v[0].slice(0, layout::CODES, layout::IO_BYTES);
            for (auto &view : v)
                view.manual_dep = true;
        }
    }

    void plan_rotation() {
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
                        const uint32_t stage_off =
                            placement[rs.relay_idx].offset + layout::EXCHANGE + layout::ROT_STAGE;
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
    }

    void plan_attention() {
        // Attention delivery: 1-hop external heads into relay's GATHERED (for 16 roots)
        // or REQUIRED (for single full source), then 64-rank wse::alltoallv to all 64 compute cores.
        if (attention == 16) {
            for (unsigned h = 0; h < 16; ++h) {
                const auto &t = in.fa[h];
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
            const auto &t = in.fa[0];
            if (t.nbytes() != 524288) throw std::invalid_argument("invalid WO full attention source");
            const unsigned sc = source_core(t);
            const uint32_t src_off = tensor_off(sc, t, 524288);
            const bool ext = core_to_idx[sc] < 0;
            const unsigned relay = ext ? 0u : static_cast<unsigned>(core_to_idx[sc]);
            uint32_t relay_src_off = src_off;
            if (ext) {
                if (views[relay][1].nbytes() < layout::REQUIRED + 524288)
                    throw std::invalid_argument(
                        "WO input attention==1 external source requires 524288 B landing space in compute core 0 "
                        "workspace"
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
                    attn_sends[relay].push_back(
                        {idx, relay_src_off + (h * 32u + row) * 1024u, dst_off, 1024u, notify_off}
                    );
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
    }

    void bind_blocks(wse::CollectiveGroup<Owners> &base_group) {
        for (unsigned index = 0; index < Owners; ++index) {
            headers[index].device = device;
            headers[index].local_core = cores[index];
            headers[index].ex_off = placement[index].offset + layout::EXCHANGE;
            base_group.local_rank = index;
            std::memcpy(frames[index] + layout::EXCHANGE + layout::ATTN_GROUP, &base_group, sizeof(base_group));
            std::memcpy(frames[index] + layout::EXCHANGE + layout::ROT_META, &headers[index], sizeof(headers[index]));
            const unsigned cohort = local_packets ? index / 16 : 0;
            auto &v = views[index];
            blocks[index].add_output(v[0]);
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
    }

    void bind_senders() {
        for (unsigned sc = 0; sc < 144; ++sc) {
            if (ext_sends[sc].empty()) continue;
            if (next_block >= blocks.size()) throw std::invalid_argument("too many WO Input blocks");
            auto &sender = blocks[next_block++];
            std::vector<Tensor> sources;
            for (const auto &send : ext_sends[sc]) {
                auto match = [&](const Tensor &t) {
                    return t.dtype == DataType::UINT8 && t.is_contiguous && t.ndims == 1 && t.nbytes() == send.bytes &&
                           source_core(t) == sc && tensor_off(sc, t, send.bytes) == send.src_off;
                };
                auto f = std::find_if(in.fa.begin(), in.fa.end(), match);
                if (f != in.fa.end()) sources.push_back(*f);
                else {
                    auto r = std::find_if(in.rotation.begin(), in.rotation.end(), match);
                    if (r == in.rotation.end()) throw std::invalid_argument("WO external sender source");
                    sources.push_back(*r);
                }
            }
            split_sources(sender, sender_views[sc], sources);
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
    }

    static unsigned source_core(const Tensor &source) {
        const auto address = source.buffer.addr + source.start_offset * get_element_size(source.dtype);
        for (unsigned candidate = 0; candidate < 144; ++candidate) {
            const auto source_window = rt_wse_local_sram(candidate);
            if (address >= source_window.base && address - source_window.base < source_window.bytes) return candidate;
        }
        throw std::invalid_argument("WO input source is outside local SRAM");
    }

    static uint32_t tensor_off(unsigned core, const Tensor &t, uint32_t bytes) {
        const auto win = rt_wse_local_sram(core);
        const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        return dsv41::wo_input::frame_offset(win.base, win.bytes, addr, bytes, bytes, 1);
    }

    void add_ext(unsigned src_core, ScalarSend send) {
        if (ext_sends[src_core].size() >= MaxExtSends)
            throw std::invalid_argument("WO input external sender exceeds CORE_MAX_SCALAR_ARGS scalar send capacity");
        ext_sends[src_core].push_back(send);
    }

    static void check_disjoint(
        const std::array<std::vector<wse::AllToAllVSend>, Owners> &lists, const std::array<uint32_t, Owners> &expected,
        const char *label
    ) {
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
    }
};

// Split the original DMA spans into disjoint input slots without changing the sends.
template <size_t N>
inline void split_sources(CoreTaskArgs &block, std::array<Tensor, N> &views, const std::vector<Tensor> &sources) {
    std::vector<Tensor> parts;
    for (const auto &source : sources) {
        if (!source.is_contiguous || source.dtype != DataType::UINT8 || !source.nbytes() || source.nbytes() % 64)
            throw std::invalid_argument("invalid sender byte source");
        uint32_t n = source.nbytes();
        auto t = source.reshape(&n, 1, true);
        const auto addr = t.buffer.addr + t.start_offset;
        bool repeated = false;
        for (const auto &p : parts) {
            auto other = p.buffer.addr + p.start_offset;
            if (addr == other && p.nbytes() == n) repeated = true;
            else if (addr < other + p.nbytes() && other < addr + n)
                throw std::invalid_argument("sender sources overlap");
        }
        if (!repeated) parts.push_back(t);
    }
    if (parts.empty() || parts.size() > N) throw std::invalid_argument("invalid sender source count");
    while (parts.size() < N) {
        auto it = std::max_element(parts.begin(), parts.end(), [](const Tensor &a, const Tensor &b) {
            return a.nbytes() < b.nbytes();
        });
        unsigned split = (it->nbytes() / 128) * 64;
        if (!split) throw std::invalid_argument("too few sender bytes");
        auto right = it->slice(0, split, it->nbytes(), 1, true);
        *it = it->slice(0, 0, split, 1, true);
        parts.insert(it + 1, right);
    }
    for (unsigned i = 0; i < N; ++i) {
        views[i] = parts[i];
        block.add_input(views[i]);
    }
}

}  // namespace stage
}  // namespace dsv41::wo_input
