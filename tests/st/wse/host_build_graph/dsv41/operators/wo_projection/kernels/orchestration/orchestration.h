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
#include <array>
#include <cstddef>
#include "../../../wo_input/kernels/orchestration/orchestration.h"
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <wse/collective_group.h>
#include <wse/collective_requirements.h>

// ── Business Types ────────────────────

namespace dsv41::wo_projection {
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;
using Tasks = std::vector<TaskId>;

#include "layout.h"
namespace stage {
inline constexpr unsigned Slots = 80, Projections = 64;

struct OutputHeader {
    uint32_t send_count;
    wse::AllToAllVReceive recv;
    wse::CollectiveGroup<Slots> group;
};

struct Inputs {
    std::array<Tensor, Slots> arenas, attention;
    std::array<unsigned, Slots> cores, projection;
    unsigned kernel = 101;
    std::array<std::array<Tensor, 6>, Projections> fields;
    unsigned group, exchange;
};

// ── Field Decoding ────────────────────

// Both layer and resident producers store eight MX rows after the head prefix.
inline void bind_pack(std::array<Tensor, 6> &fields, const Tensor &record) {
    constexpr uint32_t codes[] = {8, 4096}, scales[] = {8, 128};
    fields[0] = record.slice(0, 8192, 40960).reshape(codes, 2, true);
    fields[1] = record.slice(0, 40960, 41984).reshape(scales, 2, true);
}

inline void bind_weights(std::array<Tensor, 6> &fields, const Tensor &record) {
    if (record.dtype != DataType::UINT8 || !record.is_contiguous || record.ndims != 1 ||
        record.nbytes() != layout::WEIGHT_BYTES)
        throw std::invalid_argument("WO weight record");
    constexpr uint32_t starts[] = {0, 524288, 540672, 1196032, layout::WEIGHT_BYTES};
    constexpr uint32_t shapes[][2] = {{4096, 128}, {128, 128}, {128, 5120}, {5120, 4}};
    for (unsigned i = 0; i < 4; ++i)
        fields[i + 2] = record.slice(0, starts[i], starts[i + 1]).reshape(shapes[i], 2, true);
}

// ── Leaf Tasks ────────────────────────

class ProjectionTask {
public:
    explicit ProjectionTask(const Inputs &inputs) :
        in(inputs),
        blocks(144),
        views(Slots),
        sender_views(144) {}

    TaskId submit(const Groups &graph, const Tasks &ready) {
        launch.thread_num = 4;
        launch.group_ids = {group};

        wse::CollectiveGroup<Slots> out_group{};

        // All destination offsets must be known before the first projection sends rows.
        bind_arenas(out_group);
        plan_transfers();
        validate_rows();

        // Projection and reduction owners precede send-only cores. Each uses eight tensors and eight scalars.
        bind_blocks(out_group);
        bind_senders();

        // Slot 101 runs the selected variant. HC waits on the complete reduction.
        graph(group, members, true);
        CoreTaskArgs invocation;
        invocation.launch_spec.set_block_num(launch.placement.size());
        invocation.launch_spec.set_require_sync_start(true);
        invocation.set_dependencies(ready.data(), ready.size());
        const auto result = rt_submit_wse_task(in.kernel, invocation, launch);
        if (rt_is_fatal()) throw std::runtime_error("tail submission failed");
        return result.task_id();
    }

private:
    const Inputs &in;
    const uint32_t device = rt_wse_device_id();
    const unsigned group = in.group, exchange = in.exchange;

    struct ScalarSend {
        uint32_t src_off, dst_off, notify_off, dst_core, bytes;
    };
    static constexpr unsigned MaxInSends = 2;

    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks;
    unsigned next_block = Slots;
    std::vector<std::array<Tensor, 6>> views;
    std::array<Tensor, Slots> arenas, attention = in.attention;
    std::vector<std::array<Tensor, 8>> sender_views;
    std::array<std::vector<Tensor>, 144> sender_sources;
    std::array<unsigned, Slots> cores{};
    std::array<unsigned, Slots> proj_by_slot{};
    std::array<uint64_t, Slots> ws{};
    std::array<uint32_t, Slots> ws_offs{};
    std::array<bool, 144> active{};
    std::array<std::vector<ScalarSend>, 144> in_sends;
    std::array<std::array<uint32_t, 2>, Slots> in_src_cores{};
    std::array<uint32_t, Slots> in_src_counts{};
    std::array<uint32_t, Slots> in_expected{};
    std::array<std::vector<wse::AllToAllVSend>, Slots> out_sends;
    std::array<uint32_t, Slots> out_expected{};

    WseLaunchSpec launch;

    void bind_arenas(wse::CollectiveGroup<Slots> &out_group) {
        for (unsigned i = 0; i < Slots; ++i) {
            const unsigned core = in.cores[i];
            if (core >= 144 || active[core]) throw std::invalid_argument("duplicate WO projection Core");
            cores[i] = core;
            active[core] = true;
            out_group.members[i] = {device, core};
            const auto &v = in.arenas[i];
            if (v.dtype != DataType::UINT8 || v.ndims != 1 || !v.is_contiguous || v.nbytes() < layout::Workspace)
                throw std::invalid_argument("missing WO workspace");
            ws[i] = v.buffer.addr + v.start_offset + v.nbytes() - layout::Workspace;
            const auto win = rt_wse_local_sram(core);
            auto &out = attention[i];
            if (!out.is_contiguous || out.nbytes() != 1024 ||
                (out.dtype != DataType::BFLOAT16 && out.dtype != DataType::UINT8))
                throw std::invalid_argument("WO attention output");
            auto out_addr = out.buffer.addr + out.start_offset * get_element_size(out.dtype);
            const auto start = v.buffer.addr + v.start_offset;
            dsv41::wo_input::frame_offset(win.base, win.bytes, start, v.nbytes(), v.nbytes(), 64);
            dsv41::wo_input::frame_offset(win.base, win.bytes, out_addr, 1024, 1024, 64);
            if (out_addr < start + v.nbytes() && start < out_addr + 1024)
                throw std::invalid_argument("WO attention overlaps arena");
            out.manual_dep = true;
            ws_offs[i] =
                dsv41::wo_input::frame_offset(win.base, win.bytes, ws[i], layout::Workspace, layout::Workspace, 64);
            std::memset(reinterpret_cast<void *>(ws[i] + layout::InputPlan), 0, 64);
            std::memset(reinterpret_cast<void *>(ws[i] + layout::OutputPlan), 0, 64);
        }
    }

    void plan_transfers() {
        unsigned selected = 0;
        uint64_t shards = 0;
        for (unsigned slot = 0; slot < Slots; ++slot) {
            const unsigned core = cores[slot];
            for (unsigned pe = 0; pe < 4; ++pe)
                members.push_back({device, core, pe});
            arenas[slot] = in.arenas[slot];

            arenas[slot].manual_dep = true;
            const auto base = arenas[slot].buffer.addr + arenas[slot].start_offset;
            const auto win = rt_wse_local_sram(core);
            auto &view = views[slot];
            view[0] = arenas[slot];
            unsigned projection = Projections;
            if (in.projection[slot] != Projections) {
                projection = in.projection[slot];
                if (projection >= Projections || (shards & (1ull << projection)))
                    throw std::invalid_argument("invalid or duplicate WO projection shard");
                shards |= 1ull << projection;
                for (unsigned field = 0; field < 6; ++field)
                    view[field] = in.fields[selected][field];
                // Codes and scales arrive from one source and share the input byte counter.
                const uint32_t notify_off = ws_offs[slot] + layout::InputPlan;
                for (unsigned j = 0; j < 2; ++j) {
                    const auto &v = view[j];
                    const uint32_t bytes = j ? 1024u : 32768u;
                    if (v.nbytes() != bytes) throw std::invalid_argument("invalid WO input");
                    const unsigned sc = source_core(v);
                    if (sc == core) continue;
                    const auto src_win = rt_wse_local_sram(sc);
                    const auto addr = v.buffer.addr + v.start_offset * get_element_size(v.dtype);
                    const uint32_t src_off =
                        dsv41::wo_input::frame_offset(src_win.base, src_win.bytes, addr, bytes, bytes, 1);
                    const uint32_t dst_off = dsv41::wo_input::frame_offset(
                        win.base, win.bytes, base + layout::PartialBytes + 32768u * j, bytes, bytes, 1
                    );
                    if (in_sends[sc].size() >= MaxInSends)
                        throw std::invalid_argument("WO input sender exceeds scalar send capacity");
                    sender_sources[sc].push_back(v);
                    in_sends[sc].push_back({src_off, dst_off, notify_off, core, bytes});
                    in_expected[slot] += bytes;
                    bool seen_sc = false;
                    for (uint32_t k = 0; k < in_src_counts[slot]; ++k)
                        seen_sc |= in_src_cores[slot][k] == sc;
                    if (!seen_sc) {
                        if (in_src_counts[slot] >= 1)
                            throw std::invalid_argument(
                                "WO projection expects codes and scales on the same source Core"
                            );
                        in_src_cores[slot][in_src_counts[slot]++] = sc;
                    }
                }
                // Each destination receives eight separate 256-byte rows in projection order.
                const uint32_t partial_off =
                    dsv41::wo_input::frame_offset(win.base, win.bytes, base, 8 * Slots * 256, 8 * Slots * 256, 1);
                for (unsigned dst = 0; dst < Slots; ++dst) {
                    for (unsigned row = 0; row < 8; ++row) {
                        const uint32_t src_off = partial_off + 256u * (row * Slots + dst);
                        const uint32_t dst_off = ws_offs[dst] + layout::Rows + 256u * (8u * projection + row);
                        const uint32_t notify_off_dst = ws_offs[dst] + layout::OutputPlan;
                        out_sends[slot].push_back({dst, src_off, dst_off, 256u, notify_off_dst});
                        if (dst != slot) out_expected[dst] += 256u;
                    }
                }
                ++selected;
            }
            proj_by_slot[slot] = projection;
            const auto size = arenas[slot].nbytes() - layout::Workspace;
            if (projection == Projections ?
                    size != 0 :
                    size != layout::PartialBytes && (!exchange || size != layout::PartialBytes + layout::ACTIVATION))
                throw std::invalid_argument("WO frame differs from projection role");
        }
    }

    void validate_rows() {
        struct Range {
            uint32_t begin, end;
        };
        std::array<std::vector<Range>, Slots> writes;
        std::array<uint64_t, Slots> received{};
        for (unsigned s = 0; s < Slots; ++s) {
            for (const auto &e : out_sends[s]) {
                const Range r{e.dst_offset, e.dst_offset + e.bytes};
                const uint32_t notify = ws_offs[e.dst_rank] + layout::OutputPlan;
                if (r.begin < notify + 8u && notify < r.end)
                    throw std::invalid_argument("WO partial write overlaps notification slot");
                for (const auto &prev : writes[e.dst_rank]) {
                    if (r.begin < prev.end && prev.begin < r.end)
                        throw std::invalid_argument("WO partial write interval overlap across senders");
                }
                writes[e.dst_rank].push_back(r);
                if (e.dst_rank != s) received[e.dst_rank] += e.bytes;
            }
        }
        for (unsigned d = 0; d < Slots; ++d) {
            if (received[d] != out_expected[d]) throw std::invalid_argument("WO partial incoming byte count mismatch");
        }
    }

    void bind_blocks(wse::CollectiveGroup<Slots> &out_group) {
        for (unsigned slot = 0; slot < Slots; ++slot) {
            const unsigned core = cores[slot];
            const unsigned projection = proj_by_slot[slot];
            // Write compact 80-rank OutputHeader + sends at ws[slot] + OutputPlan + 64.
            OutputHeader hdr{};
            hdr.send_count = static_cast<uint32_t>(out_sends[slot].size());
            hdr.recv = {ws_offs[slot] + layout::OutputPlan, out_expected[slot]};
            hdr.group = out_group;
            hdr.group.local_rank = slot;
            constexpr uint32_t OutPlanCap = layout::Rows - layout::OutputPlan - 64;
            const size_t needed = sizeof(hdr) + out_sends[slot].size() * sizeof(wse::AllToAllVSend);
            if (needed > OutPlanCap) throw std::invalid_argument("WO output plan exceeds capacity");
            auto *plan_dst = reinterpret_cast<uint8_t *>(ws[slot] + layout::OutputPlan + 64);
            std::memcpy(plan_dst, &hdr, sizeof(hdr));
            if (!out_sends[slot].empty()) {
                std::memcpy(
                    plan_dst + sizeof(hdr), out_sends[slot].data(), out_sends[slot].size() * sizeof(wse::AllToAllVSend)
                );
            }
            // Save input source count and cores for contract-compliant 2-rank receive calls.
            auto *in_meta = reinterpret_cast<uint32_t *>(ws[slot] + layout::InputPlan + 16);
            in_meta[0] = in_expected[slot];
            in_meta[1] = in_src_counts[slot];
            in_meta[2] = in_src_cores[slot][0];
            in_meta[3] = in_src_cores[slot][1];
            in_meta[4] = ws_offs[slot] + layout::InputPlan;
            in_meta[5] = core;

            auto &view = views[slot];
            auto &block = blocks[slot];
            if (projection < Projections) {
                block.add_inout(arenas[slot]);
                for (auto &source : view) {
                    source.manual_dep = true;
                    block.add_input(source);
                }
            } else {
                if (hdr.send_count || out_expected[slot] != 64 * 8 * 256)
                    throw std::invalid_argument("incomplete WO reduction rows");
                constexpr unsigned header = layout::OutputPlan + 64;
                constexpr unsigned group_start = header + offsetof(OutputHeader, group);
                const auto &comm = in.arenas[slot];
                arenas[slot] = comm.slice(0, 0, header, 1, true);
                view[0] = comm.slice(0, header, group_start, 1, true);
                view[1] = comm.slice(0, group_start, header + sizeof(OutputHeader), 1, true);
                block.add_inout(arenas[slot]);
                block.add_input(view[0], view[1]);
                for (unsigned k = 0; k < 4; ++k) {
                    view[2 + k] = comm.slice(0, layout::Rows + 32768 * k, layout::Rows + 32768 * (k + 1), 1, true);
                    block.add_output(view[2 + k]);
                }
            }
            block.add_output(attention[slot]);
            const unsigned send_count = static_cast<unsigned>(in_sends[core].size());
            block.add_scalar(
                slot, projection, group,
                uint64_t(exchange | (send_count << 8)) | (uint64_t(core & 0xffu) << 16) | (uint64_t(device) << 32)
            );
            pack_in_sends(block, core);
            launch.placement.emplace_back(core);
            launch.block_args.push_back(&block);
        }
    }

    void bind_senders() {
        for (unsigned sc = 0; sc < 144; ++sc) {
            if (active[sc] || in_sends[sc].empty()) continue;
            if (next_block >= blocks.size()) throw std::invalid_argument("too many WO blocks");
            auto &sender = blocks[next_block++];
            if (attention[0].dtype != DataType::UINT8) throw std::invalid_argument("WO sender requires byte outputs");
            wo_input::stage::split_sources(sender, sender_views[sc], sender_sources[sc]);
            const unsigned send_count = static_cast<unsigned>(in_sends[sc].size());
            sender.add_scalar(
                Slots, Projections, group,
                uint64_t(exchange | (send_count << 8)) | (uint64_t(sc & 0xffu) << 16) | (uint64_t(device) << 32)
            );
            pack_in_sends(sender, sc);
            launch.placement.emplace_back(sc);
            launch.block_args.push_back(&sender);
        }
    }

    static unsigned source_core(const Tensor &t) {
        const auto addr = t.buffer.addr + t.start_offset * get_element_size(t.dtype);
        for (unsigned c = 0; c < 144; ++c) {
            const auto win = rt_wse_local_sram(c);
            if (addr >= win.base && addr - win.base < win.bytes) return c;
        }
        throw std::invalid_argument("WO projection input outside local SRAM");
    }

    void pack_in_sends(CoreTaskArgs &block, unsigned core) {
        const auto &sends = in_sends[core];
        for (unsigned i = 0; i < MaxInSends; ++i) {
            if (i < sends.size()) {
                const auto &s = sends[i];
                block.add_scalar(
                    uint64_t(s.src_off) | (uint64_t(s.dst_off) << 32),
                    uint64_t(s.notify_off) | (uint64_t(s.dst_core) << 32) | (uint64_t(s.bytes) << 40)
                );
            } else {
                block.add_scalar(0ull, 0ull);
            }
        }
    }
};

}  // namespace stage
}  // namespace dsv41::wo_projection
