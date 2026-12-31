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
#include "layout.h"
#include <functional>
#include <algorithm>
#include "orchestration_api.h"
#include <array>
#include <cstring>
#include <vector>

namespace dsv41::engram {

// ── Business Types ────────────────────

using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

struct Fields {
    std::array<Tensor, LayerOwners> x, y, models, workspace, mask;
    std::array<std::array<Tensor, 4>, 6> lookup;
    unsigned group;
    unsigned observe = 0;
    std::array<unsigned, 80> cores = [] {
        std::array<unsigned, 80> c{};
        for (unsigned r = 0; r < 80; ++r)
            c[r] = 36 * (r % 4) + r / 4;
        return c;
    }();
};

// ── Field Decoding ────────────────────

// The layer supplies the first mask slot. Only the 80 masks and six four-core columns belong to K104.
inline void decode_fields(Fields &fields, const ChipTaskArgs &root, unsigned first) {
    for (auto &mask : fields.mask)
        mask = root.tensor(first++).ref();
    for (auto &column : fields.lookup)
        for (auto &field : column)
            field = root.tensor(first++).ref();
}

template <class Row>
inline void bind_graph(Fields &f, const Row &row) {
    f.group = 3;
    for (unsigned r = 0; r < 80; ++r) {
        const unsigned c = 36 * (r % 4) + r / 4;
        f.models[r] = row.model("engram", c);
        const auto storage = row.workspace("engram", c);
        const auto size = workspace_bytes(30 * (r % 4) + r / 4);
        if (size > storage.nbytes()) throw std::invalid_argument("short Engram workspace");
        f.workspace[r] = storage.slice(0, 0, size);
        f.mask[r] = row("Engram.image_mask", c);
        if (r >= 4) continue;
        auto &table = f.lookup;
        table[0][r] = row("Engram.windows", c);
        table[1][r] = row("Engram.multipliers", c);
        table[2][r] = row("Engram.buckets", c);
        table[5][r] = row("Engram.table_ids", c);
        const auto &buckets = table[2][r];
        const auto &ids = table[5][r];
        if (storage.nbytes() < size + 100 || buckets.dtype != DataType::UINT8 || buckets.nbytes() != 96 ||
            ids.dtype != DataType::UINT8 || ids.nbytes() != 192)
            throw std::invalid_argument("invalid Engram lookup grant");
        table[3][r] = storage.slice(0, size, size + 96);
        table[4][r] = storage.slice(0, size + 96, size + 100);
        const auto *widths = reinterpret_cast<const int32_t *>(buckets.buffer.addr + buckets.start_offset);
        auto *base = reinterpret_cast<uint8_t *>(storage.buffer.addr + storage.start_offset + size);
        uint64_t total = 0;
        for (unsigned i = 0; i < 24; ++i) {
            if (widths[i] <= 0 || total + widths[i] > (1ull << 31))
                throw std::invalid_argument("invalid Engram bucket sizes");
            const auto offset = static_cast<int32_t>(total);
            std::memcpy(base + 4 * i, &offset, sizeof(offset));
            total += widths[i];
        }
        const uint32_t count = ids.nbytes() / sizeof(int32_t);
        std::memcpy(base + 96, &count, sizeof(count));
    }
}

// ── Leaf Tasks ────────────────────────

struct Placement {
    uint32_t device, core, offset;
};

struct CollectiveTables {
    std::array<Placement, LayerOwners> places{};
    std::array<layout::Directory *, LayerOwners> directories{};
    std::array<uint32_t, 4> lookup_offsets{};
    bool initialize = false;

    void publish(bool observe) const;
};

template <class Window>
inline uint32_t
checked_offset(const Window &window, const Tensor &view, unsigned bytes, DataType dtype, unsigned alignment = 64);

// Only the four lookup ranks consume scalar hash inputs. Other ranks read MX panels in the same slots.
constexpr unsigned field_alignment(unsigned rank, unsigned slot) {
    if (rank >= 4 || slot < 5 || slot > 10) return 64;
    return slot == 6 ? alignof(uint64_t) : alignof(uint32_t);
}

// In a layer, K201 reads the y shards written by K104. K234 reads the same shards as the residual.
inline void orchestrate(const Groups &graph, const Fields &fields) {
    const auto device = rt_wse_device_id();
    const unsigned group = fields.group;
    if (group >= WSE_GROUP_COUNT) throw std::invalid_argument("Invalid Engram group");
    const unsigned observe = fields.observe;
    if (observe > 1 || (fields.x[0].dtype != DataType::BFLOAT16 && fields.x[0].dtype != DataType::UINT8))
        throw std::invalid_argument("invalid lookup variant");
    std::array<bool, 144> seen{};
    std::vector<wse::GroupEndpoint> members;
    std::vector<CoreTaskArgs> blocks(LayerOwners);
    std::vector<std::array<Tensor, 12>> views(LayerOwners);
    CollectiveTables tables;
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.group_ids = {group};
    for (unsigned rank = 0; rank < LayerOwners; ++rank) {
        // The rank interleaves four regions. Each region contributes its first 20 cores and all four PEs.
        const unsigned owner = 30 * (rank % 4) + rank / 4;
        const unsigned core = fields.cores[rank];
        if (core >= 144 || seen[core]) throw std::invalid_argument("invalid Engram core");
        seen[core] = true;
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core, pe});

        // Work and directory share the layer workspace. Only T1 uses BF16 element offsets.
        auto &v = views[rank];
        const auto window = rt_wse_local_sram(core);
        const auto &work = fields.workspace[rank];
        const auto &model = fields.models[rank];
        const unsigned extra = observe ? (rank == 0 ? 56576 : 5120) : 0;
        const auto offset = checked_offset(window, work, workspace_bytes(owner) + extra, DataType::UINT8);
        checked_offset(window, model, weight_bytes(owner), DataType::UINT8);
        v[0] = work.slice(0, 0, work_bytes(rank) + extra);
        v[1] = fields.x[rank];
        v[2] = work.slice(0, directory_offset(rank) + extra, workspace_bytes(owner) + extra);
        v[3] = fields.y[rank];
        v[4] = fields.mask[rank];
        std::array<unsigned, 12> sizes{
            work_bytes(rank) + extra, 4096, layout::DirectoryBytes, 4096, 8, 32, 32, 96, 96, 4, 192,
            weight_bytes(owner)
        };

        // T5..T10 carry hash inputs on lookup cores and six groups of eight code panels elsewhere.
        // T11 supplies the full lookup model or only the scales and Gate weights.
        if (rank < 4) {
            v[11] = model;
            tables.lookup_offsets[rank] = offset + layout::Packet + 50688;
            for (unsigned i = 0; i < 6; ++i)
                v[5 + i] = fields.lookup[i][rank];
        } else {
            for (unsigned i = 0; i < 6; ++i) {
                v[5 + i] = model.slice(0, i * PanelGroupBytes, (i + 1) * PanelGroupBytes);
                sizes[5 + i] = PanelGroupBytes;
            }
            v[11] = model.slice(0, ScaleOffset, TableOffset);
            sizes[11] = TableOffset - ScaleOffset;
        }

        // K104 consumes the previous Combine shard and writes the HC input prefix.
        std::array<unsigned, 12> offsets{};
        for (unsigned i = 0; i < v.size(); ++i) {
            offsets[i] = checked_offset(
                window, v[i], sizes[i], i == 1 ? fields.x[0].dtype : DataType::UINT8, field_alignment(rank, i)
            );
            for (unsigned j = 0; j < i; ++j)
                if (offsets[i] < offsets[j] + sizes[j] && offsets[j] < offsets[i] + sizes[i])
                    throw std::invalid_argument("Overlapping Engram fields");
        }

        // Every member contributes its SRAM offsets, even when its own directory is ready.
        tables.places[rank] = {device, core, offset};
        const auto directory = offsets[2];
        const auto arena = window.base + offset;
        auto *table = reinterpret_cast<layout::Directory *>(window.base + directory);
        if (!table->ready[0]) {
            tables.directories[rank] = table;
            std::memset(reinterpret_cast<uint8_t *>(arena) + layout::Notify, 0, layout::NotifyBytes);
            tables.initialize = true;
        }

        // Tensor storage and block arguments stay live through the synchronous-start submission.
        auto &block = blocks[rank];
        block.add_inout(v[0]);
        block.add_input(v[1], v[2]);
        block.add_inout(v[3]);
        for (unsigned i = 4; i < v.size(); ++i)
            block.add_input(v[i]);
        block.add_scalar(group, rank, observe);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&block);
    }
    graph(group, members, true);

    // The group covers all 320 PEs. Only fresh directories need notification initialization and publication.
    if (tables.initialize) tables.publish(observe);

    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(blocks.size());
    invocation.launch_spec.set_require_sync_start(true);
    rt_submit_wse_task(104, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("failed to submit engram task");
}

template <class Window>
inline uint32_t
checked_offset(const Window &window, const Tensor &view, unsigned bytes, DataType dtype, unsigned alignment) {
    const auto address = view.buffer.addr + view.start_offset * get_element_size(dtype);
    if (address < view.buffer.addr || !view.is_contiguous || view.dtype != dtype ||
        view.address_space != decltype(view.address_space)::DEVICE || view.nbytes() != bytes || address < window.base ||
        bytes > window.bytes || address - window.base > window.bytes - bytes ||
        address - window.base > UINT32_MAX - bytes || !alignment || address % alignment ||
        (address - window.base) % alignment)
        throw std::invalid_argument("Invalid Engram field extent, type or placement");
    return static_cast<uint32_t>(address - window.base);
}

template <size_t N, class BufferFn>
inline void write_engram_table(
    const std::array<Placement, N> &places, const std::array<layout::Table<N> *, N> &dests, BufferFn buffer_at
) {
    wse::CollectiveGroup<N> group{};
    std::array<wse::CollectiveBuffer, N> bufs{};
    for (size_t r = 0; r < N; ++r) {
        group.members[r] = {places[r].device, places[r].core};
        bufs[r] = buffer_at(r, places[r]);
        const auto win = rt_wse_local_sram(places[r].core);
        if (!wse::detail::valid_buffers(bufs[r], win.bytes, false))
            throw std::invalid_argument("invalid Engram collective buffer");
    }
    for (size_t r = 0; r < N; ++r) {
        if (!dests[r]) continue;
        group.local_rank = static_cast<uint32_t>(r);
        dests[r]->group = group;
        dests[r]->buffers = bufs;
    }
}

inline void CollectiveTables::publish(bool observe) const {
    // PE 0 reduces four streams of 24 doubles across 80 ranks. Counters start at Notify + 64.
    std::array<layout::Table<80> *, 80> stat_dests{};
    for (unsigned r = 0; r < 80; ++r) {
        if (directories[r]) stat_dests[r] = &directories[r]->statistics;
    }
    write_engram_table<80>(places, stat_dests, [](size_t, const Placement &m) {
        return wse::CollectiveBuffer{m.offset + layout::StatsF64Src,     layout::StatsF64Bytes,
                                     m.offset + layout::StatsF64Dst,     layout::StatsF64Bytes,
                                     m.offset + layout::StatsF64Scratch, layout::StatsReq.scratch_bytes,
                                     m.offset + layout::Notify + 64u,    layout::StatsReq.counter_count};
    });
    // Ranks 0..3 gather 12672 bytes each into a separate 50688-byte source for broadcast.
    std::array<Placement, 4> lookup_places{};
    std::array<layout::Table<4> *, 4> ag_dests{};
    for (unsigned r = 0; r < 4; ++r) {
        lookup_places[r] = places[r];
        if (directories[r]) {
            ag_dests[r] = &directories[r]->pkt_ag;
        }
    }
    write_engram_table<4>(lookup_places, ag_dests, [&](size_t r, const Placement &m) {
        const auto req = wse::allgather_requirements(4, r, 12672);
        return wse::CollectiveBuffer{
            m.offset + layout::PacketSrc,
            12672u,
            lookup_offsets[r],
            50688u,
            0u,
            0u,
            req.counter_count ? m.offset + layout::Notify : 0u,
            req.counter_count
        };
    });
    if (observe) {
        std::array<layout::Table<4> *, 4> rows_dests{};
        for (unsigned i = 0; i < 4; ++i)
            if (directories[i]) rows_dests[i] = &directories[i]->rows_gather;
        write_engram_table<4>(lookup_places, rows_dests, [&](size_t r, const Placement &m) {
            const auto req = wse::gather_requirements(4, r, 192);
            return wse::CollectiveBuffer{
                m.offset + layout::RowSrc,
                192u,
                r == 0 ? m.offset + layout::Rows : 0u,
                r == 0 ? 768u : 0u,
                req.scratch_bytes ? lookup_offsets[r] + 50688u : 0u,
                req.scratch_bytes,
                req.counter_count ? m.offset + layout::Notify + 40u : 0u,
                req.counter_count
            };
        });
    }
    // Root k broadcasts to ranks k + 4i. Nonroots use counters at Notify + 32.
    for (unsigned root = 0; root < 4; ++root) {
        std::array<Placement, 20> group_places{};
        std::array<layout::Table<20> *, 20> dests{};
        for (unsigned i = 0; i < 20; ++i) {
            const unsigned r = 4 * i + root;
            group_places[i] = places[r];
            if (directories[r]) dests[i] = &directories[r]->pkt_bcast;
        }
        write_engram_table<20>(group_places, dests, [&](size_t r, const Placement &m) {
            const auto req = wse::broadcast_requirements(20, r, 50688);
            return wse::CollectiveBuffer{
                r ? 0u : lookup_offsets[root],
                r ? 0u : 50688u,
                m.offset + layout::Packet,
                50688u,
                0,
                0,
                r ? m.offset + layout::Notify + 32u : 0u,
                req.counter_count
            };
        });
    }
    // Publish only after all three protocols have valid offsets for every member.
    for (auto *table : directories)
        if (table) table->ready[0] = 1;
}
}  // namespace dsv41::engram
