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
#include <optional>
#include "orchestration_api.h"
#include "../../../../common/communication/indexer_exchange.h"
#include <cstring>
#include "layout.h"
#include <stdexcept>
#include <vector>

// ── Business Types ────────────────────

namespace dsv41::k {
using simpler::hbg::Tensor;
using Groups = std::function<void(uint32_t, const std::vector<wse::GroupEndpoint> &, bool)>;

inline constexpr unsigned Kernel = 132;
constexpr unsigned kernel_id(bool fused) { return fused ? 250 : Kernel; }

inline constexpr unsigned weight_bytes(unsigned o, unsigned transform = 0) {
    return o >= 8 ? 0 : o ? 16384 : 16640 + 32768 * (transform == 1);
}
inline constexpr unsigned workspace_bytes(unsigned o, unsigned rows = 4, unsigned transform = 0) {
    if (o >= 8) return 0;
    return rows == 8 ? (o ? 83360 : 101792 + 2048 * (transform != 0)) : (o ? 74896 : 83840);
}

struct Placement {
    unsigned device, core, offset;
};
inline uint32_t frame_offset(
    uint64_t window, uint64_t capacity, uint64_t address, uint64_t size, uint32_t required, uint32_t alignment
) {
    if (size < required || address < window || size > capacity || address - window > capacity - size ||
        address - window > UINT32_MAX - required || address % alignment || (address - window) % alignment)
        throw std::invalid_argument("invalid local cache frame");
    return address - window;
}

struct KeyInputs {
    std::array<Tensor, 8> x, split_k, split_s, combined_k, split_pages, combined_pages;
    Tensor sine, cosine, records, ht;
    unsigned transform = 0;
    unsigned key_kernel = Kernel;
};

inline uint64_t address(const Tensor &t, DataType type, unsigned bytes) {
    if (!t.is_contiguous || t.dtype != type || t.nbytes() != bytes) throw std::invalid_argument("invalid Full K field");
    return t.buffer.addr + t.start_offset * get_element_size(type);
}

template <size_t Rows>
inline void prepare_angles(KeyInputs &f, const std::array<Tensor, Rows> &rotation, const Tensor &budget) {
    static_assert(Rows == 4 || Rows == 8);
    constexpr unsigned width = Rows * 64;
    if (!budget.is_contiguous || budget.ndims != 1 || budget.dtype != DataType::FLOAT32 || budget.numel() < 2 * width)
        throw std::invalid_argument("short FP32 K angle workspace");
    f.sine = budget.slice(0, 0, width);
    f.cosine = budget.slice(0, width, 2 * width);
    auto *sine = reinterpret_cast<float *>(address(f.sine, DataType::FLOAT32, Rows * 256));
    auto *cosine = reinterpret_cast<float *>(address(f.cosine, DataType::FLOAT32, Rows * 256));
    for (unsigned r = 0; r < Rows; ++r) {
        const auto *cs = reinterpret_cast<const float *>(address(rotation[r], DataType::FLOAT32, 256));
        for (unsigned j = 0; j < 32; ++j) {
            const auto i = r * 64 + 2 * j;
            sine[i] = sine[i + 1] = cs[2 * j + 1];
            cosine[i] = cosine[i + 1] = cs[2 * j];
        }
    }
}

namespace stage {
struct KeyFrames {
    std::array<uint8_t *, 8> frame_ptrs{};
    std::array<uint32_t, 8> frame_offs{};
    std::array<Layout, 8> hdrs{};

    void install_collectives(
        unsigned device, uint32_t record_offset, unsigned rows, unsigned owner = 0,
        std::array<unsigned, 8> cores = {0, 1, 2, 3, 4, 5, 6, 7}, bool cache = true
    ) const;
};

inline uint32_t page_word(const Tensor &table, DataType dtype, unsigned pages, unsigned start);
}  // namespace stage

inline TaskId submit_pipeline(
    const Groups &, const ChipTaskArgs &, unsigned &, unsigned &, std::optional<TaskId>, bool shared = false
);
inline void submit_post(const ChipTaskArgs &, unsigned &, unsigned &);
inline std::vector<Tensor> delivery_targets(const ChipTaskArgs &args, unsigned first);

// ── Business Orchestration ────────────

// Exchanges deliver and publish indirect records. A resident latent needs no delivery.
inline void orchestrate(
    const Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar, bool pipeline,
    bool delivery = false, bool fixture = false, bool writeback = false
) {
    std::optional<TaskId> publication;
    std::vector<Tensor> produced;
    if (fixture) {
        if (delivery) {
            if (scalar + 7 > unsigned(args.scalar_count()) || args.scalar<unsigned>(scalar + 5) != 1)
                throw std::invalid_argument("expected one latent producer");
            const auto dst = tensor + args.scalar<unsigned>(scalar + 3) + args.scalar<unsigned>(scalar + 4);
            if (dst >= unsigned(args.tensor_count())) throw std::invalid_argument("missing latent destination");
            produced.push_back(args.tensor(dst).ref());
        }
        publication = indexer_exchange::submit(args, tensor, scalar);
    }
    if (!pipeline) {
        if (delivery || writeback) throw std::invalid_argument("invalid K delivery or publication");
        if (!fixture) submit_post(args, tensor, scalar);
        return;
    }
    const unsigned key_first = tensor, controls = scalar;
    if (delivery) {
        if (scalar + 10 > unsigned(args.scalar_count())) throw std::invalid_argument("invalid K delivery");
        unsigned next_tensor = tensor + 24 + 24 * args.scalar<unsigned>(scalar + 6), next_scalar = scalar + 10;
        std::vector<TaskId> sources;
        if (publication) sources.push_back(*publication);
        publication =
            indexer_exchange::submit(args, next_tensor, next_scalar, sources, produced, delivery_targets(args, tensor));
        tensor = next_tensor;
        scalar = next_scalar;
    }
    unsigned first = key_first, start = controls;
    const auto key = submit_pipeline(graph, args, first, start, publication);
    if (!delivery) {
        tensor = first;
        scalar = start;
    }
    if (writeback) {
        const unsigned owner = args.scalar<unsigned>(controls + 3);
        indexer_exchange::submit(args, tensor, scalar, {key}, {args.tensor(key_first + 3 * owner).ref()});
    }
}

// ── Field Decoding ────────────────────

inline std::vector<Tensor> delivery_targets(const ChipTaskArgs &args, unsigned first) {
    if (first + 24 > unsigned(args.tensor_count())) throw std::invalid_argument("short K operands");
    std::vector<Tensor> targets;
    for (unsigned rank = 0; rank < 8; ++rank) {
        unsigned slot = first + 3 * rank + 1;
        targets.push_back(args.tensor(slot).ref());
    }
    return targets;
}

template <class Row>
inline void bind_graph(KeyInputs &f, const Row &row) {
    for (unsigned core = 0; core < 8; ++core) {
        const auto storage = row("K.workspace", core);
        constexpr uint32_t tile[] = {128, 64};
        if (!storage.is_contiguous || storage.ndims != 1 || storage.dtype != DataType::BFLOAT16 ||
            storage.numel() < tile[0] * tile[1])
            throw std::invalid_argument("short BF16 K workspace");
        f.x[core] = storage.slice(0, 0, tile[0] * tile[1]).reshape(tile, 2);
        // The compressor overwrites the live prefix. K projects all 128 rows.
        const auto prefix = row.variant.c1() ? 8u : 4u;
        const auto base = address(f.x[core], DataType::BFLOAT16, 16384);
        const auto win = rt_wse_local_sram(core);
        frame_offset(win.base, win.bytes, base, storage.nbytes(), 16384, 128);
        std::memset(reinterpret_cast<void *>(base + prefix * 128), 0, (128 - prefix) * 128);
        if (row.variant.c1()) {
            f.split_k[core] = row("Cache.split_k", core);
            f.split_s[core] = row("Cache.split_s", core);
            f.combined_k[core] = row("Cache.combined_k", core);
        }
        f.split_pages[core] = row("Cache.split_pages", core);
        f.combined_pages[core] = row("Cache.combined_pages", core);
    }
}

// ── Leaf Tasks ────────────────────────

// K132 consumes the compressor's padded shards. Scan waits for all writes, including rank 7 after broadcast.
inline void submit_key(
    const Groups &graph, TaskId compressed, const KeyInputs &f, const std::array<Tensor, 8> &work,
    const std::array<Tensor, 8> &weights, unsigned start, unsigned rows = 4
) {
    constexpr unsigned group = 0;
    if ((rows != 4 && rows != 8) || start > 131072 - rows) throw std::invalid_argument("invalid Full K update");
    const auto device = rt_wse_device_id();
    const unsigned pages = (start + rows + 127) / 128;
    if (f.transform > 2 || (rows == 4 && f.transform)) throw std::invalid_argument("invalid K transform");
    // Explicit matrices are the exact BF16 request views supplied to both K and Post.
    if (f.transform == 2 && (f.ht.ndims != 2 || f.ht.shapes[0] != 128 || f.ht.shapes[1] != 128))
        throw std::invalid_argument("expected a BF16[128,128] K transform");
    const auto matrix = f.transform == 2 ? address(f.ht, DataType::BFLOAT16, 32768) : 0;
    if (matrix) {
        const auto win = rt_wse_local_sram(0);
        frame_offset(win.base, win.bytes, matrix, 32768, 32768, 64);
    }
    // Read the rank-7 seed before any frame header is overwritten, including on replay.
    uint32_t delay;
    std::memcpy(
        &delay, reinterpret_cast<const void *>(address(work[7], DataType::UINT8, workspace_bytes(7, rows))),
        sizeof(delay)
    );
    if (delay > 16777216) throw std::invalid_argument("invalid K publication delay");
    // Only C2 exposes a standalone owner record. C1 broadcasts from the end of the owner's frame.
    const auto records = rows == 4 ? address(f.records, DataType::UINT8, 272) :
                                     address(work[0], DataType::UINT8, workspace_bytes(0, rows, f.transform)) +
                                         workspace_bytes(0, rows, f.transform) - 544;
    const auto home = rt_wse_local_sram(0);
    const auto record_offset = k::frame_offset(home.base, home.bytes, records, rows * 68, rows * 68, 64);

    // All four PEs participate on each of the eight identity-mapped cores.
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 8; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, rank, pe});
    graph(group, members, true);
    std::array<CoreTaskArgs, 8> blocks;
    std::array<std::array<simpler::hbg::Tensor, 6>, 8> fields;
    stage::KeyFrames frames;
    auto &[frame_ptrs, frame_offs, hdrs] = frames;
    WseLaunchSpec launch;
    launch.group_ids = {group};
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 8; ++rank) {
        auto &b = blocks[rank];
        auto &v = fields[rank];

        v = {work[rank], f.x[rank], weights[rank], f.split_k[rank], f.split_s[rank], f.combined_k[rank]};
        const auto win = rt_wse_local_sram(rank);
        const auto addr = address(v[0], DataType::UINT8, workspace_bytes(rank, rows, f.transform));
        address(v[1], DataType::BFLOAT16, 16384);
        address(v[2], DataType::UINT8, weight_bytes(rank, f.transform));
        address(v[3], DataType::UINT8, pages * 8192);
        address(v[4], DataType::UINT8, pages * 512);
        address(v[5], DataType::UINT8, pages * 8704);
        frame_offs[rank] = k::frame_offset(win.base, win.bytes, addr, v[0].nbytes(), sizeof(Layout), 64);
        frame_ptrs[rank] = reinterpret_cast<uint8_t *>(addr);
        auto &layout = hdrs[rank];
        layout.delay = rank == 7 ? delay : 0;
        layout.partial = sizeof(Layout);
        layout.lanes = layout.partial + 65536;
        layout.comm = layout.lanes + LanesBytes + 64;
        if (rank) layout.records = layout.comm + rows * 2048;
        else {
            layout.rope = layout.comm + rows * 4096;
            if (rows == 8) {
                if (f.transform) layout.output = layout.rope + 2048;
                layout.records = layout.rope + 2048 + 2048 * (f.transform != 0);
            }
        }

        // Scan borrows the byte-typed split map.
        layout.split[0] = stage::page_word(f.split_pages[rank], DataType::UINT8, pages, start);
        layout.combined[0] = stage::page_word(f.combined_pages[rank], DataType::UINT32, pages, start);
        layout.split[1] = stage::page_word(f.split_pages[rank], DataType::UINT8, pages, start + rows - 1);
        layout.combined[1] = stage::page_word(f.combined_pages[rank], DataType::UINT32, pages, start + rows - 1);
        layout.first_row = start % 128;
        std::memcpy(frame_ptrs[rank], &layout, sizeof(Layout));

        // Only core zero receives the external RoPE and broadcast source addresses.
        b.add_inout(v[0]);
        b.add_input(v[1]);
        b.add_input(v[2]);
        for (unsigned i = 3; i < 6; ++i)
            b.add_inout(v[i]);
        b.add_scalar(
            rank, group, rows, f.transform ? 0u : 2u, rank ? 0 : address(f.sine, DataType::FLOAT32, rows * 256),
            rank ? 0 : address(f.cosine, DataType::FLOAT32, rows * 256), rank ? 0 : (f.transform ? matrix : records),
            delay
        );
        launch.placement.emplace_back(rank);
        launch.block_args.push_back(&b);
    }

    frames.install_collectives(device, record_offset, rows);

    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    invocation.launch_spec.set_require_sync_start(true);
    invocation.set_dependencies(&compressed, 1);
    rt_submit_wse_task(f.key_kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("cache submission failed");
}

namespace stage {
inline uint32_t page_word(const Tensor &table, DataType dtype, unsigned pages, unsigned start) {
    const auto base = address(table, dtype, pages * 4);
    if (base % alignof(uint32_t)) throw std::invalid_argument("unaligned K page table");
    const auto value = reinterpret_cast<const uint32_t *>(base)[start / 128];
    if (value >= pages) throw std::invalid_argument("invalid K page");
    return value;
}

inline void KeyFrames::install_collectives(
    unsigned device, uint32_t record_offset, unsigned rows, unsigned owner, std::array<unsigned, 8> cores, bool cache
) const {
    std::array<size_t, 8> order{};
    for (size_t lr = 0; lr < 8; ++lr)
        order[lr] = lr == 0 ? owner : (lr <= owner ? lr - 1 : lr);
    std::array<Placement, 8> ordered{};
    std::array<Table<8> *, 8> gather_dests{};
    std::array<Table<8> *, 8> bcast_dests{};
    bool need_init = false;
    for (size_t lr = 0; lr < 8; ++lr) {
        const size_t r = order[lr];
        ordered[lr] = {device, cores[r], frame_offs[r]};
        auto *tables = reinterpret_cast<CollectiveTables *>(frame_ptrs[r] + hdrs[r].lanes);
        if (!tables->ready[0]) {
            need_init = true;
            std::memset(frame_ptrs[r] + hdrs[r].lanes + LanesBytes, 0, 64);
            gather_dests[lr] = &tables->gather;
            bcast_dests[lr] = &tables->bcast;
        }
    }
    // Replay keeps ready tables. Missing ranks receive the complete ordered membership.
    if (need_init) {
        wse::CollectiveGroup<8> group{};
        std::array<wse::CollectiveBuffer, 8> gather_bufs{}, bcast_bufs{};
        const uint32_t payload = rows * 512u;
        const uint32_t bcast_bytes = rows * 68u;
        for (size_t lr = 0; lr < 8; ++lr) {
            const size_t r = order[lr];
            const auto &m = ordered[lr];
            const auto win = rt_wse_local_sram(m.core);
            group.members[lr] = {m.device, m.core};
            // Gather partials to core zero using the first notification range.
            const auto greq = wse::gather_requirements(8, lr, payload);
            const uint32_t src_off = m.offset + hdrs[r].partial;
            const uint32_t comm_off = m.offset + hdrs[r].comm;
            const uint32_t notify_off = m.offset + hdrs[r].lanes + LanesBytes;
            gather_bufs[lr] = {
                src_off,
                payload,
                lr == 0 ? comm_off : 0u,
                lr == 0 ? 8u * payload : 0u,
                lr == 0 ? 0u : comm_off,
                greq.scratch_bytes,
                greq.counter_count ? notify_off : 0u,
                greq.counter_count
            };
            if (!wse::detail::valid_buffers(gather_bufs[lr], win.bytes, false))
                throw std::invalid_argument("invalid K gather buffer");
            if (cache) {
                // Broadcast uses the second range and a distinct local receive slot on the owner.
                const auto breq = wse::broadcast_requirements(8, lr, bcast_bytes);
                const uint32_t rec_off = lr ? m.offset + hdrs[r].records : record_offset;
                bcast_bufs[lr] = {
                    lr == 0 ? rec_off : 0u,
                    lr == 0 ? bcast_bytes : 0u,
                    lr == 0 ? comm_off + 5u * payload : rec_off,
                    bcast_bytes,
                    0u,
                    0u,
                    breq.counter_count ? notify_off + 32u : 0u,
                    breq.counter_count
                };
                if (!wse::detail::valid_buffers(bcast_bufs[lr], win.bytes, false))
                    throw std::invalid_argument("invalid K broadcast buffer");
            }
        }
        for (size_t lr = 0; lr < 8; ++lr) {
            const size_t r = order[lr];
            if (!gather_dests[lr]) continue;
            group.local_rank = static_cast<uint32_t>(lr);
            gather_dests[lr]->group = group;
            gather_dests[lr]->buffers = gather_bufs;
            if (cache) {
                bcast_dests[lr]->group = group;
                bcast_dests[lr]->buffers = bcast_bufs;
            }
            reinterpret_cast<CollectiveTables *>(frame_ptrs[r] + hdrs[r].lanes)->ready[0] = 1;
        }
    }
}
}  // namespace stage

inline void submit_post(const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar) {
    if (tensor + 10 > args.tensor_count() || scalar + 2 > args.scalar_count())
        throw std::invalid_argument("short K post");
    const auto mode = args.scalar<unsigned>(scalar++), core = args.scalar<unsigned>(scalar++);
    if (mode > 1 || core >= 144) throw std::invalid_argument("invalid K post placement");
    CoreTaskArgs block, invocation;
    for (unsigned i = 0; i < 5; ++i)
        block.add_input(args.tensor(tensor++).ref());
    for (unsigned i = 5; i < 10; ++i)
        block.add_inout(args.tensor(tensor++).ref());
    block.add_scalar(mode);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    launch.placement.emplace_back(core);
    launch.block_args.push_back(&block);
    invocation.launch_spec.set_block_num(1);
    rt_submit_wse_task(0, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K post submission failed");
}

inline TaskId submit_pipeline(
    const Groups &graph, const ChipTaskArgs &args, unsigned &tensor, unsigned &scalar,
    std::optional<TaskId> publication, bool shared
) {
    if (scalar + 10 > args.scalar_count()) throw std::invalid_argument("short K pipeline");
    const auto first = scalar;
    scalar += 10;
    if (args.scalar<unsigned>(first) != 8) throw std::invalid_argument("invalid K members");
    const unsigned rows = args.scalar<unsigned>(first + 1), mode = args.scalar<unsigned>(first + 2),
                   owner = args.scalar<unsigned>(first + 3);
    const auto group = args.scalar<unsigned>(first + 4), kernel = args.scalar<unsigned>(first + 5),
               cache = args.scalar<unsigned>(first + 6);
    const auto delay = args.scalar<uint64_t>(first + 8);
    if (delay > 16777216 || (delay && !cache) || !rows || rows > 8 || owner >= 8 || mode > 2 || group >= 8 ||
        cache > 1 || args.scalar<uint64_t>(first + 7) > 131072 - rows ||
        tensor + 24 + (shared ? 0 : 24 * cache) > unsigned(args.tensor_count()) ||
        (cache && ((rows != 4 && rows != 8) || kernel != Kernel)))
        throw std::invalid_argument("invalid K pipeline placement or writeback");
    const auto device = rt_wse_device_id();
    auto core_at_rank = [&](unsigned rank) {
        unsigned core = (args.scalar<uint64_t>(first + 9) >> (rank * 8)) & 255;
        if (core >= 144) throw std::invalid_argument("invalid K core");
        return core;
    };
    std::vector<wse::GroupEndpoint> members;
    for (unsigned rank = 0; rank < 8; ++rank)
        for (unsigned pe = 0; pe < 4; ++pe)
            members.push_back({device, core_at_rank(rank), pe});
    graph(group, members, true);
    std::array<CoreTaskArgs, 8> blocks;
    std::array<std::array<simpler::hbg::Tensor, 3>, 8> fields;
    stage::KeyFrames frames;
    auto &[frame_ptrs, frame_offs, hdrs] = frames;
    WseLaunchSpec launch;
    launch.group_ids = {group};
    launch.thread_num = 4;
    for (unsigned rank = 0; rank < 8; ++rank) {
        auto &b = blocks[rank];
        auto &v = fields[rank];
        for (unsigned i = 0; i < 3; ++i) {
            v[i] = args.tensor(tensor + 3 * rank + i).ref();
        }
        if (v[0].dtype != DataType::UINT8 || v[1].dtype != DataType::BFLOAT16 || v[1].nbytes() != 16384)
            throw std::invalid_argument("invalid K workspace or padded input");
        const auto core = core_at_rank(rank);
        const auto win = rt_wse_local_sram(core);
        const uint64_t addr = v[0].buffer.addr + v[0].start_offset;
        frame_offs[rank] = frame_offset(win.base, win.bytes, addr, v[0].nbytes(), sizeof(Layout), 64);
        frame_ptrs[rank] = reinterpret_cast<uint8_t *>(addr);
        std::memcpy(&hdrs[rank], frame_ptrs[rank], sizeof(Layout));
        b.add_inout(v[0]);
        b.add_input(v[1]);
        address(v[2], DataType::UINT8, 16384 + (rank == owner ? 256 + (mode != 2 ? 32768 : 0) : 0));
        b.add_input(v[2]);
        b.add_scalar(rank, owner, rows, mode, device, group, cache);
        for (unsigned i = 0; i < 3; ++i) {
            uint64_t base = 0;
            if (cache) {
                const auto &target = args.tensor((shared ? 0 : tensor + 24) + 3 * rank + i).ref();
                constexpr unsigned widths[3] = {64, 4, 544};
                if (target.dtype != DataType::UINT8 || target.ndims != 2 || !target.shapes[0] ||
                    target.shapes[1] != widths[i])
                    throw std::invalid_argument("invalid K cache destination");
                base = target.buffer.addr + target.start_offset;
            }
            b.add_scalar(base);
        }
        b.add_scalar(delay);
        launch.placement.emplace_back(core);
        launch.block_args.push_back(&b);
    }
    std::array<unsigned, 8> cores;
    for (unsigned r = 0; r < 8; ++r)
        cores[r] = core_at_rank(r);
    frames.install_collectives(device, frame_offs[owner] + hdrs[owner].records, rows, owner, cores, cache);
    tensor += 24 + (shared ? 0 : 24 * cache);
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(8);
    invocation.launch_spec.set_require_sync_start(true);
    if (publication) invocation.set_dependencies(&*publication, 1);
    auto task = rt_submit_wse_task(kernel, invocation, launch);
    if (rt_is_fatal()) throw std::runtime_error("K pipeline submission failed");
    return task.task_id();
}
}  // namespace dsv41::k
