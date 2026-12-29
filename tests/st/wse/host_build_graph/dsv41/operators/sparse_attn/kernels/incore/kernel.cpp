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

#include "../../../../common/linx_core_context.h"
#include <wse/pipe_sync.h>
#include "../../../../common/peer.h"
#include "../../../../common/sparse_attn/kernel.cpp"
#include "../orchestration/layout.h"
#include "tensor.h"

namespace {
uint64_t sparse_bytes(int64_t value) { return reinterpret_cast<const Tensor *>(value)->nbytes(); }

template <class T>
T *sparse_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}

uint8_t *local_range(const peer::Endpoint &view, uint32_t local_core, uint64_t offset, uint64_t bytes) {
    if (!view.sram_visible || !view.sram || view.published || view.core_id != local_core || offset > view.extent ||
        bytes > view.extent - offset || view.sram > UINT64_MAX - offset || view.sram + offset > UINT64_MAX - bytes)
        __builtin_trap();
    return reinterpret_cast<uint8_t *>(view.sram + offset);
}

enum class IdSource : uint64_t { Segment, TokenRoot, LocalHeader };

unsigned lane_count(unsigned total, unsigned first) {
    if (total <= first) return 0;
    return total - first < 128 ? total - first : 128;
}

// Each compressed segment has one home-GM reader and two local decoders.
unsigned deliver_cache(
    int64_t *args, const uint64_t *meta, const sparse_attn_layout::PairExchange &pair_ex, uint8_t *local,
    uint8_t *temporary, unsigned lane, unsigned pe, uint32_t local_core, const wse::BlockGroup &block
) {
    const unsigned capacity = meta[5];
    const uint64_t role = meta[6];
    const unsigned first = (role >> 8) & 1023;
    const unsigned visible = role >> 18;
    const unsigned selected = visible > 512 ? 512 : visible;
    const bool reuse = meta[2] == 1;
    const auto form = static_cast<IdSource>(meta[7]);
    const bool primary = role & 4, local_ids = role & 128;
    if (!lane || first != 128 * (lane - 1) || capacity != lane_count(selected, first) ||
        visible > (reuse ? 512u : 65536u) || meta[5] != capacity || sparse_bytes(args[8]) != (primary ? 80 : 1))
        __builtin_trap();
    if (!capacity) {
        if (primary) __builtin_trap();
        return 0;
    }
    auto pair = wse::init_group(args, static_cast<unsigned>(args[sparse_attn_layout::FIELDS + 1]) >> 8);
    pipe_sync();
    pair.sync();
    const auto *table = primary ? sparse_tensor<peer::Endpoint>(args[8]) : nullptr;
    if (primary) {
        const auto expected = reuse ? (form == IdSource::Segment ? 4 * capacity : 2052u) : 4 * (1 + selected);
        const bool local_source = table[0].device_id == table[1].device_id && table[0].core_id == local_core;
        if (table[0].extent != expected || table[1].extent != 320 * capacity ||
            (!reuse && meta[3] != (visible + 127) / 128) || sparse_bytes(args[10]) != 4 * meta[3] || !meta[3] ||
            meta[4] > UINT64_MAX / 320 || sparse_bytes(args[5]) != meta[4] * 320 || local_ids != local_source ||
            table[1].core_id == local_core)
            __builtin_trap();
    }
    unsigned length = capacity;
    const bool dynamic = reuse && form == IdSource::LocalHeader;
    if (dynamic) {
        if (!local_ids || sparse_tensor<uint8_t>(args[9]) != local + 320 * capacity) __builtin_trap();
        const auto *header = primary ? reinterpret_cast<const uint32_t *>(local_range(table[0], local_core, 0, 4)) :
                                       sparse_tensor<uint32_t>(args[6]);
        if (header[0] > selected) __builtin_trap();
        length = lane_count(header[0], first);
        // All four PEs use this same scalar after the paired completion barrier.
        if (!pe) *reinterpret_cast<uint32_t *>(local + 320 * capacity) = length;
    }
    if (primary && length) {
        const bool root_count = reuse && form == IdSource::TokenRoot && !first;
        const unsigned skip = root_count ? 1 : 0;
        const auto offset = reuse && form == IdSource::Segment ? 0 : 4 * (first + 1 - skip);
        const auto bytes = 4 * (length + skip);
        const uint32_t *indices =
            local_ids ? reinterpret_cast<const uint32_t *>(local_range(table[0], local_core, offset, bytes)) :
                        reinterpret_cast<const uint32_t *>(temporary);
        if (root_count && indices[0] != selected) __builtin_trap();
        indices += skip;
        const auto *pages = sparse_tensor<uint32_t>(args[10]);
        const auto *pool = sparse_tensor<uint8_t>(args[5]);
        for (unsigned j = length < 4 ? 0 : pe; j < length; j += length < 4 ? 1 : 4) {
            const uint32_t id = indices[j];
            if ((!reuse && id >= visible) || id / 128 >= meta[3]) __builtin_trap();
            const uint64_t source = uint64_t(pages[id / 128]) * 128 + id % 128;
            if (source >= meta[4]) __builtin_trap();
            const uint64_t dst_off = uint64_t(j) * 320;
            const uint64_t first_b = length < 4 ? 320ull * pe / 4 : 0;
            const uint64_t end_b = length < 4 ? 320ull * (pe + 1) / 4 : 320;
            peer::copy_bytes(local + dst_off + first_b, pool + source * 320 + first_b, end_b - first_b);
        }
    }
    pipe_sync();
    block.sync();
    if (length && !pe) {
        if (primary) {
            wse::AllToAllVSend send = pair_ex.send;
            send.bytes = 320u * length;
            wse::alltoallv(args, pair_ex.group, &send, 1, {0, 0});
        } else {
            wse::alltoallv(args, pair_ex.group, nullptr, 0, {pair_ex.notify_offset, 320u * length});
        }
    }
    pipe_sync();
    pair.sync();
    return dynamic ? *sparse_tensor<uint32_t>(args[9]) : length;
}

}  // namespace

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    const unsigned pe = get_pe_id(args);
    const uint64_t meta_arg = static_cast<uint64_t>(args[FIELDS + 2]);
    const unsigned flags = static_cast<unsigned>(meta_arg & 0xffffu);
    const uint32_t local_core = static_cast<uint32_t>((meta_arg >> 16) & 0xffu);
    const uint32_t device = static_cast<uint32_t>(meta_arg >> 32);
    if (flags & 2u) {
        if (!pe) {
            const unsigned count = flags >> 8;
            for (unsigned i = 0; i < count; ++i) {
                const uint64_t s0 = static_cast<uint64_t>(args[FIELDS + 3 + 2 * i]);
                const uint64_t s1 = static_cast<uint64_t>(args[FIELDS + 4 + 2 * i]);
                const uint32_t src_off = static_cast<uint32_t>(s0 & 0xffffffffu);
                const uint32_t dst_off = static_cast<uint32_t>(s0 >> 32);
                const uint32_t bytes = static_cast<uint32_t>(s1 & 0xffffffu);
                const uint32_t notify_off = static_cast<uint32_t>((s1 >> 24) & 0x7ffffffu);
                const uint32_t dst_core = static_cast<uint32_t>(s1 >> 51);
                wse::CollectiveGroup<2> pair{0u, {{{device, local_core}, {device, dst_core}}}};
                wse::AllToAllVSend send{1u, src_off, dst_off, bytes, notify_off};
                wse::alltoallv(args, pair, &send, 1u, {0u, 0u});
            }
        }
        pipe_sync();
        return;
    }
    const auto *meta = reinterpret_cast<const uint64_t *>(workspace + META);
    auto *query = meta[0] ? reinterpret_cast<BF *>(workspace + QUERY) : sparse_tensor<BF>(args[1]);
    auto *query_src = (flags & 1u) ? sparse_tensor<BF>(args[1]) : nullptr;
    if (query_src && !meta[1]) __builtin_trap();
    auto block = wse::init_block_group(args);
    // Blocks stay in logical peer order even when their physical Cores are remapped.
    const unsigned rank = get_block_idx(args) % HEAD_CORES;
    auto barrier = wse::init_group(args, args[FIELDS]);
    auto publication = wse::init_group(args, args[FIELDS + 1] & 255);
    const bool paged = meta[2] == 2, reuse = meta[2] == 1;
    const unsigned root = meta[2] ? (meta[6] >> 3) & 7 : 0;
    if (root >= HEAD_CORES || meta[2] > 2) __builtin_trap();
    const uint64_t end = rank == root ? WORKSPACE_BYTES : GATHERED_O;
    const auto &tables = *reinterpret_cast<const StatsTable *>(workspace + STATS_TABLE);
    sparse_attn_op::ThreadGroups groups[4] = {
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank},
        {args, block, barrier, tables, workspace, rank}
    };
    if (!pe) {
        const auto &ext = *reinterpret_cast<const ExtRecvTable *>(workspace + DELIVERY_EXT_INFO);
        for (unsigned i = 0; i < ext.count; ++i) {
            const auto &e = ext.entries[i];
            wse::CollectiveGroup<2> pair{1u, {{{ext.device, e.src_core}, {ext.device, ext.local_core}}}};
            wse::alltoallv(args, pair, nullptr, 0u, {e.notify_offset, e.bytes});
        }
        if (flags & 4u) {
            for (unsigned part = 3; part >= 1; --part)
                peer::copy_bytes(workspace + QUERY + part * 16384, workspace + QUERY + part * 8192, 8192);
        }
        const auto *plan = workspace + DELIVERY + 64;
        const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<80> *>(plan);
        const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
        const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4);
        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12);
        if (send_count || recv.remote_bytes) wse::alltoallv(args, hdr, sends, send_count, recv);
    }
    pipe_sync();
    block.sync();
    auto *window = sparse_tensor<uint8_t>(args[4]);
    auto *cache = sparse_tensor<uint8_t>(args[5]);
    auto *positions = sparse_tensor<int32_t>(args[3]);
    unsigned count = meta[5], mode = meta[6];
    auto *temporary = workspace + PARTIAL_O;
    const bool dynamic = reuse && rank && count && static_cast<IdSource>(meta[7]) == IdSource::LocalHeader;
    const float *mask = dynamic ? nullptr : reinterpret_cast<const float *>(workspace + end + SINK_BYTES);
    if (sparse_tensor<uint8_t>(args[2]) != workspace + end || sparse_bytes(args[1]) != (meta[0] ? 32768 : 65536))
        __builtin_trap();
    if (paged || reuse) {
        if ((paged && (meta[0] != 1 || meta[1] != 1 || meta[7] > 128 || (rank && meta[7]))) ||
            (reuse && meta[7] > static_cast<unsigned>(IdSource::LocalHeader)))
            __builtin_trap();
        const auto extra = end + SINK_BYTES + (dynamic ? 0 : MASK_BYTES);
        if (rank) {
            const auto prefix = extra + (meta[6] & 4 ? PAIR_BYTES : 0);
            const auto tail = reuse ? count * 320 + (dynamic ? 4 : 0) : 0;
            if (count > 128 || sparse_bytes(args[0]) != prefix + tail) __builtin_trap();
            cache = paged ? temporary : (count ? workspace + prefix : workspace);
            count = deliver_cache(
                args, meta, tables.pair, cache, paged ? temporary + 128 * 320 : temporary, rank, pe, local_core, block
            );
            mode = 2;
        } else {
            const uint64_t size = sparse_bytes(args[0]);
            if (count != 128 || size < extra + 512 || size > extra + 1024 ||
                (paged && (size != extra + 512 + 4 * meta[7] || sparse_bytes(args[4]) != 256 * 544)))
                __builtin_trap();
            if (meta[6] & 64) {
                if (sparse_bytes(args[4]) != 256 * 544) __builtin_trap();
                window = temporary;
            }
            positions = sparse_tensor<int32_t>(args[7]);
            mode = 0;
        }
    } else if (meta[3]) {
        if (sparse_bytes(args[4]) != 256 * 544 || sparse_bytes(args[7]) != 4 * meta[3]) __builtin_trap();
        window = temporary;
    }
    // The source and cache size describe the whole group, including empty lanes and the window owner.
    const bool split_window = !paged && !reuse && meta[4] == 0;
    execute(
        query, query_src, sparse_tensor<float>(args[2]), positions, count, mode,
        reinterpret_cast<float *>(workspace + ALL_STATS), reinterpret_cast<float *>(temporary),
        rank == root ? reinterpret_cast<float *>(workspace + GATHERED_O) : nullptr,
        rank == root ? reinterpret_cast<BF *>(workspace + OUTPUT) : nullptr, window, cache, root, mask, split_window,
        groups
    );
    publication.sync();
}

extern "C" void execute_sparse_attn(int64_t *args) {
    operator_linx::invoke(args, [&] {
        execute_sparse_attn_native(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { execute_sparse_attn(args); }
