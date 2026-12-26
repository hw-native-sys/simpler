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

#include "../../../../common/exchange/indexed_rows.h"
#include "../../../../common/linx_core_context.h"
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

enum class IdSource : uint64_t { Segment, TokenRoot, LocalHeader };

unsigned lane_count(unsigned total, unsigned first) {
    if (total <= first) return 0;
    return total - first < 128 ? total - first : 128;
}

// Each compressed segment has one home-GM reader and two local decoders.
unsigned deliver_cache(
    int64_t *args, const uint64_t *meta, uint8_t *local, uint8_t *temporary, unsigned lane, unsigned pe,
    const wse::BlockGroup &block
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
        const bool local_source =
            table[0].device_id == table[1].device_id && table[0].core_id == static_cast<unsigned>(get_core_id());
        if (table[0].extent != expected || table[1].extent != 320 * capacity ||
            (!reuse && meta[3] != (visible + 127) / 128) || sparse_bytes(args[10]) != 4 * meta[3] || !meta[3] ||
            meta[4] > UINT64_MAX / 320 || sparse_bytes(args[5]) != meta[4] * 320 || local_ids != local_source ||
            table[1].core_id == static_cast<unsigned>(get_core_id()))
            __builtin_trap();
    }
    unsigned length = capacity;
    const bool dynamic = reuse && form == IdSource::LocalHeader;
    if (dynamic) {
        if (!local_ids || sparse_tensor<uint8_t>(args[9]) != local + 320 * capacity) __builtin_trap();
        const auto *header = primary ? reinterpret_cast<const uint32_t *>(exchange::range(table[0], 0, 4)) :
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
        const uint32_t *indices;
        if (local_ids) {
            indices = reinterpret_cast<const uint32_t *>(exchange::range(table[0], offset, bytes));
        } else {
            exchange::gather_segment(pe, temporary, table[0], offset, bytes);
            pipe_sync();
            block.sync();
            indices = reinterpret_cast<const uint32_t *>(temporary);
        }
        if (root_count && indices[0] != selected) __builtin_trap();
        indices += skip;
        const auto *pages = sparse_tensor<uint32_t>(args[10]);
        const auto *pool = sparse_tensor<uint8_t>(args[5]);
        for (unsigned j = length < 4 ? 0 : pe; j < length; j += length < 4 ? 1 : 4) {
            const uint32_t id = indices[j];
            if ((!reuse && id >= visible) || id / 128 >= meta[3]) __builtin_trap();
            const uint64_t source = uint64_t(pages[id / 128]) * 128 + id % 128;
            exchange::multicast_indexed_row(pool, meta[4], source, 320, local, table[1], j, length, pe);
        }
    }
    pipe_sync();
    pair.sync();
    return dynamic ? *sparse_tensor<uint32_t>(args[9]) : length;
}

void gather_window(
    uint8_t *dst, const uint8_t *source, const int32_t *indices, uint64_t count, unsigned pe,
    const wse::BlockGroup &block
) {
    if (count > 128) __builtin_trap();
    for (unsigned j = pe; j < count; j += 4) {
        const uint32_t row = indices[j];
        if (row >= 256) __builtin_trap();
        exchange::copy_bytes(dst + 544 * j, source + 544 * row, 544);
    }
    pipe_sync();
    block.sync();
}
}  // namespace

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    const auto *meta = reinterpret_cast<const uint64_t *>(workspace + META);
    auto *query = meta[0] ? reinterpret_cast<BF *>(workspace + QUERY) : sparse_tensor<BF>(args[1]);
    auto *query_src = meta[0] ? sparse_tensor<BF>(args[1]) : nullptr;
    if (query_src && !meta[1]) __builtin_trap();
    auto block = wse::init_block_group(args);
    // Blocks stay in logical peer order even when their physical Cores are remapped.
    const unsigned rank = get_block_idx(args) % HEAD_CORES, pe = get_pe_id(args);
    auto barrier = wse::init_group(args, args[FIELDS]);
    auto publication = wse::init_group(args, args[FIELDS + 1] & 255);
    const bool paged = meta[2] == 2, reuse = meta[2] == 1;
    const unsigned root = meta[2] ? (meta[6] >> 3) & 7 : 0;
    if (root >= HEAD_CORES || meta[2] > 2) __builtin_trap();
    uint64_t bases[HEAD_CORES];
    for (unsigned i = 0; i < HEAD_CORES; ++i)
        bases[i] = args[FIELDS + 2 + i];
    const uint64_t end = rank == root ? WORKSPACE_BYTES : GATHERED_O;
    peer::Group lane{workspace, end, rank, HEAD_CORES, bases, &barrier};
    sparse_attn_op::ThreadGroups groups[] = {{block, lane}, {block, lane}, {block, lane}, {block, lane}};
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
            count = deliver_cache(args, meta, cache, paged ? temporary + 128 * 320 : temporary, rank, pe, block);
            mode = 2;
        } else {
            const uint64_t size = sparse_bytes(args[0]);
            if (count != 128 || size < extra + 512 || size > extra + 1024 ||
                (paged && (size != extra + 512 + 4 * meta[7] || sparse_bytes(args[4]) != 256 * 544)))
                __builtin_trap();
            if (meta[6] & 64) {
                if (sparse_bytes(args[4]) != 256 * 544) __builtin_trap();
                gather_window(temporary, window, positions, (size - extra - 512) / 4, pe, block);
                window = temporary;
            }
            positions = sparse_tensor<int32_t>(args[7]);
            mode = 0;
        }
    } else if (meta[3]) {
        if (sparse_bytes(args[4]) != 256 * 544 || sparse_bytes(args[7]) != 4 * meta[3]) __builtin_trap();
        gather_window(temporary, window, sparse_tensor<int32_t>(args[7]), meta[3], pe, block);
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
