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

#include <array>
#include <cstring>
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "../../../../common/peer.h"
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
    int64_t *args, const uint64_t *meta, uint8_t *workspace, uint8_t *local, uint8_t *temporary, unsigned lane,
    unsigned pe, const wse::BlockGroup &block, wse::Group group, const sparse_attn_op::StatsTable &stats
) {
    using namespace sparse_attn_layout;
    const unsigned capacity = meta[5];
    const uint64_t role = meta[6];
    const unsigned first = (role >> 8) & 1023;
    const unsigned visible = role >> 18;
    const unsigned selected = visible > 512 ? 512 : visible;
    const bool reuse = meta[2] == 1;
    const auto form = static_cast<IdSource>(meta[7]);
    const bool primary = role & 4, local_ids = role & 128;
    if (!lane || first != 128 * (lane - 1) || capacity != lane_count(selected, first) ||
        visible > (reuse ? 512u : 65536u) || meta[5] != capacity || sparse_bytes(args[8]) != (primary ? PAIR_BYTES : 1))
        __builtin_trap();
    if (!capacity) {
        if (primary) __builtin_trap();
        return 0;
    }
    const auto *table = primary ? sparse_tensor<peer::Endpoint>(args[8]) : nullptr;
    if (primary) {
        const auto expected = reuse ? (form == IdSource::Segment ? 4 * capacity : 2052u) : 4 * (1 + selected);
        const bool local_source = table[0].device_id == group.member(group.rank()).device_id &&
                                  table[0].core_id == static_cast<unsigned>(get_core_id());
        if (table[0].extent != expected || (!reuse && meta[3] != (visible + 127) / 128) ||
            sparse_bytes(args[10]) != 4 * meta[3] || !meta[3] || meta[4] > UINT64_MAX / 320 ||
            sparse_bytes(args[5]) != meta[4] * 320 || local_ids != local_source)
            __builtin_trap();
    }
    const auto self = stats.ranks[lane], other = stats.pair_rank;
    const std::array<uint32_t, 2> ranks{primary ? self : other, primary ? other : self};
    auto push = [&](uint32_t src, uint32_t dst, uint32_t bytes, uint32_t counter) {
        const auto pair = dsv41::collective_group(group, ranks);
        if (primary) {
            const wse::AllToAllVSend send{
                1, stats.base(lane) + src, stats.pair_offset + dst, bytes, stats.pair_offset + counter
            };
            wse::alltoallv(args, pair, &send, 1, {});
        } else {
            wse::alltoallv(args, pair, nullptr, 0, {stats.base(lane) + counter, bytes});
        }
    };
    unsigned length = capacity;
    const bool dynamic = reuse && form == IdSource::LocalHeader;
    if (dynamic) {
        if (!local_ids || sparse_tensor<uint8_t>(args[9]) != local + 320 * capacity) __builtin_trap();
        const auto *header =
            primary ? reinterpret_cast<const uint32_t *>(table[0].sram) : sparse_tensor<uint32_t>(args[6]);
        if (header[0] > selected) __builtin_trap();
        length = lane_count(header[0], first);
        // Both halves bind their own Scan header. Publish the local count for replay audits.
        if (!pe) *reinterpret_cast<uint32_t *>(local + 320 * capacity) = length;
    }
    if (length) {
        // Keep the receive buffer outside mask padding, which stays zero across replays.
        constexpr uint32_t receive_offset = PARTIAL_O + 2 * 128 * 320;
        if (primary) {
            const bool root_count = reuse && form == IdSource::TokenRoot && !first;
            const unsigned skip = root_count ? 1 : 0;
            const auto offset = reuse && form == IdSource::Segment ? 0 : 4 * (first + 1 - skip);
            const uint32_t *indices;
            if (local_ids) {
                indices = reinterpret_cast<const uint32_t *>(reinterpret_cast<uint8_t *>(table[0].sram) + offset);
            } else {
                if (group.size() != 4 * 120) __builtin_trap();
                indices = reinterpret_cast<const uint32_t *>(temporary);
            }
            if (root_count && indices[0] != selected) __builtin_trap();
            indices += skip;
            const auto *pages = sparse_tensor<uint32_t>(args[10]);
            const auto *pool = sparse_tensor<uint8_t>(args[5]);
            for (unsigned j = pe; j < length; j += 4) {
                const uint32_t id = indices[j];
                if ((!reuse && id >= visible) || id / 128 >= meta[3]) __builtin_trap();
                const uint64_t source = uint64_t(pages[id / 128]) * 128 + id % 128;
                if (source >= meta[4]) __builtin_trap();
                std::memcpy(local + 320 * j, pool + source * 320, 320);
            }
        }
        pipe_sync();
        block.sync();
        if (!pe) {
            push(static_cast<uint32_t>(local - workspace), receive_offset, length * 320, PAIR_NOTIFY);
        }
        pipe_sync();
        block.sync();
        if (!primary) {
            auto *received = workspace + receive_offset;
            for (unsigned j = pe; j < length; j += 4)
                std::memcpy(local + 320 * j, received + 320 * j, 320);
        }
    }
    pipe_sync();
    block.sync();
    return dynamic ? *sparse_tensor<uint32_t>(args[9]) : length;
}

}  // namespace

static void execute_sparse_attn_native(int64_t *args) {
    using namespace sparse_attn_layout;
    auto block = wse::init_block_group(args);
    auto group = wse::init_group(args, args[FIELDS + 1]);
    const unsigned rank = args[FIELDS], pe = get_pe_id(args);
    const bool exchange = group.size() == 4 * 120;
    auto *workspace = sparse_tensor<uint8_t>(args[0]);
    if (exchange) {
        auto *plan = sparse_tensor<uint8_t>(args[1]);
        pipe_sync();
        group.sync();
        if (pe == 0) {
            static constexpr auto indices = [] {
                std::array<uint32_t, 120> ranks{};
                for (unsigned i = 0; i < 120; ++i)
                    ranks[i] = 4 * i;
                return ranks;
            }();
            const auto *words = reinterpret_cast<const uint32_t *>(plan);
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 3);
            wse::alltoallv(args, dsv41::collective_group(group, indices), sends, words[0], {words[1], words[2]});
        }
        if (rank == 5) {
            group.sync();
            return;
        }
        pipe_sync();
        block.sync();
    } else {
        pipe_sync();
        group.sync();
    }
    const auto *meta = reinterpret_cast<const uint64_t *>(workspace + META);
    auto *query = reinterpret_cast<BF *>(workspace + QUERY);
    auto *query_src = !exchange && meta[0] ? sparse_tensor<BF>(args[1]) : nullptr;
    if (query_src && !meta[1]) __builtin_trap();
    const bool paged = meta[2] == 2, reuse = meta[2] == 1;
    const unsigned root = meta[2] ? (meta[6] >> 3) & 7 : 0;
    if (rank >= 5 || root >= 5 || meta[2] > 2) __builtin_trap();
    const auto &stats = *reinterpret_cast<const sparse_attn_op::StatsTable *>(workspace + STATS_TABLE);
    const uint64_t end = rank == root ? WORKSPACE_BYTES : GATHERED_O;
    sparse_attn_op::ThreadGroups tg{args, block, group, stats, workspace, rank};
    sparse_attn_op::ThreadGroups groups[] = {tg, tg, tg, tg};
    auto *window = sparse_tensor<uint8_t>(args[4]);
    auto *cache = sparse_tensor<uint8_t>(args[5]);
    auto *positions = sparse_tensor<int32_t>(args[3]);
    unsigned count = meta[5], mode = meta[6];
    auto *temporary = workspace + PARTIAL_O;
    const bool dynamic = reuse && rank && count && static_cast<IdSource>(meta[7]) == IdSource::LocalHeader;
    const float *mask = dynamic ? nullptr : reinterpret_cast<const float *>(workspace + end + SINK_BYTES);
    if (sparse_tensor<uint8_t>(args[2]) != workspace + end ||
        (!exchange && sparse_bytes(args[1]) != (meta[0] ? 32768 : 65536)))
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
                args, meta, workspace, cache, paged ? temporary + 128 * 320 : temporary, rank, pe, block, group, stats
            );
            mode = 2;
        } else {
            const uint64_t size = sparse_bytes(args[0]);
            if (count != 128 || size < extra + 512 || size > extra + 1024 ||
                (paged && (size != extra + 512 + 4 * meta[7] || sparse_bytes(args[4]) != 256 * 544)))
                __builtin_trap();
            if (meta[6] & 64) {
                if (sparse_bytes(args[4]) != 256 * 544) __builtin_trap();
                if (!exchange) __builtin_trap();
                window = temporary;
            }
            positions = sparse_tensor<int32_t>(args[7]);
            mode = 0;
        }
    } else if (meta[3]) {
        if (sparse_bytes(args[4]) != 256 * 544 || sparse_bytes(args[7]) != 4 * meta[3]) __builtin_trap();
        if (!exchange) __builtin_trap();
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
    pipe_sync();
    group.sync();
}

extern "C" void execute_sparse_attn(int64_t *args) {
    operator_linx::invoke(args, [&] {
        execute_sparse_attn_native(args);
    });
}
extern "C" void kernel_entry(int64_t *args) { execute_sparse_attn(args); }
