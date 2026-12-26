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
#include "tensor.h"
#include "intrinsic.h"
#include <wse/collective.h>
#include "collective_group.h"
#include <wse/pipe_sync.h>
#include "peer.h"

namespace {
struct LocalCopy {
    uint64_t src;
    uint64_t dst;
    uint32_t bytes;
    uint32_t reserved;
};
static_assert(sizeof(LocalCopy) == 24);

struct BroadcastPlan {
    uint32_t mode;
    uint32_t in_bcast;
    uint32_t size;
    uint32_t payload;
    std::array<uint32_t, 16> indices;
    std::array<wse::CollectiveBuffer, 16> buffers;
};

template <unsigned N>
inline void run_broadcast(const int64_t *args, wse::Group group, const BroadcastPlan &p) {
    std::array<uint32_t, N> idx{};
    std::array<wse::CollectiveBuffer, N> buf{};
    for (unsigned i = 0; i < N; ++i) {
        idx[i] = p.indices[i];
        buf[i] = p.buffers[i];
    }
    wse::broadcast(args, dsv41::collective_group(group, idx), buf, p.payload);
}

inline void dispatch_broadcast(const int64_t *args, wse::Group group, const BroadcastPlan &p) {
    switch (p.size) {
    case 2:
        run_broadcast<2>(args, group, p);
        break;
    case 3:
        run_broadcast<3>(args, group, p);
        break;
    case 4:
        run_broadcast<4>(args, group, p);
        break;
    case 5:
        run_broadcast<5>(args, group, p);
        break;
    case 6:
        run_broadcast<6>(args, group, p);
        break;
    case 7:
        run_broadcast<7>(args, group, p);
        break;
    case 8:
        run_broadcast<8>(args, group, p);
        break;
    case 9:
        run_broadcast<9>(args, group, p);
        break;
    case 10:
        run_broadcast<10>(args, group, p);
        break;
    case 11:
        run_broadcast<11>(args, group, p);
        break;
    case 12:
        run_broadcast<12>(args, group, p);
        break;
    case 13:
        run_broadcast<13>(args, group, p);
        break;
    case 14:
        run_broadcast<14>(args, group, p);
        break;
    case 15:
        run_broadcast<15>(args, group, p);
        break;
    case 16:
        run_broadcast<16>(args, group, p);
        break;
    default:
        __builtin_trap();
    }
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &plan = *reinterpret_cast<const Tensor *>(args[0]);
    auto *plan_bytes = reinterpret_cast<uint8_t *>(plan.buffer.addr) + plan.start_offset;
    const uint64_t plan_size = plan.shapes[0];
    const auto *copies = reinterpret_cast<const LocalCopy *>(args[1]);
    const uint64_t copy_count = args[2];
    const unsigned group_id = args[3], pe = get_pe_id();
    if (!plan_bytes || plan_size < 128 || args[4] != get_core_id(args)) __builtin_trap();
    auto group = wse::init_group(args, group_id);
    pipe_sync();
    group.sync();
    if (pe == 0) {
        const auto *words = reinterpret_cast<const uint32_t *>(plan_bytes);
        if (words[0] == 1) {
            const auto &bp = *reinterpret_cast<const BroadcastPlan *>(plan_bytes);
            if (bp.in_bcast) dispatch_broadcast(args, group, bp);
        } else {
            static constexpr auto indices = [] {
                std::array<uint32_t, 120> ranks{};
                for (unsigned i = 0; i < 120; ++i)
                    ranks[i] = 4 * i;
                return ranks;
            }();
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(words + 4);
            wse::alltoallv(args, dsv41::collective_group(group, indices), sends, words[1], {words[2], words[3]});
        }
    }
    if (copy_count) {
        wse::init_block_group(args).sync();
        for (uint64_t i = pe; i < copy_count; i += 4) {
            peer::copy_bytes(
                reinterpret_cast<uint8_t *>(copies[i].dst), reinterpret_cast<const uint8_t *>(copies[i].src),
                copies[i].bytes
            );
        }
        pipe_sync();
    }
}
