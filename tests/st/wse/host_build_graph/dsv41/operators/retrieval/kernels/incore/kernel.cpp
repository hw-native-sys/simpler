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
#include <wse/collective.h>
#include "../../../../common/collective_group.h"
#include <wse/pipe_sync.h>
#include "../../../../common/index_scan_tile.h"
#include "../../../../common/linx_core_context.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
template <class T>
T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}

struct C1BcastPlan {
    uint32_t in_fa;
    uint32_t fa_bytes;
    uint32_t in_pool;
    uint32_t pool_bytes;
    std::array<uint32_t, 10> fa_indices;
    std::array<wse::CollectiveBuffer, 10> fa_buffers;
    std::array<uint32_t, 15> pool_indices;
    std::array<wse::CollectiveBuffer, 15> pool_buffers;
};
}  // namespace

extern "C" void retrieval_scan_and_select(int64_t *args) {
    using namespace dsv41::retrieval;
    auto *frame = scan_tensor<uint8_t>(args[0]);
    const auto &member = *reinterpret_cast<const Participant *>(frame);
    const auto roles = member.roles;
    const unsigned pe = get_pe_id();
    auto block = wse::init_block_group(args);
    const unsigned groups = args[Fields];
    auto group = wse::init_group(args, groups & 1);
    const auto layer = groups >> 1;
    if (layer != LayerGroup) __builtin_trap();
    const auto &plan_t = *reinterpret_cast<const Tensor *>(args[5]);
    auto *plan_bytes = reinterpret_cast<uint8_t *>(plan_t.buffer.addr) + plan_t.start_offset;
    const auto *plan_words = reinterpret_cast<const uint32_t *>(plan_bytes);
    const uint32_t c1_bcast_off = plan_words[3];
    {
        auto layer_group = wse::init_group(args, layer);
        pipe_sync();
        layer_group.sync();
        if (pe == 0) {
            static constexpr auto indices = [] {
                std::array<uint32_t, 120> ranks{};
                for (unsigned i = 0; i < 120; ++i)
                    ranks[i] = 4 * i;
                return ranks;
            }();
            const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan_words + 4);
            wse::alltoallv(
                args, dsv41::collective_group(layer_group, indices), sends, plan_words[0],
                {plan_words[1], plan_words[2]}
            );
        }
        block.sync();
    }
    const Plan *plan = nullptr;
    if (roles & (Role::Active | Role::Root | Role::Merge | Role::C1 | Role::Observe))
        plan = reinterpret_cast<const Plan *>(frame);
    if (plan && plan->capacity) {
        const auto *candidates = roles & Role::Rescan ? scan_tensor<uint32_t>(args[4]) : nullptr;
        auto call = [&](auto capacity) {
            index_scan_tile::run<decltype(capacity)::value>(
                *plan, frame, scan_tensor<uint8_t>(args[1]), scan_tensor<__bf16>(args[2]),
                scan_tensor<uint32_t>(args[3]), candidates, pe, block, group
            );
        };
        switch (plan->capacity) {
        case 128:
            call(std::integral_constant<int, 128>{});
            break;
        case 1024:
            call(std::integral_constant<int, 1024>{});
            break;
        case 8192:
            call(std::integral_constant<int, 8192>{});
            break;
        case 16384:
            call(std::integral_constant<int, 16384>{});
            break;
        default:
            __builtin_trap();
        }
    } else {
        if (roles & Role::Gather) {
            pipe_sync();
            group.sync();
            pipe_sync();
            group.sync();
        }
        if ((roles & Role::Merge) && !pe) {
            if (!plan || plan->count) __builtin_trap();
            index_scan_tile::result(*plan, frame)[0] = 0;
            if (roles & Role::Candidates) index_scan_tile::result(*plan, frame, true)[0] = 0;
        }
    }
    if (roles & Role::Return) {
        pipe_sync();
        group.sync();
        if (roles & Role::Merge) {
            const auto *target = reinterpret_cast<const peer::Endpoint *>(frame + plan->returned);
            exchange::scatter_segment(pe, frame + plan->header, *target, 0, 4 * (1 + plan->count));
        }
        pipe_sync();
        group.sync();
    }
    if (roles & Role::C1) {
        pipe_sync();
        block.sync();
        if (pe == 0 && c1_bcast_off) {
            const auto &bp = *reinterpret_cast<const C1BcastPlan *>(plan_bytes + c1_bcast_off);
            if (bp.in_fa) {
                wse::broadcast(args, dsv41::collective_group(group, bp.fa_indices), bp.fa_buffers, bp.fa_bytes);
            }
            if (bp.in_pool) {
                wse::broadcast(args, dsv41::collective_group(group, bp.pool_indices), bp.pool_buffers, bp.pool_bytes);
            }
        }
        pipe_sync();
        block.sync();
    }
    pipe_sync();
}

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        retrieval_scan_and_select(args);
    });
}
