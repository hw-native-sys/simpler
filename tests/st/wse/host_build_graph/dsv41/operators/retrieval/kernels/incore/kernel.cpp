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

#include "../../../../common/index_scan_tile.h"
#include "../../../../common/linx_core_context.h"
#include "../../../../common/selection_fa.h"
#include "../orchestration/layout.h"
#include "tensor.h"
#include "intrinsic.h"

namespace {
template <class T>
T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
}  // namespace

extern "C" void retrieval_scan_and_select(int64_t *args) {
    using namespace dsv41::retrieval;
    auto *frame = scan_tensor<uint8_t>(args[0]);
    const auto &member = *reinterpret_cast<const Participant *>(frame);
    const auto roles = member.roles;
    const unsigned pe = get_pe_id();
    auto block = wse::init_block_group(args);
    const unsigned groups = args[Fields];
    auto group = wse::init_group(args, groups & 255);
    const auto layer = groups >> 8;
    if (layer) {
        if (layer != LayerGroup && layer != DirectLayerGroup) __builtin_trap();
        // Publish the K update on child 0 and drain every query/weight receiver.
        pipe_sync();
        wse::init_group(args, layer).sync();
    }
    const Plan *plan = nullptr;
    if (roles & (Role::Active | Role::Root | Role::Merge | Role::C1 | Role::Observe | Role::FaReplica))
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
    const bool c1 = roles & Role::C1;
    const peer::Endpoint *headers = nullptr;
    if (roles & Role::FaReplica) {
        headers = reinterpret_cast<const peer::Endpoint *>(frame + (c1 ? plan->header : plan->returned));
        if (!c1 && (roles & Role::Merge) && (roles & Role::Return)) ++headers;
    }
    const auto *candidates =
        roles & Role::PoolReplica ? reinterpret_cast<const peer::Endpoint *>(frame + plan->block_output) : nullptr;
    dsv41::publish_selection_fa(group, pe, headers, candidates);
    pipe_sync();
    // Empty stripes participate too. Do not release the cross-chip cache readers early.
    if (layer) wse::init_group(args, layer).sync();
}

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        retrieval_scan_and_select(args);
    });
}
