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
#include "delivery.h"
#include "../../../../common/collective_group.h"
#include <cstring>

namespace {
struct QrPlan {
    uint32_t is_root;
    uint32_t in_bcast;
    uint32_t gather_dst_rel;
    uint32_t bcast_src_rel;
    uint8_t gather_src_map[80];
    std::array<uint32_t, 80> gather_indices;
    std::array<wse::CollectiveBuffer, 80> gather_buffers;
    std::array<uint32_t, 64> bcast_indices;
    std::array<wse::CollectiveBuffer, 64> bcast_buffers;
};
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto *plan_bytes = mla_address(args[1]);
    const auto &p = *reinterpret_cast<const QrPlan *>(plan_bytes);
    const auto group = wse::init_group(args, args[3]);
    pipe_sync();
    group.sync();
    if (get_pe_id() == 0) {
        wse::gather(args, dsv41::collective_group(group, p.gather_indices), p.gather_buffers, 132u);
        if (p.is_root) {
            pipe_sync();
            const auto *gather_dst = plan_bytes + p.gather_dst_rel;
            auto *bcast_src = plan_bytes + p.bcast_src_rel;
            for (unsigned g = 0; g < 80; ++g) {
                const unsigned s = p.gather_src_map[g];
                std::memcpy(bcast_src + 128u * s, gather_dst + 132u * g, 128u);
                std::memcpy(bcast_src + 10240u + 4u * s, gather_dst + 132u * g + 128u, 4u);
            }
            pipe_sync();
        }
        if (p.in_bcast) {
            wse::broadcast(args, dsv41::collective_group(group, p.bcast_indices), p.bcast_buffers, 10560u);
        }
    }
    pipe_sync();
}
