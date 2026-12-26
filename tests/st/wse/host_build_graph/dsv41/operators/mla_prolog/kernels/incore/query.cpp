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
struct BcastDesc {
    std::array<uint32_t, 6> indices;
    std::array<wse::CollectiveBuffer, 6> buffers;
};

struct QueryPlan {
    uint32_t in_gather;
    uint32_t is_rep;
    uint32_t gather_dst_rel;
    uint32_t a2a_src_rel;
    uint32_t a2a_dst_rel;
    uint32_t bcast_mask;
    uint32_t bcast_size[4];
    uint8_t head_map[32];
    std::array<uint32_t, 4> gather_indices;
    std::array<wse::CollectiveBuffer, 4> gather_buffers;
    std::array<uint32_t, 8> a2a_indices;
    std::array<wse::CollectiveBuffer, 8> a2a_buffers;
    BcastDesc bcast[4];
};
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto *plan_bytes = mla_address(args[1]);
    const auto &p = *reinterpret_cast<const QueryPlan *>(plan_bytes);
    const auto group = wse::init_group(args, args[3]);
    pipe_sync();
    group.sync();
    if (get_pe_id() == 0) {
        if (p.in_gather) {
            wse::gather(args, dsv41::collective_group(group, p.gather_indices), p.gather_buffers, 8192u);
        }
        if (p.is_rep) {
            pipe_sync();
            auto *gd = plan_bytes + p.gather_dst_rel;
            auto *as = plan_bytes + p.a2a_src_rel;
            auto *ad = plan_bytes + p.a2a_dst_rel;
            for (unsigned t = 0; t < 8; ++t) {
                for (unsigned m = 0; m < 4; ++m) {
                    std::memcpy(as + (t * 4u + m) * 1024u, gd + (m * 8u + t) * 1024u, 1024u);
                }
            }
            pipe_sync();
            wse::alltoall(args, dsv41::collective_group(group, p.a2a_indices), p.a2a_buffers, 4096u);
            pipe_sync();
            for (unsigned slot = 0; slot < 32; ++slot) {
                std::memcpy(gd + unsigned(p.head_map[slot]) * 1024u, ad + slot * 1024u, 1024u);
            }
            pipe_sync();
        }
        for (unsigned k = 0; k < 4; ++k) {
            if (!(p.bcast_mask & (1u << k))) continue;
            if (p.bcast_size[k] == 5) {
                std::array<uint32_t, 5> idx{};
                std::array<wse::CollectiveBuffer, 5> buf{};
                for (unsigned i = 0; i < 5; ++i) {
                    idx[i] = p.bcast[k].indices[i];
                    buf[i] = p.bcast[k].buffers[i];
                }
                wse::broadcast(args, dsv41::collective_group(group, idx), buf, 32768u);
            } else {
                wse::broadcast(args, dsv41::collective_group(group, p.bcast[k].indices), p.bcast[k].buffers, 32768u);
            }
        }
    }
    pipe_sync();
}
