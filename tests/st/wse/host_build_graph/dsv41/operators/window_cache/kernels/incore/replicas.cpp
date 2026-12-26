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
#include "intrinsic.h"
#include "tensor.h"

namespace {
struct ReplicaPlan {
    uint32_t in_gather;
    uint32_t is_rep;
    uint32_t in_bcast;
    uint32_t bcast_size;
    uint32_t gather_dst_rel;
    uint32_t ag_src_rel;
    uint32_t ag_dst_rel;
    uint32_t bcast_src_rel;
    uint32_t bcast_dst_rel;
    uint32_t write_count;
    uint64_t window_addr;
    uint8_t gather_token_map[8];
    uint8_t write_tokens[8];
    uint16_t write_slots[8];
    std::array<uint32_t, 8> gather_indices;
    std::array<wse::CollectiveBuffer, 8> gather_buffers;
    std::array<uint32_t, 4> ag_indices;
    std::array<wse::CollectiveBuffer, 4> ag_buffers;
    std::array<uint32_t, 21> bcast_indices;
    std::array<wse::CollectiveBuffer, 21> bcast_buffers;
};
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto &t = *reinterpret_cast<const Tensor *>(args[0]);
    auto *plan_bytes = reinterpret_cast<uint8_t *>(t.buffer.addr) + t.start_offset * get_element_size(t.dtype);
    const auto &p = *reinterpret_cast<const ReplicaPlan *>(plan_bytes);
    const auto group = wse::init_group(args, args[1]);
    const auto block = wse::init_block_group(args);
    const unsigned pe = get_pe_id();
    pipe_sync();
    group.sync();
    if (pe == 0) {
        if (p.in_gather) {
            wse::gather(args, dsv41::collective_group(group, p.gather_indices), p.gather_buffers, 136u);
        }
        if (p.is_rep) {
            pipe_sync();
            const auto *gd = plan_bytes + p.gather_dst_rel;
            auto *ag_src = plan_bytes + p.ag_src_rel;
            for (unsigned g = 0; g < 8; ++g) {
                std::memcpy(ag_src + unsigned(p.gather_token_map[g]) * 136u, gd + g * 136u, 136u);
            }
            pipe_sync();
            wse::allgather(args, dsv41::collective_group(group, p.ag_indices), p.ag_buffers, 1088u);
            pipe_sync();
            const auto *ag_dst = plan_bytes + p.ag_dst_rel;
            auto *bcast_src = plan_bytes + p.bcast_src_rel;
            for (unsigned token = 0; token < 8; ++token) {
                auto *row = bcast_src + token * 544u;
                for (unsigned chunk = 0; chunk < 4; ++chunk) {
                    const auto *src = ag_dst + chunk * 1088u + token * 136u;
                    std::memcpy(row + chunk * 128u, src, 128u);
                    std::memcpy(row + 512u + chunk * 8u, src + 128u, 8u);
                }
            }
            pipe_sync();
        }
        if (p.in_bcast) {
            if (p.bcast_size == 20) {
                std::array<uint32_t, 20> idx{};
                std::array<wse::CollectiveBuffer, 20> buf{};
                for (unsigned i = 0; i < 20; ++i) {
                    idx[i] = p.bcast_indices[i];
                    buf[i] = p.bcast_buffers[i];
                }
                wse::broadcast(args, dsv41::collective_group(group, idx), buf, 4352u);
            } else {
                wse::broadcast(args, dsv41::collective_group(group, p.bcast_indices), p.bcast_buffers, 4352u);
            }
        }
    }
    pipe_sync();
    block.sync();
    if (p.write_count) {
        const auto *bcast_dst = plan_bytes + p.bcast_dst_rel;
        auto *window = reinterpret_cast<uint8_t *>(p.window_addr);
        for (unsigned i = pe; i < p.write_count; i += 4) {
            std::memcpy(
                window + unsigned(p.write_slots[i]) * 544u, bcast_dst + unsigned(p.write_tokens[i]) * 544u, 544u
            );
        }
        pipe_sync();
    }
}
