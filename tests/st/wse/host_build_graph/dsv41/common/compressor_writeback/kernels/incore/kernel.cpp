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
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"
#include <wse/collective.h>
#include "../../../collective_group.h"
#include <wse/pipe_sync.h>
#include "../../../linx_core_context.h"
#include "../../../../operators/k/kernels/incore/write_records.h"

namespace {
struct Phase1Plan {
    uint32_t active;
    uint32_t size;
    uint32_t payload_bytes;
    uint32_t reserved;
    std::array<uint32_t, 9> indices;
    std::array<wse::CollectiveBuffer, 9> buffers;
};

struct Phase2Plan {
    uint32_t in_gather;
    uint32_t is_probe;
    uint32_t is_replica;
    uint32_t size;
    uint32_t pack_src_rel;
    uint32_t gather_dst_rel;
    uint32_t slice_bytes[4];
    uint64_t slice_addrs[4];
    uint64_t result_addr;
    uint8_t replica_map[9];
    uint8_t pad[3];
    std::array<uint32_t, 9> indices;
    std::array<wse::CollectiveBuffer, 9> buffers;
};
static_assert(sizeof(Phase2Plan) == 416);

void write_replicas(int64_t *args, unsigned pe) {
    const unsigned rows = args[3];
    auto *source = reinterpret_cast<const uint8_t *>(args[7]);
    if (!source) return;
    const uint32_t split[] = {uint32_t(args[5]), uint32_t(uint64_t(args[5]) >> 32)};
    const uint32_t packed[] = {uint32_t(args[6]), uint32_t(uint64_t(args[6]) >> 32)};
    dsv41::k::write_records(
        source, reinterpret_cast<uint8_t *>(args[8]), reinterpret_cast<uint8_t *>(args[9]),
        reinterpret_cast<uint8_t *>(args[10]), args[4], split, packed, rows, args[2], get_core_id(args), pe
    );
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto group = wse::init_group(args, 4);
        const auto block = wse::init_block_group(args);
        const auto pe = get_pe_id();
        const auto &t1 = *reinterpret_cast<const Tensor *>(args[0]);
        auto *p1_bytes = reinterpret_cast<uint8_t *>(t1.buffer.addr) + t1.start_offset;
        const auto &p1 = *reinterpret_cast<const Phase1Plan *>(p1_bytes);
        const auto &t2 = *reinterpret_cast<const Tensor *>(args[1]);
        auto *p2_bytes = reinterpret_cast<uint8_t *>(t2.buffer.addr) + t2.start_offset;
        const auto &p2 = *reinterpret_cast<const Phase2Plan *>(p2_bytes);

        pipe_sync();
        group.sync();
        if (pe == 0 && p1.active) {
            if (p1.size == 8) {
                std::array<uint32_t, 8> idx{};
                std::array<wse::CollectiveBuffer, 8> buf{};
                for (unsigned i = 0; i < 8; ++i) {
                    idx[i] = p1.indices[i];
                    buf[i] = p1.buffers[i];
                }
                wse::broadcast(args, dsv41::collective_group(group, idx), buf, p1.payload_bytes);
            } else {
                wse::broadcast(args, dsv41::collective_group(group, p1.indices), p1.buffers, p1.payload_bytes);
            }
        }
        pipe_sync();
        block.sync();
        if (args[3]) write_replicas(args, pe);
        pipe_sync();
        block.sync();
        if (pe == 0 && p2.in_gather) {
            if (p2.is_replica) {
                auto *pack = p2_bytes + p2.pack_src_rel;
                unsigned off = 0;
                for (unsigned i = 0; i < 4; ++i) {
                    std::memcpy(pack + off, reinterpret_cast<const uint8_t *>(p2.slice_addrs[i]), p2.slice_bytes[i]);
                    off += p2.slice_bytes[i];
                }
                pipe_sync();
            }
            if (p2.size == 8) {
                std::array<uint32_t, 8> idx{};
                std::array<wse::CollectiveBuffer, 8> buf{};
                for (unsigned i = 0; i < 8; ++i) {
                    idx[i] = p2.indices[i];
                    buf[i] = p2.buffers[i];
                }
                wse::gather(args, dsv41::collective_group(group, idx), buf, 136u);
            } else {
                wse::gather(args, dsv41::collective_group(group, p2.indices), p2.buffers, 136u);
            }
            if (p2.is_probe) {
                pipe_sync();
                const auto *gd = p2_bytes + p2.gather_dst_rel;
                auto *res = reinterpret_cast<uint8_t *>(p2.result_addr);
                for (unsigned g = 0; g < p2.size; ++g) {
                    const unsigned rep = p2.replica_map[g];
                    if (rep < 8) {
                        std::memcpy(res + 136u * rep, gd + 136u * g, 136u);
                    }
                }
            }
        }
        pipe_sync();
    });
}
