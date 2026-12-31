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
#include "tensor.h"
#include "intrinsic.h"
#include <array>
#include <wse/collective.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

namespace {
constexpr uint32_t GatherPayload = 132u;
constexpr uint32_t BcastPayload = 10560u;
constexpr uint32_t HeaderOff = 32704u;
constexpr uint32_t PermOff = 192u;
constexpr uint32_t GatherTblOff = 320u;
constexpr uint32_t BcastTblOff = 3584u;
constexpr uint32_t RootDstOff = 8384u;
constexpr uint32_t RootReorderedOff = 19008u;

struct QrHeader {
    uint32_t is_query;
    uint32_t is_root;
    uint32_t managed;
    uint32_t reserved[13];
};
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, args[3]);
    auto block = wse::init_block_group(args);
    const unsigned pe = get_pe_id();
    pipe_sync();
    group.sync();
    const auto &frame = *reinterpret_cast<const Tensor *>(args[1]);
    auto *ws = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const bool receiver = args[4] == 1;
    const auto &delivery = *reinterpret_cast<const Tensor *>(args[2]);
    const auto *remote = reinterpret_cast<const uint8_t *>(delivery.buffer.addr + delivery.start_offset);
    const auto *hdr = receiver ? reinterpret_cast<const QrHeader *>(ws + HeaderOff) : nullptr;
    const bool query = receiver ? hdr->is_query : *reinterpret_cast<const uint32_t *>(remote);
    const auto *gather = args[4] == 2 ? ws : ws + GatherTblOff;
    if (pe == 0) {
        const auto *g_grp = reinterpret_cast<const wse::CollectiveGroup<80> *>(gather);
        constexpr size_t GBufOff = (sizeof(wse::CollectiveGroup<80>) + 3u) & ~3u;
        const auto *g_bufs = reinterpret_cast<const std::array<wse::CollectiveBuffer, 80> *>(gather + GBufOff);
        wse::gather(args, *g_grp, *g_bufs, GatherPayload);
        if (receiver && hdr->is_root) {
            const auto *perm = ws + PermOff;
            const uint8_t *src = ws + RootDstOff;
            uint8_t *dst = ws + RootReorderedOff;
            for (unsigned r = 0; r < 80; ++r) {
                const unsigned logical = perm[r];
                wse::detail::tile_copy(
                    reinterpret_cast<uint64_t>(dst + logical * 128u),
                    reinterpret_cast<uint64_t>(src + r * GatherPayload), 128u
                );
                wse::detail::tile_copy(
                    reinterpret_cast<uint64_t>(dst + 10240u + logical * 4u),
                    reinterpret_cast<uint64_t>(src + r * GatherPayload + 128u), 4u
                );
            }
        }
        if (query) {
            const auto *b_grp = reinterpret_cast<const wse::CollectiveGroup<64> *>(ws + BcastTblOff);
            constexpr size_t BBufOff = (sizeof(wse::CollectiveGroup<64>) + 3u) & ~3u;
            const auto *b_bufs =
                reinterpret_cast<const std::array<wse::CollectiveBuffer, 64> *>(ws + BcastTblOff + BBufOff);
            wse::broadcast(args, *b_grp, *b_bufs, BcastPayload);
        }
    }
    pipe_sync();
    block.sync();
    if (receiver && query && hdr->managed) {
        const auto &out = *reinterpret_cast<const Tensor *>(args[2]);
        constexpr uint32_t Chunk = BcastPayload / 4u;
        wse::detail::tile_copy(
            out.buffer.addr + out.start_offset + pe * Chunk, reinterpret_cast<uint64_t>(ws + RootDstOff + pe * Chunk),
            Chunk
        );
    }
    pipe_sync();
    block.sync();
    group.sync();
}
