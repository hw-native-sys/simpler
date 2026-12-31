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
constexpr uint32_t GatherPayload = 8192u;
constexpr uint32_t A2APayload = 4096u;
constexpr uint32_t BcastPayload = 32768u;
constexpr uint32_t Buf0Off = 0u;
constexpr uint32_t Buf1Off = Buf0Off + 32768u;
constexpr uint32_t Buf2Off = Buf1Off + 32768u;
constexpr uint32_t MetaBase = Buf2Off + 32768u;
constexpr uint32_t HeaderOff = 100352u - 64u;
constexpr uint32_t GatherTblOff = MetaBase + 320u;
constexpr uint32_t A2ATblOff = MetaBase + 512u;
constexpr uint32_t BcastRootTblOff = MetaBase + 896u;
constexpr uint32_t BcastRecvTblOff = MetaBase + 1152u;
constexpr uint32_t Absent = 0xffffffffu;

template <size_t N>
void run_bcast(int64_t *args, const uint8_t *tbl) {
    const auto &grp = *reinterpret_cast<const wse::CollectiveGroup<N> *>(tbl);
    constexpr size_t BufOff = (sizeof(wse::CollectiveGroup<N>) + 3u) & ~3u;
    const auto &bufs = *reinterpret_cast<const std::array<wse::CollectiveBuffer, N> *>(tbl + BufOff);
    wse::broadcast(args, grp, bufs, BcastPayload);
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, args[3]);
    auto block = wse::init_block_group(args);
    const unsigned pe = get_pe_id();
    pipe_sync();
    group.sync();
    const unsigned role = args[4];
    const bool receiver = role & 1u;
    const bool source = role & 2u;
    auto address = [&](unsigned index) {
        const auto &view = *reinterpret_cast<const Tensor *>(args[index]);
        return reinterpret_cast<const uint8_t *>(view.buffer.addr + view.start_offset);
    };
    auto field = [&](unsigned offset) {
        return address(0) + (offset - (role >> 2));
    };
    const auto *header = source && receiver ? field(HeaderOff) : address(source ? 1 : receiver ? 2 : 0);
    const auto *flags = reinterpret_cast<const uint32_t *>(header);
    const bool active = source || receiver;
    const auto root = active ? flags[2] : *reinterpret_cast<const uint32_t *>(address(1));
    const auto receive = active ? flags[3] : *reinterpret_cast<const uint32_t *>(address(2));
    if (pe == 0) {
        if (flags[0]) {
            const auto *g_grp = reinterpret_cast<const wse::CollectiveGroup<4> *>(field(GatherTblOff));
            constexpr size_t GBufOff = (sizeof(wse::CollectiveGroup<4>) + 3u) & ~3u;
            const auto *g_bufs =
                reinterpret_cast<const std::array<wse::CollectiveBuffer, 4> *>(field(GatherTblOff) + GBufOff);
            wse::gather(args, *g_grp, *g_bufs, GatherPayload);
        }
        if (flags[1]) {
            // Transpose [4 heads, 8 tokens, 1024 B] -> [8 tokens, 4 heads, 1024 B].
            for (unsigned t = 0; t < 8u; ++t) {
                for (unsigned m = 0; m < 4u; ++m) {
                    wse::detail::tile_copy(
                        reinterpret_cast<uint64_t>(field(Buf1Off) + (t * 4u + m) * 1024u),
                        reinterpret_cast<uint64_t>(field(Buf0Off) + (m * 8u + t) * 1024u), 1024u
                    );
                }
            }
            const auto *a_grp = reinterpret_cast<const wse::CollectiveGroup<8> *>(field(A2ATblOff));
            constexpr size_t ABufOff = (sizeof(wse::CollectiveGroup<8>) + 3u) & ~3u;
            const auto *a_bufs =
                reinterpret_cast<const std::array<wse::CollectiveBuffer, 8> *>(field(A2ATblOff) + ABufOff);
            wse::alltoall(args, *a_grp, *a_bufs, A2APayload);
            // Inverse-permute sender slot s (d = s / 2, h = s % 2) and head m -> logical head 4*(4*h + m) + d.
            for (unsigned s = 0; s < 8u; ++s) {
                const unsigned d = s / 2u, h = s % 2u;
                for (unsigned m = 0; m < 4u; ++m) {
                    const unsigned head = 4u * (4u * h + m) + d;
                    wse::detail::tile_copy(
                        reinterpret_cast<uint64_t>(field(Buf0Off) + head * 1024u),
                        reinterpret_cast<uint64_t>(field(Buf2Off) + (s * 4u + m) * 1024u), 1024u
                    );
                }
            }
        }
    }
    pipe_sync();
    block.sync();
    group.sync();
    if (pe == 0) {
        // Rank 0 of wse::broadcast never waits on receivers; issue all 16 roots concurrently, then receive.
        if (root != Absent) {
            if (flags[4] == 5u) run_bcast<5>(args, field(BcastRootTblOff));
            else if (flags[4] == 6u) run_bcast<6>(args, field(BcastRootTblOff));
            else __builtin_trap();
        }
        if (receive != Absent) {
            if (flags[5] == 5u) run_bcast<5>(args, field(BcastRecvTblOff));
            else if (flags[5] == 6u) run_bcast<6>(args, field(BcastRecvTblOff));
            else __builtin_trap();
        }
    }
    pipe_sync();
    block.sync();
    if (receiver && flags[6]) {
        const auto &out = *reinterpret_cast<const Tensor *>(args[1]);
        constexpr uint32_t Chunk = BcastPayload / 4u;
        wse::detail::tile_copy(
            out.buffer.addr + out.start_offset + pe * Chunk, reinterpret_cast<uint64_t>(field(Buf2Off) + pe * Chunk),
            Chunk
        );
    }
    pipe_sync();
    block.sync();
    group.sync();
}
