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
#include <wse/collective.h>
#include <wse/group.h>
#include <wse/pipe_sync.h>

extern "C" void kernel_entry(int64_t *args) {
    auto group = wse::init_group(args, args[2]);
    auto block = wse::init_block_group(args);
    const unsigned pe = get_pe_id();
    pipe_sync();
    group.sync();
    const auto &frame = *reinterpret_cast<const Tensor *>(args[0]);
    auto *ws = reinterpret_cast<uint8_t *>(frame.buffer.addr + frame.start_offset);
    const bool receiver = args[3];
    const auto &delivery = *reinterpret_cast<const Tensor *>(args[1]);
    const auto *remote = reinterpret_cast<const uint8_t *>(delivery.buffer.addr + delivery.start_offset);
    if (pe == 0) {
        const auto *plan = receiver ? ws + 64u : remote;
        const auto &hdr = *reinterpret_cast<const wse::CollectiveGroup<120> *>(plan);
        const auto send_count = *reinterpret_cast<const uint32_t *>(plan + sizeof(hdr));
        const auto &recv = *reinterpret_cast<const wse::AllToAllVReceive *>(plan + sizeof(hdr) + 4u);
        const auto *sends = reinterpret_cast<const wse::AllToAllVSend *>(plan + sizeof(hdr) + 12u);
        if (send_count || recv.remote_bytes) wse::alltoallv(args, hdr, sends, send_count, recv);
    }
    pipe_sync();
    block.sync();
    const uint32_t managed_copy = *reinterpret_cast<const uint32_t *>(ws + 56u);
    if (receiver && managed_copy) {
        const auto &out = *reinterpret_cast<const Tensor *>(args[1]);
        constexpr uint32_t Chunk = 2048u / 4u;
        wse::detail::tile_copy(
            out.buffer.addr + out.start_offset + pe * Chunk, reinterpret_cast<uint64_t>(ws + 2048u + pe * Chunk), Chunk
        );
    }
    pipe_sync();
    block.sync();
    group.sync();
}
