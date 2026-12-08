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
#include "common.h"
extern "C" void kernel_entry(int64_t *args) {
    auto *local = arena(args), *shared = data(args[1]);
    const unsigned head = args[2], pe = get_pe_id();
    auto group = wse::init_group(args, head / 8);
    auto block = wse::init_block_group(args);
    if (group.size() != 32 || group.rank() != 4 * (head % 8) + pe || block.size() != 4)
        throw std::runtime_error("WO_input merged head-group rank mismatch");
    const unsigned device_base = group.member(group.rank()).device_id / 4 * 4;
    const auto *prefix = reinterpret_cast<const uint32_t *>(local + wi::Prefix);
    for (unsigned r = 0; r < 9; ++r)
        if (prefix[r] != 4224 * r)
            throw std::runtime_error("WO_input packet prefix mismatch");
    auto *packet = local + wi::Packet;
    copy_quarter(shared + wi::GmPacket + 4224 * head + 1056 * pe, packet + prefix[head % 8] + 1056 * pe);
    pipe_sync();
    group.sync();
    for (unsigned peer = 0; peer < 8; ++peer)
        if (peer != head % 8) {
            const auto member = group.member(4 * peer + pe);
            const auto logical = 8 * (head / 8) + peer;
            if (member.device_id != device_base + logical % 4 || member.core_id != logical / 4 || member.pe_id != pe)
                throw std::runtime_error("WO_input ordered merged peer mismatch");
            dma(args, packet + prefix[peer] + 1056 * pe, shared + wi::GmPacket + 4224 * logical + 1056 * pe, 1, 1056,
                1056, 1056);
        }
    group.sync();
    block.sync();
    for (unsigned token = 2 * pe; token < 2 * pe + 2; ++token)
        for (unsigned h = 0; h < 8; ++h) {
            for (unsigned j = 0; j < 512; j += 128)
                bytes_copy<128>(local + wi::Codes + 4096 * token + 512 * h + j, packet + prefix[h] + 512 * token + j);
            bytes_copy<16>(local + wi::Scales + 128 * token + 16 * h, packet + prefix[h] + 4096 + 16 * token);
        }
    pipe_sync();
    observe(args, 2);
}
