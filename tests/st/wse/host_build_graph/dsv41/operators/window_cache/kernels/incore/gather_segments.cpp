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
    using namespace window_cache;
    auto *arena = local_arena(args);
    auto *gm = data<uint8_t>(args[1]);
    const unsigned owner = args[3], pe = get_pe_id(), part = args[4];
    auto lane = wse::init_group(args, pe);
    if (lane.rank() != owner / 4 || lane.size() != (owner % 4 == 3 ? 29 : 30))
        throw std::runtime_error("cache gather rank mismatch");
    if (part == 0) {
        if (owner < 64) {
            auto *query = reinterpret_cast<uint8_t *>(local_tensor<uint16_t>(args, 2));
            for (unsigned token = 0; token < 8; ++token)
                copy_bytes(gm + GmQuery + owner * 8192 + token * 1024 + 256 * pe, query + token * 1024 + 256 * pe, 256);
        }
        if (owner >= 80 && owner < 112) {
            copy_bytes(gm + GmShard + (owner - 80) * 136 + 32 * pe, arena + Shard + 32 * pe, 32);
            copy_bytes(gm + GmShard + (owner - 80) * 136 + 128 + 2 * pe, arena + Shard + 128 + 2 * pe, 2);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    if (*at<uint64_t>(arena, Active)) {
        const unsigned column = owner % 6, token = 2 * (owner / 30) + (column >= 3), half = column % 3;
        for (unsigned head = 0; head < 32; ++head)
            dma_read(
                args, arena + Query + 1024 * head + 256 * pe,
                gm + GmQuery + (32 * half + head) * 8192 + 1024 * token + 256 * pe, 256);
        for (unsigned rank = 0; rank < 32; ++rank) {
            const unsigned t = rank / 4, chunk = rank % 4;
            dma_read(args, arena + Received + 544 * t + 128 * chunk + 32 * pe, gm + GmShard + rank * 136 + 32 * pe, 32);
            dma_read(
                args, arena + Received + 544 * t + 512 + 8 * chunk + 2 * pe, gm + GmShard + rank * 136 + 128 + 2 * pe,
                2);
        }
    }
    pipe_sync();
    lane.sync();
}
