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
    auto *arena = wo_projection::pointer<uint8_t>(args[0]);
    [[maybe_unused]] auto *gm = wo_projection::pointer<uint8_t>(args[1]);
    const unsigned rank = args[2], pe = get_pe_id();
    auto lane = wse::init_group(args, pe);
    exchange::Segment spans[8];
    for (unsigned token = 0; token < 8; ++token)
        spans[token] = {rank % 64, 2 * (5120 * token + 64 * rank), 128 * token, 128};
    exchange::gather_segments(
        args, lane, pe, spans, 8, gm + wo_projection::PublishedComplete, wo_projection::CompleteBytes,
        arena + wo_projection::Output, 1024
    );
}
