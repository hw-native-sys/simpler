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
#include <wse/group.h>
extern "C" void kernel_entry(int64_t *args) {
    auto *arena = own_arena(args), *shared = bytes(args[1]);
    const unsigned rank = args[2], pe = get_pe_id();
    auto lane = wse::init_group(args, pe);
    if (lane.rank() != rank || lane.size() != 80)
        throw std::runtime_error("WO gather logical lane rank mismatch");
    lane.sync();
    auto *src = reinterpret_cast<BF *>(shared + wo::SharedComplete) + 40960 * (rank % 64) + 64 * rank + 16 * pe;
    auto *dst = reinterpret_cast<BF *>(arena + wo::Output) + 16 * pe;
    dma(args, dst, src, 8, 32, 10240, 128);
    lane.sync();
    record(args, 3);
}
