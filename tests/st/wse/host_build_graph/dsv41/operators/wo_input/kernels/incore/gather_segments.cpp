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
    const unsigned rank = args[2], pe = get_pe_id(), part = args[3];
    auto lane = wse::init_group(args, pe);
    if (lane.size() != (rank % 4 == 3 ? 23 : 24) || lane.rank() != rank / 4)
        throw std::runtime_error("WO_input FA gather rank mismatch");
    if (part == 0) {
        for (unsigned root = 0; root < 16; ++root)
            if (wi::Roots[root] == rank) {
                V<BF, 128> value;
                for (unsigned head = 0; head < 32; ++head) {
                    auto *src = reinterpret_cast<BF *>(local + wi::Fa) + 512 * head + 128 * pe;
                    auto *dst = reinterpret_cast<BF *>(shared + wi::GmFa) + 16384 * root + 512 * head + 128 * pe;
                    G<BF, 1, 128> in(src), out(dst);
                    TLOAD(value, in);
                    TSTORE(out, value);
                }
            }
        pipe_sync();
        lane.sync();
        return;
    }
    if (rank < 64) {
        auto *src = shared + wi::GmFa + 32768 * (rank / 32) + 1024 * (rank % 32) + 256 * pe;
        auto *dst = local + wi::Heads + 256 * pe;
        dma(args, dst, src, 8, 256, 65536, 1024);
    }
    lane.sync();
    observe(args, 0);
}
