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
    const unsigned rank = args[2], phase = args[3], pe = get_pe_id();
    auto lane = wse::init_group(args, pe);
    if (lane.rank() != rank / 4 || lane.size() != 16) throw std::runtime_error("WO logical lane rank mismatch");
    auto *partial = reinterpret_cast<float *>(arena + wo::Partial) + 10240 * pe;
    auto *published = reinterpret_cast<float *>(shared + wo::SharedPartial) + 40960 * rank + 10240 * pe;
    auto *reduced = reinterpret_cast<float *>(shared + wo::SharedReduced) + 40960 * rank + 10240 * pe;
    auto *stage = reinterpret_cast<float *>(arena + wo::Stage) + 10240 * pe;
    V<float, 1, 32> input, sum;
    if (phase == 0) {
        for (unsigned c = 0; c < 320; ++c) {
            G<float, 1, 32> src(partial + 32 * c), dst(published + 32 * c);
            TLOAD(input, src);
            TSTORE(dst, input);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    if (phase == 1) {
        for (unsigned c = rank; c < 320; c += 64) {
            auto *src = reinterpret_cast<float *>(shared + wo::SharedPartial) + 10240 * pe + 32 * c;
            dma(args, stage, src, 64, 128, 163840, 128);
            for (unsigned r = 0; r < 64; ++r) {
                G<float, 1, 32> row(stage + 32 * r);
                TLOAD(input, row);
                if (r == 0) TMOV(sum, input);
                else
                    TADD(sum, sum, input);
            }
            G<float, 1, 32> own(partial + 32 * c), exchange(reduced + 32 * c);
            TSTORE(own, sum);
            TSTORE(exchange, sum);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    if (phase == 2) {
        for (unsigned owner = 0; owner < 64; ++owner) {
            if (owner == rank) continue;
            auto *src = reinterpret_cast<float *>(shared + wo::SharedReduced) + 40960 * owner + 10240 * pe + 32 * owner;
            dma(args, partial + 32 * owner, src, 5, 128, 8192, 8192);
        }
        pipe_sync();
        lane.sync();
        return;
    }
    V<BF, 1, 32> bf;
    auto *complete = reinterpret_cast<BF *>(arena + wo::Complete) + 10240 * pe;
    auto *exported = reinterpret_cast<BF *>(shared + wo::SharedComplete) + 40960 * rank + 10240 * pe;
    for (unsigned c = 0; c < 320; ++c) {
        G<float, 1, 32> src(partial + 32 * c);
        G<BF, 1, 32> dst(complete + 32 * c), gm(exported + 32 * c);
        TLOAD(input, src);
        TCVT<pto::LINX_RNE>(bf, input);
        TSTORE(dst, bf);
        TSTORE(gm, bf);
    }
    pipe_sync();
    record(args, 2);
}
