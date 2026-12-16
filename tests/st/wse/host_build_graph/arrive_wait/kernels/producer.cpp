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
#include "../common/transport.h"
#include "wse/counter.h"
#include "wse/pipe_sync.h"

extern "C" void kernel_entry(int64_t *args) {
    const unsigned rank = args[3], count = args[4];
    auto ready = wse::init_counter(args, 0);
    auto consumed = wse::init_counter(args, 1);
    auto *seed = handoff::data<uint32_t>(args[0]);
    auto *resident = handoff::data<uint32_t>(args[1]);
    auto *shared = handoff::data<uint32_t>(args[2]);
    for (unsigned round = 1; round <= handoff::Rounds; ++round) {
        handoff::Tile value, next;
        pto::global_tensor<uint32_t, pto::RowMajor<handoff::Rows, handoff::Columns>> input(seed), output(resident);
        pto::TLOAD(value, input);
        pto::TADDS(next, value, uint32_t(1000 * round));
        pto::TSTORE(output, next);
        pipe_sync();
        handoff::publish(resident, shared, rank, count);
        pipe_sync();
        wse::arrive(ready);
        // No source buffer can be overwritten until every consumer acknowledges.
        wse::wait_until(consumed, uint64_t(round) * count);
    }
}
