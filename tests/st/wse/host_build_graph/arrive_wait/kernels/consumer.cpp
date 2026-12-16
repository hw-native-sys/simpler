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
    const unsigned rank = args[4], count = args[5], device_order = args[6];
    const bool late = args[7];
    auto ready = wse::init_counter(args, 0);
    auto consumed = wse::init_counter(args, 1);
    auto others = wse::init_counter(args, 2);
    auto *resident = handoff::data<uint32_t>(args[0]);
    auto *shared = handoff::data<uint32_t>(args[1]);
    auto *output = handoff::data<uint32_t>(args[2]);
    auto *routes = handoff::data<uint64_t>(args[3]);
    for (unsigned round = 1; round <= handoff::Rounds; ++round) {
        wse::wait_until(ready, uint64_t(round) * count);
        if (late && rank + 1 == count) wse::wait_until(others, uint64_t(round) * (count - 1));
        handoff::Tile sum;
        pto::TEXPANDS(sum, 0u);
        for (unsigned source = 0; source < count; ++source) {
            handoff::Tile value;
            handoff::load(
                value, resident, shared, rank, source, device_order, round, routes + ((round - 1) * count + source) * 8
            );
            pto::TADD(sum, sum, value);
        }
        pto::global_tensor<uint32_t, pto::RowMajor<handoff::Rows, handoff::Columns>> target(
            output + (round - 1) * handoff::Elements
        );
        pto::TSTORE(target, sum);
        pipe_sync();
        wse::arrive(consumed);
        if (late && rank + 1 != count) wse::arrive(others);
    }
}
