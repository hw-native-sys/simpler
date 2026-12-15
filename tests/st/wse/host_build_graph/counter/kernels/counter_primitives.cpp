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
#include "wse/counter.h"
#include "wse/group.h"
#include "wse/pipe_sync.h"
#include "tensor.h"
#include <pto/pto-inst.hpp>
static uint32_t *data(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(t.buffer.addr + t.start_offset);
}
static void handoff(int64_t *args, const wse::Counter &ready, const wse::Counter &consumed) {
    const uint32_t rank = args[2], count = args[3] / 2, role = args[5];
    using Tile = pto::VecTileM16<uint32_t, 1, 1>;
    for (uint32_t round = 1; round <= 3; ++round) {
        Tile value;
        if (role == 0) {
            pto::TEXPANDS(value, 100 * round + rank);
            pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> output(data(args[0]) + rank);
            pto::TSTORE(output, value);
            pipe_sync();
            wse::arrive(ready);
            wse::wait_until(consumed, uint64_t(round) * count);
        } else {
            wse::wait_until(ready, uint64_t(round) * count);
            Tile sum;
            pto::TEXPANDS(sum, 0u);
            for (uint32_t i = 0; i < count; ++i) {
                pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> input(data(args[0]) + i);
                pto::TLOAD(value, input);
                pto::TADD(sum, sum, value);
            }
            for (uint32_t replica = 0; replica < 2; ++replica) {
                pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> output(data(args[1]) + 3 * replica + round - 1);
                pto::TSTORE(output, sum);
            }
            pipe_sync();
            wse::arrive(consumed);
        }
    }
}
extern "C" void kernel_entry(int64_t *args) {
    auto ready = wse::init_counter(args, 0);
    auto consumed = wse::init_counter(args, 1);
    if (args[4] == 10) {
        handoff(args, ready, consumed);
        return;
    }
    const uint32_t pe = get_pe_id() == 1 ? 0 : 1;
    const uint32_t rank = 2 * uint32_t(args[2]) + pe, count = args[3], mode = args[4];
    if (mode == 1) {
        for (uint32_t i = 0; i < 12; ++i) {
            auto extra = wse::init_counter(args, 2 + i);
            if (wse::wait_until(extra, 4) < 5) throw std::runtime_error("counter initial value lost");
            wse::arrive(extra);
            wse::wait_until(extra, 5 + count);
        }
        for (uint32_t i = 0; i < 8; ++i)
            wse::init_group(args, i).sync();
    }
    if (mode == 6 && rank == 0) throw std::runtime_error("injected counter producer failure");
    if (mode == 4) wse::wait_until(ready, 1);
    using Tile = pto::VecTileM16<uint32_t, 1, 1>;
    for (uint32_t round = 1; round <= 3; ++round) {
        Tile value;
        pto::TEXPANDS(value, 100 * round + rank);
        pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> slot(data(args[0]) + rank);
        pto::TSTORE(slot, value);
        pipe_sync();
        wse::arrive(ready);
        // The caller can execute independent PTO work before entering its wait.
        Tile sum;
        pto::TEXPANDS(sum, 0u);
        wse::wait_until(ready, uint64_t(round + args[5]) * count);
        if (mode == 8) {
            pto::TEXPANDS(sum, uint32_t(wse::wait_until(ready, uint64_t(round) * count)));
        }
        for (uint32_t i = 0; mode != 8 && i < count; ++i) {
            pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> input(data(args[0]) + i);
            pto::TLOAD(value, input);
            pto::TADD(sum, sum, value);
        }
        pto::global_tensor<uint32_t, pto::RowMajor<1, 1>> output(data(args[1]) + 3 * pe + round - 1);
        pto::TSTORE(output, sum);
        pipe_sync();
        wse::arrive(consumed);
        wse::wait_until(consumed, uint64_t(round + args[5]) * count);
    }
}
