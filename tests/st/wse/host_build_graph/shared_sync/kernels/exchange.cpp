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
#include <pto/pto-inst.hpp>
#include <wse/pipe_sync.h>
#include "intrinsic.h"
#include "tensor.h"
#include <chrono>
#include <stdexcept>
static uint64_t address(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype);
}
static void wait_value(const uint64_t *word, uint64_t value) {
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(word, __ATOMIC_ACQUIRE) < value)
        if (std::chrono::steady_clock::now() >= end) throw std::runtime_error("ready/ack protocol timeout");
}
extern "C" void kernel_entry(int64_t *args) {
    auto *input = reinterpret_cast<float *>(address(args[0]));
    auto *payload = reinterpret_cast<float *>(address(args[1]));
    auto *output = reinterpret_cast<float *>(address(args[2]));
    auto *observed = reinterpret_cast<uint64_t *>(address(args[3]));
    auto *ready = reinterpret_cast<uint64_t *>(args[4]), *ack = reinterpret_cast<uint64_t *>(args[5]);
    const uint64_t first = args[6];
    const bool producer = args[7];
    observed[0] = reinterpret_cast<uint64_t>(ready);
    observed[1] = reinterpret_cast<uint64_t>(ack);
    observed[2] = get_kernel_sync_region(args).base;
    observed[3] = get_core_id();
    observed[4] = get_pe_id();
    observed[5] = reinterpret_cast<uint64_t>(payload);
    observed[6] = first;
    pto::Tile<pto::Location::Vec, float, 1, 128> tile;
    for (uint32_t round = 0; round < 2; ++round) {
        if (producer) {
            wait_value(ack, first + round);
            pto::global_tensor<float, pto::RowMajor<1, 128>> source(input + round * 128), target(payload);
            pto::TLOAD(tile, source);
            pto::TSTORE(target, tile);
            pipe_sync();
            __atomic_store_n(ready, first + round + 1, __ATOMIC_RELEASE);
        } else {
            wait_value(ready, first + round + 1);
            pto::global_tensor<float, pto::RowMajor<1, 128>> source(payload), target(output + round * 128);
            pto::TLOAD(tile, source);
            pto::TSTORE(target, tile);
            pipe_sync();
            __atomic_store_n(ack, first + round + 1, __ATOMIC_RELEASE);
        }
    }
    if (producer) wait_value(ack, first + 2);
}
