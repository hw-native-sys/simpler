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
#include "wse/urma.h"
#include "tensor.h"
#include <stdexcept>

namespace {
constexpr uint64_t LANE_WORDS = 24576;
constexpr uint64_t LINEAR_WORDS = 20481;
constexpr uint64_t QUANTUM_WORDS = 4096 / sizeof(uint32_t);
constexpr uint64_t WORD = sizeof(uint32_t);

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[3], rank = args[4];
    const uint64_t dst = args[5], src = args[6], notices = args[7];
    const uint64_t lane = get_pe_id(), base = lane * LANE_WORDS;
    if (get_core_id() == 2) {
        auto *input = data(args[0]);
        for (uint64_t i = base; i < base + LANE_WORDS; ++i)
            input[i] = device * 50000 + i;
        const auto notify = dst + (2 * LANE_WORDS + 2 * lane) * WORD;
        const auto linear =
            wse::urma_write(args, dst + base * WORD, src + base * WORD, rank, LINEAR_WORDS * WORD, notify);
        const auto strided = wse::urma_submit(
            args, {dst + (base + LINEAR_WORDS + 16) * WORD, src + (base + LINEAR_WORDS) * WORD, 4, 512 * WORD,
                   768 * WORD, 1024 * WORD, notify + WORD, rank}
        );
        wse::urma_wait_source(args, strided);
        wse::urma_wait_source(args, linear);
        return;
    }

    const uint64_t counter = notices + 2 * lane * WORD;
    wse::urma_wait_notify(args, wse::urma_subscribe(args, counter, QUANTUM_WORDS * WORD));
    const auto *received = data(args[1]) + base;
    for (uint64_t i = 1; i < QUANTUM_WORDS; ++i)
        if (received[i] != received[0] + i) throw std::runtime_error("URMA prefix not visible at Notify");
    wse::urma_wait_notify(args, wse::urma_subscribe(args, counter, LINEAR_WORDS * WORD));
    wse::urma_wait_notify(args, wse::urma_subscribe(args, counter + WORD, 4 * 512 * WORD));
}
