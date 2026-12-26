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
constexpr uint64_t LINEAR_WORDS = 20480;
constexpr uint64_t WORD = sizeof(uint32_t);

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

void complete(int64_t *args, wse::UrmaEvent event) {
    wse::urma_wait(args, event);
    if (!wse::urma_test(args, event)) throw std::runtime_error("URMA event incomplete after wait");
    wse::urma_release(args, event);
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[3], peer = args[4], epoch = args[5];
    if (device == peer) return;

    const uint64_t lane = get_pe_id(), base = lane * LANE_WORDS, notice = lane * 3 * WORD;
    if (get_core_id() == 2) {
        auto *src = data(args[0]);
        for (uint64_t i = base; i < base + LANE_WORDS; ++i)
            src[i] = epoch * 1000000 + device * 50000 + i;

        const wse::UrmaWindow from{device, 2, 1, 1}, to{peer, 8, 2, args[6] == 1 ? 2u : 1u}, ready{peer, 8, 3, 1};
        const auto linear = wse::urma_submit(
            args, {from, to, base * WORD, base * WORD, 1, LINEAR_WORDS * WORD, 0, 0, ready, notice, epoch}
        );
        const auto strided = wse::urma_submit(
            args, {from, to, (base + LINEAR_WORDS) * WORD, (base + LINEAR_WORDS + 16) * WORD, 4, 512 * WORD, 768 * WORD,
                   1024 * WORD, ready, notice + WORD, epoch}
        );
        complete(args, strided);
        complete(args, linear);
        // Suppress one peer notification after the other writes have completed.
        if (args[6] == 3 && device < peer && lane == 0) return;
        const auto empty = wse::urma_submit(args, {from, to, 0, 0, 0, 0, 0, 0, ready, notice + 2 * WORD, epoch});
        if (args[6] == 2) {
            wse::urma_wait(args, empty);
            return;  // Intentional outstanding ticket at kernel retirement.
        }
        complete(args, empty);
        return;
    }

    const wse::UrmaWindow ready{device, 8, 3, 1};
    const auto *dst = data(args[1]) + base;
    const uint32_t expected = epoch * 1000000 + peer * 50000 + base;
    wse::urma_wait_notify(args, ready, notice, epoch);
    for (uint32_t i = 0; i < LINEAR_WORDS; ++i)
        if (dst[i] != expected + i) throw std::runtime_error("URMA contiguous payload not visible at Notify");
    wse::urma_wait_notify(args, ready, notice + WORD, epoch);
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t i = 0; i < 512; ++i) {
            if (dst[LINEAR_WORDS + 16 + row * 1024 + i] != expected + LINEAR_WORDS + row * 768 + i)
                throw std::runtime_error("URMA strided payload not visible at Notify");
        }
    }
    const bool missing = args[6] == 3 && device > peer && lane == 0;
    wse::urma_wait_notify(args, ready, notice + 2 * WORD, epoch, missing ? 1000 : 30000);
}
