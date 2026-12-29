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
#include "urma_test_utils.h"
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

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[3], peer = args[4], epoch = args[5];
    if (device == peer) return;

    const uint32_t peer_rank = args[7];
    const uint64_t peer_dst = args[8], peer_notice = args[9];
    const uint64_t local_src = args[10], local_notice = args[11];
    const uint64_t lane = get_pe_id(), base = lane * LANE_WORDS, notice = lane * 3 * WORD;
    if (get_core_id() == 2) {
        auto *src = data(args[0]);
        for (uint64_t i = base; i < base + LANE_WORDS; ++i)
            src[i] = epoch * 1000000 + device * 50000 + i;

        const uint64_t dst = args[6] == 1 ? peer_dst + (uint64_t{1} << 47) : peer_dst;
        const auto rank = args[6] == 5 ? UINT32_MAX : peer_rank;
        // Deliberately pass a native pointer only in the negative contract test.
        const uint64_t logical_src = args[6] == 6 ? reinterpret_cast<uint64_t>(src) : local_src;
        const auto linear = wse::urma_write(
            args, logical_src + base * WORD, rank, dst + base * WORD, LINEAR_WORDS * WORD, peer_notice + notice, epoch
        );
        const auto strided = wse::urma_submit(
            args, {local_src + (base + LINEAR_WORDS) * WORD, dst + (base + LINEAR_WORDS + 16) * WORD, rank, 4,
                   512 * WORD, 768 * WORD, 1024 * WORD, peer_notice + notice + WORD, epoch}
        );
        urma_test::complete(args, strided);
        urma_test::complete(args, linear);
        if (args[6] == 3 && device < peer && lane == 0) return;
        const auto empty =
            wse::urma_submit(args, {local_src, dst, rank, 0, 0, 0, 0, peer_notice + notice + 2 * WORD, epoch});
        if (args[6] == 2) {
            wse::urma_wait(args, empty);
            return;
        }
        urma_test::complete(args, empty);
        return;
    }

    const auto *dst = data(args[1]) + base;
    const uint32_t expected = epoch * 1000000 + peer * 50000 + base;
    wse::urma_wait_notify(args, local_notice + notice, epoch);
    for (uint32_t i = 0; i < LINEAR_WORDS; ++i)
        if (dst[i] != expected + i) throw std::runtime_error("URMA contiguous payload not visible at Notify");
    wse::urma_wait_notify(args, local_notice + notice + WORD, epoch);
    for (uint32_t row = 0; row < 4; ++row) {
        for (uint32_t i = 0; i < 512; ++i) {
            if (dst[LINEAR_WORDS + 16 + row * 1024 + i] != expected + LINEAR_WORDS + row * 768 + i)
                throw std::runtime_error("URMA strided payload not visible at Notify");
        }
    }
    const bool missing = args[6] == 3 && device > peer && lane == 0;
    wse::urma_wait_notify(args, local_notice + notice + 2 * WORD, epoch, missing ? 1000 : 30000);
}
