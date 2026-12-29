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
constexpr uint32_t Words = 4096;
constexpr uint32_t Bytes = sizeof(uint32_t);

uint32_t *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
}

}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    const auto lane = static_cast<uint32_t>(get_pe_id());
    const auto *dst = data(args[1]) + lane * 2 * Words;
    const uint64_t src = uint64_t(args[10]) + lane * Words * Bytes;
    const uint64_t local_dst = uint64_t(args[11]) + lane * 2 * Words * Bytes;
    const uint64_t notice = uint64_t(args[12]) + lane * 2 * Bytes;
    const uint32_t next_rank = args[3], next_device = args[4], prev_device = args[5], epoch = args[6];
    const uint64_t next_dst = args[7], next_notice = args[8], next_src = args[9];
    // Every destination services inbound Writes from the previous Device and
    // returning Reads from the next Device in the same single-payload pool.
    const auto push = wse::urma_write(
        args, src, next_rank, next_dst + lane * 2 * Words * Bytes, Words * Bytes, next_notice + lane * 2 * Bytes, epoch
    );
    const auto pull = wse::urma_read(
        args, next_rank, next_src + lane * Words * Bytes, local_dst + Words * Bytes, Words * Bytes, notice + Bytes,
        epoch
    );
    urma_test::complete(args, pull);
    urma_test::complete(args, push);
    wse::urma_wait_notify(args, notice, epoch);
    wse::urma_wait_notify(args, notice + Bytes, epoch);
    const uint32_t pushed = epoch * 1000000 + prev_device * 10000 + lane * Words;
    const uint32_t pulled = epoch * 1000000 + next_device * 10000 + lane * Words;
    for (uint32_t i = 0; i < Words; ++i) {
        if (dst[i] != pushed + i || dst[Words + i] != pulled + i)
            throw std::runtime_error("URMA mixed pool contention payload mismatch");
    }
}
