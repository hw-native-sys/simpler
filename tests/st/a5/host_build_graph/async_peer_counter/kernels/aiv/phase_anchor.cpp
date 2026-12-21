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
#include "../device.h"
#include "async_kernel_api.h"

using namespace peer_counter;

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    auto *signal = data<int32_t>(args[0]);
    auto *result = data<int32_t>(args[1]);
    auto *comm = reinterpret_cast<__gm__ const CommContext *>(args[2]);
    const uint32_t rank = static_cast<uint32_t>(args[3]);
    const int64_t role = args[4];
    const int32_t block = get_block_idx(args);
    const uint64_t start = now();
    if (role == 0) {
        // Pre-computation gives the placer an earlier phase with free lanes.
        while (now() - start < ticks_per_ms() / 10) {}
        return;
    }
    if (role == 1) {
        if (block >= 2) return;
        uint64_t remote = 0;
        if (peer_region(comm, rank, reinterpret_cast<uint64_t>(signal), kSignalWords * sizeof(int32_t), &remote))
            send_notification(reinterpret_cast<__gm__ int32_t *>(remote), 1, pto::comm::NotifyOp::AtomicAdd);
        return;
    }
    if (block != 0) return;
    // A missing publication must fail the synchronous wait without hanging CI.
    while (signal_value(signal) < 1) {
        if (now() - start >= 1000 * ticks_per_ms()) {
            *result = -1;
            flush_line(result);
            return;
        }
    }
    const uint64_t received = now();
    while (now() - received < ticks_per_ms() / 50) {}
    *result = 1;
    flush_line(result);
}
