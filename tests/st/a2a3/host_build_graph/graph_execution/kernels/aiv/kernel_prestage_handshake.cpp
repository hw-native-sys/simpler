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

#include <cstdint>
#include <pto/pto-inst.hpp>
#include "tensor.h"
#include "intrinsic.h"
#include "../../../worker_async_fifo/kernels/device_gate.h"
extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    auto *t = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *out = reinterpret_cast<__gm__ uint64_t *>(t->buffer.addr);
    const int block = get_block_idx(args);
    const auto address = static_cast<uint64_t>(args[1]);
    if (block == 0) {
        if (!wait_device_gate(address)) return;
    } else if (address != 0) {
        // Only block zero publishes the acknowledgement. Every block stays
        // resident until the host releases the shared cache-line gate.
        auto *gate = reinterpret_cast<__gm__ DeviceGateWord *>(address);
        const uint64_t started = device_gate_ticks();
        while (true) {
            dcci(&gate[1], cache_line_t::SINGLE_CACHE_LINE);
            dsb((mem_dsb_t)0);
            if (gate[1].value == 1) break;
            if (device_gate_ticks() - started >= 10ULL * PLATFORM_PROF_SYS_CNT_FREQ) return;
        }
    }
    out[block * 16] += 1;
    dcci(out + block * 16, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb((mem_dsb_t)0);
}
