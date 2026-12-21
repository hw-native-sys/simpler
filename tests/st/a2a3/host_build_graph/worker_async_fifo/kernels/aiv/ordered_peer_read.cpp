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
#include "../device_gate.h"
#include "platform_comm/comm_context.h"
#include "tensor.h"

namespace {
inline __aicore__ void publish(__gm__ DeviceGateWord *word, int64_t value) {
    word->value = value;
    dcci(word, cache_line_t::SINGLE_CACHE_LINE, dcci_dst_t::CACHELINE_OUT);
    dsb(static_cast<mem_dsb_t>(0));
}
}  // namespace

extern "C" __aicore__ __attribute__((always_inline)) void kernel_entry(__gm__ int64_t *args) {
    auto *local = reinterpret_cast<__gm__ Tensor *>(args[0]);
    auto *output = reinterpret_cast<__gm__ Tensor *>(args[1]);
    auto *gate = reinterpret_cast<__gm__ Tensor *>(args[2]);
    auto *order = reinterpret_cast<__gm__ Tensor *>(args[3]);
    auto *comm = reinterpret_cast<__gm__ CommContext *>(args[4]);
    const int64_t phase = args[5];
    auto *words = reinterpret_cast<__gm__ DeviceGateWord *>(order->buffer.addr);
    if (phase == 2) {
        // Sample once, before the first peer load. A late host poll cannot
        // turn an early start into a successful observation.
        dcci(&words[0], cache_line_t::SINGLE_CACHE_LINE);
        dsb(static_cast<mem_dsb_t>(0));
        publish(&words[1], words[0].value);
        set_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_S, PIPE_MTE2, EVENT_ID0);
    }

    if (!comm || comm->rankNum != 2 || comm->rankId >= 2) return;
    const uint64_t offset = local->buffer.addr + local->start_offset * sizeof(float) - comm->windowsIn[comm->rankId];
    auto *peer = reinterpret_cast<__gm__ float *>(comm->windowsIn[1u - comm->rankId] + offset);
    auto *dst = reinterpret_cast<__gm__ float *>(output->buffer.addr) + output->start_offset;
    using Shape = pto::Shape<1, 1, 1, 8, 128>;
    using Stride = pto::Stride<1024, 1024, 1024, 128, 1>;
    using GlobalData = pto::GlobalTensor<float, Shape, Stride>;
    pto::Tile<pto::TileType::Vec, float, 8, 128> tile;
    pto::TASSIGN(tile, 0);
    for (uint32_t chunk = 0; chunk < 16; ++chunk) {
        if (chunk == 8 && phase && !wait_device_gate(gate->buffer.addr)) return;
        GlobalData source(peer + chunk * 1024);
        GlobalData destination(dst + chunk * 1024);
        pto::TLOAD(tile, source);
        set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
        pto::TSTORE(destination, tile);
        set_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_MTE2, EVENT_ID0);
    }
    if (phase == 1) {
        set_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        wait_flag(PIPE_MTE3, PIPE_S, EVENT_ID0);
        publish(&words[0], 1);
    }
    pipe_barrier(PIPE_ALL);
}
