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
#include <chrono>
#include <stdexcept>
#include <thread>

#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include <wse/pipe_sync.h>
#include "intrinsic.h"
#include "tensor.h"

namespace {
struct Signals {
    uint32_t consumer_ready, source_ready, a_submitted, a_complete, b_complete;
};

void publish(uint32_t &word) { __atomic_store_n(&word, 1u, __ATOMIC_RELEASE); }

void wait_one(uint32_t &word) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (__atomic_load_n(&word, __ATOMIC_ACQUIRE) != 1u) {
        if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("WSE DMA scene timed out");
        std::this_thread::yield();
    }
}

float *data(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}

template <int Rows, int Stride>
void consume(float *src, float *out) {
    using Shape = pto::Shape<1, 1, 1, Rows, 16>;
    using Src = pto::GlobalTensor<float, Shape, pto::Stride<Rows * Stride, Rows * Stride, Rows * Stride, Stride, 1>>;
    using Dst = pto::GlobalTensor<float, Shape, pto::Stride<Rows * 16, Rows * 16, Rows * 16, 16, 1>>;
    using Tile = pto::Tile<pto::TileType::Vec, float, Rows, 16, pto::BLayout::RowMajor, Rows, 16>;
    Src source(src);
    Dst destination(out);
    Tile values;
    pto::TASSIGN(values, 0);
    pto::TLOAD(values, source);
    set_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_MTE2, PIPE_MTE3, EVENT_ID0);
    pto::TSTORE(destination, values);
    pipe_sync();
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    float *src = data(args[0]);
    float *dst = data(args[1]);
    float *out = data(args[2]);
    auto &signals = *reinterpret_cast<Signals *>(get_kernel_sync_region(args).at(0, sizeof(Signals), alignof(Signals)));
    if (get_core_id() == 2) {
        if (get_pe_id() == 2) {
            wait_one(signals.consumer_ready);
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 16; ++col)
                    src[64 * row + col] = float(100 * row + col + 1);
            }
            for (int col = 0; col < 16; ++col)
                src[160 + col] = float(1000 + col);
            publish(signals.source_ready);
        }
        return;
    }
    if (get_pe_id() == 2) {
        publish(signals.consumer_ready);
        wait_one(signals.source_ready);
        const wse::DmaTransfer a{
            reinterpret_cast<uint64_t>(dst),
            reinterpret_cast<uint64_t>(src),
            3,
            64,
            256,
            96,
            reinterpret_cast<uint64_t>(&signals.a_complete),
            1
        };
        auto event = wse::dma_submit(args, a);
        out[64] = 2 * dst[111];  // Independent work on a previously placed value.
        publish(signals.a_submitted);
        wait_one(signals.b_complete);
        consume<1, 16>(dst + 80, out + 48);
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    } else {
        wait_one(signals.a_submitted);
        const wse::DmaTransfer b{
            reinterpret_cast<uint64_t>(dst + 80),
            reinterpret_cast<uint64_t>(src + 160),
            1,
            64,
            64,
            64,
            reinterpret_cast<uint64_t>(&signals.b_complete),
            1
        };
        auto event = wse::dma_submit(args, b);
        wait_one(signals.a_complete);
        consume<3, 24>(dst, out);
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    }
}
