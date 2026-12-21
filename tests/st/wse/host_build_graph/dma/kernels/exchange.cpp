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
#include "intrinsic.h"
#include "tensor.h"

namespace {
struct Signals {
    uint32_t consumer_ready, source_ready, a_submitted;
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
    using Src = pto::global_tensor<const float, pto::RowMajor<Rows, 16, Stride>>;
    using Dst = pto::global_tensor<float, pto::RowMajor<Rows, 16>>;
    using Tile = pto::VecTileM16<float, Rows, 16>;
    Src source(src);
    Dst destination(out);
    Tile values;
    pto::TLOAD(values, source);
    pto::TSTORE(destination, values);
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
    const auto counter = reinterpret_cast<uint64_t>(dst + 112);
    for (auto invalid : {reinterpret_cast<uint64_t>(src), counter + 1, reinterpret_cast<uint64_t>(&signals)}) {
        try {
            wse::dma_subscribe(args, invalid, 1);
            throw std::runtime_error("Invalid DMA subscription accepted");
        } catch (const std::out_of_range &) {}
    }
    try {
        wse::dma_subscribe(args, counter, uint64_t{UINT32_MAX} + 1);
        throw std::runtime_error("Oversized DMA byte threshold accepted");
    } catch (const std::out_of_range &) {}
    constexpr uint32_t total_bytes = 3 * 64 + 64;
    const auto ready = wse::dma_subscribe(args, counter, total_bytes);
    if (get_pe_id() == 2) {
        publish(signals.consumer_ready);
        wait_one(signals.source_ready);
        const wse::DmaTransfer a{
            reinterpret_cast<uint64_t>(dst), reinterpret_cast<uint64_t>(src), 3, 64, 256, 96, counter
        };
        auto event = wse::dma_submit(args, a);
        out[64] = 2 * dst[111];  // Independent work on a previously placed value.
        publish(signals.a_submitted);
        wse::dma_wait(args, ready);
        consume<1, 16>(dst + 80, out + 48);
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    } else {
        wait_one(signals.a_submitted);
        const wse::DmaTransfer b{
            reinterpret_cast<uint64_t>(dst + 80), reinterpret_cast<uint64_t>(src + 160), 1, 64, 64, 64, counter
        };
        auto event = wse::dma_submit(args, b);
        wse::dma_wait(args, ready);
        if (!wse::dma_test(args, wse::dma_subscribe(args, counter, total_bytes)))
            throw std::runtime_error("Late DMA subscription missed a completed threshold");
        consume<3, 24>(dst, out);
        wse::dma_wait(args, event);
        wse::dma_release(args, event);
    }
}
