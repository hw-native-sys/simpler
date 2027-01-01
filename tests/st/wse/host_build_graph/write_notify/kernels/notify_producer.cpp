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
#include "tensor.h"
#include <wse/tensor_store.h>
#include <chrono>
#include <poll.h>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &x = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &y = *reinterpret_cast<const Tensor *>(args[2]);
    const auto gate = static_cast<int>(args[3]);
    const auto mode = args[4];
    const auto src = input.buffer.addr + input.start_offset;
    if (mode == 25) {
        pto::VecTileM16<uint8_t, 8, 128> tile;
        pto::global_tensor<uint8_t, pto::RowMajor<8, 128>> source(reinterpret_cast<uint8_t *>(src));
        pto::TLOAD(tile, source);
        wse::tstore_with_notify(args, x, tile);
        wse::tstore_with_notify(args, y, tile);
        return;
    }
    if (mode == 24) {
        // Both DMA slots remain occupied until the X readers open the engine gate.
        const auto low = wse::dma_with_notify_async(args, y, src, 512);
        const auto high = wse::dma_with_notify_async(args, y, src + 512, 512, 512);
        pto::VecTileM16<uint8_t, 8, 128> tile;
        pto::global_tensor<uint8_t, pto::RowMajor<8, 128>> source(reinterpret_cast<uint8_t *>(src));
        pto::TLOAD(tile, source);
        wse::tstore_with_notify(args, x, tile);
        wse::dma_wait_source(args, low);
        wse::dma_wait_source(args, high);
        return;
    }
    if (mode == 18 || mode == 19) {
        // The only participant is PE 3. Its logical rank 0 cannot own the ticket.
        const auto &port = wse::dma_port(args);
        const auto event = port.submit(port.engine, mode == 19 ? 0 : get_pe_id(), {x.buffer.addr, src, 1, 1024, 0, 0});
        // Polling for completion does not release the ticket.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!port.test(port.engine, event)) {
            if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("DMA completion timed out");
        }
        return;
    }
    if (mode == 3) {
        wse::dma_with_notify_async(args, input, src, 512);
        return;
    }
    if (mode == 4) {
        auto copy = x;
        wse::dma_with_notify_async(args, copy, src, 512);
        return;
    }
    if (mode == 5) {
        wse::dma_with_notify_async(args, x, src, 512, 513);
        return;
    }

    if (mode == 11) {
        const auto offset = 512 * get_pe_id(args);
        for (const auto *view : {&x, &y})
            wse::dma_with_notify_sync(args, *view, src + offset, 512, offset);
        return;
    }
    if (mode >= 15) {
        // The 4 x 96 valid rectangle of the logical 4 x 128 tile contains 384 bytes.
        pto::VecTileM16<uint8_t, 4, 128, 4, 96> tail;
        pto::global_tensor<uint8_t, pto::RowMajor<4, 96>> input_tail(reinterpret_cast<uint8_t *>(src + 640));
        pto::TLOAD(tail, input_tail);
        if (mode == 16) wse::tstore_with_notify(args, x, tail, 640);
        wse::dma_with_notify_sync(args, x, src, 640);
        if (mode == 15) {
            // Odd and even widths both require a remote read to preserve the other nibble.
            pto::global_tensor<__uint4x2, pto::RowMajor<1, 32>> packed(reinterpret_cast<__uint4x2 *>(src + 128));
            for (auto cols : {3, 4}) {
                pto::VecTileM16<__uint4x2, 1, 32, 1, pto::DYNAMIC> nibbles(cols);
                pto::TLOAD(nibbles, packed);
                try {
                    wse::tstore_with_notify(args, x, nibbles, cols * 4);
                } catch (const std::invalid_argument &) {
                    continue;
                }
                throw std::runtime_error("TSTORE accepted a remote 4-bit tile");
            }
        }
        if (mode != 16) wse::tstore_with_notify(args, x, tail, 640);
        if (mode == 17) wse::tstore_with_notify(args, x, tail);
    } else if (mode == 1) {
        // The X readers can finish before this ordinary communication kernel starts Y.
        wse::dma_with_notify_sync(args, x, src, 512);
        wse::dma_with_notify_sync(args, x, src + 512, 512, 512);
    } else {
        const auto first = wse::dma_with_notify_async(args, x, src, 512);
        if (mode == 2 || mode == 9) {
            wse::dma_wait_source(args, first);
            return;
        }
        // The synchronous send consumes only its own ticket, leaving the first for this PE.
        wse::dma_with_notify_sync(args, x, src + 512, 512, 512);
        wse::dma_wait_source(args, first);
        if (mode == 10 || mode == 12) {
            // X exceeds its own extent even when the two outputs share a threshold.
            wse::dma_with_notify_sync(args, x, src, 512);
            wse::dma_with_notify_sync(args, y, src, 512);
            return;
        }
    }
    if (gate) {
        pollfd fd{gate, POLLIN, 0};
        char token;
        if (poll(&fd, 1, 8000) != 1 || read(gate, &token, 1) != 1)
            throw std::runtime_error("readers could not run before writer completion");
    }
    if (mode == 0 || mode >= 15) {
        // The same packed data can be sent as whole bytes.
        pto::VecTileM16<uint8_t, 8, 128> tile;
        pto::global_tensor<uint8_t, pto::RowMajor<8, 128>> source(reinterpret_cast<uint8_t *>(src));
        pto::TLOAD(tile, source);
        wse::tstore_with_notify(args, y, tile);
    } else wse::dma_with_notify_sync(args, y, src, 1024);
}
