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
#include <wse/dma.h>
#include <poll.h>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &x = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &y = *reinterpret_cast<const Tensor *>(args[2]);
    const auto gate = static_cast<int>(args[3]);
    const auto mode = args[4];
    const auto src = input.buffer.addr + input.start_offset;
    if (mode == 3) {
        wse::write_with_notify(args, input, src, 512);
        return;
    }
    if (mode == 4) {
        auto copy = x;
        wse::write_with_notify(args, copy, src, 512);
        return;
    }
    if (mode == 5) {
        wse::write_with_notify(args, x, src, 512, 513);
        return;
    }

    if (mode == 11) {
        const auto offset = 512 * get_pe_id(args);
        for (const auto *view : {&x, &y})
            wse::dma_wait_source(args, wse::write_with_notify(args, *view, src + offset, 512, offset));
        return;
    }
    const auto first = wse::write_with_notify(args, x, src, 512);
    if (mode == 2 || mode == 9) {
        wse::dma_wait_source(args, first);
        return;
    }
    const auto second = wse::write_with_notify(args, x, src + 512, 512, 512);
    wse::dma_wait_source(args, first);
    wse::dma_wait_source(args, second);
    if (mode == 10) {
        // The combined total would still be 2048 bytes.
        wse::dma_wait_source(args, wse::write_with_notify(args, x, src, 512));
        wse::dma_wait_source(args, wse::write_with_notify(args, y, src, 512));
        return;
    }
    if (gate) {
        pollfd fd{gate, POLLIN, 0};
        char token;
        if (poll(&fd, 1, 8000) != 1 || read(gate, &token, 1) != 1)
            throw std::runtime_error("readers could not run before writer completion");
    }
    wse::dma_wait_source(args, wse::write_with_notify(args, y, src, 1024));
}
