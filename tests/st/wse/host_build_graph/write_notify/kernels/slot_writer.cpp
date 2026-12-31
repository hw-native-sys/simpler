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
#include "intrinsic.h"
#include "tensor.h"
#include <wse/dma.h>
#include <cstring>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[1]);
    const auto &out = *reinterpret_cast<const Tensor *>(args[2]);
    const auto mode = static_cast<int32_t>(args[4]);
    if (mode >= 2) {
        const auto *src = reinterpret_cast<const uint8_t *>(input.buffer.addr);
        auto *dst = reinterpret_cast<uint8_t *>(out.buffer.addr);
        for (uint32_t i = 0; i < 512; ++i)
            dst[i] = src[i] ^ mode;
        return;
    }
    if (mode) {
        const auto ticket = wse::dma_with_notify_async(args, out, input.buffer.addr, 512);
        if (mode < 0) return;
        wse::dma_wait_source(args, ticket);
    } else {
        const auto offset = 512 * get_block_idx(args);
        if (offset + 512 > out.nbytes() || input.nbytes() < 512) throw std::runtime_error("invalid copy range");
        std::memcpy(
            reinterpret_cast<void *>(out.buffer.addr + offset), reinterpret_cast<const void *>(input.buffer.addr), 512
        );
    }
    if (args[3] && write(static_cast<int>(args[3]), "x", 1) != 1)
        throw std::runtime_error("cannot signal slot reuse test");
}
