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
#include <pto/pto-inst.hpp>
#include "intrinsic.h"
#include "tensor.h"
#include <poll.h>
#include <unistd.h>
#include <stdexcept>

extern "C" void kernel_entry(int64_t *args) {
    if (pto::get_thread_idx() != 0) return;
    if (args[2] >= 0) {
        char token = 'R';
        if (write(static_cast<int>(args[2]), &token, 1) != 1) throw std::runtime_error("arrival pipe failed");
        pollfd gate{static_cast<int>(args[3]), POLLIN, 0};
        if (poll(&gate, 1, 30000) != 1 || read(gate.fd, &token, 1) != 1)
            throw std::runtime_error("consumer gate failed");
    }
    const auto &source = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &destination = *reinterpret_cast<const Tensor *>(args[1]);
    for (uint32_t i = 0; i < source.shapes[0]; i += 128) {
        pto::global_tensor<float, pto::RowMajor<1, 128>> from(
            reinterpret_cast<float *>(source.buffer.addr) + source.start_offset + i
        );
        pto::global_tensor<float, pto::RowMajor<1, 128>> to(
            reinterpret_cast<float *>(destination.buffer.addr) + destination.start_offset + i
        );
        pto::Tile<pto::Location::Vec, float, 1, 128> tile;
        pto::TLOAD(tile, from);
        pto::TSTORE(to, tile);
    }
}
