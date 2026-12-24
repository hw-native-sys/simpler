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
#include <cstring>
#include <poll.h>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    if (args[2]) {
        if (write(static_cast<int>(args[2]), "R", 1) != 1) throw std::runtime_error("cannot report gate arrival");
        pollfd gate{static_cast<int>(args[3]), POLLIN, 0};
        char release;
        if (poll(&gate, 1, 30000) != 1 || read(gate.fd, &release, 1) != 1)
            throw std::runtime_error("HBG handoff gate timed out");
    }
    const auto &src = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &dst = *reinterpret_cast<const Tensor *>(args[1]);
    std::memcpy(
        reinterpret_cast<void *>(dst.buffer.addr + dst.start_offset),
        reinterpret_cast<const void *>(src.buffer.addr + src.start_offset), src.shapes[0]
    );
}
