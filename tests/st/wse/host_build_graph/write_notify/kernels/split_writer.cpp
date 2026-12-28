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

static void wait_gate(int gate) {
    pollfd fd{gate, POLLIN, 0};
    char token;
    if (poll(&fd, 1, 8000) != 1 || read(gate, &token, 1) != 1)
        throw std::runtime_error("split Tensor reader did not release the writer");
}

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    if (args[2]) wait_gate(args[2]);
    const auto src = input.buffer.addr + input.start_offset;
    wse::dma_wait_source(args, wse::write_with_notify(args, output, src, 512));
    if (args[3]) wait_gate(args[3]);
}
