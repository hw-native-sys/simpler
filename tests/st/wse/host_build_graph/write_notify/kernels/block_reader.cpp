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
#include <wse/group.h>
#include <cstring>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[2]);
    if (args[4] == 2) {
        wse::init_group(args, 0).sync();
        if (wse::init_block_group(args).rank()) return;
    }
    const bool shared = args[4] == 1;
    const auto bytes = shared ? 512 : input.nbytes();
    const auto offset = shared ? 512 * get_block_idx(args) : 0;
    std::memcpy(
        output.data_as<uint8_t>() + output.start_offset + offset,
        input.data_as<uint8_t>() + input.start_offset + offset, bytes
    );
    // Only the fast reader can release the second DMA. A task-wide wait would deadlock here.
    if (args[3] && write(static_cast<int>(args[3]), "x", 1) != 1)
        throw std::runtime_error("cannot release second Block writer");
}
