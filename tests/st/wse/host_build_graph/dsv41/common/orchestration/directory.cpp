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
#include "intrinsic.h"
#include "../peer_binding.h"
extern "C" void kernel_entry(int64_t *args) {
    if (get_pe_id()) return;
    const auto &target = *reinterpret_cast<const Tensor *>(args[0]);
    auto *directory =
        reinterpret_cast<peer::Endpoint *>(target.buffer.addr + target.start_offset * get_element_size(target.dtype));
    const unsigned first = args[21], count = args[22];
    for (unsigned i = 0; i < count; ++i) {
        const auto &source = *reinterpret_cast<const Tensor *>(args[1 + i]);
        const unsigned child = (args[23] >> (2 * i)) & 3;
        const unsigned device = args[24 + child];
        const unsigned core = (args[28 + i / 12] >> (5 * (i % 12))) & 31;
        directory[first + i] = {
            source.buffer.addr + source.start_offset * get_element_size(source.dtype),
            0,
            source.numel() * get_element_size(source.dtype),
            device,
            core,
            1,
            0
        };
    }
}
