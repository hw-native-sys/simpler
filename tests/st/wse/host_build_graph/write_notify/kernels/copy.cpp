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
#include <cstdint>
#include "tensor.h"
#include "intrinsic.h"

extern "C" void kernel_entry(int64_t *args) {
    auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    const auto *src = reinterpret_cast<const uint8_t *>(input.buffer.addr) + input.start_offset;
    auto *dst = reinterpret_cast<uint8_t *>(output.buffer.addr) + output.start_offset;
    // Single-PE writers copy whole inputs. Receiver PEs 2 and 3 copy alternating bytes.
    const auto threads = get_thread_num(args);
    for (uint32_t i = get_pe_id(args) % threads; i < input.shapes[0]; i += threads)
        dst[i] = src[i];
}
