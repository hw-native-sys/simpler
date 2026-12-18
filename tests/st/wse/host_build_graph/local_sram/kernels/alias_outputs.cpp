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
#include "tensor.h"
#include "intrinsic.h"
using namespace pto;
extern "C" void kernel_entry(int64_t *args) {
    Tile<Location::Vec, uint32_t, 1, 128> value;
    TEXPANDS(value, 17u);
    for (unsigned index = 0; index < 2; ++index) {
        const auto &tensor = *reinterpret_cast<const Tensor *>(args[index]);
        auto *base = reinterpret_cast<uint32_t *>(tensor.buffer.addr) + tensor.start_offset;
        global_tensor<uint32_t, RowMajor<1, 128>> target(base);
        TSTORE(target, value);
    }
}
