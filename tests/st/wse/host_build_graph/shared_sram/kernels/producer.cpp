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

extern "C" void kernel_entry(int64_t *args) {
    const auto pe = pto::get_thread_idx();
    auto pointer = [&](int index) {
        const auto &t = *reinterpret_cast<const Tensor *>(args[index]);
        return reinterpret_cast<float *>(t.buffer.addr) + t.start_offset;
    };
    pto::global_tensor<float, pto::RowMajor<1, 128>> input(pointer(0) + pe * 128);
    pto::Tile<pto::Location::Vec, float, 1, 128> values, shifted;
    pto::TLOAD(values, input);
    pto::TADDS(shifted, values, static_cast<float>(args[6]));
    for (int dest = 0; dest < 4; ++dest) {
        pto::global_tensor<float, pto::RowMajor<1, 128>> output(pointer(1 + dest) + pe * 128);
        pto::TSTORE(output, shifted);
    }
    pto::global_tensor<float, pto::RowMajor<1, 128>> gm(pointer(5) + pe * 128);
    pto::TADDS(shifted, values, static_cast<float>(args[6] + 700000));
    pto::TSTORE(gm, shifted);
}
