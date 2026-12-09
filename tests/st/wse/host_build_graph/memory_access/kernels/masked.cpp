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

template <typename T>
T *data(int64_t argument) {
    const auto &t = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<T *>(t.buffer.addr) + t.start_offset;
}
extern "C" void kernel_entry(int64_t *args) {
    using namespace pto;
    Tile<Location::Vec, int32_t, 1, 8> indices;
    Tile<Location::Vec, uint8_t, 1, 32, BLayout::RowMajor, 1, 8> mask;
    Tile<Location::Vec, float, 1, 8> values;
    global_tensor<int32_t, RowMajor<1, 8>> index_source(data<int32_t>(args[0]));
    global_tensor<uint8_t, RowMajor<1, 8>> mask_source(data<uint8_t>(args[1]));
    global_tensor<float, RowMajor<1, 8>> source(data<float>(args[2]));
    global_tensor<float, RowMajor<1, 8>> scattered(data<float>(args[2]) + 8);
    global_tensor<float, RowMajor<1, 8>> output(reinterpret_cast<float *>(args[4]));
    TLOAD(indices, index_source);
    TLOAD(mask, mask_source);
    MGATHER_MASK(values, source, indices, mask);
    TSTORE(output, values);
    MSCATTER_MASK(scattered, values, indices, mask);
    auto *observed = data<uint32_t>(args[3]);
    observed[0] = get_pe_id();
    observed[1] = pto::get_thread_idx();
}
