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
#include <cstring>
#include "tensor.h"

namespace {
template <typename T>
using Row = pto::global_tensor<T, pto::RowMajor<1, 8>>;

template <typename T>
T *data(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<T *>(tensor.buffer.addr) + tensor.start_offset;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    using namespace pto;
    auto *remote = data<float>(args[1]);
    auto *local = data<float>(args[2]);
    Row<const int32_t> index_source(data<int32_t>(args[0]));
    Row<const float> source(remote), prefetch_source(remote + 16);
    Row<float> prefetch_result(local), result(reinterpret_cast<float *>(args[3]));

    Tile<Location::Vec, int32_t, 1, 8> indices, byte_offsets;
    Tile<Location::Vec, float, 1, 8> values, prefetched;
    TLOAD(indices, index_source);
    TMULS(byte_offsets, indices, static_cast<int32_t>(sizeof(float)));
    MGATHER(values, source, byte_offsets);
    TSTORE(result, values);
    MSCATTER_ADD(reinterpret_cast<uint64_t>(remote + 8), byte_offsets, values, 8);

    TLOAD(prefetched, prefetch_source);
    TSTORE(prefetch_result, prefetched);
    std::memcpy(local + 8, remote, 2 * sizeof(float));
    local[10] = *static_cast<volatile float *>(remote + 7);
}
