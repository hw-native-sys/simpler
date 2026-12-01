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
using Row = pto::GlobalTensor<T, pto::Shape<1, 1, 1, 1, 8>, pto::Stride<8, 8, 8, 8, 1>>;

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
    Row<uint32_t> index_source(data<uint32_t>(args[0]));
    Row<float> source(remote), sums(remote + 8), prefetch_source(remote + 16);
    Row<float> prefetch_result(local), result(reinterpret_cast<float *>(args[3]));

    Tile<TileType::Vec, uint32_t, 1, 8> indices;
    Tile<TileType::Vec, float, 1, 8> values, scale, prefetched;
    TASSIGN(indices, 0);
    TASSIGN(values, 32);
    TASSIGN(scale, 64);
    TASSIGN(prefetched, 96);
    for (int i = 0; i < 8; ++i)
        scale.SetElement(0, i, 1.0f);

    TLOAD(indices, index_source);
    MGATHER(values, source, indices);
    TSTORE_FP(result, values, scale);
    MSCATTER<Coalesce::Elem, ScatterAtomicOp::Add>(sums, values, indices);

    TPREFETCH(prefetched, prefetch_source);
    TSTORE(prefetch_result, prefetched);
    std::memcpy(local + 8, remote, 2 * sizeof(float));
    local[10] = *static_cast<volatile float *>(remote + 7);
}
