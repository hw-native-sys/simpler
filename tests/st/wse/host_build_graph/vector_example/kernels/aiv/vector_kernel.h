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
#pragma once
#include <cstdint>
#include <cstring>
#include <pto/pto-inst.hpp>
#include "tensor.h"

namespace wse_test {
using Tile = pto::VecTileM32<float, 32, 128 * 128 / 32>;
using Global = pto::global_tensor<float, pto::RowMajor<Tile::Rows, Tile::Cols>>;
inline float *data(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
}
inline void store(Tile &tile, int64_t target) {
    Global output(data(target));
    pto::TSTORE(output, tile);
}
template <class Compute>
void binary(int64_t *args, Compute compute) {
    Tile lhs, rhs, result;
    Global left(data(args[0])), right(data(args[1]));
    pto::TLOAD(lhs, left);
    pto::TLOAD(rhs, right);
    compute(result, lhs, rhs);
    store(result, args[2]);
}
inline void add_scalar(int64_t *args) {
    Tile input, result;
    Global source(data(args[0]));
    pto::TLOAD(input, source);
    const auto bits = static_cast<uint32_t>(args[2]);
    float scalar;
    std::memcpy(&scalar, &bits, sizeof(scalar));
    pto::TADDS(result, input, scalar);
    store(result, args[1]);
}
}  // namespace wse_test
