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
#include "tensor.h"
#include "wse/pe_identity.h"
#include <cstdint>
#include <pto/pto-inst.hpp>

namespace handoff {
constexpr unsigned Rows = 8, Columns = 32, Elements = Rows * Columns, Rounds = 3;
using Tile = pto::VecTileM32<uint32_t, 32, Columns, Rows, Columns>;
template <class T>
T *data(int64_t argument) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(argument);
    return reinterpret_cast<T *>(tensor.buffer.addr) + tensor.start_offset;
}
inline void publish(uint32_t *resident, uint32_t *shared, unsigned rank, unsigned count) {
    if (count == 1) return;
    Tile value;
    pto::global_tensor<uint32_t, pto::RowMajor<Rows, Columns>> source(resident), target(shared + rank * Elements);
    pto::TLOAD(value, source);
    pto::TSTORE(target, value);
}
inline void load(
    Tile &value, uint32_t *resident, uint32_t *shared, unsigned rank, unsigned source_rank, unsigned device_order,
    unsigned round, uint64_t *record
) {
    const bool own = source_rank == rank;
    auto *address = own ? resident : shared + source_rank * Elements;
    pto::global_tensor<uint32_t, pto::RowMajor<Rows, Columns>> source(address);
    pto::TLOAD(value, source);
    // Bounded evidence describes this executed load, not a full access stream.
    record[0] = reinterpret_cast<uint64_t>(address);
    record[1] = (device_order >> (4 * source_rank)) & 15;
    record[2] = own ? 2 : UINT32_MAX;
    record[3] = (device_order >> (4 * rank)) & 15;
    record[4] = get_core_id();
    record[5] = own ? 1 : 2;  // Peer-Core SRAM or shared GM.
    record[6] = Elements * sizeof(uint32_t);
    record[7] = round;
}
}  // namespace handoff
