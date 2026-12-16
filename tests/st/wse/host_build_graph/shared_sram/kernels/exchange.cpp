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
    auto &record = *reinterpret_cast<const Tensor *>(args[10]);
    auto *observed = reinterpret_cast<uint64_t *>(record.buffer.addr) + record.start_offset + pe * 10;
    observed[9] = get_core_id();
    pto::Tile<pto::Location::Vec, float, 1, 128> tile;
    for (int source = 0; source < 8; ++source) {
        auto *address = pointer(source) + pe * 128;
        observed[source] = reinterpret_cast<uint64_t>(pointer(source));
        pto::global_tensor<float, pto::RowMajor<1, 128>> from(address);
        pto::global_tensor<float, pto::RowMajor<1, 128>> to(pointer(9) + (source * 4 + pe) * 128);
        pto::TLOAD(tile, from);
        pto::TSTORE(to, tile);
    }
    observed[8] = reinterpret_cast<uint64_t>(pointer(8));
    for (int source = 0; source < 4; ++source) {
        pto::global_tensor<float, pto::RowMajor<1, 128>> from(pointer(8) + (source * 4 + pe) * 128);
        pto::global_tensor<float, pto::RowMajor<1, 128>> to(pointer(9) + ((8 + source) * 4 + pe) * 128);
        pto::TLOAD(tile, from);
        pto::TSTORE(to, tile);
    }
}
