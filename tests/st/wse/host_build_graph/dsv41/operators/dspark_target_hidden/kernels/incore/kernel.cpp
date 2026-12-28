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
#include "../../../../common/linx_core_context.h"

template <class T>
static T *address(int64_t arg) {
    const auto &t = *reinterpret_cast<const Tensor *>(arg);
    return reinterpret_cast<T *>(t.buffer.addr + t.start_offset);
}

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        auto *x = address<__bf16>(args[0]);
        auto *out = address<__bf16>(args[1]);
        for (unsigned row = get_pe_id(); row < 8; row += 4) {
            for (unsigned col = 0; col < 64; col += 32) {
                pto::VecTileM32<float, 32, 1> sum, value, mean;
                pto::VecTileM32<__bf16, 32, 1> raw;
                pto::TEXPANDS(sum, 0.f);
                for (unsigned stream = 0; stream < 4; ++stream) {
                    pto::global_tensor<__bf16, pto::RowMajor<32, 1>> input(x + (4 * row + stream) * 64 + col);
                    pto::TLOAD(raw, input);
                    pto::TCVT(value, raw);
                    pto::TADD(sum, sum, value);
                }
                pto::TMULS(mean, sum, 0.25f);
                pto::TCVT(raw, mean);
                pto::global_tensor<__bf16, pto::RowMajor<32, 1>> output(out + 64 * row + col);
                pto::TSTORE(output, raw);
            }
        }
    });
}
