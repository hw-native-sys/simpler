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
#include "tensor.h"
#include "layout.h"
#include "kernel.cpp"

extern "C" void kernel_entry(int64_t *args) {
    const auto &local = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(local.buffer.addr) + local.start_offset;
    const unsigned pe = get_pe_id();
    mhc_ref::normalize_ffn_owner(
        reinterpret_cast<float *>(base + hcffn::Statistics),
        reinterpret_cast<mhc_ref::BF *>(base + hcffn::Norm),
        reinterpret_cast<mhc_ref::BF *>(base + hcffn::Gamma),
        reinterpret_cast<const float *>(base + hcffn::Scales),
        reinterpret_cast<const float *>(base + hcffn::Bias),
        reinterpret_cast<float *>(base + hcffn::Coefficients),
        reinterpret_cast<float *>(base + hcffn::Scratch) + pe * 32,
        pe);
}
