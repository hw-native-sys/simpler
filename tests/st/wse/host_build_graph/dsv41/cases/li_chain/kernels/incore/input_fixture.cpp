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

namespace {
void copy_tiles(const __bf16 *input, __bf16 *output, unsigned elements, unsigned pe) {
    constexpr unsigned width = 64;
    using Values = pto::VecTileM32<__bf16, 32, 2>;
    for (unsigned offset = width * pe; offset < elements; offset += 4 * width) {
        Values tile;
        pto::global_tensor<__bf16, pto::RowMajor<32, 2>> source(input + offset);
        pto::global_tensor<__bf16, pto::RowMajor<32, 2>> target(output + offset);
        pto::TLOAD(tile, source);
        pto::TSTORE(target, tile);
    }
}
}  // namespace

extern "C" void bound_input_fixture(int64_t *args) {
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<__bf16 *>(arena.buffer.addr) + arena.start_offset;
    const auto pe = get_pe_id();
    constexpr unsigned norm = 8 * 64, latent = 8 * 512;
    copy_tiles(base, base + norm, norm, pe);
    if (args[1] == 64) copy_tiles(base + 2 * norm, base + 2 * norm + latent, latent, pe);
}

extern "C" void kernel_entry(int64_t *args) { bound_input_fixture(args); }
