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
#include <dlfcn.h>
#include <cstdlib>
extern "C" void kernel_entry(int64_t *args) {
    const auto pe = get_pe_id();
    const auto tile = get_block_idx(args) * get_thread_num(args) + pe;
    auto pointer = [&](int i) {
        auto *t = reinterpret_cast<Tensor *>(args[i]);
        return reinterpret_cast<float *>(t->buffer.addr) + t->start_offset;
    };
    auto hook = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "wse_independent_probe"));
    const bool gated = args[3] != 0;
    if (gated && !hook) std::abort();
    if (gated && tile == 0) hook(0);
    pto::global_tensor<float, pto::RowMajor<2, 2>> source(pointer(0)), destination(pointer(1) + tile * 4);
    pto::CubeTileM32<float, 2, 2> a;
    pto::CubeTileN8<float, 2, 2> b;
    pto::CubeAccumulatorM32<float, 2, 2> c;
    pto::TLOAD(a, source);
    pto::TLOAD(b, source);
    pto::TMATMUL(c, a, b, pto::fixp::keep_acc().relu());
    pto::TSTORE(destination, c);
    pointer(2)[tile * 2] = get_core_id();
    pointer(2)[tile * 2 + 1] = pe;
    if (gated && tile > 0 && tile <= 4) hook(tile);
}
