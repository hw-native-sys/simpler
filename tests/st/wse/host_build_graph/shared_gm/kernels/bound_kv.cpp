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
#include <dlfcn.h>
#include <pto/pto-inst.hpp>
#include <wse/dma.h>
#include <wse/pipe_sync.h>
#include "tensor.h"
#include "intrinsic.h"
static uint64_t address(int64_t arg) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(arg);
    return tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype);
}
extern "C" void kernel_entry(int64_t *args) {
    const uint32_t words = reinterpret_cast<const Tensor *>(args[0])->shapes[0];
    auto *source = reinterpret_cast<int32_t *>(address(args[0]));
    auto *output = reinterpret_cast<int32_t *>(address(args[1]));
    auto *observation = reinterpret_cast<uint64_t *>(address(args[2]));
    if (args[4] == 3) {
        auto event = wse::dma_copy_async(
            args, {reinterpret_cast<uint64_t>(output), reinterpret_cast<uint64_t>(source), 1, words * 4, 0, 0}
        );
        auto probe = reinterpret_cast<void (*)(bool)>(dlsym(RTLD_DEFAULT, "wse_dma_submitted"));
        if (probe) probe(wse::dma_test(args, event));
        wse::dma_wait_source(args, event);
        return;
    }
    pto::Tile<pto::Location::Vec, int32_t, 1, 128> tile;
    for (unsigned row = 0; row < words / 128; ++row) {
        pto::global_tensor<int32_t, pto::RowMajor<1, 128>> input(source + 128 * row), target(output + 128 * row);
        pto::TLOAD(tile, input);
        pto::TSTORE(target, tile);
    }
    pipe_sync();
    observation[0] = reinterpret_cast<uint64_t>(source);
    observation[1] = args[3];
    observation[2] = get_core_id();
    observation[3] = get_pe_id();
}
