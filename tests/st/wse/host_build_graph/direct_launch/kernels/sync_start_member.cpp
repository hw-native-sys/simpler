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
#include <stdexcept>
#include "sram_args.h"
#include "tensor.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<Tensor *>(args[0]);
    auto *out = reinterpret_cast<float *>(tensor.buffer.addr) + tensor.start_offset;
    const bool member = args[1], sync = args[2];
    const int64_t probe = args[3];
    const int block = get_block_idx(args), pe = get_pe_id();
    const int lane = pe - 2;
    if (probe) {
        const char *name = probe == 3 ? (sync ? "wse_sync_swimlane_probe" : "wse_independent_swimlane_probe") :
                           probe == 2 ? "wse_sync_failure_probe" :
                           sync       ? "wse_sync_start_probe" :
                                        "wse_independent_start_probe";
        auto gate = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, name));
        if (!gate) throw std::runtime_error("missing SPMD start probe");
        gate(member ? 1 + 2 * block + lane : 0);
        if (probe == 2 && !member) throw std::runtime_error("injected busy-Core failure");
    }
    if (!member) {
        out[0] = 7;
        return;
    }

    float base = 10.0f;
    if (args[4]) {
        // The SS publishes the shared seed in GM before both Blocks start.
        base = *reinterpret_cast<const float *>(args[4]) + 3.0f;
    }
    out[block * 2 + lane] = base + 10 * block + lane;
}
