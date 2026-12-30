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
#include "kernel_mode.h"
#include "sram_args.h"
#include "tensor.h"

extern "C" __attribute__((visibility("default"))) uint32_t wse_kernel_mode() {
    return static_cast<uint32_t>(WseKernelMode::SINGLE_THREAD);
}

extern "C" void kernel_entry(int64_t *args) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(args[0]);
    const int32_t block = get_block_idx(args), blocks = get_block_num(args);
    uint64_t address, bytes;
    if (get_thread_num(args) != 1 || get_pe_id() != -1 || get_core_id() != get_core_id(args) || block < 0 ||
        block >= blocks || tensor.dtype != DataType::UINT32 || tensor.ndims != 1 || tensor.strides[0] != 1 ||
        !wse::tensor_span(tensor, address, bytes)) {
        report_kernel_error(args, 1);
        return;
    }
    auto *values = reinterpret_cast<uint32_t *>(address);
    const uint64_t size = tensor.shapes[0];
    const uint32_t bias = static_cast<uint32_t>(args[1]);
    for (uint64_t i = size * block / blocks; i < size * (block + 1) / blocks; ++i)
        values[i] = 2 * values[i] + bias;
}
