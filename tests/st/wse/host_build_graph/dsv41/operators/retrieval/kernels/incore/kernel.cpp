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
#include "scan.h"

template <class T>
static T *scan_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    return reinterpret_cast<T *>(tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype));
}
extern "C" void retrieval_scan_and_select(int64_t *args) {
    auto *arena = scan_tensor<uint8_t>(args[0]);
    const auto *meta = reinterpret_cast<const uint64_t *>(arena);
    const unsigned token = meta[6], stripe = meta[7], device = meta[10];
    auto block = wse::init_block_group(args);
    auto barrier = wse::init_group(args, args[9] + get_pe_id());
    const auto *keys = scan_tensor<peer::Endpoint>(args[5]);
    const auto *scales = scan_tensor<peer::Endpoint>(args[6]);
    auto key_group =
        peer::mixed_group(reinterpret_cast<uint8_t *>(keys[0].sram), keys[0].extent, token, 8, keys, device);
    auto scale_group =
        peer::mixed_group(reinterpret_cast<uint8_t *>(scales[0].sram), scales[0].extent, token, 8, scales, device);
    const auto *cand_pool = meta[12] ? scan_tensor<uint32_t>(args[4]) : nullptr;
    retrieval::scan(
        block, barrier, stripe, arena, scan_tensor<uint8_t>(args[1]) + token * meta[8], scan_tensor<__bf16>(args[2]),
        scan_tensor<uint32_t>(args[3]), key_group, scale_group, cand_pool
    );
}
extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        retrieval_scan_and_select(args);
    });
}
