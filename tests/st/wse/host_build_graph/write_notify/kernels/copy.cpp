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
#include "sram_args.h"
#include "wse/dma.h"
#include <algorithm>

template <uint32_t ChunkBytes>
void copy(int64_t *args) {
    const auto &input = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &output = *reinterpret_cast<const Tensor *>(args[1]);
    uint64_t src{}, dst{}, bytes{}, size{};
    if (!input.is_contiguous || !output.is_contiguous || !wse::tensor_span(input, src, bytes) ||
        !wse::tensor_span(output, dst, size) || bytes != size)
        throw std::invalid_argument("Invalid contiguous copy");
    if (src != dst && src < dst + bytes && dst < src + bytes) throw std::invalid_argument("overlapping WSE copy");
    wse::SramView target;
    const auto &group = reinterpret_cast<const LocalContext *>(args[SPMD_LOCAL_CONTEXT_INDEX])->block_group;
    if (wse::make_sram_view(args, output, target) && target.owner != static_cast<uint32_t>(get_core_id())) {
        for (uint64_t i = group.rank * ChunkBytes; i < bytes; i += group.size * ChunkBytes)
            wse::dma_with_notify_sync(args, output, src + i, std::min<uint64_t>(ChunkBytes, bytes - i), i);
        return;
    }
    for (uint64_t i = group.rank; i < bytes; i += group.size)
        reinterpret_cast<uint8_t *>(dst)[i] = reinterpret_cast<const uint8_t *>(src)[i];
}

extern "C" void kernel_entry(int64_t *args) { copy<1024>(args); }
