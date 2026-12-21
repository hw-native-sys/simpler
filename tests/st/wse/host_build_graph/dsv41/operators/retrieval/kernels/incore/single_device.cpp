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
#include <stdexcept>

namespace {
const Tensor &byte_tensor(int64_t value) {
    const auto &tensor = *reinterpret_cast<const Tensor *>(value);
    if (tensor.dtype != DataType::UINT8 || !tensor.is_contiguous)
        throw std::invalid_argument("Retrieval requires contiguous byte tensors");
    return tensor;
}
}  // namespace

extern "C" void kernel_entry(int64_t *args) {
    operator_linx::invoke(args, [&] {
        const auto &workspace = byte_tensor(args[0]);
        const auto &keys = byte_tensor(args[1]);
        const auto &scales = byte_tensor(args[2]);
        auto *arena = workspace.data_as<uint8_t>() + workspace.start_offset;
        const auto bytes = workspace.nbytes();
        if (bytes < retrieval_layout::PREFIX || reinterpret_cast<uintptr_t>(arena) % alignof(uint64_t))
            throw std::invalid_argument("Retrieval metadata exceeds workspace or is misaligned");
        const auto *meta = reinterpret_cast<const uint64_t *>(arena);
        if (meta[8] || meta[12]) throw std::invalid_argument("Packed Retrieval requires one query row and a full scan");
        const auto block = wse::init_block_group(args);
        const auto barrier = wse::init_group(args, args[3] + get_pe_id());
        const auto stripe = barrier.rank();
        if (barrier.size() != 15 || stripe != meta[7])
            throw std::invalid_argument("Retrieval Group order differs from stripe placement");
        const auto query = meta[13], weight = meta[14], pages = meta[15];
        if (query > bytes || bytes - query < 2176 || weight > bytes || bytes - weight < 64 || pages > bytes ||
            meta[2] > (bytes - pages) / sizeof(uint32_t) || weight % alignof(__bf16) || pages % alignof(uint32_t))
            throw std::invalid_argument("Retrieval inputs exceed the packed workspace or are misaligned");

        // Each Block receives its token's two cache views directly, including their admitted extents.
        const uint64_t key_base = keys.buffer.addr + keys.start_offset;
        const uint64_t scale_base = scales.buffer.addr + scales.start_offset;
        const peer::Group key_group{reinterpret_cast<uint8_t *>(key_base), keys.nbytes(), 0, 1, &key_base};
        const peer::Group scale_group{reinterpret_cast<uint8_t *>(scale_base), scales.nbytes(), 0, 1, &scale_base};
        retrieval::scan(
            block, barrier, stripe, arena, arena + query, reinterpret_cast<const __bf16 *>(arena + weight),
            reinterpret_cast<uint32_t *>(arena + pages), key_group, scale_group, nullptr
        );
    });
}
