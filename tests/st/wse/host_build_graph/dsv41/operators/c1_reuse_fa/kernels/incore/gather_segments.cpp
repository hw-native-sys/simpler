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
#include "../../../common/exchange/segments.cpp"
#include "../orchestration/layout.h"
#include "tensor.h"

extern "C" void gather_segments(int64_t *args) {
    using namespace c1_reuse_fa_layout;
    const auto &arena = *reinterpret_cast<const Tensor *>(args[0]);
    auto *base = reinterpret_cast<uint8_t *>(arena.buffer.addr + arena.start_offset * get_element_size(arena.dtype));
    auto barrier = wse::init_group(args, 0);
    const auto *bases = reinterpret_cast<const uint64_t *>(base + PEER_BASES);
    peer::Group lane{base, nullptr, arena.shapes[0], 0, static_cast<unsigned>(args[1]), CORES, bases, &barrier};
    exchange::gather_segments(
        lane, get_pe_id(), reinterpret_cast<const exchange::Segment *>(base + SPANS),
        *reinterpret_cast<const uint64_t *>(base + SPAN_COUNT)
    );
}
extern "C" void kernel_entry(int64_t *args) { gather_segments(args); }
