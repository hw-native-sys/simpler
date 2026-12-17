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
#pragma once
#include "exchange/rows.h"

namespace dsv41 {
// Query stripes are three columns of five Cores. Only rank zero owns a source header.
inline void publish_selection_fa(
    const peer::Group &group, const wse::BlockGroup &block, unsigned pe, uint64_t root_address, uint8_t *local
) {
    constexpr uint32_t bytes = 513 * sizeof(int32_t);
    constexpr uint32_t prefix[16] = {0,     bytes, bytes, bytes, bytes, bytes, bytes, bytes,
                                     bytes, bytes, bytes, bytes, bytes, bytes, bytes, bytes};
    if (!group.rank()) block.sync();
    const uint64_t sources[15] = {root_address};
    auto *root = reinterpret_cast<uint8_t *>(root_address);
    const peer::Group lane{root, bytes, group.rank(), group.size(), sources, group.barrier};
    exchange::gather_rows(lane, pe, 1, prefix, root, local, -1, 10);
}
}  // namespace dsv41
