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
#include "rows.h"
namespace exchange {
inline void read_indexed_row(
    const peer::Group &lane, unsigned source, uint64_t local_table, unsigned index, unsigned row_count, unsigned pitch,
    unsigned bytes, uint8_t *dest
) {
    if (source >= lane.size() || index >= row_count || bytes > pitch) __builtin_trap();
    auto *src =
        reinterpret_cast<const uint8_t *>(lane.peer_address(source, local_table + uint64_t(index) * pitch, bytes));
    copy_bytes(dest, src, bytes);
}
}  // namespace exchange
