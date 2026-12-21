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
#include "exchange/indexed_rows.h"

namespace dsv41 {
inline void gather_header(unsigned pe, const peer::Endpoint *pair, unsigned capacity) {
    const auto bytes = pair[0].extent;
    if (bytes != pair[1].extent || bytes < 4 || bytes > capacity || bytes % 4) __builtin_trap();
    exchange::gather_segment(pe, exchange::range(pair[0], 0, bytes), pair[1], 0, bytes);
}

// Both headers belong to the same ordered selection and share a readiness and consumed round.
inline void publish_selection_fa(
    const wse::Group &group, unsigned pe, const peer::Endpoint *destinations, const peer::Endpoint *candidates
) {
    pipe_sync();
    group.sync();
    if (destinations) gather_header(pe, destinations, 2052);
    if (candidates) gather_header(pe, candidates, 8196);
    pipe_sync();
    group.sync();
}
}  // namespace dsv41
