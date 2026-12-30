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

#include <pto/pto-inst.hpp>
#include <wse/sa.h>
#include <utility>

namespace pto {
// The LINX CPU store completes before returning. Publish only the valid payload
// of this invocation, excluding tile padding and gaps in the destination view.
template <GlobalMemoryView G, class S>
    requires(Readable<S> || SharedReadable<S>)
inline void TSTORE_WITH_NOTIFY(G &dst, S &&src, uintptr_t counter_addr, const wse::SaHandle &sa) {
    constexpr unsigned bits = linx_cpu::bits<linx_cpu::dtype_t<S>>;
    // A sub-byte store reads the destination to preserve the other nibble.
    if constexpr (bits < 8)
        throw std::invalid_argument("WSE remote TSTORE needs a whole-byte tile. Pack sub-byte elements first");
    const uint64_t rows = linx_cpu::validRows(src);
    const uint64_t cols = linx_cpu::validCols(src);
    const uint64_t bytes = rows * cols * (bits / 8);
    if (bytes > UINT32_MAX) throw std::overflow_error("WSE TSTORE byte count exceeds counter capacity");
    pto::TSTORE(dst, std::forward<S>(src));
    sa.publish(counter_addr, static_cast<uint32_t>(bytes));
}
}  // namespace pto
