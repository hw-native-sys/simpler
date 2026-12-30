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

namespace wse::detail {
// Graph outputs and explicit SA stores use the same remote write contract.
template <typename Element>
inline uint32_t tstore_bytes(uint64_t rows, uint64_t cols) {
    constexpr unsigned bits = pto::linx_cpu::bits<Element>;
    // A sub-byte store reads the destination to preserve the other nibble.
    if constexpr (bits < 8)
        throw std::invalid_argument("WSE remote TSTORE needs a whole-byte tile. Pack sub-byte elements first");
    const uint64_t pitch = cols * (bits / 8);
    if (pitch && rows > UINT32_MAX / pitch) throw std::overflow_error("WSE TSTORE byte count exceeds counter capacity");
    return static_cast<uint32_t>(rows * pitch);
}

// LINX completes the store synchronously. A failed store must not credit the receiver.
template <pto::GlobalMemoryView G, class S, class Publish>
inline void tstore_and_publish(G &dst, S &&src, uint32_t bytes, Publish publish) {
    // An earlier read fault must leave the destination intact. A fault during the store must not publish.
    check_sram_reads();
    pto::TSTORE(dst, std::forward<S>(src));
    check_sram_reads();
    publish(bytes);
}
}  // namespace wse::detail

namespace pto {
// The LINX CPU store completes before returning. Publish only the valid payload
// of this invocation, excluding tile padding and gaps in the destination view.
template <GlobalMemoryView G, class S>
    requires(Readable<S> || SharedReadable<S>)
inline void TSTORE_WITH_NOTIFY(G &dst, S &&src, uintptr_t counter_addr, const wse::SaHandle &sa) {
    const auto bytes =
        wse::detail::tstore_bytes<linx_cpu::dtype_t<S>>(linx_cpu::validRows(src), linx_cpu::validCols(src));
    wse::detail::tstore_and_publish(dst, std::forward<S>(src), bytes, [&](uint32_t written) {
        sa.publish(counter_addr, written);
    });
}
}  // namespace pto

namespace wse {
// InCore chooses the destination view and the receiving Core's SA key.
template <pto::GlobalMemoryView G, class S>
    requires(pto::Readable<S> || pto::SharedReadable<S>)
inline void tstore_publish(const int64_t *args, G &dst, S &&tile, uintptr_t key) {
    pto::TSTORE_WITH_NOTIFY(dst, std::forward<S>(tile), key, bind_sa(args));
}
}  // namespace wse
