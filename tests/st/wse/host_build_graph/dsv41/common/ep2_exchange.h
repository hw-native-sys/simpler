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

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include "wse/urma.h"

namespace dsv41::ep2 {
// Only PE0 calls this. The local subscription observes the reciprocal write;
// successful source completion alone does not authorize an RX read.
inline void exchange(
    int64_t *args, unsigned peer, uint64_t tx, uint64_t peer_tx, unsigned dst_offset, unsigned bytes,
    unsigned counter_offset, unsigned epoch
) {
    const auto *trace = std::getenv("DSV41_EP2_TRACE");
    const auto stamp = [] {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };
    const auto dst = peer_tx + dst_offset;
    const auto notify = peer_tx + counter_offset;
    const uint64_t threshold = uint64_t(epoch) * bytes;
    const auto sub = wse::urma_subscribe(args, tx + counter_offset, threshold);
    const auto start = trace ? stamp() : 0;
    const auto event = wse::urma_write(args, dst, tx, peer, bytes, notify);
    wse::urma_wait_source(args, event);
    const auto released = trace ? stamp() : 0;
    wse::urma_wait_notify(args, sub);
    if (!trace) return;
    const auto acquired = stamp();
    // One short append per completed exchange, shared by the two simulator processes.
    auto *out = std::fopen(trace, "a");
    if (!out) throw std::runtime_error("cannot open EP2 trace");
    const int result = std::fprintf(
        out, "[%u,%u,%llu,%llu,%llu,%u,%llu,%llu,%u,%lld,%lld,%lld]\n", peer, unsigned(get_core_id(args)),
        static_cast<unsigned long long>(tx), static_cast<unsigned long long>(dst),
        static_cast<unsigned long long>(notify), bytes, static_cast<unsigned long long>(threshold),
        static_cast<unsigned long long>(event.id), event.slot, static_cast<long long>(start),
        static_cast<long long>(released), static_cast<long long>(acquired)
    );
    if (std::fclose(out) || result < 0) throw std::runtime_error("cannot append EP2 trace");
}
}  // namespace dsv41::ep2
