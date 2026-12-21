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

#include "comm/async/backends/urma/cq_row.h"
#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::urma {

inline constexpr uint32_t kMaxJettiesPerCore = 8;
inline constexpr uint32_t kLayoutPerPeer = 0;
inline constexpr uint32_t kLayoutSharedPool = 1;
inline constexpr uint32_t kInfoRows = 0;
inline constexpr uint32_t kInfoRankCount = 4;
inline constexpr uint32_t kInfoSq = 8;
inline constexpr uint32_t kInfoScq = 24;
inline constexpr uint32_t kInfoLayout = 56;
inline constexpr uint32_t kInfoJettyCount = 60;
inline constexpr uint32_t kInfoJettiesPerCore = 64;
inline constexpr uint32_t kCqBytes = 48;
inline constexpr uint32_t kCqBuf = 0;
inline constexpr uint32_t kCqTail = 16;
inline constexpr uint32_t kCqDb = 24;
inline constexpr uint32_t kCqShift = 36;
inline constexpr uint32_t kCqDepth = 40;
inline constexpr uint32_t kCqDbMode = 44;
inline constexpr uint32_t kDbModeSw = 1;
inline constexpr uint32_t kWqBytes = 64;
inline constexpr uint32_t kWqTail = 16;
inline constexpr uint32_t kWqDepth = 40;

inline __aicore__ CompletionToken
event_token(uint32_t queue_row, uint32_t target_bb, uint32_t target_cqe, uint64_t workspace) {
    return make_token(
        Backend::URMA, CompletionType::URMA_EVENT_HANDLE, (static_cast<uint64_t>(queue_row) << 32) | target_bb,
        target_cqe, workspace
    );
}

template <typename Io>
inline __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io) {
    const uint64_t workspace = token.backend_cookie;
    if (workspace == 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    const uint32_t queue_row = static_cast<uint32_t>(token.addr >> 32);
    const uint32_t target_bb = static_cast<uint32_t>(token.addr);
    const uint32_t target_cqe = token.expected_value;

    const uint32_t rows_per_peer = io.load_u32(workspace + kInfoRows);
    const uint32_t rank_count = io.load_u32(workspace + kInfoRankCount);
    const uint64_t sq_ptr = io.load_u64(workspace + kInfoSq);
    const uint64_t scq_ptr = io.load_u64(workspace + kInfoScq);
    const uint32_t layout = io.load_u32(workspace + kInfoLayout);
    const uint32_t jetty_count = io.load_u32(workspace + kInfoJettyCount);
    const uint32_t jetties_per_core = io.load_u32(workspace + kInfoJettiesPerCore);
    const bool per_peer = layout == kLayoutPerPeer;
    if ((!per_peer && layout != kLayoutSharedPool) || rank_count == 0 || rows_per_peer == 0 || jetty_count == 0 ||
        queue_row >= jetty_count || jetties_per_core == 0 || jetties_per_core > kMaxJettiesPerCore ||
        (per_peer && static_cast<uint64_t>(rank_count) * rows_per_peer != jetty_count) || sq_ptr == 0 || scq_ptr == 0) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    const uint64_t cq = scq_ptr + static_cast<uint64_t>(queue_row) * kCqBytes;
    const uint64_t wq = sq_ptr + static_cast<uint64_t>(queue_row) * kWqBytes;
    if (io.load_u32(cq + kCqDbMode) != kDbModeSw) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    const uint64_t cq_buf = io.load_u64(cq + kCqBuf);
    const uint64_t cq_tail_addr = io.load_u64(cq + kCqTail);
    const uint64_t cq_db = io.load_u64(cq + kCqDb);
    const uint32_t cqe_shift = io.load_u32(cq + kCqShift);
    const uint32_t cq_depth = io.load_u32(cq + kCqDepth);
    const uint64_t wq_tail_addr = io.load_u64(wq + kWqTail);
    const uint32_t wq_depth = io.load_u32(wq + kWqDepth);
    const auto state = poll_row<CompletionPollState>(
        io, cq_buf, cq_tail_addr, cq_db, cqe_shift, cq_depth, wq_tail_addr, wq_depth, target_bb, target_cqe
    );
    return {state, state == CompletionPollState::FAILED ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_NONE};
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::URMA_EVENT_HANDLE;

    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        (void)env;
        return urma::poll(token, io);
    }

    // Only the AICPU consumer publishes tails; accepted AIV posts never enter ISA's CQ drain.
    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::urma
