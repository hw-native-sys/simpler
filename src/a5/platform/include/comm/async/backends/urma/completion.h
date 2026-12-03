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

#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::urma {

inline constexpr uint32_t kCqeBytes = 64;
inline constexpr uint32_t kMaxJettiesPerCore = 8;
inline constexpr uint32_t kLayoutPerPeer = 0;
inline constexpr uint32_t kLayoutSharedPool = 1;
inline constexpr uint32_t kDoorbellMask = 0xFFFFFFu;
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
inline constexpr uint32_t kWqBytes = 64;
inline constexpr uint32_t kWqTail = 16;
inline constexpr uint32_t kWqDepth = 40;

inline __aicore__ bool has_reached(uint32_t current, uint32_t target) {
    return static_cast<int32_t>(current - target) >= 0;
}

inline __aicore__ bool is_power_of_two(uint32_t value) { return value != 0 && (value & (value - 1u)) == 0; }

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
    const uint64_t cq_buf = io.load_u64(cq + kCqBuf);
    const uint64_t cq_tail_addr = io.load_u64(cq + kCqTail);
    const uint64_t cq_db = io.load_u64(cq + kCqDb);
    const uint32_t cqe_shift = io.load_u32(cq + kCqShift);
    const uint32_t cq_depth = io.load_u32(cq + kCqDepth);
    const uint64_t wq_tail_addr = io.load_u64(wq + kWqTail);
    const uint32_t wq_depth = io.load_u32(wq + kWqDepth);
    if (cq_buf == 0 || cq_tail_addr == 0 || cq_db == 0 || wq_tail_addr == 0 || cqe_shift != 6 ||
        !is_power_of_two(cq_depth) || !is_power_of_two(wq_depth) || cq_depth >= (1u << 31) || wq_depth >= (1u << 31)) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    const uint32_t completed_cqe = io.load_u32(cq_tail_addr);
    const uint32_t completed_bb = io.load_u32(wq_tail_addr);
    if (has_reached(completed_cqe, target_cqe)) {
        return has_reached(completed_bb, target_bb) ? poll_ready() : poll_pending();
    }
    if (target_cqe - completed_cqe > cq_depth || target_bb - completed_bb > wq_depth) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    for (uint32_t sequence = completed_cqe; sequence != target_cqe; ++sequence) {
        const uint64_t cqe = cq_buf + kCqeBytes * static_cast<uint64_t>(sequence & (cq_depth - 1u));
        const uint32_t dw0 = io.load_u32(cqe);
        const bool owner = ((dw0 >> 2) & 1u) != 0;
        if (owner == (((sequence / cq_depth) & 1u) != 0)) return poll_pending();
        if ((dw0 >> 16) != 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    io.store_u32(cq_tail_addr, target_cqe);
    io.store_u32(cq_db, target_cqe & kDoorbellMask);
    io.store_u32(wq_tail_addr, target_bb);
    return poll_ready();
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
