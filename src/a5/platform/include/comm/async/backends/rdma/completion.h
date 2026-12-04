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

namespace simpler::comm::async::rdma {

inline constexpr uint32_t kHandleRankShift = 32;
inline constexpr uint32_t kCqeBytes = 64;
inline constexpr uint32_t kCqUpdateMask = 0xffffffu;
inline constexpr uint32_t kWorkspaceMagic = 0x52444d41u;
inline constexpr uint32_t kWorkspaceVersion = 1u;
inline constexpr uint32_t kBackendHns1825 = 1u;
inline constexpr uint32_t kErrorRank = 0xffffffffu;
inline constexpr uint32_t kInfoMagic = 0;
inline constexpr uint32_t kInfoVersion = 4;
inline constexpr uint32_t kInfoBackend = 8;
inline constexpr uint32_t kInfoQpNum = 12;
inline constexpr uint32_t kInfoRankCount = 16;
inline constexpr uint32_t kInfoSq = 24;
inline constexpr uint32_t kInfoScq = 40;
inline constexpr uint32_t kCqBytes = 64;
inline constexpr uint32_t kWqBytes = 96;
inline constexpr uint32_t kCqBuf = 8;
inline constexpr uint32_t kCqCqeSize = 16;
inline constexpr uint32_t kCqDepth = 20;
inline constexpr uint32_t kCqTail = 32;
inline constexpr uint32_t kCqDbSw = 56;
inline constexpr uint32_t kWqTail = 32;
inline constexpr uint32_t kOwnerShift = 31;
inline constexpr uint32_t kOpcodeShift = 27;
inline constexpr uint32_t kOpcodeMask = 0x1f;
inline constexpr uint32_t kOpcodeError = 0x1e;
inline constexpr uint32_t kOpcodeInvalid = 0x1f;

inline __aicore__ bool has_reached(uint32_t current, uint32_t target) {
    return static_cast<int32_t>(current - target) >= 0;
}

inline __aicore__ bool is_power_of_two(uint32_t value) { return value != 0 && (value & (value - 1u)) == 0; }

inline __aicore__ bool owner_ready(bool owner, uint32_t cur_tail, uint32_t cq_ring) {
    const bool expected_owner = (cur_tail & cq_ring) == 0;
    return owner != expected_owner;
}

inline __aicore__ CompletionToken event_token(uint64_t event_handle, uint64_t workspace) {
    return make_token(Backend::RDMA, CompletionType::RDMA_EVENT_HANDLE, event_handle, 0, workspace);
}

// The SQ tail mirror holds the CQ consumer index (pto-isa RingCqDoorbell writes
// both mirrors from the same curTail). Advancing it keeps the AICore post path's
// head-minus-tail drain check from seeing a stale near-full queue after the
// AICPU poller has already consumed completions.
template <typename Io>
inline __aicore__ void update_tails(Io &io, uint64_t cq_tail, uint64_t cq_db_sw, uint64_t wq_tail, uint32_t next_tail) {
    if (cq_tail != 0) io.store_u32(cq_tail, next_tail);
    if (cq_db_sw != 0) io.store_u32(cq_db_sw, __builtin_bswap32(next_tail & kCqUpdateMask));
    if (wq_tail != 0) io.store_u32(wq_tail, next_tail);
}

// Reports the CQE that failed, before the tail moves past it. Runtimes that can
// log pass their own hook; the shared layer keeps no logging dependency.
struct NoErrorHook {
    __aicore__ void
    operator()(const CompletionToken & /*token*/, uint64_t /*cqe*/, uint32_t /*tail*/, uint32_t /*cq_depth*/) const {}
};

template <typename Io, typename OnCqeError = NoErrorHook>
inline __aicore__ CompletionPollResult
poll(const CompletionToken &token, Io &io, OnCqeError on_cqe_error = OnCqeError{}) {
    const uint64_t handle = token.addr;
    const uint64_t workspace = token.backend_cookie;
    if (handle == 0) return poll_ready();
    const uint32_t dest_rank = static_cast<uint32_t>(handle >> kHandleRankShift);
    const uint32_t target_head = static_cast<uint32_t>(handle);
    if (dest_rank == kErrorRank || workspace == 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    if (target_head == 0) return poll_ready();

    const uint32_t magic = io.load_u32(workspace + kInfoMagic);
    const uint32_t version = io.load_u32(workspace + kInfoVersion);
    const uint32_t backend = io.load_u32(workspace + kInfoBackend);
    const uint32_t qp_num = io.load_u32(workspace + kInfoQpNum);
    const uint32_t rank_count = io.load_u32(workspace + kInfoRankCount);
    const uint64_t sq_ptr = io.load_u64(workspace + kInfoSq);
    const uint64_t scq_ptr = io.load_u64(workspace + kInfoScq);
    if (magic != kWorkspaceMagic || version != kWorkspaceVersion || backend != kBackendHns1825 || qp_num == 0 ||
        dest_rank >= rank_count || sq_ptr == 0 || scq_ptr == 0) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    const uint64_t ctx_index = static_cast<uint64_t>(dest_rank) * qp_num;
    const uint64_t cq = scq_ptr + ctx_index * kCqBytes;
    const uint64_t wq = sq_ptr + ctx_index * kWqBytes;
    const uint64_t cq_buf = io.load_u64(cq + kCqBuf);
    const uint32_t cqe_size_field = io.load_u32(cq + kCqCqeSize);
    const uint32_t cq_depth = io.load_u32(cq + kCqDepth);
    const uint64_t cq_tail_addr = io.load_u64(cq + kCqTail);
    const uint64_t cq_db_sw = io.load_u64(cq + kCqDbSw);
    const uint64_t wq_tail_addr = io.load_u64(wq + kWqTail);
    const uint32_t cqe_size = cqe_size_field == 0 ? kCqeBytes : cqe_size_field;
    if (cqe_size < 32 || cqe_size > kCqeBytes || cq_buf == 0 || cq_tail_addr == 0 || cq_db_sw == 0 ||
        !is_power_of_two(cq_depth)) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    uint32_t cur_tail = io.load_u32(cq_tail_addr);
    if (has_reached(cur_tail, target_head)) return poll_ready();

    uint32_t next_tail = cur_tail;
    while (!has_reached(next_tail, target_head)) {
        const uint64_t cqe =
            cq_buf + static_cast<uint64_t>(cqe_size) * static_cast<uint64_t>(next_tail & (cq_depth - 1));
        const uint32_t owner_id_qpn = io.load_u32(cqe);
        const uint32_t op_sr_wqebb = io.load_u32(cqe + 4);
        const uint32_t cqe_type = (op_sr_wqebb >> kOpcodeShift) & kOpcodeMask;
        const bool owner = (owner_id_qpn & (1u << kOwnerShift)) != 0;
        if (cqe_type == kOpcodeInvalid || !owner_ready(owner, next_tail, cq_depth)) break;
        if (cqe_type == kOpcodeError) {
            on_cqe_error(token, cqe, next_tail, cq_depth);
            ++next_tail;
            update_tails(io, cq_tail_addr, cq_db_sw, wq_tail_addr, next_tail);
            return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        }
        ++next_tail;
    }
    if (next_tail != cur_tail) update_tails(io, cq_tail_addr, cq_db_sw, wq_tail_addr, next_tail);
    return has_reached(next_tail, target_head) ? poll_ready() : poll_pending();
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::RDMA_EVENT_HANDLE;

    // Env must provide on_cqe_error(token, cqe, tail, cq_depth).
    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        return rdma::poll(token, io, env.on_cqe_error);
    }

    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::rdma
