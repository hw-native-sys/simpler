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

#include <cstddef>
#include <pto/comm/async/rdma/backends/hns_1825/hns_1825_types.hpp>

#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::rdma {

namespace isa = pto::comm::rdma;
namespace hns = pto::comm::rdma::hns_1825;

inline constexpr uint32_t kCqUpdateMask = 0xffffffu;
inline constexpr uint32_t kOwnerShift = 31;
inline constexpr uint32_t kOpcodeShift = 27;
inline constexpr uint32_t kOpcodeMask = 0x1f;
inline constexpr uint32_t kOpcodeError = 0x1e;
inline constexpr uint32_t kOpcodeInvalid = 0x1f;

inline __aicore__ bool
valid_queue(uint32_t magic, uint32_t version, uint32_t backend, uint32_t ranks, uint32_t qps, uint64_t queue_index) {
    const uint64_t count = static_cast<uint64_t>(ranks) * qps;
    return magic == isa::kRdmaWorkspaceMagic && version == isa::kRdmaWorkspaceVersion &&
           backend == static_cast<uint32_t>(pto::comm::RdmaBackend::HNS_1825) && count <= UINT32_MAX &&
           queue_index < count;
}

inline __aicore__ bool is_power_of_two(uint32_t value) { return value != 0 && (value & (value - 1u)) == 0; }

template <typename T>
inline __aicore__ bool valid_address(uint64_t addr) {
    return addr != 0 && addr % alignof(T) == 0;
}

inline __aicore__ bool valid_queue_bases(uint64_t sq, uint64_t cq) {
    return valid_address<hns::SqContext>(sq) && valid_address<hns::CqContext>(cq);
}

inline __aicore__ bool valid_cq_layout(uint32_t depth, uint32_t stride, uint64_t buffer, uint64_t tail, uint64_t db) {
    return depth >= 4 && is_power_of_two(depth) && (stride == sizeof(hns::Cqe) || stride == hns::kDefaultCqeSize) &&
           valid_address<hns::Cqe>(buffer) && valid_address<uint32_t>(tail) && valid_address<uint32_t>(db);
}

inline __aicore__ bool cqe_owner(uint32_t owner_id_qpn) { return (owner_id_qpn >> kOwnerShift) != 0; }

inline __aicore__ uint32_t cqe_opcode(uint32_t op_sr_wqebb) { return (op_sr_wqebb >> kOpcodeShift) & kOpcodeMask; }

inline __aicore__ bool owner_ready(bool owner, uint32_t cur_tail, uint32_t cq_ring) {
    const bool expected_owner = (cur_tail & cq_ring) == 0;
    return owner != expected_owner;
}

inline __aicore__ CompletionToken queue_target_token(uint32_t queue_index, uint32_t target_head, uint64_t workspace) {
    return make_token(Backend::RDMA, CompletionType::RDMA_QUEUE_TARGET, queue_index, target_head, workspace);
}

// Reports the CQE that failed, before the tail moves past it. Runtimes that can
// log pass their own hook; the shared layer keeps no logging dependency.
struct NoErrorHook {
    __aicore__ void
    operator()(const CompletionToken & /*token*/, uint64_t /*cqe*/, uint32_t /*tail*/, uint32_t /*cq_depth*/) const {}
};

// cqLock is shared with ISA Wait/Test and senders making room in the queue.
// The NIC consumer index includes an error CQE; completedHead covers only successes.
template <typename Io, typename OnCqeError>
inline __aicore__ CompletionPollResult
poll_locked(const CompletionToken &token, uint64_t sq, uint64_t cq, uint64_t state, Io &io, OnCqeError &on_cqe_error) {
    const uint32_t target = token.expected_value;
    const uint64_t completed_addr = state + offsetof(hns::QueueState, completedHead);
    const uint64_t error_addr = state + offsetof(hns::QueueState, error);
    const uint64_t begin = io.load_u64(completed_addr);
    if (begin >= target) return poll_ready();
    if (io.load_u64(error_addr) != 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);

    const uint64_t posted = io.load_u64(state + offsetof(hns::QueueState, postedHead));
    if (begin >= posted) return poll_pending();
    const uint64_t buffer = io.load_u64(cq + offsetof(hns::CqContext, bufAddr));
    const uint32_t depth = io.load_u32(cq + offsetof(hns::CqContext, depth));
    const uint32_t size_field = io.load_u32(cq + offsetof(hns::CqContext, cqeSize));
    const uint32_t stride = size_field == 0 ? hns::kDefaultCqeSize : size_field;
    const uint64_t cq_tail = io.load_u64(cq + offsetof(hns::CqContext, tailAddr));
    const uint64_t sq_tail = io.load_u64(sq + offsetof(hns::SqContext, tailAddr));
    const uint64_t doorbell = io.load_u64(cq + offsetof(hns::CqContext, dbSwAddr));
    if (!valid_cq_layout(depth, stride, buffer, cq_tail, doorbell) || !valid_address<uint32_t>(sq_tail)) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    uint64_t consumed = begin;
    uint64_t completed = begin;
    uint32_t error = 0;
    while (consumed < posted && consumed < target && consumed - begin < hns::kCqProgressBatch) {
        const uint64_t cqe = buffer + (consumed & (depth - 1)) * stride;
        const bool owner = cqe_owner(io.load_u32(cqe + offsetof(hns::Cqe, owner_id_qpn)));
        const uint32_t opcode = cqe_opcode(io.load_u32(cqe + offsetof(hns::Cqe, op_sr_wqebb)));
        if (opcode == kOpcodeInvalid || !owner_ready(owner, static_cast<uint32_t>(consumed), depth)) break;
        ++consumed;
        if (opcode == kOpcodeError) {
            error = io.load_u8(cqe + offsetof(hns::Cqe, syndrome));
            if (error == 0) error = hns::kCqeError;
            on_cqe_error(token, cqe, static_cast<uint32_t>(completed), depth);
            break;
        }
        completed = consumed;
    }
    if (consumed != begin) {
        const auto ci = static_cast<uint32_t>(consumed);
        io.store_u32(cq_tail, ci);
        io.store_u32(sq_tail, ci);
        io.store_u32(doorbell, __builtin_bswap32(ci & kCqUpdateMask));
        io.store_u64(completed_addr, completed);
    }
    if (error != 0) {
        // A producer timeout can publish the first queue error outside cqLock.
        io.compare_exchange_u64(error_addr, 0, error);
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    return completed >= target ? poll_ready() : poll_pending();
}

template <typename Io, typename OnCqeError = NoErrorHook>
inline __aicore__ CompletionPollResult
poll(const CompletionToken &token, Io &io, OnCqeError on_cqe_error = OnCqeError{}) {
    const uint64_t workspace = token.backend_cookie;
    const uint64_t index = token.addr;
    if (!valid_address<isa::RdmaInfo>(workspace)) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    if (!valid_queue(
            io.load_u32(workspace + offsetof(isa::RdmaInfo, magic)),
            io.load_u32(workspace + offsetof(isa::RdmaInfo, version)),
            io.load_u32(workspace + offsetof(isa::RdmaInfo, backend)),
            io.load_u32(workspace + offsetof(isa::RdmaInfo, rankCount)),
            io.load_u32(workspace + offsetof(isa::RdmaInfo, qpNum)), index
        )) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    const uint64_t sq_base = io.load_u64(workspace + offsetof(isa::RdmaInfo, sqPtr));
    const uint64_t cq_base = io.load_u64(workspace + offsetof(isa::RdmaInfo, scqPtr));
    if (!valid_queue_bases(sq_base, cq_base)) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    const uint64_t sq = sq_base + index * sizeof(hns::SqContext);
    const uint64_t cq = cq_base + index * sizeof(hns::CqContext);
    const uint64_t state = io.load_u64(sq + offsetof(hns::SqContext, stateAddr));
    if (!valid_address<hns::QueueState>(state)) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    const uint64_t lock = state + offsetof(hns::QueueState, cqLock);
    if (!io.compare_exchange_u64(lock, 0, 1)) return poll_pending();
    const auto result = poll_locked(token, sq, cq, state, io, on_cqe_error);
    io.store_u64(lock, 0);
    return result;
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::RDMA_QUEUE_TARGET;

    // Env must provide on_cqe_error(token, cqe, tail, cq_depth).
    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        return rdma::poll(token, io, env.on_cqe_error);
    }

    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::rdma
