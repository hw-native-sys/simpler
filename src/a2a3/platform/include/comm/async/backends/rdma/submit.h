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

#ifndef __gm__
#define __gm__
#endif

#if !defined(PTO_RDMA_SUPPORTED) || !defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED)
#error "A3 RDMA kernels require the PTO IN_DIE backend"
#endif

#include <pto/pto-inst.hpp>
#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>
#include <pto/comm/async/rdma/rdma_async_intrin.hpp>
#include <pto/comm/async_common/async_event_impl.hpp>

#include "comm/async/backends/rdma/completion.h"
#include "comm/async/backends/rdma/detail/submission.h"
#include "comm/async/backends/rdma/detail/request.h"
#include "platform_comm/async/writer.h"
#include "platform_comm/comm_context.h"

namespace simpler::rdma {

struct InDieProducer {
    const pto::comm::rdma::RdmaExecContext &context;
    __gm__ pto::comm::rdma::in_die::Queue *queue;
    pto::comm::rdma::in_die::Transfer transfer;
    uint32_t lkey;
    uint32_t rkey;

    inline __aicore__ bool lock() {
        return pto::comm::rdma::in_die::Lock(
            queue, pto::comm::rdma::in_die::CoreLeaf(), context.tmpBuf, context.syncId, true,
            pto::comm::rdma::ReadSystemCycle()
        );
    }
    inline __aicore__ void unlock() {
        pto::comm::rdma::in_die::Unlock(
            queue, pto::comm::rdma::in_die::CoreLeaf(), pto::comm::rdma::in_die::kCoreIdBits - 1, context.tmpBuf,
            context.syncId
        );
    }
    inline __aicore__ uint32_t read32(uint64_t address) { return pto::comm::rdma::in_die::Load(address); }
    inline __aicore__ uint32_t queue_error() { return read32(reinterpret_cast<uint64_t>(&queue->error)); }
    inline __aicore__ void stage(uint32_t head) {
        pto::comm::rdma::in_die::StageWqe(context, queue, head, transfer, lkey, rkey);
    }
    inline __aicore__ void publish(uint32_t head) {
        const uint64_t doorbell =
            queue->sq.number | (uint64_t(head & 0xffffU) << 32) | (uint64_t(queue->serviceLevel) << 48);
        pto::comm::rdma::in_die::Store(queue->sq.head, head, context.tmpBuf, context.syncId);
        pto::comm::rdma::in_die::Store(queue->sq.doorbell, doorbell, context.tmpBuf, context.syncId);
    }
};

}  // namespace simpler::rdma

namespace simpler::comm::async {
namespace rdma {

template <typename Scratch>
struct Request {
    RdmaTransferArgsV1 args;
    Scratch &scratch;
    uint32_t sync_id;
    bool put;
};

template <typename Writer>
inline __aicore__ SubmitResult reject_invalid(Writer &writer) {
    fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    publish(writer);
    return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
}

template <typename Writer>
inline __aicore__ int32_t registration_error_or(Writer &writer, int32_t fallback) {
    if (writer.error_code() == SIMPLER_ERROR_NONE) fail(writer, fallback);
    const int32_t error = writer.error_code();
    return error != SIMPLER_ERROR_NONE ? error : fallback;
}

template <typename Writer>
inline __aicore__ SubmitResult
reject_after_reserve(Writer &writer, CompletionReservation &reservation, uint32_t submitted_count) {
    const bool closed = finish(writer, reservation, 0);
    const int32_t error = registration_error_or(
        writer, closed ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED
    );
    publish(writer);
    return {SubmitState::REJECTED, error, submitted_count, 0};
}

template <typename Writer, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, const Request<Scratch> &request) {
    const RdmaTransferArgsV1 &args = request.args;
    if (args.comm_context == 0 || args.comm_context % alignof(CommContext) != 0 || request.sync_id > 7 ||
        writer.error_code() != SIMPLER_ERROR_NONE) {
        return reject_invalid(writer);
    }
    auto *context = reinterpret_cast<__gm__ CommContext *>(args.comm_context);
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*context);
    if (context->rankNum == 0 || context->rankNum > COMM_MAX_RANK_NUM || workspace.addr == 0 ||
        workspace.addr % alignof(pto::comm::rdma::RdmaInfo) != 0 ||
        workspace.size < sizeof(pto::comm::rdma::RdmaInfo) || workspace.addr > UINT64_MAX - workspace.size) {
        return reject_invalid(writer);
    }
    auto *info = reinterpret_cast<__gm__ pto::comm::rdma::RdmaInfo *>(workspace.addr);
    if (info->magic != pto::comm::rdma::kRdmaWorkspaceMagic ||
        info->version != pto::comm::rdma::kRdmaWorkspaceVersion || info->backend != pto::comm::RdmaBackend::IN_DIE ||
        info->rankCount != context->rankNum || info->qpNum == 0 || info->qpNum > 8 ||
        !rdma_request_in_bounds(args, context->rankId, context->rankNum, info->qpNum, context->winSize)) {
        return reject_invalid(writer);
    }
    const uint64_t queue_bytes = uint64_t(info->rankCount) * info->qpNum * sizeof(pto::comm::rdma::in_die::Queue);
    if (workspace.size <
            sizeof(*info) + queue_bytes + uint64_t(info->rankCount + 1) * sizeof(pto::comm::rdma::RdmaMemInfo) ||
        info->sqPtr != workspace.addr + sizeof(*info) || info->scqPtr != info->sqPtr ||
        info->memPtr != info->sqPtr + queue_bytes) {
        return reject_invalid(writer);
    }
    const uint64_t local = context->windowsIn[context->rankId];
    auto *workspace_gm = reinterpret_cast<__gm__ uint8_t *>(workspace.addr);
    const uint64_t remote =
        pto::comm::rdma::in_die::PeerMrBaseAddr(workspace_gm, static_cast<uint32_t>(args.peer_rank));
    auto *memory = reinterpret_cast<__gm__ pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
    if (memory[context->rankId].addr != local || memory[args.peer_rank].addr != remote ||
        memory[context->rankId].size < context->winSize || memory[args.peer_rank].size < context->winSize) {
        return reject_invalid(writer);
    }
    if (local == 0 || remote == 0 || local > UINT64_MAX - context->winSize || remote > UINT64_MAX - context->winSize) {
        return reject_invalid(writer);
    }
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            request.scratch, workspace_gm, context->rankId, session, request.sync_id,
            static_cast<uint32_t>(args.qp_index)
        )) {
        return reject_invalid(writer);
    }
    const auto execution = pto::comm::rdma::MakeExecContext(session, static_cast<uint32_t>(args.peer_rank));
    auto *queue = pto::comm::rdma::in_die::GetQueue(info, static_cast<uint32_t>(args.peer_rank), args.qp_index);
    if (queue->sq.head == 0 || queue->sq.tail == 0 || queue->cq.tail == 0 || queue->sq.doorbell == 0 ||
        queue->cq.doorbell == 0 || queue->cq.buffer == 0 || queue->cq.stride != 32 || queue->sq.stride != 64 ||
        ((queue->sq.head | queue->sq.tail | queue->cq.tail) & 3U) != 0 ||
        ((queue->sq.doorbell | queue->cq.doorbell) & 7U) != 0) {
        return reject_invalid(writer);
    }

    CompletionReservation reservation{};
    if (!reserve(writer, 1, reservation)) {
        const int32_t error =
            writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        publish(writer);
        return {SubmitState::REJECTED, error, 0, 0};
    }

    simpler::rdma::InDieProducer producer{
        execution,
        queue,
        {local + args.local_offset, remote + args.remote_offset, args.nbytes,
         request.put ? pto::comm::rdma::in_die::kWrite : pto::comm::rdma::in_die::kRead},
        memory[context->rankId].lkey,
        memory[args.peer_rank].rkey
    };
    const auto posted = simpler::rdma::try_submit_in_die(*queue, producer);
    if (posted.state == simpler::rdma::InDieSubmitState::NotSubmitted) {
        if (finish(writer, reservation, 0)) return {SubmitState::BUSY, SIMPLER_ERROR_NONE, 0, 0};
        const int32_t error = registration_error_or(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::REJECTED, error, 0, 0};
    }
    if (posted.state != simpler::rdma::InDieSubmitState::Submitted) {
        return reject_after_reserve(writer, reservation, 0);
    }
    const pto::comm::AsyncEvent event(
        pto::comm::rdma::EncodeHandle(execution, posted.target), pto::comm::DmaEngine::RDMA
    );
    if (event.postFailed || event.handle == 0 || static_cast<uint32_t>(event.handle >> 32) == UINT32_MAX ||
        event.CompletionRecordCount(session) != 1 ||
        static_cast<uint32_t>(event.handle >> 32) != args.peer_rank * info->qpNum + args.qp_index ||
        static_cast<uint32_t>(event.handle) == 0) {
        return reject_after_reserve(writer, reservation, 1);
    }
    const auto record = event.CompletionRecordAt(session, 0);
    auto *queues = reinterpret_cast<__gm__ pto::comm::rdma::in_die::Queue *>(info->sqPtr);
    const auto &cq = queues[static_cast<uint32_t>(event.handle >> 32)].cq;
    const auto index = static_cast<uint32_t>(event.handle) - 1;
    if (cq.depth < 2 || (cq.depth & (cq.depth - 1)) != 0 || cq.stride != 32 || record.addr == nullptr ||
        record.kind != pto::comm::CompletionKind::RDMA_IN_DIE_CQE ||
        reinterpret_cast<uint64_t>(record.addr) != cq.buffer + uint64_t(index & (cq.depth - 1)) * cq.stride ||
        record.expected != ((index & cq.depth) == 0 ? 1U : 0U)) {
        return reject_after_reserve(writer, reservation, 1);
    }
    if (!commit(writer, reservation, event_token(event.handle, workspace.addr))) {
        return reject_after_reserve(writer, reservation, 1);
    }
    if (!finish(writer, reservation, 1)) {
        const int32_t error = registration_error_or(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::PARTIAL_FAILURE, error, 1, 1};
    }
    publish(writer);
    return {SubmitState::ACCEPTED, SIMPLER_ERROR_NONE, 1, 1};
}

}  // namespace rdma

using rdma::submit_request;

}  // namespace simpler::comm::async
