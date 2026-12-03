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
#include <pto/comm/async_common/async_event_impl.hpp>
#include <pto/comm/async/rdma/rdma_async_intrin.hpp>
#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>

#if !defined(PTO_RDMA_SUPPORTED) || !defined(PTO_RDMA_BACKEND_IN_DIE_SUPPORTED)
#error "A3 RDMA kernels require the PTO IN_DIE backend"
#endif

#include "async_kernel_api.h"
#include "platform_comm/comm_context.h"
#include "comm/rdma/rdma_request.h"
#include "comm/rdma/in_die_submission.h"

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

inline __aicore__ bool fail_request(AsyncCtx &ctx) {
    if (ctx.completion_error_code != nullptr && *ctx.completion_error_code == SIMPLER_ERROR_NONE)
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    pto2::detail::defer_flush(ctx);
    return false;
}

template <bool Put, typename Scratch>
inline __aicore__ bool
submit_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    if (!async_ctx_is_deferred(ctx) || !ctx.task_token.is_valid() || ctx.completion_count == nullptr ||
        ctx.completion_entries == nullptr || ctx.completion_error_code == nullptr ||
        ctx.completion_capacity > MAX_COMPLETIONS_PER_TASK || request.comm_context == 0 ||
        request.comm_context % alignof(CommContext) != 0 || sync_id > 7)
        return fail_request(ctx);
    if (*ctx.completion_error_code != SIMPLER_ERROR_NONE) return fail_request(ctx);
    if (*ctx.completion_count >= ctx.completion_capacity) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
        pto2::detail::defer_flush(ctx);
        return false;
    }
    auto *context = reinterpret_cast<__gm__ CommContext *>(request.comm_context);
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*context);
    if (context->rankNum == 0 || context->rankNum > COMM_MAX_RANK_NUM || workspace.addr == 0 ||
        workspace.addr % alignof(pto::comm::rdma::RdmaInfo) != 0 ||
        workspace.size < sizeof(pto::comm::rdma::RdmaInfo) || workspace.addr > UINT64_MAX - workspace.size)
        return fail_request(ctx);
    auto *info = reinterpret_cast<__gm__ pto::comm::rdma::RdmaInfo *>(workspace.addr);
    if (info->magic != pto::comm::rdma::kRdmaWorkspaceMagic ||
        info->version != pto::comm::rdma::kRdmaWorkspaceVersion || info->backend != pto::comm::RdmaBackend::IN_DIE ||
        info->rankCount != context->rankNum || info->qpNum == 0 || info->qpNum > 8 ||
        !rdma_request_in_bounds(request, context->rankId, context->rankNum, info->qpNum, context->winSize))
        return fail_request(ctx);
    const uint64_t queue_bytes = uint64_t(info->rankCount) * info->qpNum * sizeof(pto::comm::rdma::in_die::Queue);
    if (workspace.size <
            sizeof(*info) + queue_bytes + uint64_t(info->rankCount + 1) * sizeof(pto::comm::rdma::RdmaMemInfo) ||
        info->sqPtr != workspace.addr + sizeof(*info) || info->scqPtr != info->sqPtr ||
        info->memPtr != info->sqPtr + queue_bytes)
        return fail_request(ctx);
    const uint64_t local = context->windowsIn[context->rankId];
    auto *workspace_gm = reinterpret_cast<__gm__ uint8_t *>(workspace.addr);
    const uint64_t remote = pto::comm::rdma::in_die::PeerMrBaseAddr(workspace_gm, request.peer_rank);
    auto *memory = reinterpret_cast<__gm__ pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
    if (memory[context->rankId].addr != local || memory[request.peer_rank].addr != remote ||
        memory[context->rankId].size < context->winSize || memory[request.peer_rank].size < context->winSize)
        return fail_request(ctx);
    if (local == 0 || remote == 0 || local > UINT64_MAX - context->winSize || remote > UINT64_MAX - context->winSize)
        return fail_request(ctx);
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            scratch, workspace_gm, context->rankId, session, sync_id, static_cast<uint32_t>(request.qp_index)
        ))
        return fail_request(ctx);
    const auto execution = pto::comm::rdma::MakeExecContext(session, static_cast<uint32_t>(request.peer_rank));
    auto *queue = pto::comm::rdma::in_die::GetQueue(info, request.peer_rank, request.qp_index);
    if (queue->sq.head == 0 || queue->sq.tail == 0 || queue->cq.tail == 0 || queue->sq.doorbell == 0 ||
        queue->cq.doorbell == 0 || queue->cq.buffer == 0 || queue->cq.stride != 32 || queue->sq.stride != 64 ||
        ((queue->sq.head | queue->sq.tail | queue->cq.tail) & 3U) != 0 ||
        ((queue->sq.doorbell | queue->cq.doorbell) & 7U) != 0)
        return fail_request(ctx);
    InDieProducer producer{
        execution,
        queue,
        {local + request.local_offset, remote + request.remote_offset, request.nbytes,
         Put ? pto::comm::rdma::in_die::kWrite : pto::comm::rdma::in_die::kRead},
        memory[context->rankId].lkey,
        memory[request.peer_rank].rkey
    };
    const auto posted = try_submit_in_die(*queue, producer);
    if (posted.state == InDieSubmitState::NotSubmitted) return false;
    if (posted.state != InDieSubmitState::Submitted) return fail_request(ctx);
    const pto::comm::AsyncEvent event(
        pto::comm::rdma::EncodeHandle(execution, posted.target), pto::comm::DmaEngine::RDMA
    );
    if (event.postFailed || event.handle == 0 || static_cast<uint32_t>(event.handle >> 32) == UINT32_MAX ||
        event.CompletionRecordCount(session) != 1 ||
        static_cast<uint32_t>(event.handle >> 32) != request.peer_rank * info->qpNum + request.qp_index ||
        static_cast<uint32_t>(event.handle) == 0)
        return fail_request(ctx);
    const auto record = event.CompletionRecordAt(session, 0);
    auto *queues = reinterpret_cast<__gm__ pto::comm::rdma::in_die::Queue *>(info->sqPtr);
    const auto &cq = queues[static_cast<uint32_t>(event.handle >> 32)].cq;
    const auto index = static_cast<uint32_t>(event.handle) - 1;
    if (cq.depth < 2 || (cq.depth & (cq.depth - 1)) != 0 || cq.stride != 32 || record.addr == nullptr ||
        record.kind != pto::comm::CompletionKind::RDMA_IN_DIE_CQE ||
        reinterpret_cast<uint64_t>(record.addr) != cq.buffer + uint64_t(index & (cq.depth - 1)) * cq.stride ||
        record.expected != ((index & cq.depth) == 0 ? 1U : 0U))
        return fail_request(ctx);
    const CompletionToken token{
        event.handle, 0, COMPLETION_ENGINE_ROCE, COMPLETION_TYPE_RDMA_IN_DIE_EVENT_HANDLE, workspace.addr
    };
    if (!register_completion_condition(ctx, token)) return fail_request(ctx);
    pto2::detail::defer_flush(ctx);
    return true;
}

template <typename Scratch>
inline __aicore__ bool
rdma_put_async_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    return submit_checked<true>(ctx, request, scratch, sync_id);
}

template <typename Scratch>
inline __aicore__ bool
rdma_get_async_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    return submit_checked<false>(ctx, request, scratch, sync_id);
}

}  // namespace simpler::rdma
