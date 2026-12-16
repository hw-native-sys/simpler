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
#include "platform_comm/async/backends/rdma/peer_tensor.h"
#include "platform_comm/async/backends/rdma/request.h"
#include "platform_comm/async/writer.h"
#include "platform_comm/comm_context.h"

// The peer may change between posts. Only the native session supplies the local binding.
template <typename Dst, typename Src>
struct RdmaSessionRequest {
    RdmaOp op;
    Dst dst;
    Src src;
    __gm__ uint8_t *workspace;
    uint32_t peer_rank;
};

template <typename Dst, typename Src>
inline __aicore__ RdmaSessionRequest<Dst, Src>
RdmaTget(const Dst &dst, const Src &src, __gm__ uint8_t *workspace, uint32_t peer_rank) {
    return {RdmaOp::TGET, dst, src, workspace, peer_rank};
}

template <typename Dst, typename Src>
inline __aicore__ RdmaSessionRequest<Dst, Src>
RdmaTput(const Dst &dst, const Src &src, __gm__ uint8_t *workspace, uint32_t peer_rank) {
    return {RdmaOp::TPUT, dst, src, workspace, peer_rank};
}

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

template <typename Tensor>
inline __aicore__ int64_t flat_elements(Tensor &tensor) {
    const int64_t count = tensor.GetShape(4);
    if (count <= 0 || tensor.GetStride(4) != 1) return 0;
    for (int dim = 0; dim < 4; ++dim) {
        if (tensor.GetShape(dim) != 1 || tensor.GetStride(dim) != count) return 0;
    }
    return count;
}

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

// The provider verifies the rank and MR tables against the domain before publishing the workspace.
inline __aicore__ __gm__ pto::comm::rdma::RdmaInfo *
in_die_workspace(__gm__ uint8_t *workspace, uint32_t peer_rank, uint32_t local_rank) {
    auto *info = ranked_workspace(workspace, peer_rank, local_rank);
    if (info == nullptr || info->backend != pto::comm::RdmaBackend::IN_DIE || info->sqPtr == 0) return nullptr;
    return info;
}

struct InDieTarget {
    __gm__ pto::comm::rdma::RdmaInfo *info;
    uint32_t peer_rank;
    uint32_t local_rank;
    uint32_t qp_index;
};

inline __aicore__ bool
contains_transfer(const __gm__ pto::comm::rdma::RdmaMemInfo &mr, uint64_t address, uint64_t bytes) {
    const uint64_t offset = address - mr.addr;
    return mr.addr != 0 && address >= mr.addr && offset % 64 == 0 && offset <= mr.size && bytes <= mr.size - offset &&
           address <= UINT64_MAX - bytes;
}

template <typename Writer>
inline __aicore__ SubmitResult post_transfer(
    Writer &writer, InDieTarget target, const pto::comm::rdma::in_die::Transfer &transfer,
    const pto::comm::AsyncSession &session
) {
    auto *info = target.info;
    auto *workspace = reinterpret_cast<__gm__ uint8_t *>(info);
    const auto *memory = reinterpret_cast<__gm__ const pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
    const auto execution = pto::comm::rdma::MakeExecContext(session, target.peer_rank);
    // IN_DIE stages a 64-byte WQE in the session's UB buffer before publishing the SQ head.
    if (writer.error_code() != SIMPLER_ERROR_NONE || execution.backend != pto::comm::RdmaBackend::IN_DIE ||
        execution.myPe != target.local_rank || execution.qpIdx != target.qp_index || execution.syncId > 7 ||
        execution.tmpBuf.addr == nullptr || execution.tmpBuf.size < 64)
        return reject_invalid(writer);
    auto *queue = pto::comm::rdma::in_die::GetQueue(info, target.peer_rank, target.qp_index);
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
        execution, queue, transfer, memory[target.local_rank].lkey, memory[target.peer_rank].rkey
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
        static_cast<uint32_t>(event.handle >> 32) != target.peer_rank * info->qpNum + target.qp_index ||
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
    if (!commit(writer, reservation, event_token(event.handle, reinterpret_cast<uint64_t>(workspace)))) {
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

template <typename Writer, typename Scratch>
inline __aicore__ SubmitResult post_transfer(
    Writer &writer, InDieTarget target, const pto::comm::rdma::in_die::Transfer &transfer, Scratch &scratch,
    uint32_t sync_id
) {
    pto::comm::AsyncSession session;
    if (sync_id > 7 || writer.error_code() != SIMPLER_ERROR_NONE ||
        !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            scratch, reinterpret_cast<__gm__ uint8_t *>(target.info), target.local_rank, session, sync_id,
            target.qp_index
        ))
        return reject_invalid(writer);
    return post_transfer(writer, target, transfer, session);
}

template <typename TensorRequest>
inline __aicore__ bool prepare_tensor_transfer(
    TensorRequest &request, uint32_t local_rank, InDieTarget &target, pto::comm::rdma::in_die::Transfer &transfer
) {
    using Src = decltype(request.src);
    using Dst = decltype(request.dst);
    using Element = typename Src::RawDType;
    static_assert(
        std::is_same_v<Element, typename Dst::RawDType> && Src::layout == Dst::layout,
        "RDMA tensors must have matching element types and layouts"
    );
    auto *info = in_die_workspace(request.workspace, request.peer_rank, local_rank);
    const int64_t count = flat_elements(request.src);
    if (info == nullptr || count <= 0 || count > static_cast<int64_t>(INT32_MAX / sizeof(Element)) ||
        count > flat_elements(request.dst))
        return false;

    const bool put = request.op == RdmaOp::TPUT;
    const uint64_t src = reinterpret_cast<uint64_t>(request.src.data());
    const uint64_t dst = reinterpret_cast<uint64_t>(request.dst.data());
    target = {info, request.peer_rank, local_rank, 0};
    transfer = {
        put ? src : dst, put ? dst : src, static_cast<uint64_t>(count) * sizeof(Element),
        put ? pto::comm::rdma::in_die::kWrite : pto::comm::rdma::in_die::kRead
    };
    const auto *memory = reinterpret_cast<__gm__ const pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
    return transfer.bytes % 64 == 0 && contains_transfer(memory[local_rank], transfer.local, transfer.bytes) &&
           contains_transfer(memory[request.peer_rank], transfer.remote, transfer.bytes);
}

template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, RdmaRequestDescriptor<Dst, Src, Scratch> request) {
    InDieTarget target{};
    pto::comm::rdma::in_die::Transfer transfer{};
    if (!prepare_tensor_transfer(request, request.local_rank, target, transfer)) return reject_invalid(writer);
    return post_transfer(writer, target, transfer, request.scratch, request.sync_id);
}

template <typename Writer, typename Dst, typename Src>
inline __aicore__ SubmitResult
submit_request(Writer &writer, RdmaSessionRequest<Dst, Src> request, const pto::comm::AsyncSession &session) {
    // Check the engine before accessing its active configuration. Tensor requests always use QP 0.
    InDieTarget target{};
    pto::comm::rdma::in_die::Transfer transfer{};
    if (!session.valid || session.engine != pto::comm::DmaEngine::RDMA || session.contextGm != request.workspace ||
        session.qpIdxBase != 0 || !prepare_tensor_transfer(request, session.cfg.rdma.myPe, target, transfer))
        return reject_invalid(writer);
    return post_transfer(writer, target, transfer, session);
}

// The standalone builtin supplies domain-relative offsets and an explicit QP in its six scalar arguments.
template <typename Writer, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, const Request<Scratch> &request) {
    const auto &args = request.args;
    if (request.sync_id > 7 || writer.error_code() != SIMPLER_ERROR_NONE || args.comm_context == 0 ||
        args.comm_context % alignof(CommContext) != 0)
        return reject_invalid(writer);
    auto *context = reinterpret_cast<__gm__ CommContext *>(args.comm_context);
    const auto &workspace = comm_workspace<CommWorkspaceKind::RDMA>(*context);
    if (workspace.size < sizeof(pto::comm::rdma::RdmaInfo) || workspace.addr > UINT64_MAX - workspace.size ||
        context->rankNum > COMM_MAX_RANK_NUM || args.peer_rank >= context->rankNum)
        return reject_invalid(writer);
    const auto peer_rank = static_cast<uint32_t>(args.peer_rank);
    auto *info = in_die_workspace(reinterpret_cast<__gm__ uint8_t *>(workspace.addr), peer_rank, context->rankId);
    if (info == nullptr || info->rankCount != context->rankNum || info->qpNum > 8 ||
        !rdma_request_in_bounds(args, context->rankId, context->rankNum, info->qpNum, context->winSize)) {
        return reject_invalid(writer);
    }
    const uint64_t queue_bytes = uint64_t(info->rankCount) * info->qpNum * sizeof(pto::comm::rdma::in_die::Queue);
    // The notification operand follows the per-rank memory registrations.
    const uint64_t memory_bytes = uint64_t(info->rankCount + 1) * sizeof(pto::comm::rdma::RdmaMemInfo);
    if (sizeof(*info) + queue_bytes + memory_bytes > workspace.size || info->sqPtr != workspace.addr + sizeof(*info) ||
        info->scqPtr != info->sqPtr || info->memPtr != info->sqPtr + queue_bytes)
        return reject_invalid(writer);
    const auto *memory = reinterpret_cast<__gm__ const pto::comm::rdma::RdmaMemInfo *>(info->memPtr);
    const auto &local = memory[context->rankId];
    const auto &remote = memory[peer_rank];
    if (local.addr != context->windowsIn[context->rankId] || !contains_transfer(local, local.addr, context->winSize) ||
        !contains_transfer(remote, remote.addr, context->winSize))
        return reject_invalid(writer);
    const pto::comm::rdma::in_die::Transfer transfer{
        local.addr + args.local_offset, remote.addr + args.remote_offset, args.nbytes,
        request.put ? pto::comm::rdma::in_die::kWrite : pto::comm::rdma::in_die::kRead
    };
    return post_transfer(
        writer, {info, peer_rank, context->rankId, static_cast<uint32_t>(args.qp_index)}, transfer, request.scratch,
        request.sync_id
    );
}

}  // namespace rdma

using rdma::submit_request;

}  // namespace simpler::comm::async
