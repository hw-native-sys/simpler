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

#include <pto/comm/async/rdma/rdma_device_common.hpp>

#include "comm/async/backends/rdma/completion.h"
#include "platform_comm/async/writer.h"

#if defined(PTO_RDMA_SUPPORTED)
#include <pto/comm/async/rdma/rdma_async_intrin.hpp>
#include <pto/comm/async_common/async_event_impl.hpp>
#endif

namespace simpler::comm::async {
namespace rdma {

enum class Operation : uint8_t {
    TGET = 0,
    TPUT = 1,
};

template <typename Dst, typename Src, typename Scratch>
struct Request {
    Operation operation{Operation::TGET};
    Dst dst;
    Src src;
    Scratch scratch;
    __gm__ uint8_t *workspace{nullptr};
    uint32_t peer_rank{0};
    uint32_t local_rank{0};
    uint32_t sync_id{0};
};

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch> tget(
    const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t peer_rank,
    uint32_t local_rank, uint32_t sync_id = 0
) {
    return Request<Dst, Src, Scratch>{Operation::TGET, dst, src, scratch, workspace, peer_rank, local_rank, sync_id};
}

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch> tput(
    const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t peer_rank,
    uint32_t local_rank, uint32_t sync_id = 0
) {
    return Request<Dst, Src, Scratch>{Operation::TPUT, dst, src, scratch, workspace, peer_rank, local_rank, sync_id};
}

// A deferred ISA error carries its status in expected_value and has no workspace to poll.
inline __aicore__ CompletionToken decode_event_token(uint64_t handle, uint64_t workspace) {
    uint32_t queue_index = 0;
    uint32_t target_head = 0;
    isa::DecodeHandle(handle, queue_index, target_head);
    return queue_target_token(queue_index, target_head, isa::IsErrorHandle(handle) ? 0 : workspace);
}

// Registers one already-posted RDMA event. A zero handle is a synchronous
// completion and stores no token. The non-deferred Wait stays with the caller.
template <typename Writer, typename Event>
inline __aicore__ SubmitResult
submit_request(Writer &writer, const Event &event, uint64_t workspace, uint32_t expected_engine) {
    if (event.handle == 0) {
        publish(writer);
        return {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 1, 0};
    }
    if (static_cast<uint32_t>(event.engine) != expected_engine || workspace == 0) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, 0};
    }
    CompletionReservation reservation{};
    if (!reserve(writer, 1, reservation)) {
        // A full deferred slab is a registration failure. A writer that already
        // recorded its own reserve error keeps that code.
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        const int32_t error =
            writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
        publish(writer);
        return {SubmitState::REJECTED, error, 1, 0};
    }
    if (!commit(writer, reservation, decode_event_token(event.handle, workspace))) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, 1, 0};
    }
    if (!finish(writer, reservation, 1)) {
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        return {SubmitState::PARTIAL_FAILURE, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, 1, 1};
    }
    publish(writer);
    return {SubmitState::ACCEPTED, SIMPLER_ERROR_NONE, 1, 1};
}

#if defined(PTO_RDMA_SUPPORTED)
template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, Request<Dst, Src, Scratch> request) {
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
            request.scratch, request.workspace, request.local_rank, session, request.sync_id
        )) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    }
    pto::comm::AsyncEvent event;
    if (request.operation == Operation::TGET) {
        event = pto::comm::TGET_ASYNC<pto::comm::DmaEngine::RDMA>(request.dst, request.src, session, request.peer_rank);
    } else {
        event = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::RDMA>(request.dst, request.src, session, request.peer_rank);
    }
    const SubmitResult result = submit_request(
        writer, event, reinterpret_cast<uint64_t>(request.workspace), static_cast<uint32_t>(pto::comm::DmaEngine::RDMA)
    );
    if (result.failed()) (void)event.Wait(session);
    return result;
}
#endif

}  // namespace rdma

using rdma::submit_request;

}  // namespace simpler::comm::async
