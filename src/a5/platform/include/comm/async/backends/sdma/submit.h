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

#include <pto/comm/async_common/async_event_impl.hpp>
#include <pto/comm/comm_types.hpp>
#include <pto/comm/pto_comm_inst.hpp>

#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/writer.h"

namespace simpler::comm::async {
namespace sdma {

template <typename Dst, typename Src, typename Scratch>
struct Request {
    Operation operation{Operation::TGET};
    Dst dst;
    Src src;
    Scratch scratch;
    __gm__ uint8_t *workspace{nullptr};
    uint32_t sync_id{0};
    TputCompletion tput_completion{TputCompletion::SYNCHRONOUS};
};

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch>
tget(const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t sync_id = 0) {
    return Request<Dst, Src, Scratch>{Operation::TGET,           dst, src, scratch, workspace, sync_id,
                                      TputCompletion::ASYNC_POST};
}

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch> tput(
    const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t sync_id = 0,
    TputCompletion tput_completion = TputCompletion::SYNCHRONOUS
) {
    return Request<Dst, Src, Scratch>{Operation::TPUT, dst, src, scratch, workspace, sync_id, tput_completion};
}

inline __aicore__ bool is_post_done_record(pto::comm::CompletionKind kind) {
    return kind == pto::comm::CompletionKind::SDMA_POST_DONE;
}

namespace detail {

template <typename Writer, typename Src>
inline __aicore__ bool
needs_submission(Writer &writer, Operation operation, Src &src, bool workspace_matches, SubmitResult &result) {
    const auto error = writer.error_code();
    if (error != SIMPLER_ERROR_NONE) {
        result = {SubmitState::REJECTED, error, 0, 0};
    } else if ((operation != Operation::TGET && operation != Operation::TPUT) || !workspace_matches) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        result = {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    } else if (src.GetShape(static_cast<int>(pto::GlobalTensorDim::DIM_4)) == 0) {
        result = {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 0, 0};
    } else {
        return true;
    }
    publish(writer);
    return false;
}

// A synchronous TPUT copies inline. It only needs completion space if the SDK returns a handle.
template <typename Writer, typename Dst, typename Src>
inline __aicore__ SubmitResult submit_with_session(
    Writer &writer, Operation operation, Dst &dst, Src &src, pto::comm::AsyncSession &session,
    TputCompletion tput_completion
) {
    if (!session.valid || session.engine != pto::comm::DmaEngine::SDMA || session.cfg.sdma.queueNum == 0) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    }

    const bool synchronous_tput = operation == Operation::TPUT && tput_completion == TputCompletion::SYNCHRONOUS;

    CompletionReservation reservation{};
    if (!synchronous_tput && !reserve(writer, session.cfg.sdma.queueNum, reservation)) {
        const int32_t error =
            writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        publish(writer);
        return {SubmitState::REJECTED, error, 0, 0};
    }

    pto::comm::AsyncEvent event = operation == Operation::TGET ? pto::comm::TGET_ASYNC(dst, src, session) :
                                                                 pto::comm::TPUT_ASYNC(dst, src, session);

    if (synchronous_tput) {
        if (!event.postFailed && event.handle == 0) {
            // The inline copy orders MTE3 against MTE2 for scratch reuse. Wait for the
            // last GM store on the scalar pipe before publishing completion.
            set_flag(PIPE_MTE3, PIPE_S, session.syncId);
            wait_flag(PIPE_MTE3, PIPE_S, session.syncId);
            publish(writer);
            return {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 1, 0};
        }
        // The copy already ran, so capacity is only needed for the records the
        // SDK unexpectedly exported.
        if (!reserve(writer, session.cfg.sdma.queueNum, reservation)) {
            const int32_t error =
                writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
            publish(writer);
            return {SubmitState::REJECTED, error, 1, 0};
        }
    }

    return commit_event_records(
        writer, reservation, event, session, static_cast<uint32_t>(pto::comm::DmaEngine::SDMA),
        pto::comm::kCompletionRecordCountError, is_post_done_record
    );
}

}  // namespace detail

template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(
    Writer &writer, Operation operation, Dst &dst, Src &src, Scratch &scratch, __gm__ uint8_t *workspace,
    uint32_t sync_id, TputCompletion tput_completion = TputCompletion::SYNCHRONOUS
) {
    SubmitResult result;
    if (!detail::needs_submission(writer, operation, src, true, result)) return result;
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession(scratch, workspace, session, sync_id)) session.valid = false;
    return detail::submit_with_session(writer, operation, dst, src, session, tput_completion);
}

// Building a session snapshots its queues' post IDs. Own those queues exclusively from construction
// through completion registration, with this session as their only submitter. Build a fresh session
// after releasing ownership or posting to the same queues through another session.
template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult
submit_request(Writer &writer, Request<Dst, Src, Scratch> request, pto::comm::AsyncSession &session) {
    SubmitResult result;
    const bool workspace_matches = request.workspace != nullptr && session.contextGm == request.workspace;
    if (!detail::needs_submission(writer, request.operation, request.src, workspace_matches, result)) return result;
    return detail::submit_with_session(
        writer, request.operation, request.dst, request.src, session, request.tput_completion
    );
}

template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, Request<Dst, Src, Scratch> request) {
    return submit_request(
        writer, request.operation, request.dst, request.src, request.scratch, request.workspace, request.sync_id,
        request.tput_completion
    );
}

}  // namespace sdma

using sdma::submit_request;

}  // namespace simpler::comm::async
