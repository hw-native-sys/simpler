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

#include "platform_comm/async/backends/sdma/queued_submit.h"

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
    // A5 SDMA TPUT uses a synchronous MTE copy. ASYNC_POST changes the
    // adapter's reservation and event checks only. TGET always uses the queue.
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

namespace detail {

// The default TPUT path needs no completion slot when the MTE copy succeeds.
// The queued path reserves before posting and expects a completion record.
template <typename Writer, typename Dst, typename Src>
inline __aicore__ SubmitResult submit_with_session(
    Writer &writer, Operation operation, Dst &dst, Src &src, pto::comm::AsyncSession &session,
    TputCompletion tput_completion
) {
    if (operation != Operation::TPUT || tput_completion != TputCompletion::SYNCHRONOUS) {
        return submit_queued(writer, operation, dst, src, session);
    }

    SubmitResult result;
    if (!check_session(writer, session, result)) return result;
    pto::comm::AsyncEvent event = pto::comm::TPUT_ASYNC(dst, src, session);
    // The inline copy has no post-done record. A zero handle alone does
    // not establish success when PTO reports a failed post.
    if (!event.postFailed && event.handle == 0) {
        publish(writer);
        return {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 1, 0};
    }

    // A failed post or unexpected handle may still carry completion records.
    // The post counts even if the subsequent reservation fails.
    CompletionReservation reservation{};
    if (!reserve(writer, session.cfg.sdma.queueNum, reservation)) return reservation_failed(writer, 1);
    return register_event(writer, reservation, event, session);
}

}  // namespace detail

// Fresh sessions snapshot the queue tails. An empty request completes
// before building a session and touches no queue state.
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
