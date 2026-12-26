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
};

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch>
tget(const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t sync_id = 0) {
    return Request<Dst, Src, Scratch>{Operation::TGET, dst, src, scratch, workspace, sync_id};
}

template <typename Dst, typename Src, typename Scratch>
inline __aicore__ Request<Dst, Src, Scratch>
tput(const Dst &dst, const Src &src, const Scratch &scratch, __gm__ uint8_t *workspace, uint32_t sync_id = 0) {
    return Request<Dst, Src, Scratch>{Operation::TPUT, dst, src, scratch, workspace, sync_id};
}

// Deferred SDMA submit: reserve completion capacity, post the transfer to the
// queue, then commit the post-done records exported by PTO-ISA. A zero-element
// transfer does not post. TPUT and TGET both post; a zero handle means the
// queue rejected the post.
template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(
    Writer &writer, Operation operation, Dst &dst, Src &src, Scratch &scratch, __gm__ uint8_t *workspace,
    uint32_t sync_id
) {
    SubmitResult result;
    if (!detail::needs_submission(writer, operation, src, true, result)) return result;
    pto::comm::AsyncSession session;
    if (!pto::comm::BuildAsyncSession(scratch, workspace, session, sync_id)) session.valid = false;
    return detail::submit_queued(writer, operation, dst, src, session);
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
    return detail::submit_queued(writer, request.operation, request.dst, request.src, session);
}

template <typename Writer, typename Dst, typename Src, typename Scratch>
inline __aicore__ SubmitResult submit_request(Writer &writer, Request<Dst, Src, Scratch> request) {
    return submit_request(
        writer, request.operation, request.dst, request.src, request.scratch, request.workspace, request.sync_id
    );
}

}  // namespace sdma

using sdma::submit_request;

}  // namespace simpler::comm::async
