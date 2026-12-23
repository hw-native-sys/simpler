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

namespace simpler::comm::async::sdma {

inline __aicore__ bool is_post_done_record(pto::comm::CompletionKind kind) {
    return kind == pto::comm::CompletionKind::SDMA_POST_DONE;
}

namespace detail {

// A prior writer error takes precedence over a malformed request. With a
// caller-owned session the workspace must match even for an empty transfer.
// A false result publishes the outcome without consuming queue capacity.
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

// The engine selects the active member of PTO's configuration union.
// Only a valid SDMA session has a readable SDMA queue count.
template <typename Writer>
inline __aicore__ bool check_session(Writer &writer, const pto::comm::AsyncSession &session, SubmitResult &result) {
    if (session.valid && session.engine == pto::comm::DmaEngine::SDMA && session.cfg.sdma.queueNum != 0) return true;
    fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    publish(writer);
    result = {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    return false;
}

// A reservation can fail either side of a post. The writer's specific
// error takes precedence over the default capacity error in both cases.
template <typename Writer>
inline __aicore__ SubmitResult reservation_failed(Writer &writer, uint32_t submitted) {
    const int32_t error =
        writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
    publish(writer);
    return {SubmitState::REJECTED, error, submitted, 0};
}

// Both submission paths decode records against the session that issued
// the transfer. A failed post can still have records for queued work.
template <typename Writer>
inline __aicore__ SubmitResult register_event(
    Writer &writer, CompletionReservation &reservation, const pto::comm::AsyncEvent &event,
    const pto::comm::AsyncSession &session
) {
    return commit_event_records(
        writer, reservation, event, session, static_cast<uint32_t>(pto::comm::DmaEngine::SDMA),
        pto::comm::kCompletionRecordCountError, is_post_done_record
    );
}

// A queued transfer can expose one post-done record per queue. A full
// writer must reject it before PTO sees either a GET or a PUT.
template <typename Writer, typename Dst, typename Src>
inline __aicore__ SubmitResult
submit_queued(Writer &writer, Operation operation, Dst &dst, Src &src, pto::comm::AsyncSession &session) {
    SubmitResult result;
    if (!check_session(writer, session, result)) return result;
    CompletionReservation reservation{};
    if (!reserve(writer, session.cfg.sdma.queueNum, reservation)) return reservation_failed(writer, 0);

    pto::comm::AsyncEvent event = operation == Operation::TGET ? pto::comm::TGET_ASYNC(dst, src, session) :
                                                                 pto::comm::TPUT_ASYNC(dst, src, session);
    return register_event(writer, reservation, event, session);
}

}  // namespace detail
}  // namespace simpler::comm::async::sdma
