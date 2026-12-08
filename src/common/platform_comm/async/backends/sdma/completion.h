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
#include "platform_comm/async/writer.h"

namespace simpler::comm::async::sdma {

enum class Operation : uint8_t {
    TGET = 0,
    TPUT = 1,
};

// How PTO-ISA completes a TPUT on the calling platform. A2/A3 posts the
// transfer to a queue, so a zero handle there means the post was rejected. The
// A5 SDMA path copies inline through the MTE fallback and always reports handle
// zero without producing a completion record.
enum class TputCompletion : uint8_t {
    ASYNC_POST = 0,
    SYNCHRONOUS = 1,
};

template <typename Io>
inline __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io) {
    if (token.addr == 0 || token.backend_cookie == 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    const uint64_t completed = io.load_u64(token.addr);
    return completed >= token.backend_cookie ? poll_ready() : poll_pending();
}

inline __aicore__ CompletionToken post_done_token(uint64_t record_addr, uint64_t post_id) {
    return make_token(Backend::SDMA, CompletionType::SDMA_EVENT_RECORD, record_addr, 0, post_id);
}

// Registers the records of one posted event. `count_error` is the sentinel
// CompletionRecordCount returns when the event cannot be decoded. `is_post_done`
// accepts a record kind that names a post-done record.
//
// Every event reaching here was expected to post asynchronous work, so a zero
// handle means the queue rejected it. submit_request answers a synchronous
// TPUT before calling this helper.
template <typename Writer, typename Event, typename Session, typename IsPostDone>
inline __aicore__ SubmitResult commit_event_records(
    Writer &writer, CompletionReservation &reservation, const Event &event, const Session &session,
    uint32_t expected_engine, uint32_t count_error, IsPostDone is_post_done
) {
    if (static_cast<uint32_t>(event.engine) != expected_engine) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, 0};
    }

    const uint32_t count = event.CompletionRecordCount(session);
    const bool bad_count = count == 0 || count == count_error || count > reservation.capacity;
    if (event.postFailed && bad_count) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, 0};
    }
    if (!event.postFailed && event.handle == 0) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, 0};
    }
    if (!event.postFailed && bad_count) {
        finish(writer, reservation, 0);
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, 0};
    }

    uint32_t registered = 0;
    bool commit_failed = false;
    bool kind_rejected = false;
    for (uint32_t index = 0; index < count; ++index) {
        const auto record = event.CompletionRecordAt(session, index);
        if (!is_post_done(record.kind) || record.addr == nullptr || record.expected == 0) {
            kind_rejected = true;
            break;
        }
        if (!commit(writer, reservation, post_done_token(reinterpret_cast<uint64_t>(record.addr), record.expected))) {
            commit_failed = true;
            break;
        }
        ++registered;
    }
    const bool finished = finish(writer, reservation, registered);
    if (commit_failed || !finished) {
        fail(writer, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        publish(writer);
        const SubmitState state = registered == 0 ? SubmitState::REJECTED : SubmitState::PARTIAL_FAILURE;
        return {state, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, 1, registered};
    }
    if (kind_rejected || event.postFailed) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        const SubmitState state = registered == 0 ? SubmitState::REJECTED : SubmitState::PARTIAL_FAILURE;
        return {state, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 1, registered};
    }
    publish(writer);
    return {SubmitState::ACCEPTED, SIMPLER_ERROR_NONE, 1, registered};
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::SDMA_EVENT_RECORD;

    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        (void)env;
        return sdma::poll(token, io);
    }

    // PTO-ISA stores the latest completed post ID as a monotonic uint64_t in one
    // cache-line-sized record per queue. poll compares it with the post ID in
    // backend_cookie; do not clear or otherwise retire the shared record.
    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::sdma
