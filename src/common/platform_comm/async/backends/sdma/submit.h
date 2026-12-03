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
    TputCompletion tput_completion{TputCompletion::ASYNC_POST};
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
    TputCompletion tput_completion = TputCompletion::ASYNC_POST
) {
    return Request<Dst, Src, Scratch>{Operation::TPUT, dst, src, scratch, workspace, sync_id, tput_completion};
}

inline __aicore__ bool is_post_done_record(pto::comm::CompletionKind kind) {
    return kind == pto::comm::CompletionKind::SDMA_POST_DONE;
}

struct DefaultSessionBuilder {
    template <typename Scratch>
    __aicore__ bool
    operator()(Scratch &scratch, __gm__ uint8_t *workspace, pto::comm::AsyncSession &session, uint32_t sync_id) const {
        return pto::comm::BuildAsyncSession(scratch, workspace, session, sync_id);
    }
};

// Deferred SDMA submit: reserve completion capacity, post, then commit the
// post-done records exported by PTO-ISA. A zero-element transfer does not post.
// A synchronous TPUT copies inline and needs no completion record, so it posts
// before reserving and only reserves if the SDK unexpectedly returns a handle.
template <typename Writer, typename Dst, typename Src, typename Scratch, typename BuildSession = DefaultSessionBuilder>
inline __aicore__ SubmitResult submit_request(
    Writer &writer, Operation operation, Dst &dst, Src &src, Scratch &scratch, __gm__ uint8_t *workspace,
    uint32_t sync_id, TputCompletion tput_completion = TputCompletion::ASYNC_POST, BuildSession build_session = {}
) {
    if (writer.error_code() != SIMPLER_ERROR_NONE) {
        publish(writer);
        return {SubmitState::REJECTED, writer.error_code(), 0, 0};
    }
    if (operation != Operation::TGET && operation != Operation::TPUT) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    }
    if (src.GetShape(static_cast<int>(pto::GlobalTensorDim::DIM_4)) == 0) {
        publish(writer);
        return {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 0, 0};
    }

    pto::comm::AsyncSession session;
    if (!build_session(scratch, workspace, session, sync_id) || session.cfg.sdma.queueNum == 0) {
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

template <typename Writer, typename Dst, typename Src, typename Scratch, typename BuildSession = DefaultSessionBuilder>
inline __aicore__ SubmitResult
submit_request(Writer &writer, Request<Dst, Src, Scratch> request, BuildSession build_session = {}) {
    return submit_request(
        writer, request.operation, request.dst, request.src, request.scratch, request.workspace, request.sync_id,
        request.tput_completion, build_session
    );
}

}  // namespace sdma

using sdma::submit_request;

}  // namespace simpler::comm::async
