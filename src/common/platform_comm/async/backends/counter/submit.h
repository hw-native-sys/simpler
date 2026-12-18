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

#include "platform_comm/async/backends/counter/completion.h"
#include "platform_comm/async/writer.h"

namespace simpler::comm::async {
namespace counter {

template <typename Writer>
inline __aicore__ SubmitResult submit_request(Writer &writer, const WaitRequest &request) {
    if (request.addr == 0 || request.addr % sizeof(uint32_t) != 0 ||
        request.expected_value > static_cast<uint32_t>(INT32_MAX)) {
        fail(writer, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        publish(writer);
        return {SubmitState::REJECTED, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, 0, 0};
    }
    CompletionReservation reservation{};
    if (!reserve(writer, 1, reservation)) {
        const int32_t error =
            writer.error_code() != SIMPLER_ERROR_NONE ? writer.error_code() : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        publish(writer);
        return {SubmitState::REJECTED, error, 0, 0};
    }
    if (!commit(writer, reservation, token_for(request))) {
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

}  // namespace counter

using counter::submit_request;

}  // namespace simpler::comm::async
