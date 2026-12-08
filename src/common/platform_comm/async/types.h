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

#include <stdint.h>

#include "runtime_status/error_codes.h"

#ifndef __aicore__
#define __aicore__
#endif

namespace simpler::comm::async {

// Logical backend name. A completion entry stores engine_id(backend), the
// historical engine id, not this enumerator.
enum class Backend : uint32_t {
    COUNTER = 0,
    SDMA = 1,
    URMA = 2,
    RDMA = 3,
    CCU = 4,
    RDMA_IN_DIE = 5,
};

enum class CompletionType : int32_t {
    COUNTER = 0,
    SDMA_EVENT_RECORD = 1,
    URMA_EVENT_HANDLE = 2,
    RDMA_EVENT_HANDLE = 3,
    CCU = 4,
    RDMA_IN_DIE_EVENT_HANDLE = 5,
};

enum class CompletionPollState : uint8_t {
    PENDING = 0,
    READY = 1,
    FAILED = 2,
};

enum class SubmitState : uint8_t {
    ACCEPTED = 0,
    COMPLETED_SYNCHRONOUSLY = 1,
    REJECTED = 2,
    PARTIAL_FAILURE = 3,
    // Nothing was posted and no error was recorded; the caller may retry.
    BUSY = 4,
};

struct SubmitResult {
    SubmitState state{SubmitState::REJECTED};
    int32_t error_code{SIMPLER_ERROR_NONE};
    uint32_t submitted_count{0};
    uint32_t registered_count{0};

    __aicore__ bool failed() const { return state == SubmitState::REJECTED || state == SubmitState::PARTIAL_FAILURE; }
};

struct CompletionPollResult {
    CompletionPollState state{CompletionPollState::PENDING};
    int32_t error_code{SIMPLER_ERROR_NONE};
};

// Historical engine id stored in a completion entry.
inline __aicore__ constexpr uint32_t engine_id(Backend backend) {
    switch (backend) {
    case Backend::COUNTER:
    case Backend::SDMA:
        return 0;
    case Backend::RDMA:
        return 1;
    case Backend::RDMA_IN_DIE:
        return 1;
    case Backend::URMA:
        return 2;
    case Backend::CCU:
        return 3;
    }
    return 0;
}

inline __aicore__ CompletionPollResult poll_failed(int32_t error_code) {
    return {CompletionPollState::FAILED, error_code};
}

inline __aicore__ CompletionPollResult poll_pending() { return {CompletionPollState::PENDING, SIMPLER_ERROR_NONE}; }

inline __aicore__ CompletionPollResult poll_ready() { return {CompletionPollState::READY, SIMPLER_ERROR_NONE}; }

}  // namespace simpler::comm::async
