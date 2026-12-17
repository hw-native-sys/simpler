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

#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::counter {

struct WaitRequest {
    uint64_t addr{0};
    uint32_t expected_value{0};
};

inline __aicore__ WaitRequest wait(uint64_t addr, uint32_t expected_value) { return {addr, expected_value}; }

inline __aicore__ CompletionToken token_for(const WaitRequest &request) {
    return make_token(Backend::COUNTER, CompletionType::COUNTER, request.addr, request.expected_value, 0);
}

template <typename Io>
inline __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io) {
    if (token.addr == 0 || token.addr % sizeof(uint32_t) != 0 || token.backend_cookie != 0) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    const uint32_t sample = io.load_u32(token.addr);
    // A negative int32 counter is below every supported threshold.
    if (sample > static_cast<uint32_t>(INT32_MAX)) return poll_pending();
    return sample >= token.expected_value ? poll_ready() : poll_pending();
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::COUNTER;

    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        (void)env;
        return counter::poll(token, io);
    }

    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::counter
