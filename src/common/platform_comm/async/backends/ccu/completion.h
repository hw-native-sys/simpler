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

#include "platform_comm/ccu/ccu_native_abi.h"
#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::ccu {

inline __aicore__ CompletionToken event_token(uint64_t address, uint64_t mask) {
    return make_token(Backend::CCU, CompletionType::CCU, address, 0, mask);
}

template <typename Io>
inline __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io) {
    if (token.addr == 0 || token.addr % alignof(uint64_t) != 0 || token.backend_cookie != SIMPLER_CCU_EVENT_MASK) {
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
    const uint64_t sample = io.load_u64(token.addr);
    io.device_barrier();
    if ((sample & token.backend_cookie) != token.backend_cookie) return poll_pending();
    io.store_u64(token.addr, 0);
    const uint64_t cleared = io.load_u64(token.addr);
    io.device_barrier();
    if (cleared != 0) return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return poll_ready();
}

struct Backend {
    static constexpr CompletionType kType = CompletionType::CCU;

    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &io, Env &env) {
        (void)env;
        return ccu::poll(token, io);
    }

    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &) {}
};

}  // namespace simpler::comm::async::ccu
