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

#include "comm/async/backends/rdma/detail/cursor.h"
#include "platform_comm/async/completion_token.h"

namespace simpler::comm::async::rdma {

inline __aicore__ CompletionToken event_token(uint64_t handle, uint64_t workspace) {
    return make_token(Backend::RDMA_IN_DIE, CompletionType::RDMA_IN_DIE_EVENT_HANDLE, handle, 0, workspace);
}

// Env must provide in_die_cursor(), in_die_epoch(), in_die_device() and in_die_retire().
struct Backend {
    static constexpr CompletionType kType = CompletionType::RDMA_IN_DIE_EVENT_HANDLE;

    template <typename Io, typename Env>
    static __aicore__ CompletionPollResult poll(const CompletionToken &token, Io &, Env &env) {
        if (token.engine != engine_id(simpler::comm::async::Backend::RDMA_IN_DIE) || token.expected_value != 0) {
            return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        }
        const auto result = simpler::rdma::poll_in_die_completion(
            token.addr, token.backend_cookie, env.in_die_epoch(), env.in_die_cursor(), env.in_die_device()
        );
        if (result.state == simpler::rdma::InDiePollState::Ready) return poll_ready();
        if (result.state == simpler::rdma::InDiePollState::Pending) return poll_pending();
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }

    template <typename Env>
    static __aicore__ void retire(const CompletionToken &, Env &env) {
        env.in_die_retire();
    }
};

}  // namespace simpler::comm::async::rdma
