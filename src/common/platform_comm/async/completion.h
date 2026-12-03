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

#include "platform_comm/async/backends/ccu/completion.h"
#include "platform_comm/async/backends/counter/completion.h"
#include "platform_comm/async/backends/rdma/completion.h"
#include "platform_comm/async/backends/sdma/completion.h"
#include "platform_comm/async/backends/urma/completion.h"

namespace simpler::comm::async {

// `on_cqe_error` reaches the only backend that can scan past a failed hardware
// completion; every other backend reports its failure through the result.
template <typename Io, typename OnCqeError = rdma::NoErrorHook>
inline __aicore__ CompletionPollResult
poll_completion(const CompletionToken &token, Io &io, OnCqeError on_cqe_error = OnCqeError{}) {
    switch (static_cast<CompletionType>(token.completion_type)) {
    case CompletionType::COUNTER:
        return counter::poll(token, io);
    case CompletionType::SDMA_EVENT_RECORD:
        return sdma::poll(token, io);
    case CompletionType::URMA_EVENT_HANDLE:
        return urma::poll(token, io);
    case CompletionType::RDMA_EVENT_HANDLE:
        return rdma::poll(token, io, on_cqe_error);
    case CompletionType::CCU:
        return ccu::poll(token, io);
    default:
        return poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    }
}

}  // namespace simpler::comm::async
