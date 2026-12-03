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
#include "platform_comm/async/dispatch.h"

namespace simpler::comm::async {

using ArchCompletionBackends = BackendList<counter::Backend, sdma::Backend, urma::Backend, rdma::Backend, ccu::Backend>;

template <typename Io, typename Env = NoPollEnv>
inline __aicore__ CompletionPollResult poll_completion(const CompletionToken &token, Io &io, Env &&env = Env{}) {
    return poll_in(ArchCompletionBackends{}, token, io, env);
}

template <typename Env = NoPollEnv>
inline __aicore__ void retire_completion(const CompletionToken &token, Env &&env = Env{}) {
    retire_in(ArchCompletionBackends{}, token, env);
}

}  // namespace simpler::comm::async
