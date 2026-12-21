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

namespace simpler::comm::async {

template <typename... Backends>
struct BackendList {};

// Backends that keep no runtime state take this empty environment.
struct NoPollEnv {};

// A completion type absent from the list stays FAILED with COMPLETION_INVALID.
template <typename Io, typename Env, typename... Backends>
inline __aicore__ CompletionPollResult
poll_in(BackendList<Backends...>, const CompletionToken &token, Io &io, Env &env) {
    CompletionPollResult result = poll_failed(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    (void)((token.completion_type == static_cast<int32_t>(Backends::kType) ?
                (result = Backends::poll(token, io, env), true) :
                false) ||
           ...);
    return result;
}

// A completion type absent from the list is left untouched.
template <typename Env, typename... Backends>
inline __aicore__ void retire_in(BackendList<Backends...>, const CompletionToken &token, Env &env) {
    (void)((token.completion_type == static_cast<int32_t>(Backends::kType) ? (Backends::retire(token, env), true) :
                                                                             false) ||
           ...);
}

}  // namespace simpler::comm::async
