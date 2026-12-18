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

#include "platform_comm/async/types.h"

namespace simpler::comm::async {

// One completion condition. `engine` is the historical engine id.
struct CompletionToken {
    uint64_t addr{0};
    uint32_t expected_value{0};
    uint32_t engine{0};
    int32_t completion_type{0};
    uint64_t backend_cookie{0};
};

static_assert(sizeof(CompletionToken) == 32, "CompletionToken layout drift");
static_assert(alignof(CompletionToken) == 8, "CompletionToken alignment drift");

inline __aicore__ CompletionToken
make_token(Backend backend, CompletionType type, uint64_t addr, uint32_t expected_value, uint64_t backend_cookie) {
    CompletionToken token;
    token.addr = addr;
    token.expected_value = expected_value;
    token.engine = engine_id(backend);
    token.completion_type = static_cast<int32_t>(type);
    token.backend_cookie = backend_cookie;
    return token;
}

}  // namespace simpler::comm::async
