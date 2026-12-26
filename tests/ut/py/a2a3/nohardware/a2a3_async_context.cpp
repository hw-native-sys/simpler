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

#include <cassert>
#include <initializer_list>
#include <pto/pto-inst.hpp>
#include "async_kernel_api.h"

int main() {
    for (bool prior_error : {false, true}) {
        DeferredCompletionSlab slab{};
        auto ctx = AsyncCtx::make(TEST_TASK_ID, &slab);
        ctx.completion_capacity = 1;
        CompletionToken first{};
        first.expected_value = 77;
        assert(register_completion_condition(ctx, first));
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_NONE);
        assert(slab.error_code == SIMPLER_ERROR_NONE);

        if (prior_error) {
            pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
            assert(slab.error_code == SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        }
        assert(!register_completion_condition(ctx, CompletionToken{}));
        const int expected = prior_error ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID : SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        assert(slab.error_code == expected);
        assert(!register_completion_condition(ctx, CompletionToken{}));
        assert(slab.error_code == expected);
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_NONE);
        assert(slab.error_code == expected);
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        assert(slab.error_code == expected);
        assert(slab.count == 1 && slab.entries[0].expected_value == first.expected_value);
    }
}
