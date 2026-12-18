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

#include <pto/pto-inst.hpp>

#include "../stamp.h"
#include "async_kernel_api.h"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
    using namespace full_wave_test;
    if (args[1] == 0 && args[5] == static_cast<int32_t>(Scenario::AicDefer) && get_block_idx(args) == 0) {
        auto ctx = get_async_ctx(args);
        save_expected_notification_counter(ctx, output_words(args) + kSlotWords, kSideValue);
    }
    stamp_wave(args, 0);
}
