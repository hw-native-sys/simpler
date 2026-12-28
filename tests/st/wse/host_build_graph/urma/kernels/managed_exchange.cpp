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
#include "wse/urma.h"

extern "C" void kernel_entry(int64_t *args) {
    const uint32_t device = args[4], peer = args[5];
    if (device > peer) {
        wse::urma_wait_notify(args, {device, 2, 2, 1}, 0, 1);
        return;
    }
    const wse::UrmaWindow src{device, 2, 1, 1, wse::UrmaMemory::Global};
    const wse::UrmaWindow dst{peer, 2, 1, 1, wse::UrmaMemory::Global};
    const auto event = wse::urma_submit(args, {src, dst, 0, 0, 1, 32, 0, 0, {peer, 2, 2, 1}, 0, 1});
    wse::urma_wait(args, event);
    wse::urma_release(args, event);
}
