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
    if (args[3] < 0) return;
    const auto peer = static_cast<uint32_t>(args[3]);
    const auto lane = get_pe_id();
    const uint64_t local = args[4 + lane], bytes = args[7];
    const uint64_t mirror = args[6] + 2 * lane * bytes;

    // PE 0 uses SRAM and PE 1 uses GM. Each lane has separate write and read ranges.
    const auto push = wse::urma_write(args, mirror, local, bytes, peer);
    const auto pull = wse::urma_read(args, local + bytes, mirror + bytes, bytes, peer);
    wse::urma_wait_source(args, pull);
    wse::urma_wait_source(args, push);
}
