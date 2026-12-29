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
#include "urma_test_utils.h"

extern "C" void kernel_entry(int64_t *args) {
    const uint64_t peer = args[1];
    const uint32_t rank = args[2], action = args[3];
    const uint64_t addr = args[4];
    if (!action) return;
    const uint64_t bytes = 16 * sizeof(uint32_t);
    auto event =
        action == 1 ? wse::urma_write(args, addr, rank, peer, bytes) : wse::urma_read(args, rank, peer, addr, bytes);
    urma_test::complete(args, event);
}
