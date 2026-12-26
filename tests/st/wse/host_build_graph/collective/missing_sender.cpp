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
#include <wse/collective.h>
#include "collective_test_group.h"

extern "C" void kernel_entry(int64_t *args) {
    const auto &window = *reinterpret_cast<const Tensor *>(args[0]);
    const auto &t = *reinterpret_cast<const TestTables *>(window.buffer.addr + TABLE_OFFSET);
    const auto &group = t.group;
    // Omit the root push. Receivers must time out without a synchronization Group.
    if (group.rank() == 0) return;
    wse::broadcast(args, group, t.broadcast, 131);
}
