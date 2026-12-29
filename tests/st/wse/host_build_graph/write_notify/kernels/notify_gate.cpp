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
#include <wse/group.h>
#include <cstdint>
#include <stdexcept>
#include <unistd.h>

extern "C" void kernel_entry(int64_t *args) {
    if (static_cast<int>(args[0]) == -1) {
        wse::init_group(args, 0).sync();
        return;
    }
    if (args[0] && write(static_cast<int>(args[0]), "x", 1) != 1)
        throw std::runtime_error("failed to release the test producer");
}
