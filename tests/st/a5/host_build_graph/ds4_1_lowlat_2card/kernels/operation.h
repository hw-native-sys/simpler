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
#include <cstdint>

namespace lowlat {
// Shared by the Host schedule row and the device's publication and reset adapters.
enum class Operation : int32_t {
    COMPUTE = 0,
    MESH = 1,
    ENGRAM_SEND = 2,
    ENGRAM_GATHER = 3,
    HEAD_SEND = 4,
    HEAD_GATHER = 5,
    CLEAR_MESH = 6,
    CLEAR_ENGRAM = 7,
    CLEAR_HEAD = 8
};
}  // namespace lowlat
