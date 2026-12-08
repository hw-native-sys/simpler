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
namespace layer25 {
constexpr uint64_t MiB = 1024 * 1024;
constexpr uint64_t HC = 0, Projection = 1 * MiB, Packet = 3 * MiB, Cache = 4 * MiB, Attention = 5 * MiB;
constexpr uint64_t WoInput = 7 * MiB, WoProjection = 8 * MiB, HcFfn = 10 * MiB, Gate = 11 * MiB, Ffn = 12 * MiB,
                   Bytes = 16 * MiB;
}  // namespace layer25
