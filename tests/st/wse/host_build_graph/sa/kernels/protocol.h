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

// Scalar 0 in test_sa_protocol selects the same scenario for orchestration and kernel code.
enum class Scenario : int64_t {
    CoreEvents = 0,
    Unconsumed = 1,
    CancelWaiters = 2,
    OrderedTasks = 3,
    PeerExit = 4,
    SingleBlockLeak = 5,
    SameCoreBlocks = 6,
    DistributedLeafLeak = 7,
    InitReceiver = 8,
    StoreBytes = 9,
};
