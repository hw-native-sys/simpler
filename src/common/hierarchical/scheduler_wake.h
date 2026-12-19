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

#include <condition_variable>
#include <cstdint>
#include <mutex>

// A slot can be released by a different Scheduler. A weak reference to
// this signal never extends the lifetime of the Scheduler or its queues.
struct SchedulerWake {
    std::mutex mutex;
    std::condition_variable cv;
    uint64_t generation{0};

    void signal() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            ++generation;
        }
        cv.notify_one();
    }
};
