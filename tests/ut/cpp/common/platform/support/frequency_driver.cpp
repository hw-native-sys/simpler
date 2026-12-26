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
#include "frequency_driver.h"

#include <chrono>

#include "ascend_hal.h"

using namespace frequency_driver;

namespace {
using Clock = std::chrono::steady_clock;

void register_poller() {
    struct Poller {
        Poller() { ++live_pollers; }
        ~Poller() { --live_pollers; }
    };
    thread_local Poller poller;
    ++calls;
}

}  // namespace

extern "C" {
void *__wrap_dlopen(const char *, int) { return nullptr; }

int halGetDeviceInfo(uint32_t device, int32_t module, int32_t info, int64_t *out) {
    ++calls;
    if (bad_counter || device != 5 || module != MODULE_TYPE_SYSTEM || info != INFO_TYPE_SYS_COUNT) return -1;
    *out = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    return 0;
}

int halGetDeviceInfoByBuff(uint32_t device, int32_t module, int32_t info, void *out, int32_t *bytes) {
    if (device != 5 || module != MODULE_TYPE_AICORE || info != INFO_TYPE_CURRENT_FREQ || *bytes != sizeof(unsigned))
        return -1;
    register_poller();
    *static_cast<unsigned *>(out) = 1850;
    return 0;
}
}
