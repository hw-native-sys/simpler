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
#include <cstring>
#include <dlfcn.h>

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

struct CpuInfo {
    unsigned max_freq, cur_freq, count, utilization[16];
};
}  // namespace

extern "C" {
void *__real_dlopen(const char *, int);
void *__wrap_dlopen(const char *name, int flags) {
    return std::strcmp(name, "libdcmi.so") == 0 ? __real_dlopen(nullptr, flags) : nullptr;
}

int halGetDeviceInfo(uint32_t device, int32_t module, int32_t info, int64_t *out) {
    ++calls;
    if (bad_counter || device != 5 || module != MODULE_TYPE_SYSTEM || info != INFO_TYPE_SYS_COUNT) return -1;
    *out = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch()).count();
    return 0;
}

int dcmi_init() { return 0; }
int dcmiv2_init() { return 0; }

int dcmi_get_card_id_device_id_from_logicid(int *card, int *chip, unsigned device) {
    if (device != 5) return -1;
    *card = 3;
    *chip = 1;
    return 0;
}

int dcmiv2_get_device_frequency(int device, int type, unsigned *out) {
    if (device != 5 || (type != 6 && type != 7)) return -1;
    register_poller();
    *out = type == 7 ? 1850 : 1600;
    return 0;
}

int dcmiv2_get_device_aicpu_info(int device, CpuInfo *out) {
    if (device != 5) return -1;
    register_poller();
    out->cur_freq = 2000;
    return 0;
}

int dcmi_get_device_frequency(int card, int chip, int type, unsigned *out) {
    return card == 3 && chip == 1 ? dcmiv2_get_device_frequency(5, type, out) : -1;
}

int dcmi_get_device_aicpu_info(int card, int chip, CpuInfo *out) {
    return card == 3 && chip == 1 ? dcmiv2_get_device_aicpu_info(5, out) : -1;
}
}
