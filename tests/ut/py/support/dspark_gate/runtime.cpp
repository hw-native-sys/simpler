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

#include <cstdio>
#include <cstdlib>

#include "platform_comm/comm.h"
#include "worker/runtime_c_api.h"

extern "C" {
CommHandle comm_init(int, int, void *, const char *) { std::abort(); }
int comm_destroy(CommHandle) { std::abort(); }
int comm_alloc_windows(CommHandle, size_t, uint64_t *) { std::abort(); }
int simpler_launch_run_on_stream(DeviceContextHandle, RuntimeHandle, void *, RuntimeHandle) { std::abort(); }
int simpler_prepare_run(
    DeviceContextHandle, RuntimeHandle, int32_t, const void *, const CallConfig *, const NativeRunDescriptor *
) {
    std::abort();
}
void set_run_calendar_start_gate_impl() { std::abort(); }

int simpler_prepare_run_with_calendar_start_gate(
    DeviceContextHandle, RuntimeHandle, int32_t, const void *, const CallConfig *,
    const NativeRunDescriptor *descriptor, const CalendarStartGate *start
) {
    if (!descriptor || !start || !start->epoch) std::abort();
    std::printf("start epoch=%llu\n", static_cast<unsigned long long>(start->epoch));
    return 0;
}
}
