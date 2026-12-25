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

#include "device_phase_capture.h"

#include "host/device_phase_request.h"
#include "host_log.h"
#include "profiling_config.h"

bool device_phase_capture_enabled(bool clock_alignment) {
#if SIMPLER_HOST_STRACE
    return device_phase_requested(clock_alignment) &&
           HostLogger::get_instance().is_enabled(simpler::log::LogLevel::TIMING);
#else
    (void)clock_alignment;
    return false;
#endif
}
