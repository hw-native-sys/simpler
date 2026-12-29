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

#include <cstdlib>
#include <cstring>

#include "host_log.h"
#include "profiling_config.h"

// The Host and device clock domains need a common window when a mixed
// swimlane capture exports its alignment log. Ordinary runs opt in separately.
inline bool device_phase_requested(bool clock_alignment) {
    if (!SIMPLER_HOST_STRACE || !HostLogger::get_instance().is_enabled(simpler::log::LogLevel::TIMING)) return false;
    if (clock_alignment) return true;
    const char *value = std::getenv("SIMPLER_DEVICE_STRACE_ENABLE");
    return value != nullptr && std::strcmp(value, "1") == 0;
}
