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

// Single source of truth for CANN/RTS return codes that indicate a device or
// driver fault requiring a reset rather than a transient capacity refusal or
// retryable per-object release failure. Header-only and free of host-only
// includes so both host runtime helpers and shared arena utilities agree.
static inline bool simpler_error_requires_device_reset(int32_t rc) noexcept {
    switch (rc) {
    case 107022:  // ACL_ERROR_RT_DEVICE_TASK_ABORT
    case 507000:  // ACL_ERROR_RT_INTERNAL_ERROR
    case 507014:  // ACL_ERROR_RT_AICORE_TIMEOUT
    case 507015:  // ACL_ERROR_RT_AICORE_EXCEPTION
    case 507017:  // ACL_ERROR_RT_AICPU_TIMEOUT
    case 507018:  // ACL_ERROR_RT_AICPU_EXCEPTION
    case 507046:  // ACL_ERROR_RT_STREAM_SYNC_TIMEOUT
    case 507899:  // ACL_ERROR_RT_DRV_INTERNAL_ERROR
        return true;
    default:
        return false;
    }
}
