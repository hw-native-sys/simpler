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

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
/** Page-backing policy for caller-owned device buffer allocations. */
enum class DevicePagePolicy : uint32_t {
    DEFAULT = 0,
    HUGE_ONLY = 1,
};

inline constexpr size_t DEVICE_HUGE_PAGE_BYTES = 2ULL * 1024 * 1024;

inline constexpr bool is_valid_device_page_policy(uint32_t value) noexcept {
    return value == static_cast<uint32_t>(DevicePagePolicy::DEFAULT) ||
           value == static_cast<uint32_t>(DevicePagePolicy::HUGE_ONLY);
}

inline constexpr bool align_device_huge_page_bytes(size_t logical_bytes, size_t *physical_bytes_out) noexcept {
    if (logical_bytes == 0 || logical_bytes > SIZE_MAX - (DEVICE_HUGE_PAGE_BYTES - 1)) {
        return false;
    }
    if (physical_bytes_out != nullptr) {
        *physical_bytes_out =
            ((logical_bytes + DEVICE_HUGE_PAGE_BYTES - 1) / DEVICE_HUGE_PAGE_BYTES) * DEVICE_HUGE_PAGE_BYTES;
    }
    return true;
}

inline constexpr bool validate_device_page_policy_request(
    size_t logical_bytes, DevicePagePolicy page_policy, size_t *physical_bytes_out = nullptr
) noexcept {
    if (!is_valid_device_page_policy(static_cast<uint32_t>(page_policy))) return false;
    if (page_policy == DevicePagePolicy::HUGE_ONLY) {
        return align_device_huge_page_bytes(logical_bytes, physical_bytes_out);
    }
    if (physical_bytes_out != nullptr) *physical_bytes_out = logical_bytes;
    return true;
}
#endif
