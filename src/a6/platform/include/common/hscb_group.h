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

namespace simpler::hscb {

// dav_9201 GroupSync reserves a distinct notification range per ACSQ.
// Calendar allocation budget per queue. Only the groups used by this launch are reset.
inline constexpr uint32_t GROUP_COUNT = 32;
inline constexpr uint32_t QUEUE_COUNT = 128;
inline constexpr uint64_t NOTIFY_BASE = 77824;
inline constexpr uint64_t QUEUE_STRIDE = 160;
inline constexpr uint64_t CLEAR = 1ULL << 22;
inline constexpr uint64_t SCB0 = 8ULL << 17;
static_assert(GROUP_COUNT <= QUEUE_STRIDE);
static_assert(NOTIFY_BASE + (QUEUE_COUNT - 1) * QUEUE_STRIDE + GROUP_COUNT <= (1ULL << 17));

#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint64_t wait_port(uint32_t core, bool vector) {
    return 0x21c000000ULL + core * 0x20000ULL + (vector ? 0x10000ULL : 0);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint64_t record_command(uint32_t queue, uint32_t group) {
    return (uint64_t{queue} << 25) | (NOTIFY_BASE + queue * QUEUE_STRIDE + group);
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
    constexpr uint64_t wait_command(uint32_t queue, uint32_t group, uint32_t target) {
    return record_command(queue, group) | SCB0 | (uint64_t{target} << 32);
}

}  // namespace simpler::hscb
