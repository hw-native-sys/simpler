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

/**
 * The caller declares the ranks of one matched calendar-selection group.
 * allgather writes size equal-length messages in rank order. It must be
 * bounded, return the same collective outcome to all members, and must not
 * reenter bind. The descriptor and context are borrowed only during prepare.
 * group_id identifies the communicator lifetime, not a physical device.
 */
typedef struct CalendarPhaseGroup {
    uint64_t group_id;
    uint32_t rank;
    uint32_t size;
    void *context;
    int (*allgather)(void *context, const void *local, size_t bytes, void *peers, size_t peer_bytes);
} CalendarPhaseGroup;
