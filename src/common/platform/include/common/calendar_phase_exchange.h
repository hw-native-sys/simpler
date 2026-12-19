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

enum {
    CALENDAR_GROUP_CONTROLLED = 1,
    CALENDAR_GROUP_STORAGE = 2,
    CALENDAR_GROUP_TRAIN = 4,
    CALENDAR_PLAN_TRAIN_NEXT = 1,
    // One bit per publication in the one-byte presence probe.
    CALENDAR_MAX_PUBLICATIONS = 8,
};

typedef struct CalendarPublication {
    uint64_t identity;
    uint64_t version;
    uint32_t train;
} CalendarPublication;

typedef struct CalendarPreparedPlan {
    uint64_t identity;
    uint64_t version;
    uint32_t samples;
    uint32_t flags;
} CalendarPreparedPlan;

/**
 * The caller declares the ranks of one matched Calendar group.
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
    // Every rank must match the same publication before training or reuse.
    uint64_t generation;
    uint64_t attempt;
    uint64_t plan_version;
    uint32_t capabilities;
    CalendarPreparedPlan *prepared;
    // Only rank zero receives port declarations. Non-root peers pass nullptr, 0.
    int (*gather)(void *context, const void *local, size_t bytes, void *peers, size_t peer_bytes);
    uint32_t samples;
    uint64_t storage_identity;
    // Borrowed, newest first. Unused entries have identity zero.
    const CalendarPublication *publications;
} CalendarPhaseGroup;
