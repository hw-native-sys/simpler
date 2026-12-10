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

#include <stdint.h>

/** Device window layout for the optional pre-START participant rendezvous. */
#define CALENDAR_START_GATE_MAX_RANKS 64U
#define CALENDAR_START_GATE_ALIGNMENT 128U
#define CALENDAR_START_GATE_RESULT_OFFSET 256U
#define CALENDAR_START_GATE_CONFIG_OFFSET 384U

typedef struct CalendarStartGateConfig {
    uint32_t rank;
    uint32_t size;
    uint64_t arrivals_offset;
} CalendarStartGateConfig;

/* Config is followed by size uint64_t window addresses, then one root-side
 * arrival line per rank. The caller initializes the entire window to zero. */
