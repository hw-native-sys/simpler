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

#include "graph_calendar_cache.cpp"

extern "C" __attribute__((visibility("default"))) bool aicpu_orchestration_static_calendar() { return true; }

extern "C" __attribute__((visibility("default"))) void aicpu_orchestration_entry_steps(const ChipTaskArgs &args) {
    rt_set_calendar_steps(args.scalar<uint32_t>(3));
    aicpu_orchestration_entry_outer(args);
}
