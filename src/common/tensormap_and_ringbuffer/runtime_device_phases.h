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

// Phase, parent, track, optional display label. Row order assigns slots.
// Cleanup can start before another participant returns from GraphBuild.
#define SIMPLER_RUNTIME_PHASES(X)                             \
    X(Preamble, Execute, Initialization)                      \
    X(GraphBuild, Execute, Runtime)                           \
    X(PostOrch, Execute, Cleanup)                             \
    X(Orch, Execute, Orchestrator)                            \
    X(Sched, Execute, Scheduler)                              \
    X(ConfigValidate, GraphBuild, Runtime, "Config_Validate") \
    X(SmReset, GraphBuild, Runtime, "SM_Reset")
