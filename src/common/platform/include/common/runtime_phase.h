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

#include "common/device_phase.h"
#include "runtime_device_phases.h"

// Host and AICPU compile the same ordered rows. Only Host expands the metadata.
namespace device_phase {
#define SIMPLER_PHASE_INDEX(name, ...) name,
enum class Index : unsigned { SIMPLER_RUNTIME_PHASES(SIMPLER_PHASE_INDEX) Count };
#undef SIMPLER_PHASE_INDEX

inline constexpr auto Execute = AicpuPhase::Executor;
#define SIMPLER_PHASE_SLOT(name, ...) inline constexpr auto name = runtime_phase<static_cast<unsigned>(Index::name)>();
SIMPLER_RUNTIME_PHASES(SIMPLER_PHASE_SLOT)
#undef SIMPLER_PHASE_SLOT
}  // namespace device_phase
