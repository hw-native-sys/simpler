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

#include "task_interface/task_args.h"

// Platform headers precede this default on the runtime and orchestration include paths.
struct EntryArgLimits {
    static constexpr int kMaxTensorArgs = CHIP_MAX_TENSOR_ARGS;
    static constexpr int kMaxScalarArgs = CHIP_MAX_SCALAR_ARGS;
};

using PlatformChipArgs = ChipStorageTaskArgs;
