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
#include "host_build_graph/kernel_argument_layout.h"
#include "arg_direction.h"
#include "intrinsic.h"

inline constexpr uint32_t TASK_IMAGE_TENSOR_STRIDE = simpler::hbg::KERNEL_TENSOR_STRIDE;
static_assert(simpler::hbg::KERNEL_TENSOR_LIMIT == CORE_SIGNATURE_TENSOR_LIMIT);
static_assert(simpler::hbg::KERNEL_ARGUMENT_LIMIT == CORE_SIGNATURE_LIMIT);
