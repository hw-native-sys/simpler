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
namespace layout {
constexpr unsigned ACTIVATION = 8 * (4096 + 128);
constexpr unsigned PartialBytes = 8 * 5120 * sizeof(float);
constexpr unsigned PARTIAL = 1024;
constexpr unsigned SCRATCH = PARTIAL + 8 * 5120 * sizeof(float);
constexpr unsigned InputPlan = 0, OutputPlan = 2048, Rows = OutputPlan + 16384;
constexpr unsigned Workspace = Rows + 64 * 8 * 64 * sizeof(float);
constexpr unsigned WEIGHT_BYTES = 4096 * 128 + 128 * 128 + 128 * 5120 + 5120 * 4;
static_assert(Workspace == 149504 && WEIGHT_BYTES == 1216512);
static_assert(SCRATCH == 164864 && ACTIVATION == 33792);
}  // namespace layout
