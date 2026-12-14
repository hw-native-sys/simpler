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
constexpr unsigned RESIDUAL = 0;
constexpr unsigned ATTENTION = 4096;
constexpr unsigned COEFF = 5120;
constexpr unsigned FN = 5888;
constexpr unsigned SCALE = 38656;
constexpr unsigned BIAS = 38720;
constexpr unsigned GAMMA = 38848;
constexpr unsigned Z = 49088;
constexpr unsigned WORK = 53184;
constexpr unsigned STATISTICS = 59328;
constexpr unsigned FFN_COEFF = 60352;
constexpr unsigned NORM = 61120;
constexpr unsigned OBS = 62144;
constexpr unsigned ARENA = 80064;
}  // namespace layout
