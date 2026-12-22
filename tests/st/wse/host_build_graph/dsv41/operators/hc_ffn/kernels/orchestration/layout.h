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
constexpr unsigned FN = 0;
constexpr unsigned SCALE = 32768;
constexpr unsigned BIAS = 32832;
constexpr unsigned GAMMA = 32960;
constexpr unsigned Z = 33088;
constexpr unsigned WORK = 37184;
constexpr unsigned STATISTICS = 39232;
constexpr unsigned FFN_COEFF = 40256;
constexpr unsigned NORM = 41024;
constexpr unsigned TABLE = 42048;
constexpr unsigned INPUTS = 45248;
}  // namespace layout
