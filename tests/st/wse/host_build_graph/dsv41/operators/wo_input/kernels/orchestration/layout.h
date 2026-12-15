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
constexpr unsigned HEADS = 0;
constexpr unsigned ROTATION = 8192;
constexpr unsigned PACKET = 10240;
constexpr unsigned PREFIX = 44032;
constexpr unsigned CODES = 44096;
constexpr unsigned SCALES = 76864;
constexpr unsigned ROOT = 77888;
constexpr unsigned OBS = 110656;
constexpr unsigned ARENA = OBS + 4 * 8 * 56;
}  // namespace layout
