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
constexpr unsigned PACKET = 8192;
constexpr unsigned CODES = 12416;
constexpr unsigned SCALES = 45184;
constexpr unsigned GATHERED = 46208;
constexpr unsigned TABLE = GATHERED + 8 * 4224;
constexpr unsigned NOTIFY = TABLE + 320;
constexpr unsigned ARENA = NOTIFY + 64;
}  // namespace layout
