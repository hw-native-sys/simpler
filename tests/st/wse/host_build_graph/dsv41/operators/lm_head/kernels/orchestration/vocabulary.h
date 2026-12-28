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

namespace dsv41::vocab {
inline constexpr unsigned Ranks = 120, Size = 129280;
constexpr unsigned boundary(unsigned rank) { return 16 * (rank * (Size / 16) / Ranks); }
constexpr unsigned score_bytes(unsigned rank) { return 8 * (boundary(rank + 1) - boundary(rank)) * 2; }
}  // namespace dsv41::vocab
