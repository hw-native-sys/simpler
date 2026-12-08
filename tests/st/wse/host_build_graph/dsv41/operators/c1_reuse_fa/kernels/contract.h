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
#include <cstdint>
namespace c1 {
constexpr uint64_t Q = 0, Window = 32768, Visible = 172032, Selection = 172544, Table = 174720;
constexpr uint64_t Records = 175232, Lengths = 216192, KV = 216320, Stats = 347392, AllStats = 347520;
constexpr uint64_t Partial = 348160, Gathered = 479232, Output = 520192, Observe = 552960;
constexpr uint64_t Sink = 553088, Scratch = 553344, ScratchStride = 196608, Expanded = 1339776,
                   SourceSelection = 1405312, ArenaBytes = 1441792;
constexpr uint64_t MailStats = 0, MailPartial = 10240, MailHeaders = 10496000, MailBytes = 10512416;
constexpr uint32_t local_core(uint32_t group, uint32_t lane) {
    return 6 * lane + (group % 4 < 2 ? group % 4 : group % 4 + 1);
}
constexpr uint32_t device(uint32_t group) { return group / 4; }
constexpr uint32_t attention_group(uint32_t group) { return group % 4; }
constexpr uint32_t selection_group(uint32_t group) { return (group % 4) / 2; }
constexpr uint32_t attention_rank(uint32_t lane, uint32_t pe) { return 4 * lane + pe; }
constexpr uint32_t selection_rank(uint32_t group, uint32_t lane, uint32_t pe) {
    return 20 * (group % 2) + attention_rank(lane, pe);
}
}  // namespace c1
