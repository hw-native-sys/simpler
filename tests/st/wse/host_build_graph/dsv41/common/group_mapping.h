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

#include <vector>
#include "orchestration_api.h"

namespace dsv41 {
inline unsigned logical_device_id() { return rt_wse_device_id() % 4; }
inline void define_group(unsigned id, std::vector<wse::GroupMember> members) {
    const unsigned base = rt_wse_device_id() / 4 * 4;
    for (auto &member : members)
        member.device_id += base;
    rt_define_wse_group(id, members);
}
}  // namespace dsv41
