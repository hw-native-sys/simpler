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
#include "orchestration.h"
#include <algorithm>
#include <tuple>

// ── Entry Contracts ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

// ── Program Entries ───────────────────
extern "C" void dsv41_compressor_60(const ChipTaskArgs &root) {
    unsigned tensor = 0, scalar = 0;
    auto group = [](unsigned id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](auto a, auto b) {
                return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
            });
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("compressor group definition failed");
    };
    dsv41::c1_compressor::orchestrate(group, root, tensor, scalar, {});
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("extra compressor fields");
}
