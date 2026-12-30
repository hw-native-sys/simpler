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
// ── Entry Contracts ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}
// ── Program Entries ───────────────────
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    const auto graph = [](uint32_t id, auto members, bool) {
        std::sort(members.begin(), members.end(), [](auto a, auto b) {
            return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
        });
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("W group failed");
    };
    unsigned tensor = 0, scalar = 0;
    dsv41::indexer_qw::IndexInputs f{};
    dsv41::indexer_qw::orchestrate_host(graph, root, tensor, scalar, f);
    if (tensor != root.tensor_count() || scalar != root.scalar_count())
        throw std::invalid_argument("unexpected QW arguments");
}
