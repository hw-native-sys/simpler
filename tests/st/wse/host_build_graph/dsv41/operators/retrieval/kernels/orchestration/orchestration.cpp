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
#include "../../../sparse_attn/kernels/orchestration/orchestration.h"

// ── Entry Contracts ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

// ── Program Entries ───────────────────
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    unsigned tensor = 0, scalar = 0;
    retrieval::ScanInputs scan{};
    retrieval::decode_direct(scan, root, tensor, scalar);
    const bool attention = root.scalar<uint64_t>(scalar++);
    sparse_attn::FaInputs fa{};
    if (attention) {
        if (!scan.rescan) throw std::invalid_argument("expected C1 rescan");
        sparse_attn::decode_paged(fa, root, tensor, scalar, true);
        fa.start = scan.start;
        fa.headers = scan.headers;
    }
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("unexpected Scan fields");
    auto groups = [](uint32_t id, const std::vector<wse::GroupEndpoint> &members, bool canonical) {
        auto ordered = members;
        if (canonical)
            std::sort(ordered.begin(), ordered.end(), [](auto &a, auto &b) {
                return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
            });
        rt_define_wse_domain_group(id, ordered);
        if (rt_is_fatal()) throw std::runtime_error("invalid Scan group");
    };
    const auto selected = retrieval::orchestrate(groups, scan, {}, {});
    if (attention) sparse_attn::orchestrate(groups, fa, selected);
}
