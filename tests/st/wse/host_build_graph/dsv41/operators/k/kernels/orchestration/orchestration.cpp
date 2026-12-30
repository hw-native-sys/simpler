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
#include "../../../../common/communication/indexer_exchange.h"
#include <algorithm>
#include <tuple>

// ── Entry Contracts ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

// ── Program Entries ───────────────────
extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (!root.scalar_count()) throw std::invalid_argument("missing K stages");
    auto flags = root.scalar<unsigned>(0);
    if (!flags || flags > 31 || (flags & 16 && flags != 16)) throw std::invalid_argument("invalid K stages");
    unsigned tensor = 0, scalar = 1;
    k::Tasks ready;
    auto group = [](unsigned id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](auto a, auto b) {
                return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
            });
        rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("K group definition failed");
    };
    // Latent rows may be resident already. Each non-empty exchange consumes only its own fields.
    std::vector<simpler::hbg::Tensor> produced;
    if (flags & 1) {
        if (flags & 2) {
            if (root.scalar_count() < 8 || root.scalar<unsigned>(scalar + 5) != 1)
                throw std::invalid_argument("expected one latent producer");
            const auto dst = root.scalar<unsigned>(scalar + 3) + root.scalar<unsigned>(scalar + 4);
            if (dst >= unsigned(root.tensor_count())) throw std::invalid_argument("missing latent destination");
            produced.push_back(root.tensor(dst).ref());
        }
        ready = {indexer_exchange::submit(root, tensor, scalar, ready)};
    }
    const unsigned key_first = tensor, controls = scalar;
    if (flags & 20) ready = k::orchestrate(group, root, tensor, scalar, ready, flags & 4, flags & 2, produced);
    if (flags & 8) {
        if (!(flags & 4)) throw std::invalid_argument("unbound K publication");
        const unsigned owner = root.scalar<unsigned>(controls + 3);
        indexer_exchange::submit(root, tensor, scalar, ready, {root.tensor(key_first + 3 * owner).ref()});
    }
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("extra K fields");
}
