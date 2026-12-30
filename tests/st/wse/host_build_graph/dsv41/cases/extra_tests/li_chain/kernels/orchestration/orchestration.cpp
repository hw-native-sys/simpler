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
#include <algorithm>
#include <map>
#include <tuple>
#include "../../../../../common/communication/indexer_exchange.h"
#include "../../../../../operators/k/kernels/orchestration/orchestration.h"
#include "../../../../../operators/q/kernels/orchestration/orchestration.h"
#include "../../../../../operators/qa_norm/kernels/orchestration/orchestration.h"
#include "../../../../../operators/weights/kernels/orchestration/orchestration.h"

// ── Entry Contracts ───────────────────
namespace {
using Members = std::vector<wse::GroupEndpoint>;
auto location(const wse::GroupEndpoint &ep) { return std::tie(ep.device_id, ep.core_id, ep.pe_id); }
}  // namespace

// ── Program Entries ───────────────────
extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    if (root.scalar_count() < 2 || root.scalar<uint64_t>(0) > 1 || root.scalar<uint64_t>(1) > 1)
        throw std::invalid_argument("invalid LI producer or delivery flag");
    unsigned tensor = 0, scalar = 2;

    // Reused groups retain their declared order unless the leaf requests canonical membership.
    std::map<uint32_t, Members> groups;
    auto graph = [&](uint32_t id, Members members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](auto &a, auto &b) {
                return location(a) < location(b);
            });
        auto previous = groups.find(id);
        if (previous != groups.end() &&
            std::equal(
                members.begin(), members.end(), previous->second.begin(), previous->second.end(), [](auto &a, auto &b) {
                    return location(a) == location(b);
                }
            ))
            return;
        if (!rt_is_fatal()) rt_define_wse_domain_group(id, members);
        if (rt_is_fatal()) throw std::runtime_error("LI group declaration failed");
        groups[id] = std::move(members);
    };

    // Only Q consumes the optional K14 packets. Projection weights use the independent norm operands.
    std::optional<TaskId> packet_source;
    std::vector<Tensor> packets;
    if (root.scalar<uint64_t>(0)) {
        qa_norm::Fields fields;
        qa_norm::Inputs qa, gamma;
        qa_norm::decode_fields(root, fields, qa, gamma, tensor, scalar);
        if (fields.count != 80 || fields.publish) throw std::invalid_argument("LI requires 80 QR packets");
        packet_source = qa_norm::normalize(fields, qa, gamma);
        packets.assign(fields.packet.begin(), fields.packet.end());
    }
    q::orchestrate(graph, root, tensor, scalar, packets, packet_source);
    weights::orchestrate(graph, root, tensor, scalar);

    // A local latent view needs no delivery task.
    k::orchestrate(graph, root, tensor, scalar, true, root.scalar<uint64_t>(1) != 0);
    if (tensor != unsigned(root.tensor_count()) || scalar != unsigned(root.scalar_count()))
        throw std::invalid_argument("unconsumed LI fields");
}
