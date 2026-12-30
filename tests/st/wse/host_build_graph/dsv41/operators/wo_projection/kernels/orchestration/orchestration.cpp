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

namespace {
using namespace dsv41;
using namespace dsv41::wo_projection::stage;
// 80 writable arenas and 80 output shards precede the 64 input triples selected by the mask.
constexpr unsigned Tensors = 2 * Slots + Projections * 3;
Inputs decode(const ChipTaskArgs &args);
}  // namespace

// ── Program Entries ───────────────────

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &args) {
    return {.expected_arg_count = args.tensor_count() + args.scalar_count()};
}

extern "C" void field_entry(const ChipTaskArgs &args) {
    const auto graph = [](uint32_t id, std::vector<wse::GroupEndpoint> members, bool canonical) {
        if (canonical)
            std::sort(members.begin(), members.end(), [](const auto &a, const auto &b) {
                return std::tie(a.device_id, a.core_id, a.pe_id) < std::tie(b.device_id, b.core_id, b.pe_id);
            });
        rt_define_wse_domain_group(id, std::move(members));
        if (rt_is_fatal()) throw std::runtime_error("Group declaration failed");
    };
    ProjectionTask{decode(args)}.submit(graph, {});
}

// ── Argument Decoding ─────────────────

namespace {
Inputs decode(const ChipTaskArgs &args) {
    constexpr unsigned Header = 4, RankWords = Projections / 8, PlacementWords = Slots / 8;
    if (args.tensor_count() != Tensors || args.scalar_count() != Header + RankWords + PlacementWords)
        throw std::invalid_argument("invalid WO projection arguments");

    const unsigned group = args.scalar<unsigned>(0);
    const unsigned exchange = args.scalar<unsigned>(1);
    const uint64_t mask_lo = args.scalar<uint64_t>(2);
    const uint64_t mask_hi = args.scalar<uint64_t>(3);
    if (group >= WSE_GROUP_COUNT || exchange > 1 || (mask_hi >> 16) ||
        __builtin_popcountll(mask_lo) + __builtin_popcountll(mask_hi) != Projections)
        throw std::invalid_argument("invalid WO projection header");

    auto has_projection = [&](unsigned slot) {
        return slot < 64 ? ((mask_lo >> slot) & 1ull) != 0 : ((mask_hi >> (slot - 64)) & 1ull) != 0;
    };
    auto assignment = [&](unsigned selected) {
        const auto word = args.scalar<uint64_t>(Header + selected / 8);
        return static_cast<unsigned>((word >> (8 * (selected % 8))) & 0xffu);
    };
    Inputs in{};
    in.group = group;
    in.exchange = exchange;
    unsigned selected = 0;
    for (unsigned slot = 0; slot < Slots; ++slot) {
        in.cores[slot] = (args.scalar<uint64_t>(Header + RankWords + slot / 8) >> (8 * (slot % 8))) & 255;
        in.arenas[slot] = args.tensor(slot).ref();
        in.attention[slot] = args.tensor(Slots + slot).ref();
        in.projection[slot] = Projections;
        if (!has_projection(slot)) continue;
        in.projection[slot] = assignment(selected);
        if (in.projection[slot] >= Projections) throw std::invalid_argument("invalid WO projection shard");
        const unsigned pos = 2 * Slots + 3 * selected;
        in.fields[selected][0] = args.tensor(pos).ref();
        in.fields[selected][1] = args.tensor(pos + 1).ref();
        bind_weights(in.fields[selected], args.tensor(pos + 2).ref());
        ++selected;
    }
    return in;
}
}  // namespace
