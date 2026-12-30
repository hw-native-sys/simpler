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

#include "../../../../operators/sampling/kernels/orchestration/orchestration.h"

// ── Entry Contracts ───────────────────

namespace {
using namespace dsv41;
constexpr unsigned DraftTensors = 5 * hc_head::HiddenRanks + 4 * vocab::Ranks;
constexpr unsigned TargetTensors = DraftTensors + vocab::Ranks + 1;
constexpr unsigned Scalars = vocab::Ranks / 8;

template <bool Target>
void entry(const ChipTaskArgs &root);
}  // namespace

extern "C" OrchestrationConfig target_config(const ChipTaskArgs &) {
    return {.expected_arg_count = TargetTensors + Scalars};
}
extern "C" OrchestrationConfig draft_config(const ChipTaskArgs &) {
    return {.expected_arg_count = DraftTensors + Scalars};
}

// ── Program Entries ───────────────────

extern "C" void target_entry(const ChipTaskArgs &root) { entry<true>(root); }
extern "C" void draft_entry(const ChipTaskArgs &root) { entry<false>(root); }

// ── Argument Decoding ─────────────────

namespace {
template <bool Target>
void entry(const ChipTaskArgs &root) {
    if (root.tensor_count() != (Target ? TargetTensors : DraftTensors) || root.scalar_count() != Scalars)
        throw std::invalid_argument("invalid combined LM head arguments");

    // The shared E0..879 prefix ends at K255 scratch. Target adds K254 scratch and its root result.
    output_head::HiddenShards x{}, pre{}, gamma{}, h{}, z{};
    output_head::VocabShards weight{}, logits{}, replicas{}, workspace{};
    output_head::Cores cores{};
    unsigned next = 0;
    auto decode = [&](auto &shards) {
        for (auto &view : shards)
            view = root.tensor(next++).ref();
    };
    decode(x);
    decode(pre);
    decode(gamma);
    decode(weight);
    decode(h);
    decode(z);
    decode(logits);
    decode(replicas);
    decode(workspace);
    for (unsigned rank = 0; rank < vocab::Ranks; ++rank)
        cores[rank] = static_cast<uint8_t>(root.scalar<uint64_t>(rank / 8) >> (8 * (rank % 8)));

    output_head::preflight(x, pre, gamma, weight, h, z, logits, workspace, cores, &replicas);
    sampling::Shards sampling_work{};
    Tensor predictions{};
    if constexpr (Target) {
        decode(sampling_work);
        predictions = root.tensor(next).ref();
        sampling::preflight(logits, predictions, sampling_work, cores);
        // K254 may neither overwrite a live head view nor alias its counters.
        for (unsigned rank = 0; rank < vocab::Ranks; ++rank) {
            auto disjoint = [&](const Tensor &view) {
                const auto start = view.buffer.addr + view.start_offset;
                auto overlaps = [&](const Tensor &other) {
                    const auto base = other.buffer.addr + other.start_offset;
                    return start < base + other.nbytes() && base < start + view.nbytes();
                };
                if (overlaps(sampling_work[rank]) || (!rank && overlaps(predictions)))
                    throw std::invalid_argument("Sampling overlaps active head data");
            };
            if (rank < hc_head::HiddenRanks)
                for (const auto *view : {&x[rank], &pre[rank], &gamma[rank], &h[rank], &z[rank]})
                    disjoint(*view);
            for (const auto *view : {&weight[rank], &replicas[rank], &workspace[rank]})
                disjoint(*view);
        }
    }
    output_head::deploy(x, pre, gamma, weight, h, z, logits, workspace, cores, &replicas, Target);
    if constexpr (Target) sampling::deploy(logits, predictions, sampling_work, cores);
}
}  // namespace
