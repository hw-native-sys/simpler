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
#include "../../../../operators/dspark_projection/kernels/orchestration/deploy.h"
#include "../../../../operators/embedding/kernels/orchestration/deploy.h"
#include "../../../../operators/ffn/kernels/orchestration/draft.h"
#include "../../../../layers/lm_head/kernels/orchestration/deploy.h"
#include "attention0.h"
#include "attention1.h"
#include "attention2.h"

namespace dsv41::drafter {
struct Region {
    unsigned core, offset, length;
    TensorArgType access;
};
constexpr Region Regions[] = {
#include "regions.inc"
};

inline const char *request_error(const ChipTaskArgs &root) {
    if (root.tensor_count() != std::size(Regions) || root.scalar_count() != 30) return "invalid Draft signature";
    const auto n = root.scalar<unsigned>(15);
    if (n == 0 || n > 8) return "invalid Draft history length";
    for (unsigned slot = 0; slot < std::size(Regions); ++slot) {
        const auto &region = Regions[slot];
        const auto &tensor = root.tensor(slot).ref();
        const auto sram = rt_wse_local_sram(region.core);
        if (tensor.dtype != DataType::UINT8 || tensor.ndims != 1 || !tensor.is_contiguous ||
            tensor.nbytes() != region.length || uint64_t(region.offset) + region.length > sram.bytes ||
            tensor.buffer.addr + tensor.start_offset != sram.base + region.offset)
            return "invalid Draft SRAM region";
    }
    return nullptr;
}

// Public producer and consumer views share the same bounded Root segment.
template <size_t N>
static std::array<Tensor, N> shards(
    const ChipTaskArgs &root, const std::array<unsigned, N> &slots, const std::array<unsigned, N> &starts,
    const std::array<unsigned, N> &lengths
) {
    std::array<Tensor, N> result;
    for (unsigned rank = 0; rank < N; ++rank) {
        const auto &window = root.tensor(slots[rank]).ref();
        if (Regions[slots[rank]].access == TensorArgType::OUTPUT_EXISTING &&
            (starts[rank] || lengths[rank] != window.nbytes()))
            throw std::invalid_argument("Draft score shard must cover its output");
        if (!lengths[rank] || uint64_t(starts[rank]) + lengths[rank] > window.nbytes())
            throw std::invalid_argument("Draft shard outside local SRAM");
        result[rank] = window.slice(0, starts[rank], starts[rank] + lengths[rank]);
    }
    return result;
}
}  // namespace dsv41::drafter

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) {
    return {.expected_arg_count = int(std::size(dsv41::drafter::Regions)) + 30};
}

extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &root) {
    using namespace dsv41;
    using drafter::shards;
    if (const char *error = drafter::request_error(root)) {
        rt_report_fatal(SIMPLER_ERROR_INVALID_ARGS, "%s", error);
        return;
    }
    embedding::Cores cores{};
    projection::Cores dense{};
    std::array<bool, PhysicalCoreCount> used{};
    for (unsigned rank = 0; rank < cores.size(); ++rank) {
        const auto slot = interleaved_owner(rank);
        const auto core = physical_core_id(root, 0, rank, slot);
        if (core >= used.size() || used[core]) throw std::invalid_argument("invalid Draft placement");
        used[core] = true;
        cores[rank] = core;
        if (rank < dense.size()) dense[rank] = core;
    }
    const auto n = root.scalar<unsigned>(15);
    std::array<unsigned, 8> ids{};
    for (unsigned r = 0; r < 8; ++r)
        ids[r] = root.scalar<unsigned>(16 + r);
    std::array<unsigned, 3> local{}, requests{};
    for (unsigned i = 0; i < 3; ++i) {
        local[i] = root.scalar<unsigned>(24 + 2 * i);
        requests[i] = root.scalar<unsigned>(25 + 2 * i);
    }
#include "views.inc"
    projection::preflight(projection_f, projection_w, projection_gamma, projection_c, projection_workspace, dense, n);
    embedding::preflight(embedding_table, embedding_workspace, embedding_x, embedding_mix, cores, 7, ids);
    std::array<Tensor, 80> first_x, first_mix;
    std::copy_n(embedding_x.begin(), 80, first_x.begin());
    std::copy_n(embedding_mix.begin(), 80, first_mix.begin());
    auto submit0 = dspark_swa::preflight0(root, first_x, first_mix, projection_c, post_z[0], xffn[0], ffn_coeff[0], n);
    auto submit1 = dspark_swa::preflight1(root, x[0], pre_mix[0], projection_c, post_z[1], xffn[1], ffn_coeff[1], n);
    auto submit2 = dspark_swa::preflight2(root, x[1], pre_mix[1], projection_c, post_z[2], xffn[2], ffn_coeff[2], n);
    auto experts = [&](auto stage, unsigned i) {
        stage(
            dense, post_z[i], xffn[i], ffn_coeff[i], gate_w[i], bias[i], external[i], up_w[i], down_w[i], remote[i],
            remote_ids[i], selected[i], dispatch[i], packed[i], hidden[i], down[i], x[i], pre_mix[i], gate_workspace[i],
            ffn_workspace[i], local[i], requests[i]
        );
    };
    for (unsigned i = 0; i < 3; ++i)
        experts(draft_moe::validate, i);
    output_head::preflight(x[2], pre_mix[2], head_gamma, head_w, head_h, head_z, head_logits, head_workspace, cores);

    projection::deploy(projection_f, projection_w, projection_gamma, projection_c, projection_workspace, dense, n);
    embedding::deploy(embedding_table, embedding_workspace, embedding_x, embedding_mix, cores, 7, ids);
    // The legacy attention stages share one group declaration per physical
    // membership for the whole Run. New tasks use their Tensor dependencies.
    orchestration::Composition legacy;
    submit0(legacy);
    experts(draft_moe::submit, 0);
    submit1(legacy);
    experts(draft_moe::submit, 1);
    submit2(legacy);
    experts(draft_moe::submit, 2);
    output_head::deploy(x[2], pre_mix[2], head_gamma, head_w, head_h, head_z, head_logits, head_workspace, cores);
}
