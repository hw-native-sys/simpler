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
#include "../../operators/mla_prolog/kernels/orchestration/deploy.h"
#include "../../operators/mla_prolog/kernels/orchestration/history.h"
#include "../../operators/sparse_attn/kernels/orchestration/deploy.h"
#include "../../operators/wo_input/kernels/orchestration/deploy.h"
#include "../../operators/wo_projection/kernels/orchestration/deploy.h"
#include "../../operators/hc_ffn/kernels/orchestration/deploy.h"

namespace dsv41::dspark_swa {
using Activations = std::array<Tensor, 80>;

inline std::array<Tensor, 40> hidden_outputs(const ChipTaskArgs &qkv) {
    if (qkv.tensor_count() != 40 || qkv.scalar_count() != 6)
        throw std::invalid_argument("invalid history KV arguments");
    std::array<Tensor, 40> result;
    for (unsigned i = 0; i < 40; ++i) {
        const auto &keys = qkv.tensor(i).ref();
        if (keys.dtype != DataType::UINT8 || !keys.is_contiguous || keys.ndims != 1 || keys.nbytes() < 2048)
            throw std::invalid_argument("invalid history projection storage");
        result[i] = keys.slice(0, 0, 2048);
        result[i].manual_dep = false;
    }
    return result;
}

inline void validate_activations(
    const Activations &x, const Activations &pre_mix, const Activations &c, const std::array<unsigned, 120> &placement
) {
    for (unsigned r = 0; r < 80; ++r) {
        const auto sram = rt_wse_local_sram(placement[r]);
        orchestration::workspace_offset(sram, x[r], pre_mix[r], 4096, 128, 4);
        orchestration::workspace_offset(sram, pre_mix[r], c[r], 128, 1024, 2);
        orchestration::workspace_offset(sram, x[r], c[r], 4096, 1024, 2);
    }
}

// The original MLA and WO operators still use explicit completion for their indirect SRAM readers.
inline void legacy_attention(
    orchestration::Composition &graph, const Activations &x, const Activations &pre_mix, const Activations &post_z,
    const Activations &xffn, const Activations &ffn_coeff, const ChipTaskArgs &history_qkv,
    const ChipTaskArgs &history_cache, const mla_prolog::Arguments &front, const ChipTaskArgs &swa,
    const ChipTaskArgs &packets, const ChipTaskArgs &wo, const ChipTaskArgs &ffn
) {
    const auto kv = graph.call(history_qkv, window_qkv::deploy_context_kv);
    const auto computed = graph.call(history_cache, window_cache::deploy_compute, kv);
    const auto written = graph.call(history_cache, window_cache::submit_replicas, computed);
    const auto [ready, query] = mla_prolog::deploy(graph, front, written, &x, &pre_mix, window_cache::submit_replicas);
    const auto attended = graph.call(swa, sparse_attn::deploy_with_query, ready, query);
    const auto packed = graph.call(packets, wo_input::deploy, attended);
    const auto projected = graph.call(wo, wo_projection::deploy, packed);
    graph.call(
        ffn,
        [&](const ChipTaskArgs &args) {
            hc_ffn::deploy_results(args, post_z, xffn, ffn_coeff);
        },
        projected
    );
}
}  // namespace dsv41::dspark_swa
