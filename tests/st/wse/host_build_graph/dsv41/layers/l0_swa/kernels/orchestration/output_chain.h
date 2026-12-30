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
#include "../../../../operators/wo_input/kernels/orchestration/deploy.h"
#include "../../../../operators/wo_projection/kernels/orchestration/deploy.h"
#include "../../../../operators/hc_ffn/kernels/orchestration/deploy.h"
#include "../../../../operators/gate/kernels/orchestration/deploy.h"
#include "../../../../operators/ffn/kernels/orchestration/deploy.h"
#include "../../../../common/orchestration/native_arguments.h"

namespace dsv41::l0_swa {

inline orchestration::Tasks deploy_output_chain(
    orchestration::Composition &graph, const ChipTaskArgs &wo_input_args, const ChipTaskArgs &wo,
    const ChipTaskArgs &hc, const orchestration::Tasks &attended
) {
    const auto packed = graph.call(wo_input_args, wo_input::deploy, attended);
    const auto projected = graph.call(wo, wo_projection::deploy, packed);
    return graph.call(hc, hc_ffn::deploy, projected);
}

inline orchestration::Tasks deploy_moe(
    orchestration::Composition &graph, const ChipTaskArgs &gate_args, const ChipTaskArgs &ffn_args,
    const ChipTaskArgs *combine, const orchestration::Tasks &mixed
) {
    const auto routed = graph.call(gate_args, gate::deploy, mixed);
    const auto experts = graph.call(ffn_args, ffn::deploy, routed);
    return combine ? graph.call(*combine, ffn::deploy_combine, experts) : experts;
}

}  // namespace dsv41::l0_swa
