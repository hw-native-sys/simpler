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

#include "../../../../common/orchestration/composition.h"
#include "../../../../common/orchestration/native_arguments.h"
#include "../../../../operators/wo_input/kernels/orchestration/deploy.h"
#include "../../../../operators/wo_projection/kernels/orchestration/deploy.h"
#include "../../../../operators/hc_ffn/kernels/orchestration/deploy.h"
#include "../../../../operators/gate/kernels/orchestration/deploy.h"
#include "../../../../operators/ffn/kernels/orchestration/deploy.h"

namespace dsv41::l0_swa {
struct OutputArguments {
    const ChipTaskArgs &input, &projection, &hc, &gate, &ffn;
};

inline orchestration::Tasks deploy_output_ffn(
    orchestration::Composition &graph, const OutputArguments &args, const orchestration::Tasks &attention
) {
    const auto packed = graph.call(args.input, wo_input::deploy, attention);
    const auto projected = graph.call(args.projection, wo_projection::deploy, packed);
    const auto mixed = graph.call(args.hc, hc_ffn::deploy, projected);
    const auto routed = graph.call(args.gate, gate::deploy, mixed);
    return graph.call(args.ffn, ffn::deploy, routed);
}
}  // namespace dsv41::l0_swa
