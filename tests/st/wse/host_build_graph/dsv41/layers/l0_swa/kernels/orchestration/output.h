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
#include "bindings.h"

namespace dsv41::l0_swa {
inline dsv41::orchestration::Tasks deploy_output_ffn(
    dsv41::orchestration::Composition &graph, const ChipTaskArgs &args,
    const dsv41::orchestration::Tasks &attention = {}
) {
    auto input_args = l0_bindings::wo_input(args);
    const auto packed = graph.call(input_args->value, dsv41::wo_input::deploy, attention);
    auto wo_args = l0_bindings::wo(args);
    const auto projected = graph.call(wo_args->value, dsv41::wo_projection::deploy, packed);
    auto hc_args = l0_bindings::hc_ffn(args);
    const auto mixed = graph.call(hc_args->value, dsv41::hc_ffn::deploy, projected);
    auto gate_args = l0_bindings::gate(args);
    const auto routed = graph.call(gate_args->value, dsv41::gate::deploy, mixed);
    auto ffn_args = l0_bindings::ffn(args);
    return graph.call(ffn_args->value, dsv41::ffn::deploy, routed);
}

}  // namespace dsv41::l0_swa
