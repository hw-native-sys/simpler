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
    orchestration::Composition &graph, const orchestration::RootViewArguments &wo_input_args,
    const orchestration::RootViewArguments &wo, const orchestration::RootViewArguments &hc,
    const orchestration::RootViewArguments &gate_args, const orchestration::RootViewArguments &ffn_args,
    const orchestration::Tasks &attended
) {
    const auto packed = wo_input::deploy(graph, wo_input_args, attended);
    const auto projected = wo_projection::deploy(graph, wo, packed);
    const auto mixed = hc_ffn::deploy(graph, hc, projected);
    const auto routed = gate::deploy(graph, gate_args, mixed);
    return ffn::deploy(graph, ffn_args, routed);
}

}  // namespace dsv41::l0_swa
