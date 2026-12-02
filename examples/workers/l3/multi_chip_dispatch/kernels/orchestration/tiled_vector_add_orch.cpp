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
#include <stddef.h>
#include <stdint.h>

#include "orchestration_api.h"  // NOLINT(build/include_subdir)

extern "C" {

__attribute__((visibility("default"))) OrchestrationConfig
vector_add_orchestration_config(const ChipTaskArgs &orch_args) {
    (void)orch_args;  // NOLINT(readability/casting)
    return OrchestrationConfig{
        .expected_arg_count = 3,  // a, b, out
    };
}

__attribute__((visibility("default"))) void vector_add_orchestration(const ChipTaskArgs &orch_args) {
    const simpler::tmr::Tensor &a = orch_args.tensor(0).ref();
    const simpler::tmr::Tensor &b = orch_args.tensor(1).ref();
    const simpler::tmr::Tensor &out = orch_args.tensor(2).ref();

    constexpr uint32_t tile_elements = 128 * 128;
    const uint32_t shape[1] = {tile_elements};
    for (uint32_t offset = 0; offset < a.shapes[0]; offset += tile_elements) {
        const uint32_t offsets[1] = {offset};
        const auto a_tile = a.view(shape, offsets);
        const auto b_tile = b.view(shape, offsets);
        const auto out_tile = out.view(shape, offsets);
        CoreTaskArgs params;
        params.add_input(a_tile);
        params.add_input(b_tile);
        params.add_output(out_tile);
        rt_submit_aiv_task(0, params);
    }
}

}  // extern "C"
