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

#include "orchestration_api.h"
#include <fstream>

// The pool-free chain has no calendar bindings. Observe the borrowed views before the real submit copies them.
namespace dsv41::ffn::stage {
inline constexpr auto rt_submit_wse_task = [](int32_t id, const CoreTaskArgs &args, const WseLaunchSpec &launch) {
    if (id == 136) {
        std::ofstream out(CombineTrace, std::ios::app);
        out.exceptions(std::ios::failbit | std::ios::badbit);
        for (unsigned r = 0; r < 80; ++r) {
            const auto &block = *launch.block_args.at(r);
            if (block.tag(1) != TensorArgType::OUTPUT_EXISTING || block.tag(2) != TensorArgType::OUTPUT_EXISTING)
                throw std::invalid_argument("invalid K136 receiver outputs");
            out << launch.placement.at(r).core_id;
            for (unsigned slot : {0u, 1u, 2u}) {
                const auto &view = block.tensor(slot).ref();
                if (!view.is_contiguous || view.dtype != DataType::UINT8)
                    throw std::invalid_argument("invalid K136 receiver view");
                out << ' ' << view.buffer.addr + view.start_offset << ' ' << view.nbytes();
            }
            out << '\n';
        }
    }
    return ::rt_submit_wse_task(id, args, launch);
};
}  // namespace dsv41::ffn::stage
