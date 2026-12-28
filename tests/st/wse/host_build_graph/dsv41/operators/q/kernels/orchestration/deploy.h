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
#include <array>
#include <stdexcept>
#include <vector>
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/composition.h"
#include "../../../../common/indexer_exchange.h"

namespace dsv41::q {
inline constexpr unsigned Fields = 3;

inline void deploy_with_qr(const ChipTaskArgs &args, const std::vector<Tensor> &qr) {
    constexpr unsigned MaxBlocks = 120;
    if (!args.scalar_count() && !args.tensor_count()) return;
    const unsigned n = args.scalar<unsigned>(0), stage = args.scalar<unsigned>(1);
    const auto kernel = args.scalar<unsigned>(2);
    if (!qr.empty() && (stage != 1 || qr.size() != n)) throw std::invalid_argument("invalid QR projection");
    if (!n || n > MaxBlocks || args.tensor_count() != n * (qr.empty() ? Fields : 1) ||
        args.scalar_count() != 3 + (n + 7) / 8 || (stage != 1 && stage != 2))
        throw std::invalid_argument("invalid Q arguments");
    std::vector<CoreTaskArgs> blocks(n);
    std::vector<std::array<Tensor, Fields>> views(n);
    WseLaunchSpec launch;
    launch.thread_num = 4;
    for (unsigned i = 0; i < n; ++i) {
        auto &v = views[i];
        if (qr.empty()) {
            for (unsigned f = 0; f < Fields; ++f) {
                v[f] = args.tensor(Fields * i + f).ref();
                v[f].manual_dep = true;
            }
        } else {
            v[0] = args.tensor(i).ref();
            v[0].manual_dep = true;
            const uint32_t codes[]{8, 1280}, scales[]{8, 40};
            v[1] = qr[i].slice(0, 0, 10240).reshape(codes, 2);
            v[2] = qr[i].slice(0, 10240, 10560).reshape(scales, 2);
        }
        auto &block = blocks[i];
        block.add_inout(v[0]);
        block.add_input(v[1]);
        block.add_input(v[2]);
        block.add_scalar(stage);
        launch.placement.emplace_back(physical_core_id(args, 3, i, 0));
        launch.block_args.push_back(&block);
    }
    CoreTaskArgs invocation;
    invocation.launch_spec.set_block_num(n);
    orchestration::submit(kernel, invocation, launch);
}
inline void deploy(const ChipTaskArgs &args) { deploy_with_qr(args, {}); }
}  // namespace dsv41::q
