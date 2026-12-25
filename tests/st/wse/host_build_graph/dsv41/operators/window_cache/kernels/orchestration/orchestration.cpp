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
#include "deploy.h"
#include "../../../../common/orchestration/standalone.h"

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void dsv41_window_cache_frames(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace orchestration;
    constexpr unsigned computes = 32, receivers = 80, frames = computes + receivers;
    constexpr unsigned scalars = 2 + core_words(120) + core_words(computes);
    constexpr unsigned slab = 256 * 544, slot_bytes = 8 * sizeof(uint32_t);
    if (unsigned(root.scalar_count()) != scalars) throw std::invalid_argument("invalid Window Cache Root scalars");
    const unsigned flags = root.scalar<unsigned>(1), mask = flags >> 8;
    const unsigned rotation_base = frames + (mask & 1u ? computes : 0);
    if (mask & ~3u || unsigned(root.tensor_count()) != rotation_base + (mask & 2u ? computes : 0))
        throw std::invalid_argument("invalid Window Cache resident inputs");
    std::vector<Tensor> views(window_cache::Tensors);
    for (unsigned i = 0; i < computes; ++i) {
        const auto &frame = root.tensor(i).ref();
        views[i] = frame_bytes(frame, 0, 136);
        views[112 + i] = mask & 1u ? root.tensor(frames + i).ref() : data_view(frame, 448, DataType::FLOAT32, {8, 512});
        views[144 + i] = mask & 2u ?
                             root.tensor(rotation_base + i).ref() :
                             data_view(frame, 448 + (mask & 1u ? 0 : 8 * 512 * 4), DataType::FLOAT32, {8, 32, 2});
        views[176 + i] = data_view(frame, 192, DataType::BFLOAT16, {128});
    }
    for (unsigned i = 0; i < receivers; ++i) {
        const auto &frame = root.tensor(computes + i).ref();
        views[32 + i] = data_view(frame, 0, DataType::UINT8, {256, 544});
        views[208 + i] = data_view(frame, slab, DataType::UINT32, {8});
        views[288 + i] = frame_bytes(frame, slab + slot_bytes, 1280);
    }
    std::array<uint64_t, scalars> stage{};
    for (unsigned i = 0; i < stage.size(); ++i)
        stage[i] = root.scalar<uint64_t>(i);
    stage[1] = flags & 255;
    RootViewArguments args(root, std::move(views), stage.data(), stage.size());
    Composition graph;
    const auto ready = window_cache::deploy_phase(graph, args, false);
    window_cache::deploy_phase(graph, args, true, ready);
}
