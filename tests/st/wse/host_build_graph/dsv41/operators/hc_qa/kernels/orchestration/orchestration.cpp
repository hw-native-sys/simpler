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

extern "C" void dsv41_hc_qa_frames(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace orchestration;
    constexpr unsigned owners = hc_qa::Owners, scalars = 3 + core_words(owners);
    constexpr unsigned arena = 265536, tables = 3200, x_bytes = 4096, mix_bytes = 128;
    if (unsigned(root.scalar_count()) < scalars) throw std::invalid_argument("missing HC QA Root scalars");
    const uint64_t flags = root.scalar<uint64_t>(2);
    const unsigned mask = flags & 255;
    if (mask & ~3u || flags >> 16) throw std::invalid_argument("invalid HC QA Root flags");
    RootInputs inputs(root, owners, scalars, flags >> 8);
    std::vector<Tensor> views(hc_qa::Tensors);
    for (unsigned rank = 0; rank < owners; ++rank) {
        const auto &frame = root.tensor(rank).ref();
        views[rank] = frame_bytes(frame, 0, arena);
        views[owners + rank] = frame_bytes(frame, arena, tables);
        auto &x = views[2 * owners + 2 * rank];
        auto &mix = views[2 * owners + 2 * rank + 1];
        const auto &source = mask & 1u ? inputs.next() : frame;
        if (mask == 3 && source.nbytes() > x_bytes) {
            if (source.nbytes() < x_bytes + mix_bytes) throw std::invalid_argument("invalid HC QA source span");
            x = frame_bytes(source, 0, x_bytes);
            mix = frame_bytes(source, source.nbytes() - mix_bytes, mix_bytes);
        } else {
            x = data_view(source, 0, DataType::UINT8, {x_bytes});
            mix = mask & 2u ? data_view(inputs.next(), 0, DataType::UINT8, {mix_bytes}) :
                              frame_bytes(frame, x_bytes, mix_bytes);
        }
    }
    inputs.finish();
    std::array<uint64_t, scalars> stage{};
    for (unsigned i = 0; i < stage.size(); ++i)
        stage[i] = root.scalar<uint64_t>(i);
    stage[2] = mask;
    RootViewArguments args(root, std::move(views), stage.data(), stage.size());
    Composition graph;
    const auto ready = hc_qa::deploy_phase(graph, args, true);
    hc_qa::deploy_phase(graph, args, false, ready);
}
