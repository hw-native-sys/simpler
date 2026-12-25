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

extern "C" void dsv41_wo_projection_frames(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace orchestration;
    using namespace wo_projection;
    constexpr unsigned header = 3, words = core_words(Slots), rank_words = core_words(Projections);
    constexpr unsigned root_scalars = header + 2 * words, codes_bytes = 8 * 4096, scales_bytes = 8 * 128;
    RootInputs inputs(root, Slots, root_scalars, 0);
    const unsigned resident = root.scalar<unsigned>(2);
    if (resident > 1) throw std::invalid_argument("invalid WO projection resident mode");

    std::vector<Tensor> views(Tensors);
    std::array<uint64_t, 4 + rank_words + words> stage{};
    stage[0] = root.scalar<uint64_t>(0);
    stage[1] = root.scalar<uint64_t>(1);
    for (unsigned i = 0; i < words; ++i)
        stage[4 + rank_words + i] = root.scalar<uint64_t>(header + i);

    unsigned selected = 0;
    for (unsigned slot = 0; slot < Slots; ++slot) {
        const unsigned projection = packed_scalar(root, header + words, slot, 8);
        if (projection > Projections) throw std::invalid_argument("invalid WO projection rank");
        const bool active = projection < Projections;
        const auto &frame = root.tensor(slot).ref();
        const unsigned payload = active ? layout::WEIGHT_BYTES + (resident ? 0 : layout::ACTIVATION) : 0;
        if (frame.nbytes() <= payload + layout::TABLE_BYTES)
            throw std::invalid_argument("invalid WO projection frame extent");
        const unsigned length = frame.nbytes() - payload - layout::TABLE_BYTES;
        views[slot] = frame_bytes(frame, 0, length);
        views[Slots + slot] = frame_bytes(frame, length, layout::TABLE_BYTES);
        if (!active) continue;
        if (selected >= Projections) throw std::invalid_argument("too many WO projections");
        stage[2 + slot / 64] |= uint64_t{1} << (slot % 64);
        stage[4 + selected / 8] |= uint64_t(projection) << (8 * (selected % 8));
        const unsigned cursor = length + layout::TABLE_BYTES, activation = cursor + layout::WEIGHT_BYTES;
        unsigned field = 2 * Slots + 6 * selected;
        if (resident) {
            const auto &codes = inputs.next();
            if (codes.ndims == 1) {
                if (codes.nbytes() < codes_bytes + scales_bytes)
                    throw std::invalid_argument("invalid WO activation span");
                views[field++] = data_view(codes, 0, DataType::UINT8, {8, 4096});
                views[field++] = data_view(codes, codes.nbytes() - scales_bytes, DataType::UINT8, {8, 128});
            } else {
                views[field++] = codes;
                views[field++] = inputs.next();
            }
        } else {
            views[field++] = data_view(frame, activation, DataType::UINT8, {8, 4096});
            views[field++] = data_view(frame, activation + codes_bytes, DataType::UINT8, {8, 128});
        }
        views[field++] = data_view(frame, cursor, DataType::UINT8, {4096, 128});
        views[field++] = data_view(frame, cursor + 4096 * 128, DataType::UINT8, {128, 128});
        views[field++] = data_view(frame, cursor + (4096 + 128) * 128, DataType::UINT8, {128, 5120});
        views[field] = data_view(frame, cursor + (4096 + 128 + 5120) * 128, DataType::UINT8, {5120, 4});
        ++selected;
    }
    inputs.finish();
    RootViewArguments args(root, std::move(views), stage.data(), stage.size());
    Composition graph;
    wo_projection::deploy(graph, args);
}
