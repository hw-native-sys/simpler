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
#include "../../../../common/core_map.h"
#include "../../../../common/orchestration/standalone.h"

namespace {
constexpr std::array<unsigned, 3> Bytes = {4096, 1024, 768};
constexpr unsigned Missing = 3;
// Ordered fields in a co-core span. The first and last fields are at its bounds.
constexpr unsigned CarrierFields[12][3] = {
    {0, Missing, 1}, {0, Missing, 2}, {1, Missing, 0}, {1, Missing, 2}, {2, Missing, 0}, {2, Missing, 1},
    {0, 1, 2},       {0, 2, 1},       {1, 0, 2},       {1, 2, 0},       {2, 0, 1},       {2, 1, 0},
};

Tensor activation(const Tensor &tensor, unsigned field, uint64_t offset) {
    using dsv41::orchestration::data_view;
    if (field == 0) return data_view(tensor, offset, DataType::BFLOAT16, {8, 4, 64});
    if (field == 1) return data_view(tensor, offset, DataType::BFLOAT16, {8, 64});
    return data_view(tensor, offset, DataType::FLOAT32, {8, 24});
}
}  // namespace

extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &root) {
    return {.expected_arg_count = root.tensor_count() + root.scalar_count()};
}

extern "C" void dsv41_hc_ffn_frames(const ChipTaskArgs &root) {
    using namespace dsv41;
    using namespace orchestration;
    constexpr unsigned owners = hc_ffn::Owners, header = 2, role_start = header + core_words(owners);
    if (unsigned(root.scalar_count()) < role_start) throw std::invalid_argument("missing HC FFN Root scalars");
    const unsigned flags = root.scalar<unsigned>(1);
    const unsigned resident = flags & 255, width = (flags >> 8) & 255;
    const unsigned repeats = (flags >> 16) & 255, middle_count = flags >> 24;
    if (resident & ~7u || !width || width > 8 || middle_count > owners)
        throw std::invalid_argument("invalid HC FFN Root flags");
    const unsigned offset_start = role_start + (owners * width + 63) / 64;
    RootInputs inputs(root, owners, offset_start + (middle_count + 1) / 2, repeats);
    unsigned middle = 0;

    std::vector<Tensor> views(hc_ffn::Tensors);
    std::array<uint64_t, 1 + owners> scalars{};
    scalars[0] = root.scalar<uint64_t>(0);
    for (unsigned rank = 0; rank < owners; ++rank) {
        const auto &frame = root.tensor(rank).ref();
        const unsigned role = packed_scalar(root, role_start, rank, width);
        const unsigned remote = role & 7u, code = role >> 3;
        if (remote & ~resident || code > std::size(CarrierFields))
            throw std::invalid_argument("invalid HC FFN Root source role");
        views[rank] = frame_bytes(frame, 0, hc_ffn::layout::IO_BYTES);
        auto *operands = &views[2 * owners + 3 * rank];
        unsigned merged = 0;
        if (code) {
            const auto &carrier = inputs.next();
            const auto [first, inner, last] = CarrierFields[code - 1];
            merged = (1u << first) | (1u << last);
            if (carrier.ndims != 1 || carrier.nbytes() < Bytes[first] + Bytes[last])
                throw std::invalid_argument("invalid HC FFN source span");
            operands[first] = activation(carrier, first, 0);
            operands[last] = activation(carrier, last, carrier.nbytes() - Bytes[last]);
            if (inner != Missing) {
                if (middle >= middle_count) throw std::invalid_argument("missing HC FFN middle source offset");
                operands[inner] = activation(carrier, inner, packed_scalar(root, offset_start, middle++, 32));
                merged |= 1u << inner;
            }
            if (merged & ~resident) throw std::invalid_argument("HC FFN carrier includes a host-initialized input");
        }
        unsigned cursor = hc_ffn::layout::IO_BYTES;
        for (unsigned field = 0; field < Bytes.size(); ++field) {
            if (merged & (1u << field)) continue;
            const bool borrowed = resident & (1u << field);
            operands[field] = activation(borrowed ? inputs.next() : frame, field, borrowed ? 0 : cursor);
            if (!borrowed) cursor += Bytes[field];
        }
        const unsigned ws_start =
            (cursor + hc_ffn::layout::ALIGNMENT - 1) / hc_ffn::layout::ALIGNMENT * hc_ffn::layout::ALIGNMENT;
        if (ws_start >= frame.nbytes()) throw std::invalid_argument("missing HC FFN Root workspace tail");
        views[owners + rank] = frame_bytes(frame, ws_start, frame.nbytes() - ws_start);
        const auto core = dsv41::physical_core_id(root, header, rank, 0);
        const auto ws_offset = orchestration::workspace_offset(
            rt_wse_local_sram(core), views[rank], views[owners + rank], hc_ffn::layout::IO_BYTES,
            hc_ffn::layout::REQUIRED, hc_ffn::layout::ALIGNMENT
        );
        scalars[1 + rank] = uint64_t(core) | (uint64_t(remote) << 8) | (uint64_t(ws_offset) << 32);
    }
    if (middle != middle_count) throw std::invalid_argument("extra HC FFN middle source offsets");
    inputs.finish();
    RootViewArguments args(root, std::move(views), scalars.data(), scalars.size());
    Composition graph;
    hc_ffn::deploy(graph, args);
}
