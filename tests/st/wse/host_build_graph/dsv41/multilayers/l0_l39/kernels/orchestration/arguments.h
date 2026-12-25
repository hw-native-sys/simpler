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

#include "../../../../common/orchestration/native_arguments.h"

namespace dsv41::backbone {
struct Layout {
    DataType dtype;
    TensorArgType tag;
    uint8_t ndims;
    std::array<uint32_t, 5> shape, stride;
    bool passthrough;
};

struct Field {
    uint32_t window, layout, offset;
};

struct Record {
    uint32_t first, tensors, scalar, scalars;
    uint64_t signature;
};

enum class Family;
struct KernelVariant {
    Family family;
    int32_t kernel, child;
};

inline thread_local unsigned layer;
}  // namespace dsv41::backbone

#include "table.h"

namespace dsv41::backbone {
inline int32_t resolve_kernel(int32_t kernel) {
    for (const auto &v : Variants)
        if (v.family == Families[layer] && v.kernel == kernel) return v.child;
    return kernel;
}

inline orchestration::RootViewPtr bind(const ChipTaskArgs &root, unsigned stage) {
    if (rt_wse_device_id() != Device || layer >= Layers || stage >= Stages)
        throw std::invalid_argument("invalid layer binding");
    const auto &row = Records[stage * Layers + layer];
    if (!row.signature) throw std::invalid_argument("unbound layer stage");
    std::vector<orchestration::ViewDesc> descs(row.tensors);
    for (unsigned i = 0; i < row.tensors; ++i) {
        const auto &field = Fields[row.first + i];
        const auto &layout = Layouts[field.layout];
        auto &desc = descs[i];
        desc.source_kind = layout.passthrough ? 1 : 0;
        desc.window = static_cast<uint16_t>(field.window);
        desc.offset = field.offset;
        desc.dtype = layout.dtype;
        desc.tag = layout.tag;
        desc.ndims = layout.ndims;
        desc.shape = layout.shape;
        desc.stride = layout.stride;
    }
    return std::make_unique<orchestration::RootViewArguments>(
        root, std::move(descs), Scalars + row.scalar, row.scalars
    );
}

inline orchestration::RootViewPtr bind(const orchestration::RootViewArguments &view, unsigned stage) {
    return bind(view.root(), stage);
}
}  // namespace dsv41::backbone
