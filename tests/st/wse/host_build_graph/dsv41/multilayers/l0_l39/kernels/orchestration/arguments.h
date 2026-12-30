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
using orchestration::NativeArguments;
struct Layout {
    DataType dtype;
    TensorArgType tag;
    std::initializer_list<uint32_t> shape, stride;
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

inline std::unique_ptr<NativeArguments> bind(const ChipTaskArgs &root, unsigned stage) {
    const auto device = rt_wse_device_id();
    unsigned rank = 0;
    while (rank < Ranks && Devices[rank] != device)
        ++rank;
    if (rank == Ranks || layer >= Layers || stage >= Stages) throw std::invalid_argument("invalid layer binding");
    const auto &row = Records[(stage * Ranks + rank) * Layers + layer];
    if (!row.signature) throw std::invalid_argument("unbound layer stage");
    auto args = std::make_unique<NativeArguments>(row.tensors);
    for (unsigned i = 0; i < row.tensors; ++i) {
        const auto &field = Fields[row.first + i];
        const auto &layout = Layouts[field.layout];
        if (layout.passthrough) {
            args->tensor_ref(i, root, field.window, layout.tag);
        } else {
            args->tensor(i, root, field.window, field.offset, layout.dtype, layout.shape, layout.stride, layout.tag);
        }
    }
    for (unsigned i = 0; i < row.scalars; ++i)
        args->value.add_scalar(Scalars[row.scalar + i]);
    args->verify(root, row.signature);
    return args;
}
}  // namespace dsv41::backbone
