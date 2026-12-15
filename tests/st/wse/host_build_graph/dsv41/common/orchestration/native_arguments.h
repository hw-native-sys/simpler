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
#include <initializer_list>
#include <memory>

namespace dsv41::orchestration {
struct NativeArguments {
    ChipTaskArgs value;
    std::vector<simpler::hbg::Tensor> tensors;
    explicit NativeArguments(uint32_t count) :
        tensors(count) {
        if (count > CHIP_MAX_TENSOR_ARGS) throw std::invalid_argument("native Tensor capacity exceeded");
    }
    [[gnu::noinline]] void tensor(
        uint32_t index, const ChipTaskArgs &root, uint32_t window, uint64_t offset, DataType dtype,
        std::initializer_list<uint32_t> shape, std::initializer_list<uint32_t> stride, TensorArgType tag
    ) {
        if (index >= tensors.size() || window >= uint32_t(root.tensor_count()) || shape.size() != stride.size() ||
            !shape.size() || shape.size() > 5)
            throw std::invalid_argument("invalid native Tensor binding");
        const auto &source = root.tensor(window).ref();
        uint64_t extent = 1;
        auto step = stride.begin();
        for (auto dimension : shape) {
            if (!dimension || !*step || uint64_t(dimension - 1) * *step > UINT64_MAX - extent)
                throw std::invalid_argument("invalid native Tensor shape or stride");
            extent += uint64_t(dimension - 1) * *step++;
        }
        const auto width = get_element_size(dtype);
        if (source.dtype != DataType::UINT8 || source.ndims != 1 || !width || offset > source.shapes[0] ||
            extent > (source.shapes[0] - offset) / width)
            throw std::invalid_argument("native Tensor exceeds actual window");
        tensors[index].copy(
            simpler::hbg::make_tensor_strided(
                reinterpret_cast<void *>(source.buffer.addr + source.start_offset + offset), shape.begin(),
                stride.begin(), shape.size(), dtype
            )
        );
        switch (tag) {
        case TensorArgType::INPUT:
            value.add_input(tensors[index]);
            break;
        case TensorArgType::INOUT:
            value.add_inout(tensors[index]);
            break;
        case TensorArgType::OUTPUT_EXISTING:
            value.add_output(tensors[index]);
            break;
        case TensorArgType::NO_DEP:
            value.add_no_dep(tensors[index]);
            break;
        default:
            throw std::invalid_argument("native arguments require preallocated views");
        }
    }
    [[gnu::noinline]] void verify(const ChipTaskArgs &root, uint64_t expected) const {
        if (value.has_error()) throw std::invalid_argument("invalid direct native arguments");
        uint64_t signature = 0xcbf29ce484222325ull;
        auto word = [&](uint64_t v) {
            signature = (signature ^ v) * 0x100000001b3ull;
        };
        word(value.tensor_count());
        word(value.scalar_count());
        for (int32_t i = 0; i < value.tensor_count(); ++i) {
            const auto &tensor = value.tensor(i).ref();
            const auto address = tensor.buffer.addr + tensor.start_offset;
            uint32_t window = 0;
            for (; window < uint32_t(root.tensor_count()); ++window) {
                const auto &candidate = root.tensor(window).ref();
                const auto base = candidate.buffer.addr + candidate.start_offset;
                if (address >= base && address - base < candidate.shapes[0]) break;
            }
            if (window == uint32_t(root.tensor_count())) throw std::invalid_argument("unbound actual Tensor address");
            const auto &base = root.tensor(window).ref();
            word(window);
            word(address - base.buffer.addr - base.start_offset);
            word(static_cast<uint64_t>(tensor.dtype));
            word(static_cast<uint64_t>(value.tag(i)));
            word(tensor.ndims);
            for (uint32_t dimension = 0; dimension < tensor.ndims; ++dimension)
                word(tensor.shapes[dimension]);
            for (uint32_t dimension = 0; dimension < tensor.ndims; ++dimension)
                word(tensor.strides[dimension]);
        }
        std::vector<uint64_t> scalars(value.scalar_count());
        value.pack_scalars(scalars.data());
        for (auto scalar : scalars)
            word(scalar);
        if (signature != expected) throw std::invalid_argument("direct native Args differ from original Host bindings");
    }
};
using NativeArgs = std::vector<std::unique_ptr<NativeArguments>>;
}  // namespace dsv41::orchestration
