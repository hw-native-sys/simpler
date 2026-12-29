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
#include "wse/chip_arg_limits.h"
#include <initializer_list>
#include <memory>

namespace dsv41::orchestration {
struct NativeArguments {
    ChipTaskArgs value;
    std::vector<simpler::hbg::Tensor> tensors;
    std::vector<uint32_t> windows;
    explicit NativeArguments(uint32_t count) :
        tensors(count),
        windows(count, UINT32_MAX) {
        if (count > wse::ChipArgLimits::kMaxTensorArgs) throw std::invalid_argument("native Tensor capacity exceeded");
    }
    [[gnu::noinline]] void tensor(
        uint32_t index, const ChipTaskArgs &root, uint32_t window, uint64_t offset, DataType dtype,
        std::initializer_list<uint32_t> shape, std::initializer_list<uint64_t> stride, TensorArgType tag
    ) {
        if (index >= tensors.size() || window >= uint32_t(root.tensor_count()) || shape.size() != stride.size() ||
            !shape.size() || shape.size() > 5)
            throw std::invalid_argument("invalid native Tensor binding");
        const auto &source = root.tensor(window).ref();
        uint64_t extent = 1;
        auto step = stride.begin();
        for (auto dimension : shape) {
            if (!dimension || !*step || uint64_t(dimension - 1) > (UINT64_MAX - extent) / *step)
                throw std::invalid_argument("invalid native Tensor shape or stride");
            extent += uint64_t(dimension - 1) * *step++;
        }
        uint64_t capacity = 1;
        for (int dimension = source.ndims - 1; dimension >= 0; --dimension) {
            if (source.strides[dimension] != capacity)
                throw std::invalid_argument("native root window must be contiguous bytes");
            capacity *= source.shapes[dimension];
        }
        const auto width = get_element_size(dtype);
        if (source.dtype != DataType::UINT8 || !source.ndims || !width || offset > capacity ||
            extent > (capacity - offset) / width)
            throw std::invalid_argument("native Tensor exceeds actual window");
        tensors[index].copy(
            simpler::hbg::make_tensor_strided(
                reinterpret_cast<void *>(source.buffer.addr + source.start_offset + offset), shape.begin(),
                stride.begin(), shape.size(), dtype
            )
        );
        windows[index] = window;
        add(index, tag);
    }
    void tensor_ref(uint32_t index, const ChipTaskArgs &root, uint32_t window, TensorArgType tag) {
        if (index >= tensors.size() || window >= uint32_t(root.tensor_count()))
            throw std::invalid_argument("invalid native retained argument");
        tensors[index].copy(root.tensor(window).ref());
        windows[index] = window;
        add(index, tag);
    }
    void add(uint32_t index, TensorArgType tag) {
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
            const auto address = tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype);
            const auto window = windows[i];
            if (window >= uint32_t(root.tensor_count())) throw std::invalid_argument("unbound actual Tensor");
            const auto &base = root.tensor(window).ref();
            word(window);
            const auto start = base.buffer.addr + base.start_offset * get_element_size(base.dtype);
            if (address < start) throw std::invalid_argument("native Tensor precedes bound root");
            word(address - start);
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
}  // namespace dsv41::orchestration
