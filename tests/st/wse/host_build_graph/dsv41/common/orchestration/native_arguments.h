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
#include <array>
#include <initializer_list>
#include <memory>
#include <vector>

namespace dsv41::orchestration {
class ViewBuilder {
public:
    explicit ViewBuilder(uint32_t count) :
        tensors(count) {}

    template <class Args>
    void tensor(
        uint32_t index, const Args &root, uint32_t window, uint64_t offset, DataType dtype,
        std::initializer_list<uint32_t> shape, std::initializer_list<uint32_t> stride, TensorArgType
    ) {
        if (index >= tensors.size() || window >= uint32_t(root.tensor_count()) || shape.size() != stride.size() ||
            !shape.size() || shape.size() > 5)
            throw std::invalid_argument("invalid orchestration view");
        uint64_t extent = 1;
        auto step = stride.begin();
        for (auto dimension : shape) {
            if (!dimension || !*step || uint64_t(dimension - 1) * *step > UINT64_MAX - extent)
                throw std::invalid_argument("invalid orchestration view shape");
            extent += uint64_t(dimension - 1) * *step++;
        }
        const auto &source = root.tensor(window).ref();
        uint64_t capacity = 1;
        for (int dimension = source.ndims - 1; dimension >= 0; --dimension) {
            if (source.strides[dimension] != capacity)
                throw std::invalid_argument("native root window must be contiguous bytes");
            capacity *= source.shapes[dimension];
        }
        const auto width = get_element_size(dtype);
        if (source.dtype != DataType::UINT8 || !width || offset > capacity || extent > (capacity - offset) / width)
            throw std::invalid_argument("orchestration view exceeds its root window");
        tensors[index] = simpler::hbg::make_tensor_strided(
            reinterpret_cast<void *>(source.buffer.addr + source.start_offset + offset), shape.begin(), stride.begin(),
            shape.size(), dtype
        );
    }

    struct Slot {
        const simpler::hbg::Tensor &tensor;
        const simpler::hbg::Tensor &ref() const { return tensor; }
    };
    Slot tensor(uint32_t index) const {
        if (index >= tensors.size()) throw std::invalid_argument("orchestration view index out of range");
        return Slot{tensors[index]};
    }
    template <class Args>
    void tensor_ref(uint32_t index, const Args &root, uint32_t window, TensorArgType tag) {
        if (index >= tensors.size() || window >= uint32_t(root.tensor_count()))
            throw std::invalid_argument("invalid orchestration retained view");
        tensors[index] = root.tensor(window).ref();
    }

private:
    std::vector<simpler::hbg::Tensor> tensors;
};

// A generated view is an orchestration-local descriptor.  It never becomes a
// ChipTaskArgs and therefore cannot consume another public ABI slot.
struct ViewDesc {
    uint8_t source_kind = 0;  // 0 = physical SRAM window + offset, 1 = passthrough (e.g. GM home)
    uint16_t window = 0;
    uint64_t offset = 0;
    DataType dtype = DataType::UINT8;
    TensorArgType tag = TensorArgType::INPUT;
    uint8_t ndims = 0;
    std::array<uint32_t, 5> shape{};
    std::array<uint32_t, 5> stride{};
};

class RootViewArguments {
public:
    RootViewArguments(
        const ChipTaskArgs &root, std::vector<simpler::hbg::Tensor> tensors, const uint64_t *scalars,
        uint32_t scalar_count
    ) :
        root_(&root),
        descs_(nullptr),
        tensors_(std::move(tensors)),
        scalars_(scalars),
        scalar_count_(scalar_count) {}

    template <class Args>
    RootViewArguments(
        const Args &root, const ViewDesc *descs, uint32_t tensor_count, const uint64_t *scalars, uint32_t scalar_count
    ) :
        root_(&extract_root(root)),
        descs_(descs),
        tensors_(tensor_count),
        scalars_(scalars),
        scalar_count_(scalar_count) {
        init_views(root);
    }

    template <class Args>
    RootViewArguments(
        const Args &root, std::vector<ViewDesc> owned_descs, const uint64_t *scalars, uint32_t scalar_count
    ) :
        root_(&extract_root(root)),
        owned_descs_(std::move(owned_descs)),
        descs_(owned_descs_.data()),
        tensors_(owned_descs_.size()),
        scalars_(scalars),
        scalar_count_(scalar_count) {
        init_views(root);
    }

    struct TensorSlot {
        const simpler::hbg::Tensor &tensor;
        const simpler::hbg::Tensor &ref() const { return tensor; }
    };

    TensorSlot tensor(uint32_t index) const {
        if (index >= tensors_.size()) throw std::invalid_argument("generated native view index out of range");
        return TensorSlot{tensors_[index]};
    }
    const ViewDesc &desc(uint32_t index) const {
        if (!descs_ || index >= tensors_.size())
            throw std::invalid_argument("generated native view descriptor out of range");
        return descs_[index];
    }
    TensorArgType tag(uint32_t index) const { return desc(index).tag; }
    uint32_t tensor_count() const { return static_cast<uint32_t>(tensors_.size()); }
    uint32_t scalar_count() const { return scalar_count_; }
    template <class T>
    T scalar(uint32_t index) const {
        if (index >= scalar_count_) throw std::invalid_argument("generated native scalar index out of range");
        return static_cast<T>(scalars_[index]);
    }
    const ChipTaskArgs &root() const { return *root_; }

private:
    template <class Args>
    void init_views(const Args &root) {
        for (uint32_t index = 0; index < tensors_.size(); ++index) {
            const auto &desc = descs_[index];
            if (desc.window >= uint32_t(root.tensor_count()) || !desc.ndims || desc.ndims > 5)
                throw std::invalid_argument("invalid generated native view descriptor");
            if (desc.source_kind == 1) {
                tensors_[index] = root.tensor(desc.window).ref();
                continue;
            }
            const auto &source = root.tensor(desc.window).ref();
            uint64_t extent = 1;
            for (uint32_t dimension = 0; dimension < desc.ndims; ++dimension) {
                if (!desc.shape[dimension] || !desc.stride[dimension] ||
                    uint64_t(desc.shape[dimension] - 1) * desc.stride[dimension] > UINT64_MAX - extent)
                    throw std::invalid_argument("invalid generated native view shape");
                extent += uint64_t(desc.shape[dimension] - 1) * desc.stride[dimension];
            }
            uint64_t capacity = 1;
            for (int dimension = source.ndims - 1; dimension >= 0; --dimension) {
                if (source.strides[dimension] != capacity)
                    throw std::invalid_argument("native root window must be contiguous bytes");
                capacity *= source.shapes[dimension];
            }
            const auto width = get_element_size(desc.dtype);
            if (source.dtype != DataType::UINT8 || !width || desc.offset > capacity ||
                extent > (capacity - desc.offset) / width)
                throw std::invalid_argument("generated native view exceeds its root window");
            tensors_[index] = simpler::hbg::make_tensor_strided(
                reinterpret_cast<void *>(source.buffer.addr + source.start_offset + desc.offset), desc.shape.data(),
                desc.stride.data(), desc.ndims, desc.dtype
            );
        }
    }

    static const ChipTaskArgs &extract_root(const ChipTaskArgs &root) { return root; }
    static const ChipTaskArgs &extract_root(const RootViewArguments &views) { return views.root(); }

    const ChipTaskArgs *root_;
    std::vector<ViewDesc> owned_descs_;
    const ViewDesc *descs_;
    std::vector<simpler::hbg::Tensor> tensors_;
    const uint64_t *scalars_;
    uint32_t scalar_count_;
};

using RootView = RootViewArguments;
using RootViewPtr = std::unique_ptr<RootViewArguments>;
}  // namespace dsv41::orchestration
