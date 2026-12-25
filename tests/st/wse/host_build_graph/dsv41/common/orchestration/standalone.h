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

#include "native_arguments.h"

namespace dsv41::orchestration {
inline uint64_t packed_scalar(const ChipTaskArgs &root, unsigned first, unsigned index, unsigned width) {
    const unsigned slot = first + index * width / 64, shift = index * width % 64;
    if (slot >= unsigned(root.scalar_count()) || (shift + width > 64 && slot + 1 >= unsigned(root.scalar_count())))
        throw std::invalid_argument("truncated packed Root scalar");
    auto word = root.scalar<uint64_t>(slot) >> shift;
    if (shift + width > 64) word |= root.scalar<uint64_t>(slot + 1) << (64 - shift);
    return word & ((uint64_t{1} << width) - 1);
}

inline Tensor data_view(const Tensor &tensor, uint64_t offset, DataType dtype, std::initializer_list<uint32_t> shape) {
    const unsigned width = get_element_size(dtype);
    uint64_t bytes = width;
    for (unsigned n : shape)
        bytes *= n;
    const auto address = tensor.buffer.addr + tensor.start_offset * get_element_size(tensor.dtype) + offset;
    if (!tensor.is_device_memory() || !tensor.is_contiguous || offset > tensor.nbytes() ||
        bytes > tensor.nbytes() - offset || address % width)
        throw std::invalid_argument("standalone Root field exceeds its data operand");
    return simpler::hbg::make_tensor_external(
        reinterpret_cast<void *>(address), shape.begin(), shape.size(), dtype, true, tensor.version,
        tensor.address_space
    );
}

inline Tensor frame_bytes(const Tensor &frame, unsigned begin, unsigned length) {
    if (frame.dtype != DataType::UINT8 || frame.ndims != 1 || !frame.is_contiguous || !frame.is_device_memory() ||
        begin > frame.nbytes() || length > frame.nbytes() - begin)
        throw std::invalid_argument("standalone Root field exceeds its byte frame");
    return frame.slice(0, begin, begin + length, 1, true);
}

class RootInputs {
public:
    RootInputs(const ChipTaskArgs &root, unsigned frames, unsigned first_repeat, unsigned repeats) :
        root_(root),
        frames_(frames),
        next_(frames),
        repeat_word_(first_repeat),
        repeats_(repeats) {
        if (frames > unsigned(root.tensor_count()) || first_repeat + (repeats + 3) / 4 != unsigned(root.scalar_count()))
            throw std::invalid_argument("invalid standalone Root input signature");
    }

    const Tensor &next() {
        const auto index = consumed_++;
        if (!repeats_ && unsigned(root_.tensor_count()) == frames_ + 1) {
            next_ = frames_ + 1;
            return root_.tensor(frames_).ref();
        }
        if (repeat_ < repeats_) {
            const auto word = packed_scalar(root_, repeat_word_, repeat_, 16);
            if ((word & 255) == index) {
                const unsigned slot = frames_ + (word >> 8);
                if (slot >= next_) throw std::invalid_argument("standalone Root repeats an unknown Input");
                ++repeat_;
                return root_.tensor(slot).ref();
            }
        }
        if (next_ >= unsigned(root_.tensor_count())) throw std::invalid_argument("missing standalone Root input");
        return root_.tensor(next_++).ref();
    }

    void finish() const {
        if (next_ != unsigned(root_.tensor_count()) || repeat_ != repeats_)
            throw std::invalid_argument("extra standalone Root inputs");
    }

private:
    const ChipTaskArgs &root_;
    unsigned frames_, next_, repeat_word_, repeats_, repeat_ = 0, consumed_ = 0;
};
}  // namespace dsv41::orchestration
