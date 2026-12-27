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

#include <algorithm>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

#include "arg_direction.h"
#include "tensor_geometry.h"
#include "chip_args_view.h"
#include "program_input.h"

// A user-provided constructor keeps make_shared from zero-filling the unused slots.
template <typename Storage = ChipStorageTaskArgs>
std::shared_ptr<const Storage> snapshot_chip_args(ChipArgsView args) {
    struct Snapshot {
        Storage data;
        explicit Snapshot(ChipArgsView src) { src.copy_to(data); }
    };
    auto owner = std::make_shared<Snapshot>(args);
    return {owner, &owner->data};
}

// Owns only call-value bytes. Admission, execution and retirement belong to the caller.
// Copies retain native storage; no Python object or GIL-dependent destructor is present.
template <typename Storage>
class BasicCallArgumentSnapshot {
public:
    explicit BasicCallArgumentSnapshot(const Storage &args) {
        args_.copy_from(args);
        struct Control {
            uint64_t begin;
            uint64_t end;
            int32_t index;
            bool writes;
        };
        // Check original addresses before private copies hide writable aliases.
        std::vector<Control> controls;
        for (int32_t i = 0; i < args_.tensor_count(); ++i) {
            const auto &tensor = args_.tensor(i);
            if (const auto *error = tensor_transfer_error(tensor.address_space, tensor.transfer))
                throw std::invalid_argument(error);
            if (tensor.direction() == ArgDirection::SCALAR)
                throw std::invalid_argument("argument snapshot requires a tensor direction");
            if (tensor.transfer == TensorTransfer::H2D) {
                if (!program_h2d_range_valid(tensor) || !tensor.is_contiguous() || tensor.start_offset != 0)
                    throw std::invalid_argument("HOST/H2D requires a contiguous in-bounds view with zero start_offset");
                if (tensor.direction() != ArgDirection::OUT && tensor.nbytes() && !tensor.buffer.addr)
                    throw std::invalid_argument("HOST/H2D input has no source");
            }
            if (tensor.address_space != AddressSpace::HOST || tensor.transfer != TensorTransfer::NONE) continue;
            const bool writes = tensor.direction() != ArgDirection::IN;
            has_writable_host_arguments_ |= writes;
            if (tensor.ndims == 0 || tensor.ndims > MAX_TENSOR_DIMS)
                throw std::invalid_argument("HOST control snapshot has invalid rank");
            if (writes && std::find(tensor.shapes, tensor.shapes + tensor.ndims, 0u) != tensor.shapes + tensor.ndims)
                continue;
            const auto element_size = get_element_size(tensor.dtype);
            if (element_size == 0) throw std::invalid_argument("HOST control snapshot has invalid dtype");
            for (uint32_t dim = 0; dim < tensor.ndims; ++dim) {
                if (tensor.shapes[dim] == 0 || tensor.strides[dim] == 0)
                    throw std::invalid_argument("HOST control snapshot requires nonempty positive-stride views");
            }
            const auto offset = tensor_mul_sat(tensor.start_offset, element_size);
            const auto extent = view_extent_bytes(tensor.shapes, tensor.strides, tensor.ndims, tensor.dtype);
            const auto bytes = tensor_add_sat(offset, extent);
            if (bytes == TENSOR_EXTENT_UNREPRESENTABLE || bytes > tensor.buffer.size ||
                bytes > std::numeric_limits<size_t>::max() - sizeof(uint64_t) || tensor.buffer.addr == 0 ||
                tensor.buffer.addr > std::numeric_limits<uintptr_t>::max() - bytes)
                throw std::invalid_argument("HOST control snapshot exceeds backing bounds");
            const Control view{tensor.buffer.addr + offset, tensor.buffer.addr + bytes, i, writes};
            for (const auto &other : controls) {
                if ((writes || other.writes) && view.begin < other.end && other.begin < view.end)
                    throw std::invalid_argument("overlapping HOST/NONE arguments with a writer");
            }
            controls.push_back(view);
        }
        for (const auto &view : controls) {
            if (view.writes) continue;
            auto &tensor = args_.tensor(view.index);
            const auto bytes = view.end - tensor.buffer.addr;
            auto storage = std::make_shared<std::vector<uint64_t>>((bytes + sizeof(uint64_t) - 1) / sizeof(uint64_t));
            std::memcpy(storage->data(), reinterpret_cast<const void *>(tensor.buffer.addr), bytes);
            tensor.buffer.addr = reinterpret_cast<uintptr_t>(storage->data());
            tensor.buffer.size = bytes;
            storage_.push_back(std::move(storage));
        }
    }

    BasicCallArgumentSnapshot(const BasicCallArgumentSnapshot &other) { *this = other; }
    BasicCallArgumentSnapshot &operator=(const BasicCallArgumentSnapshot &other) {
        if (this == &other) return *this;
        auto storage = other.storage_;
        args_.copy_from(other.args_);
        storage_ = std::move(storage);
        has_writable_host_arguments_ = other.has_writable_host_arguments_;
        return *this;
    }

    bool has_writable_host_arguments() const { return has_writable_host_arguments_; }
    const Storage &args() const { return args_; }

private:
    bool has_writable_host_arguments_{false};
    Storage args_;
    std::vector<std::shared_ptr<std::vector<uint64_t>>> storage_;
};

class CallArgumentSnapshot : public BasicCallArgumentSnapshot<ChipStorageTaskArgs> {
public:
    using BasicCallArgumentSnapshot::BasicCallArgumentSnapshot;
};
