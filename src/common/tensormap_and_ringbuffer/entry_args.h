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
/**
 * Where the `tmr` runtime keeps the arguments its orchestration entry was called
 * with.
 *
 * This header is runtime-internal and separate from tensor.h. It reaches only
 * this runtime's `Tensor` and the capacity constants, never the L3+ argument
 * surface in src/common/task_interface/task_args.h and so never the address-free
 * wire `Tensor` that buffer.h declares at global scope. A kernel translation
 * unit needs this runtime's `Tensor` but none of that, and gets it from
 * tensor.h, which stays clear of both.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include "task_interface/arg_direction.h"
#include "tensor.h"

namespace simpler::tmr {

/**
 * Entry arguments as this runtime's device descriptor carries them.
 *
 * `Runtime::set_orch_args` adopts the boundary ChipStorageTaskArgs into this
 * once, on the host, before orchestration runs; from there inward nothing holds
 * a bare ChipTensor.
 *
 * Simulation keeps the fixed layout. Onboard preparation snapshots the
 * occupied tensor and scalar ranges separately, then encodes boundary
 * descriptors and scalar values in the launch packet.
 */
struct alignas(64) EntryArgsStorage {
    uint64_t scalars_[CHIP_MAX_SCALAR_ARGS];
    int32_t tensor_count_{0};
    int32_t scalar_count_{0};
    alignas(64) Tensor tensors_[CHIP_MAX_TENSOR_ARGS];

    void add_tensor(const Tensor &t) {
        if (scalar_count_ > 0) throw std::logic_error("TaskArgs: cannot add tensor after scalar");
        if (static_cast<size_t>(tensor_count_) >= CHIP_MAX_TENSOR_ARGS) {
            throw std::out_of_range("TaskArgs: tensor capacity exceeded");
        }
        tensors_[tensor_count_++] = t;
    }

    void add_scalar(uint64_t s) {
        if (static_cast<size_t>(scalar_count_) >= CHIP_MAX_SCALAR_ARGS) {
            throw std::out_of_range("TaskArgs: scalar capacity exceeded");
        }
        scalars_[scalar_count_++] = s;
    }

    const Tensor &tensor(int32_t i) const { return tensors_[i]; }
    uint64_t scalar(int32_t i) const { return scalars_[i]; }

    int32_t tensor_count() const { return tensor_count_; }
    int32_t scalar_count() const { return scalar_count_; }

    void clear() {
        tensor_count_ = 0;
        scalar_count_ = 0;
    }
};

static_assert(
    std::is_standard_layout_v<EntryArgsStorage> && std::is_trivially_copyable_v<EntryArgsStorage>,
    "EntryArgsStorage must retain a fixed, trivially copyable layout"
);
static_assert(alignof(Tensor) == 64 && offsetof(EntryArgsStorage, tensors_) % 64 == 0);
static_assert(
    offsetof(EntryArgsStorage, tensors_) + CHIP_MAX_TENSOR_ARGS * sizeof(Tensor) == sizeof(EntryArgsStorage),
    "tensors_ must end the resident entry storage"
);

}  // namespace simpler::tmr
