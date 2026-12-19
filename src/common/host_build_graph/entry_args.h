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
 * Where the `hbg` runtime keeps the arguments its orchestration entry was called
 * with.
 *
 * This header is runtime-internal, and separate from tensor.h for that reason: it
 * reaches the L3+ argument surface in src/common/task_interface/task_args.h, and
 * through it the address-free wire `Tensor` at global scope in buffer.h. A kernel
 * translation unit needs this runtime's `Tensor` but none of that, and gets it from
 * tensor.h, which stays clear of both.
 */

#pragma once

#include "task_interface/arg_direction.h"
#include "task_interface/task_args.h"
#include "tensor.h"

namespace simpler::hbg {

// The host orchestrator and deferred output delivery read the same bound
// tensors. Construct only the occupied entries of the fixed-capacity storage.
struct EntryArgsStorage : TaskArgsTpl<Tensor, uint64_t, CHIP_MAX_TENSOR_ARGS, CHIP_MAX_SCALAR_ARGS> {
    explicit EntryArgsStorage(const ChipStorageTaskArgs &args) {
        for (int32_t i = 0; i < args.tensor_count(); ++i) {
            add_tensor(Tensor::from_boundary(args.tensor(i)));
        }
        for (int32_t i = 0; i < args.scalar_count(); ++i) {
            add_scalar(args.scalar(i));
        }
    }
};

}  // namespace simpler::hbg
