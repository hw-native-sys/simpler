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

#include <optional>
#include <stdexcept>
#include "task_args.h"

// Borrowed only until submission takes its snapshot. The host can have
// Workers with different fixed tensor capacities in the same process.
struct ChipArgsView {
    template <size_t T, size_t S>
    ChipArgsView(const TaskArgsTpl<ChipTensor, uint64_t, T, S> &args) :
        tensors(args.tensor_data()),
        scalars(args.scalar_data()),
        nt(args.tensor_count()),
        ns(args.scalar_count()) {
        if (static_cast<size_t>(nt) > T || static_cast<size_t>(ns) > S)
            throw std::invalid_argument("chip argument count exceeds source storage");
    }

    template <size_t T, size_t S>
    void copy_to(TaskArgsTpl<ChipTensor, uint64_t, T, S> &dst) const {
        dst.copy_from(tensors, nt, scalars, ns);
    }

    const ChipTensor *tensors;
    const uint64_t *scalars;
    int32_t nt, ns;
    // Only local Program mailboxes supply a plan. -1 selects the compact
    // parent snapshot even if no shared mapping could be allocated.
    std::optional<int32_t> input_pack_offset;
};
