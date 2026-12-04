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

#include <cstddef>

#include "task_args.h"
#include "utils/retained_temp_bump.h"

inline size_t packed_tensor_staging_bytes(const ChipTensor &tensor) {
    if (tensor.transfer != TensorTransfer::H2D) return 0;
    return RetainedTempBump::align_up(static_cast<size_t>(tensor.nbytes()));
}

/**
 * How many bytes of retained temporary buffer one run's device arguments need.
 *
 * This is one half of a pair that must not drift: a bind sizes the buffer with
 * this function and then slices it in its own argument loop, so the two have to
 * agree on which tensors take a slice and how much each consumes. A tensor
 * counted here but not sliced there — or the reverse — shifts every later slice
 * off the offsets this size was computed from, and nothing detects it until a
 * kernel reads the wrong bytes. It lives here, in one copy shared by both
 * runtimes and both architectures, precisely because that failure is silent.
 *
 * Precondition: validate_program_tensor_transfers returned 0 for this call. Thus HOST
 * transfers are contiguous H2D with zero start_offset. HOST/NONE and DEVICE/NONE
 * have no device staging slice in this sizing pass or the bind allocation loop.
 *
 * The predicate: only a nonempty HOST/H2D tensor takes
 * one, rounded up to the bump's slice alignment — including a pure `OUT`
 * tensor, which needs the device buffer but no H2D copy-in, so this is not the
 * same set as the tensors `bind.args` reports as `h2d=`.
 *
 * Separate from `utils/retained_temp_bump.h` so that header stays free of
 * task_interface types; it needs only <cstddef>, and its unit test compiles
 * without the task_interface include path this header requires.
 */
inline size_t packed_temp_bytes(const ChipStorageTaskArgs *orch_args) {
    size_t required = 0;
    for (int i = 0; i < orch_args->tensor_count(); i++) {
        required += packed_tensor_staging_bytes(orch_args->tensor(i));
    }
    return required;
}

inline bool is_read_only_staging_arg(const ArgDirection *signature, size_t count, size_t index) {
    return signature != nullptr && index < count && signature[index] == ArgDirection::IN;
}

struct HostStagingPlan {
    size_t execution_input_bytes{0};
    size_t retained_bytes{0};
};

// Split only mixed calls. A call without outputs already has no deferred
// readback to hold its input staging.
inline HostStagingPlan plan_host_staging(
    const ChipStorageTaskArgs *args, const ArgDirection *signature, size_t signature_count, bool allow_split
) {
    if (!allow_split) return {0, packed_temp_bytes(args)};
    HostStagingPlan plan;
    for (int i = 0; i < args->tensor_count(); ++i) {
        const size_t bytes = packed_tensor_staging_bytes(args->tensor(i));
        if (is_read_only_staging_arg(signature, signature_count, i)) {
            plan.execution_input_bytes += bytes;
        } else {
            plan.retained_bytes += bytes;
        }
    }
    if (plan.retained_bytes == 0) return {0, plan.execution_input_bytes};
    return plan;
}
