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

#include <memory>
#include <optional>
#include "task_interface/call_argument_snapshot.h"

// The lane inspects only the occupied descriptors. Native preparation retains
// the same owner and passes the exact fixed-layout POD to the selected runtime.
struct ChipRunArgs {
    template <typename Storage>
    static ChipRunArgs capture(ChipArgsView args) {
        auto owner = snapshot_chip_args<Storage>(args);
        return {owner, owner->tensor_data(), owner->tensor_count(), sizeof(Storage), args.input_pack_offset};
    }

    std::shared_ptr<const void> storage;
    const ChipTensor *tensors;
    int32_t count;
    uint32_t storage_bytes;
    std::optional<int32_t> input_pack_offset{};
};
