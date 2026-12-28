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
#include <utility>

#include "task_interface/program_input.h"
#include "utils/retained_temp_bump.h"

// Small H2D arguments occupy two bands in device order: IN then INOUT.
// Each band preserves argument order, including inputs whose producer is pending.
class ProgramInputLayout {
public:
    struct Cursor {
        size_t input{0};
        size_t inout{0};

        size_t take(ArgDirection direction, size_t bytes) {
            auto &offset = direction == ArgDirection::IN ? input : inout;
            return std::exchange(offset, offset + RetainedTempBump::align_up(bytes));
        }
    };

    // A band-relative offset. IN offsets are final even before all arguments
    // are known. The cursor places INOUT after the complete IN band.
    std::optional<size_t> add(ArgDirection direction, size_t bytes) {
        if (!bytes || bytes > kProgramInputMaxTensorBytes ||
            (direction != ArgDirection::IN && direction != ArgDirection::INOUT))
            return std::nullopt;
        ++count;
        payload += bytes;
        return sizes_.take(direction, bytes);
    }

    Cursor cursor() const { return {0, sizes_.input}; }
    size_t span() const { return sizes_.input + sizes_.inout; }
    bool fits_shared() const { return span() <= kProgramInputMaxSpanBytes; }
    // A single private copy has no next tensor to align.
    size_t allocation_bytes() const { return count == 1 ? payload : span(); }

    size_t payload{0};
    size_t count{0};

private:
    Cursor sizes_;
};
