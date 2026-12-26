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
#include <stdexcept>
#include <string>

// Child function IDs occupy [0, CHIP_MAX_FUNC_ID).
inline constexpr int CHIP_MAX_FUNC_ID = 2048;
inline constexpr int CHIP_MAX_CHILDREN = CHIP_MAX_FUNC_ID;

// Fitting the signature block alone does not ensure either argument array fits.
inline void validate_chip_signature_counts(size_t count, size_t scalars, size_t max_tensors, size_t max_scalars) {
    if (scalars > max_scalars)
        throw std::invalid_argument(
            "ChipCallable scalar count " + std::to_string(scalars) + " exceeds scalar capacity " +
            std::to_string(max_scalars)
        );
    if (count - scalars > max_tensors)
        throw std::invalid_argument(
            "ChipCallable tensor count " + std::to_string(count - scalars) + " exceeds tensor capacity " +
            std::to_string(max_tensors)
        );
}
