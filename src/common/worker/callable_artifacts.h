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
#include <cstdint>
#include <vector>

#include "../task_interface/callable.h"

struct RegisteredCallableArtifacts {
    std::vector<std::vector<uint8_t>> ccu_modules;
    std::vector<ArgDirection> signature;

    static RegisteredCallableArtifacts
    capture(const void *raw, size_t size, int max_signature = CHIP_MAX_SIGNATURE_ARGS) {
        validate_chip_callable_buffer(raw, size, max_signature);
        return collect(*static_cast<const ChipCallable *>(raw));
    }

    static RegisteredCallableArtifacts capture_unsized(const void *raw, int max_signature = CHIP_MAX_SIGNATURE_ARGS) {
        const auto *callable = validate_chip_callable_header(raw, max_signature);
        validate_chip_callable_storage(callable, UINT32_MAX);
        return collect(*callable);
    }

private:
    static RegisteredCallableArtifacts collect(const ChipCallable &callable) {
        return {callable.ccu_modules(), {callable.signature(), callable.signature() + callable.sig_count()}};
    }
};
