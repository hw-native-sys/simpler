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

#include <cstdint>

inline constexpr const char *SIMPLER_NATIVE_STORAGE_CAPSULE = "simpler.NativeStorage";

// The producer owns the immutable descriptor and a reference for the capsule's
// lifetime. Each retained reference independently pins the full allocation.
// Callbacks must not enter Python, acquire the GIL or reenter the allocator.
struct SimplerNativeStorage {
    uint64_t address;
    uint64_t nbytes;
    uint64_t process_id;
    uint64_t context_generation;
    int device_id;
    void *context;
    void (*retain)(void *) noexcept;
    void (*release)(void *) noexcept;
};
