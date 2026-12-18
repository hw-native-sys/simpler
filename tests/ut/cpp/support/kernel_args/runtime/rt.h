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
// Minimal RTS declarations for CPU-only host tests.
#pragma once

#include <cstddef>
#include <cstdint>

struct rtHostInputInfo_t {
    uint32_t addrOffset;
    uint32_t dataOffset;
};
using rtStream_t = void *;
using rtError_t = int32_t;
constexpr rtError_t RT_ERROR_NONE = 0;
constexpr uint32_t RT_MEMORY_HBM = 0x2U;
constexpr uint32_t RT_MEMORY_POLICY_HUGE_PAGE_ONLY = 0x800U;
enum rtMemcpyKind_t { RT_MEMCPY_HOST_TO_DEVICE = 1, RT_MEMCPY_DEVICE_TO_DEVICE = 3 };

extern "C" {
rtError_t rtMalloc(void **ptr, uint64_t bytes, uint32_t type, uint16_t module_id);
rtError_t rtFree(void *ptr);
rtError_t rtMallocHost(void **ptr, uint64_t bytes, uint16_t module_id);
rtError_t rtFreeHost(void *ptr);
rtError_t rtMemset(void *ptr, size_t capacity, int32_t value, size_t bytes);
rtError_t
rtMemcpyAsync(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind, rtStream_t stream);
rtError_t rtMemcpy(void *dst, uint64_t capacity, const void *src, uint64_t bytes, rtMemcpyKind_t kind);
rtError_t rtStreamQuery(rtStream_t stream);
}
