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
#include "host/memory_allocator.h"

#include <acl/acl.h>
#include <runtime/rt.h>

#include <limits>

#include "runtime_status/error_codes.h"

int MemoryAllocator::alloc_huge_caller(size_t size, void **out) {
    *out = nullptr;
    constexpr size_t page = 2U << 20;
    if (size == 0 || size > std::numeric_limits<size_t>::max() - (page - 1)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    const size_t physical = (size + page - 1) & ~(page - 1);

    int32_t device = -1;
    const int device_rc = aclrtGetDevice(&device);
    if (device_rc != ACL_SUCCESS) return device_rc;
    if (device < 0) return PTO_RUNTIME_ERR_INVALID_STATE;

    auto reservation = begin_reservation(/*caller_owned=*/true);
    if (!reservation.valid()) return PTO_RUNTIME_ERR_INTERNAL;
    void *ptr = nullptr;
    const int rc = rtMalloc(&ptr, physical, RT_MEMORY_HBM | RT_MEMORY_POLICY_HUGE_PAGE_ONLY, 0);
    if (ptr == nullptr) return rc != 0 ? rc : PTO_RUNTIME_ERR_INTERNAL;
    if (!reservation.track(ptr, 0, physical)) return rc != 0 ? rc : PTO_RUNTIME_ERR_INTERNAL;
    *out = ptr;
    if (rc != 0) return rc;
    if (reinterpret_cast<uintptr_t>(ptr) > UINTPTR_MAX - (physical - 1)) return PTO_RUNTIME_ERR_INTERNAL;

    aclrtPtrAttributes attrs{};
    const int attr_rc = aclrtPointerGetAttributes(ptr, &attrs);
    if (attr_rc != ACL_SUCCESS) return attr_rc;
    if (attrs.location.type != ACL_MEM_LOCATION_TYPE_DEVICE || attrs.location.id != static_cast<uint32_t>(device) ||
        attrs.pageSize != page)
        return PTO_RUNTIME_ERR_INTERNAL;
    ptr_size_map_.at(ptr).bytes = size;
    return 0;
}
