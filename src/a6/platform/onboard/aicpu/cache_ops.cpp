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
#include <cstddef>

#include "aicpu/cache_maintenance.h"

namespace aicpu_cache_maintenance __attribute__((visibility("hidden"))) {

    // The runtime assumes coherent GM. Callers must still order publication and observation.

    void invalidate_range_impl(const void * /* addr */, size_t /* size */) {}

    void invalidate_ranges_impl(const void *const *, size_t, size_t) {}

    void flush_range_impl(const void * /* addr */, size_t /* size */) {}

    void flush_ranges_impl(const void *const *, size_t, size_t) {}

}  // namespace aicpu_cache_maintenance
