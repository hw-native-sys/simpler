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
#include <cstdint>

#include "aicpu/cache_maintenance.h"

namespace aicpu_cache_maintenance __attribute__((visibility("hidden"))) {

#if defined(__aarch64__)

    template <typename Op>
    static inline void for_each_cache_line(const void *addr, size_t size, Op op) {
        const size_t kCacheLineSize = 64;
        uintptr_t start = reinterpret_cast<uintptr_t>(addr) & ~(kCacheLineSize - 1);
        uintptr_t end = (reinterpret_cast<uintptr_t>(addr) + size + kCacheLineSize - 1) & ~(kCacheLineSize - 1);
        for (uintptr_t p = start; p < end; p += kCacheLineSize) {
            op(p);
        }
    }

    static inline void clean_invalidate_cache_lines(const void *addr, size_t size) {
        for_each_cache_line(addr, size, [](uintptr_t p) {
            __asm__ __volatile__("dc civac, %0" ::"r"(p) : "memory");
        });
    }

    static inline void clean_cache_lines(const void *addr, size_t size) {
        for_each_cache_line(addr, size, [](uintptr_t p) {
            __asm__ __volatile__("dc cvac, %0" ::"r"(p) : "memory");
        });
    }

    static inline void complete_writeback() {
        __asm__ __volatile__("dsb sy" ::: "memory");
        __asm__ __volatile__("isb" ::: "memory");
    }

    void invalidate_range_impl(const void *addr, size_t size) {
        if (addr == nullptr || size == 0) return;
        clean_invalidate_cache_lines(addr, size);
        complete_writeback();
    }

    void invalidate_ranges_impl(const void *const *ranges, size_t count, size_t bytes_per_range) {
        if (ranges == nullptr || count == 0 || bytes_per_range == 0) return;
        bool maintained = false;
        for (size_t i = 0; i < count; ++i) {
            if (ranges[i] == nullptr) continue;
            clean_invalidate_cache_lines(ranges[i], bytes_per_range);
            maintained = true;
        }
        if (maintained) complete_writeback();
    }

    void flush_range_impl(const void *addr, size_t size) {
        if (addr == nullptr || size == 0) return;
        clean_cache_lines(addr, size);
        complete_writeback();
    }

    void flush_ranges_impl(const void *const *ranges, size_t count, size_t bytes_per_range) {
        if (ranges == nullptr || count == 0 || bytes_per_range == 0) return;
        bool maintained = false;
        for (size_t i = 0; i < count; ++i) {
            if (ranges[i] == nullptr) continue;
            clean_cache_lines(ranges[i], bytes_per_range);
            maintained = true;
        }
        if (maintained) complete_writeback();
    }

#else

    // host_build_graph runs orchestration on the host CPU, which reaches device
    // memory only through driver H2D DMA (cache-coherent on x86). The manual
    // AICPU-side cache maintenance the aarch64 path performs has no host-side
    // referent here, so both operations are inert.
    void invalidate_range_impl(const void * /* addr */, size_t /* size */) {}

    void invalidate_ranges_impl(const void *const *, size_t, size_t) {}

    void flush_range_impl(const void * /* addr */, size_t /* size */) {}

    void flush_ranges_impl(const void *const *, size_t, size_t) {}

#endif

}  // namespace aicpu_cache_maintenance
