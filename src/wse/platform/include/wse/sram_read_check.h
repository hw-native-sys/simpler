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
#include "wse/pe_identity.h"
#include <cstddef>
#include <cstring>

// All mutable state belongs to the executor's per-worker invocation.
namespace wse {
namespace {
// These hooks can run inside noexcept code. Record faults at the load and
// raise at the kernel boundary before reporting a successful Block.
__attribute__((no_sanitize("address", "thread", "undefined"))) static bool
read_allowed(const volatile void *src, size_t bytes) {
    auto *ctx = invocation();
    if (!ctx || !bytes) return true;
    const auto p = reinterpret_cast<uintptr_t>(src);
    if (p >= ctx->end || (p < ctx->first && bytes <= ctx->first - p)) return true;
    const auto &local = ctx->regions[ctx->core];
    if (p >= local.base && p < local.base + local.capacity && bytes <= local.base + local.capacity - p) return true;
    for (uint32_t i = 0; i < ctx->count; ++i) {
        const auto &r = ctx->regions[i];
        if (i != static_cast<uint32_t>(ctx->core) && p < r.runtime_base && (p >= r.base || bytes > r.base - p)) {
            ctx->remote_read = i;
            return false;
        }
    }
    return true;
}
}  // namespace
}  // namespace wse

#define WSE_LOAD_CALLBACK \
    __attribute__((visibility("hidden"), used, no_sanitize("address", "thread", "undefined"))) inline
extern "C" {
#if defined(WSE_OUTLINE_LOADS)
#define WSE_LOAD_SIZE(n) \
    WSE_LOAD_CALLBACK void __asan_load##n##_noabort(void *p) { wse::read_allowed(p, n); }
WSE_LOAD_CALLBACK void __asan_loadN_noabort(void *p, size_t n) { wse::read_allowed(p, n); }
WSE_LOAD_CALLBACK void __asan_handle_no_return() {}

// GCC prefixes even uninstrumented direct calls to the memory builtins.
// An indirect call reaches libc without recursively entering these hooks.
WSE_LOAD_CALLBACK void *__asan_memcpy(void *dst, const void *src, size_t n) {
    auto *volatile copy = &std::memcpy;
    return wse::read_allowed(src, n) ? copy(dst, src, n) : dst;
}
WSE_LOAD_CALLBACK void *__asan_memmove(void *dst, const void *src, size_t n) {
    auto *volatile move = &std::memmove;
    return wse::read_allowed(src, n) ? move(dst, src, n) : dst;
}
WSE_LOAD_CALLBACK void *__asan_memset(void *dst, int value, size_t n) {
    auto *volatile fill = &std::memset;
    return fill(dst, value, n);
}
#else
// Preserve sanitizer diagnostics on explicitly instrumented builds.
#define WSE_FORWARD_READ(name, n)                   \
    void __real_##name(void *);                     \
    WSE_LOAD_CALLBACK void __wrap_##name(void *p) { \
        wse::read_allowed(p, n);                    \
        __real_##name(p);                           \
    }
#if defined(__SANITIZE_THREAD__)
#define WSE_LOAD_SIZE(n) WSE_FORWARD_READ(__tsan_read##n, n)
void __real___tsan_read_range(void *, size_t);
WSE_LOAD_CALLBACK void __wrap___tsan_read_range(void *p, size_t n) {
    wse::read_allowed(p, n);
    __real___tsan_read_range(p, n);
}

#define WSE_ATOMIC_LOAD(bits, type)                                                               \
    type __real___tsan_atomic##bits##_load(const volatile type *, int);                           \
    WSE_LOAD_CALLBACK type __wrap___tsan_atomic##bits##_load(const volatile type *p, int order) { \
        wse::read_allowed(p, sizeof(type));                                                       \
        return __real___tsan_atomic##bits##_load(p, order);                                       \
    }
WSE_ATOMIC_LOAD(8, uint8_t)
WSE_ATOMIC_LOAD(16, uint16_t)
WSE_ATOMIC_LOAD(32, uint32_t)
WSE_ATOMIC_LOAD(64, uint64_t)
WSE_ATOMIC_LOAD(128, __uint128_t)
#undef WSE_ATOMIC_LOAD
#elif defined(__SANITIZE_ADDRESS__)
#define WSE_LOAD_SIZE(n) WSE_FORWARD_READ(__asan_load##n, n)
void __real___asan_loadN(void *, size_t);
WSE_LOAD_CALLBACK void __wrap___asan_loadN(void *p, size_t n) {
    wse::read_allowed(p, n);
    __real___asan_loadN(p, n);
}
#else
#error WSE kernels require load instrumentation
#endif
void *__real_memcpy(void *, const void *, size_t);
void *__real_memmove(void *, const void *, size_t);
WSE_LOAD_CALLBACK void *__wrap_memcpy(void *dst, const void *src, size_t n) {
    return wse::read_allowed(src, n) ? __real_memcpy(dst, src, n) : dst;
}
WSE_LOAD_CALLBACK void *__wrap_memmove(void *dst, const void *src, size_t n) {
    return wse::read_allowed(src, n) ? __real_memmove(dst, src, n) : dst;
}
#endif
WSE_LOAD_SIZE(1)
WSE_LOAD_SIZE(2)
WSE_LOAD_SIZE(4)
WSE_LOAD_SIZE(8)
WSE_LOAD_SIZE(16)
#undef WSE_LOAD_SIZE
#undef WSE_FORWARD_READ
}
#undef WSE_LOAD_CALLBACK
