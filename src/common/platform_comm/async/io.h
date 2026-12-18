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

#include <stdint.h>

namespace simpler::comm::async {

// Compile-time device access used by poll. AICPU supplies atomic loads and an
// AArch64 barrier. AICore supplies its own GM read, DCCI, and pipe barrier.
// The methods are not virtual and are not function pointers.
//
//   uint8_t load_u8(uint64_t addr);
//   bool compare_exchange_u64(uint64_t addr, uint64_t expected, uint64_t desired);
//   uint32_t load_u32(uint64_t addr);
//   uint64_t load_u64(uint64_t addr);
//   void store_u32(uint64_t addr, uint32_t value);
//   void store_u64(uint64_t addr, uint64_t value);
// store_u32 and store_u64 return only after that store is ordered before a later load.
//   void acquire();
//   void release();
//   void device_barrier();

struct HostAtomicIo {
    uint8_t load_u8(uint64_t addr) const {
        auto *pointer = reinterpret_cast<volatile uint8_t *>(static_cast<uintptr_t>(addr));
        return __atomic_load_n(pointer, __ATOMIC_ACQUIRE);
    }

    bool compare_exchange_u64(uint64_t addr, uint64_t expected, uint64_t desired) const {
        auto *pointer = reinterpret_cast<volatile uint64_t *>(static_cast<uintptr_t>(addr));
        return __atomic_compare_exchange_n(pointer, &expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }

    uint32_t load_u32(uint64_t addr) const {
        auto *pointer = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(addr));
        return __atomic_load_n(pointer, __ATOMIC_ACQUIRE);
    }

    uint64_t load_u64(uint64_t addr) const {
        auto *pointer = reinterpret_cast<volatile uint64_t *>(static_cast<uintptr_t>(addr));
        return __atomic_load_n(pointer, __ATOMIC_ACQUIRE);
    }

    void store_u32(uint64_t addr, uint32_t value) const {
        auto *pointer = reinterpret_cast<volatile uint32_t *>(static_cast<uintptr_t>(addr));
        __atomic_store_n(pointer, value, __ATOMIC_RELEASE);
        device_barrier();
    }

    void store_u64(uint64_t addr, uint64_t value) const {
        auto *pointer = reinterpret_cast<volatile uint64_t *>(static_cast<uintptr_t>(addr));
        __atomic_store_n(pointer, value, __ATOMIC_RELEASE);
        device_barrier();
    }

    void acquire() const { __atomic_thread_fence(__ATOMIC_ACQUIRE); }
    void release() const { __atomic_thread_fence(__ATOMIC_RELEASE); }

    void device_barrier() const {
#if defined(__aarch64__)
        __asm__ __volatile__("dsb sy" ::: "memory");
#else
        __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
    }
};

}  // namespace simpler::comm::async
