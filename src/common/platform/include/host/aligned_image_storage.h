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
#include <memory>
#include <new>
#include "../../../worker/runtime_c_api.h"
#include "acl_error_names.h"

struct AlignedImageStorage {
    std::unique_ptr<std::byte[]> storage;
    size_t capacity{0};
    // Optional DMA-pinned host block managed explicitly by the runner on a valid
    // device context (never freed in ~AlignedImageStorage, and abandoned on
    // unproven completion).
    void *pinned_storage{nullptr};
    size_t pinned_capacity{0};

    bool is_pinned() const { return pinned_storage != nullptr; }

    int acquire(size_t bytes, size_t alignment, void **out) {
        if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *out = nullptr;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        if (pinned_storage != nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
        const size_t needed = bytes + alignment - 1;
        if (capacity < needed) {
            std::unique_ptr<std::byte[]> next(new (std::nothrow) std::byte[needed]);
            if (!next) return PTO_RUNTIME_ERR_INTERNAL;
            storage = std::move(next);
            capacity = needed;
        }
        const auto raw = reinterpret_cast<uintptr_t>(storage.get());
        *out = reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
        return 0;
    }

    int view_pinned(size_t bytes, size_t alignment, void **out) const {
        if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *out = nullptr;
        if (pinned_storage == nullptr || bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 ||
            bytes > SIZE_MAX - (alignment - 1) || pinned_capacity < bytes + alignment - 1)
            return PTO_RUNTIME_ERR_INVALID_STATE;
        const auto raw = reinterpret_cast<uintptr_t>(pinned_storage);
        *out = reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
        return 0;
    }

    template <typename AllocPinned, typename FreePinned>
    int acquire_pinned(size_t bytes, size_t alignment, AllocPinned alloc_pinned, FreePinned free_pinned, void **out) {
        if (out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        *out = nullptr;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        const size_t needed = bytes + alignment - 1;
        if (pinned_storage != nullptr) {
            if (pinned_capacity >= needed) return view_pinned(bytes, alignment, out);
            // Refuse overwriting a live pinned allocation; caller must release or detach first.
            return PTO_RUNTIME_ERR_INVALID_STATE;
        }
        void *next = nullptr;
        const int rc = alloc_pinned(&next, needed);
        if (rc != 0 || next == nullptr) {
            if (next != nullptr) {
                // On a device-reset fault, stop immediately without calling
                // `free_pinned(next)` and retain the pointer for fatal abandon
                // while preserving the original reset status.
                if (acl_error_requires_device_reset(rc)) {
                    storage.reset();
                    capacity = 0;
                    pinned_storage = next;
                    pinned_capacity = 0;
                    return rc;
                }
                const int free_rc = free_pinned(next);
                if (free_rc != 0) {
                    storage.reset();
                    capacity = 0;
                    pinned_storage = next;
                    pinned_capacity = 0;
                    return free_rc;
                }
            }
            return rc != 0 ? rc : PTO_RUNTIME_ERR_INTERNAL;
        }
        storage.reset();
        capacity = 0;
        pinned_storage = next;
        pinned_capacity = needed;
        return view_pinned(bytes, alignment, out);
    }

    template <typename FreePinned>
    int release_pinned(FreePinned free_pinned) {
        if (pinned_storage == nullptr) return 0;
        const int rc = free_pinned(pinned_storage);
        if (rc == 0) {
            pinned_storage = nullptr;
            pinned_capacity = 0;
        }
        return rc;
    }

    void abandon_pinned() noexcept {
        pinned_storage = nullptr;
        pinned_capacity = 0;
    }

    bool holds_region(const void *source, size_t bytes) const {
        const void *backing = pinned_storage != nullptr ? pinned_storage : static_cast<const void *>(storage.get());
        const size_t cap = pinned_storage != nullptr ? pinned_capacity : capacity;
        if (backing == nullptr || source == nullptr || bytes == 0) return false;
        const auto raw = reinterpret_cast<uintptr_t>(backing);
        const auto base = reinterpret_cast<uintptr_t>(source);
        return base >= raw && base - raw <= cap && bytes <= cap - (base - raw);
    }
};
