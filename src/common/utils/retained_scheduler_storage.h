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
#include <functional>
#include <memory>
#include <new>
#include <utility>

// A device-only prefix stores the proof for rows in [rows_begin, rows_end).
// Offsets are relative to the scheduler base. Equal offsets mean an ordinary
// image with no assembled rows. The host uploads only outside the interval.
struct SchedulerStorageResidency {
    size_t record_bytes;
    size_t rows_begin;
    size_t rows_end;
    void *address{nullptr};
};

/**
 * One pipeline slot's retained pair of blocks for device-side scheduler state:
 * the device block the scheduler reads and the host block a bind builds that
 * state in before the single H2D that ships it.
 *
 * A request can reuse the retained allocation when its capacity, alignment
 * and protected row interval cover the new image.
 *
 * The host prepares the uploaded regions. An optional, aligned device prefix
 * is zeroed on fresh allocation. The device alone updates it thereafter.
 *
 * Both sides hold two addresses that are equal only when the allocator returns
 * an already-aligned block: the raw allocation, which is what a free takes, and
 * the aligned base inside it, which is what a caller is handed and what has
 * `bytes` behind it.
 *
 * Failure rules:
 *
 *   - growth prepares the host side first, the side that can fail without
 *     touching the device, so a host failure leaves the device plan as the last
 *     successful acquire left it;
 *   - a failed device allocation keeps the previous device block, its capacity
 *     and the aligned base already handed out;
 *   - the replacement is recorded before the predecessor is released, so no
 *     window has the slot naming a block that is already gone;
 *   - a release that fails leaves that one block in `held_after_failed_release`
 *     and the slot refuses every later growth, which bounds the slot at its
 *     current block plus that one and keeps the record from being overwritten.
 *     The failed block keeps whatever owner the caller's allocator gives it.
 *
 * Reports failure by return value and logs nothing: this header is included by
 * translation units that do not share one logging backend, and the caller has
 * the slot index its message needs.
 *
 * The device allocate and free are supplied per call, so this class has no
 * platform dependency and every failure path above is reachable in a test.
 * `device_alloc(bytes)` returns the raw block or nullptr; `device_free(ptr)`
 * takes a raw block and returns 0 on success.
 */
class RetainedSchedulerStorage {
public:
    enum class Status : uint32_t {
        Ok = 0,
        // Zero length, a non-power-of-two alignment, or a length whose
        // alignment padding would overflow.
        InvalidRequest = 1,
        HostUnavailable = 2,
        // The device block could not be replaced. The previous one, if any, is
        // still recorded and still the one handed out.
        DeviceUnavailable = 3,
        // A previous release failed and that block is still held, so this slot
        // grows no further.
        GrowthRefused = 4,
    };

    using ClearPrefix = std::function<int(void *, size_t)>;

    RetainedSchedulerStorage() = default;
    RetainedSchedulerStorage(const RetainedSchedulerStorage &) = delete;
    RetainedSchedulerStorage &operator=(const RetainedSchedulerStorage &) = delete;

    /**
     * Hand out both aligned bases, growing either side only if it is too small
     * or wrongly aligned for this request.
     */
    template <class DeviceAlloc, class DeviceFree>
    Status acquire(
        size_t bytes, size_t alignment, DeviceAlloc device_alloc, DeviceFree device_free, void **device_out,
        void **host_out, SchedulerStorageResidency *residency = nullptr, const ClearPrefix &clear = {}
    ) {
        if (residency != nullptr) residency->address = nullptr;
        if (device_out != nullptr) *device_out = nullptr;
        if (host_out != nullptr) *host_out = nullptr;
        if (device_out == nullptr || host_out == nullptr || bytes == 0 || alignment == 0 ||
            (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1)) {
            return Status::InvalidRequest;
        }
        const size_t raw_bytes = bytes + alignment - 1;

        if (!fits(host_addr_, host_capacity_, bytes, alignment)) {
            std::unique_ptr<std::byte[]> storage(new (std::nothrow) std::byte[raw_bytes]);
            if (storage == nullptr) return Status::HostUnavailable;
            host_addr_ = align_up(storage.get(), alignment);
            host_storage_ = std::move(storage);
            host_capacity_ = bytes;
        }

        const auto status = acquire_device(bytes, alignment, device_alloc, device_free, device_out, residency, clear);
        if (status == Status::Ok) *host_out = host_addr_;
        return status;
    }

    bool covers_device(size_t bytes, size_t alignment, const SchedulerStorageResidency *residency = nullptr) const {
        if (!bytes || !alignment || (alignment & (alignment - 1)) ||
            !fits(device_addr_, device_capacity_, bytes, alignment))
            return false;
        if (!residency) return record_bytes_ == 0;
        if (record_bytes_ != residency->record_bytes) return false;
        if (residency->rows_begin == residency->rows_end) return rows_begin_ == rows_end_ || bytes <= rows_begin_;
        // A prepared upload may execute even if its subsequent AICPU launch
        // fails. Every upload sharing this generation must spare its row span.
        return rows_begin_ == residency->rows_begin && rows_end_ == residency->rows_end;
    }

    // Onboard binds build their initialization data in slot-local host memory.
    template <class DeviceAlloc, class DeviceFree>
    Status acquire_device(
        size_t bytes, size_t alignment, DeviceAlloc device_alloc, DeviceFree device_free, void **device_out,
        SchedulerStorageResidency *residency = nullptr, const ClearPrefix &clear = {}
    ) {
        if (residency) residency->address = nullptr;
        if (device_out == nullptr) return Status::InvalidRequest;
        *device_out = nullptr;
        if (bytes == 0 || alignment == 0 || (alignment & (alignment - 1)) != 0 || bytes > SIZE_MAX - (alignment - 1))
            return Status::InvalidRequest;
        const size_t padded_bytes = bytes + alignment - 1;
        const size_t prefix = residency ? residency->record_bytes : 0;
        if (residency && (!clear || !prefix || prefix % alignment != 0 || prefix > SIZE_MAX - padded_bytes ||
                          residency->rows_begin > residency->rows_end || residency->rows_end > bytes))
            return Status::InvalidRequest;
        if (!covers_device(bytes, alignment, residency)) {
            if (failed_release_ != nullptr) return Status::GrowthRefused;
            void *allocation = device_alloc(padded_bytes + prefix);
            if (allocation == nullptr) return Status::DeviceUnavailable;
            auto *base = static_cast<std::byte *>(align_up(allocation, alignment));
            if (prefix && clear(base, prefix) != 0) {
                if (device_free(allocation) != 0) failed_release_ = allocation;
                return Status::DeviceUnavailable;
            }
            void *previous = device_allocation_;
            device_allocation_ = allocation;
            device_addr_ = base + prefix;
            device_capacity_ = bytes;
            record_bytes_ = prefix;
            rows_begin_ = residency ? residency->rows_begin : 0;
            rows_end_ = residency ? residency->rows_end : 0;
            if (previous != nullptr && device_free(previous) != 0) {
                failed_release_ = previous;
            }
        }

        *device_out = device_addr_;
        if (residency) residency->address = static_cast<std::byte *>(device_addr_) - prefix;
        return Status::Ok;
    }

    /**
     * Release both device blocks this slot holds and forget the pair.
     *
     * Every block is attempted, so one failure cannot strand the other, and the
     * first failing code is returned. The entry is cleared either way: a failed
     * free leaves the address with the caller's allocator, and clearing here is
     * what makes a second release a no-op rather than a second free.
     */
    template <class DeviceFree>
    int release(DeviceFree device_free) {
        int first_error = 0;
        for (void *allocation : {device_allocation_, failed_release_}) {
            if (allocation == nullptr) continue;
            const int rc = device_free(allocation);
            if (rc != 0 && first_error == 0) first_error = rc;
        }
        forget();
        return first_error;
    }

    // Fallible owner cleanup: keep every failed address and its host source
    // for a later retry. Successful frees are never attempted twice.
    template <class DeviceFree>
    int release_preserving_failure(DeviceFree device_free) {
        int first_error = 0;
        for (void **allocation : {&device_allocation_, &failed_release_}) {
            if (*allocation == nullptr) continue;
            const int rc = device_free(*allocation);
            if (rc == 0) {
                *allocation = nullptr;
            } else if (first_error == 0) {
                first_error = rc;
            }
        }
        if (device_allocation_ == nullptr) {
            device_addr_ = nullptr;
            device_capacity_ = 0;
        }
        if (first_error == 0) forget();
        return first_error;
    }

    /** Forget the pair without any device call, after a force reset. */
    void abandon() { forget(); }

    /** The aligned base handed out, not the allocation it sits in. */
    void *device_addr() const { return device_addr_; }
    void *host_addr() const { return host_addr_; }
    size_t device_capacity() const { return device_capacity_; }
    size_t device_bytes() const { return device_addr_ ? device_capacity_ + record_bytes_ : 0; }
    size_t host_capacity() const { return host_capacity_; }
    /**
     * The raw allocation whose release failed, or null. Refuses growth while
     * set, and is a block a free takes rather than a base anything reads.
     */
    void *held_after_failed_release() const { return failed_release_; }

private:
    static void *align_up(void *p, size_t alignment) {
        const uintptr_t raw = reinterpret_cast<uintptr_t>(p);
        return reinterpret_cast<void *>((raw + alignment - 1) & ~static_cast<uintptr_t>(alignment - 1));
    }

    static bool fits(const void *addr, size_t capacity, size_t bytes, size_t alignment) {
        return addr != nullptr && capacity >= bytes && reinterpret_cast<uintptr_t>(addr) % alignment == 0;
    }

    void forget() {
        device_allocation_ = nullptr;
        device_addr_ = nullptr;
        device_capacity_ = 0;
        failed_release_ = nullptr;
        host_storage_.reset();
        host_addr_ = nullptr;
        host_capacity_ = 0;
    }

    void *device_allocation_{nullptr};
    void *device_addr_{nullptr};
    size_t device_capacity_{0};
    size_t record_bytes_{0};
    size_t rows_begin_{0};
    size_t rows_end_{0};
    void *failed_release_{nullptr};
    std::unique_ptr<std::byte[]> host_storage_;
    void *host_addr_{nullptr};
    size_t host_capacity_{0};
};
