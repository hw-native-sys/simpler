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

#include <Python.h>
#include <atomic>
#include <new>
#include <unistd.h>

#include "native_storage.h"
#include "native_submission.h"

namespace {
// The caller keeps the whole set of device allocations until every native pin is released.
std::atomic<int> pins{0};
}  // namespace

extern "C" int storage_references() { return pins.load(); }

extern "C" PyObject *storage_owner(uint64_t address, uint64_t nbytes, int device, uint64_t generation) {
    auto *storage = new (std::nothrow) SimplerNativeStorage{
        address,
        nbytes,
        static_cast<uint64_t>(getpid()),
        generation,
        device,
        &pins,
        [](void *p) noexcept {
            ++*static_cast<std::atomic<int> *>(p);
        },
        [](void *p) noexcept {
            --*static_cast<std::atomic<int> *>(p);
        }
    };
    if (!storage) return PyErr_NoMemory();
    auto *capsule = PyCapsule_New(storage, SIMPLER_NATIVE_STORAGE_CAPSULE, [](PyObject *obj) {
        delete static_cast<SimplerNativeStorage *>(PyCapsule_GetPointer(obj, SIMPLER_NATIVE_STORAGE_CAPSULE));
    });
    if (!capsule) delete storage;
    return capsule;
}

extern "C" int submit_native(const SimplerNativeSubmission *submission, char *message, size_t capacity) noexcept {
    return submission->submit(submission->context, message, capacity);
}
