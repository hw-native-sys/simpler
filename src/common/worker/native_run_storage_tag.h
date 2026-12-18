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
#include <cstring>

/**
 * The tag a prepared run's storage carries while its carrier object is alive.
 *
 * The platform writes into worker-owned storage. Zero means the carrier has
 * been destroyed. Proof of input release requires a separate marker after
 * successful cleanup. Both are byte reads after the carrier's lifetime.
 */
inline constexpr uint64_t kNativeRunContextMagic = UINT64_C(0x534d504c52554e31);  // "SMPLRUN1"

// Live carrier retained past finalize because queue reclamation failed;
// callers still observe the original execution error, while ChipWorker
// treats it as irrecoverable rather than a retryable context refusal.
inline constexpr uint64_t kNativeRunContextRetainedMagic = UINT64_C(0x534d504c52455431);  // "SMPLRET1"

inline constexpr bool is_live_native_run_magic(uint64_t magic) noexcept {
    return magic == kNativeRunContextMagic || magic == kNativeRunContextRetainedMagic;
}

// Host-only result in the destroyed carrier's storage. The caller serializes
// operations on this storage and reads the result before handing it out again.
inline constexpr uint64_t kNativeRunPrepareReleasedMagic = UINT64_C(0x534d504c5052454c);  // "SMPLPREL"
struct NativePreparationRelease {
    uint64_t magic;
    const void *context;
    const void *storage;
};
inline constexpr size_t kNativeRunPrepareReleaseBytes = sizeof(NativePreparationRelease);

inline void publish_released_preparation(void *storage, const void *context) noexcept {
    const NativePreparationRelease receipt{kNativeRunPrepareReleasedMagic, context, storage};
    std::memcpy(storage, &receipt, sizeof(receipt));
}

// A refusal before placement construction must not expose a previous result.
// Live carriers and unrecognized storage remain intact.
inline bool reset_native_run_storage(void *storage, size_t bytes) noexcept {
    if (storage == nullptr || bytes < kNativeRunPrepareReleaseBytes) return false;
    uint64_t magic = 0;
    std::memcpy(&magic, storage, sizeof(magic));
    if (magic == 0) return true;
    if (magic != kNativeRunPrepareReleasedMagic) return false;
    std::memset(storage, 0, kNativeRunPrepareReleaseBytes);
    return true;
}

inline bool consume_released_preparation(void *storage, size_t bytes, const void *context) noexcept {
    if (storage == nullptr || bytes < kNativeRunPrepareReleaseBytes) return false;
    NativePreparationRelease receipt{};
    std::memcpy(&receipt, storage, sizeof(receipt));
    if (receipt.magic != kNativeRunPrepareReleasedMagic || receipt.context != context || receipt.storage != storage)
        return false;
    std::memset(storage, 0, sizeof(receipt));
    return true;
}
