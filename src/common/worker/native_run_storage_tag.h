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

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "runtime_c_api.h"

/**
 * The tag a prepared run's storage carries while its carrier object is alive.
 *
 * The platform writes into worker-owned storage. Zero means the carrier has
 * been destroyed, not that all bindings were released. A pre-execution refusal
 * whose cleanup succeeded instead leaves a release marker and its run epoch.
 * Reading either is a byte read, never a use of a destroyed carrier object.
 */
inline constexpr uint64_t kNativeRunContextMagic = UINT64_C(0x534d504c52554e31);  // "SMPLRUN1"

// Host-only result in the destroyed carrier's storage; no device image changes.
inline constexpr uint64_t kNativeRunPrepareReleasedMagic = UINT64_C(0x534d504c5052454c);  // "SMPLPREL"
// Proved physical last-use + caller-binding release when error finalization destroys a launched carrier.
// Keep word 0 zeroed so callers checking `tag == 0` still observe RunStorageTag::Destroyed.
inline constexpr uint64_t kNativeRunLastUseProvedMagic = UINT64_C(0x534d504c4c555345);   // "SMPLLUSE"
inline constexpr uint64_t kNativeRunLastUseVerdictMagic = UINT64_C(0x534d504c56455244);  // "SMPLVERD"
inline constexpr size_t kNativeRunPrepareReleaseBytes = 2 * sizeof(uint64_t);
inline constexpr size_t kNativeRunLastUseProvedBytes = 3 * sizeof(uint64_t);
static_assert(sizeof(SimplerNativeRunState) == 12);

struct NativeRunVerdictReceipt {
    uint64_t magic;
    uint64_t run_epoch;
    SimplerNativeRunState state;
};

inline void publish_released_preparation(void *storage, uint64_t run_epoch) noexcept {
    const std::array<uint64_t, 2> receipt{kNativeRunPrepareReleasedMagic, run_epoch};
    std::memcpy(storage, receipt.data(), sizeof(receipt));
}

inline void
publish_proved_last_use(void *storage, uint64_t run_epoch, const SimplerNativeRunState *verdict = nullptr) noexcept {
    const std::array<uint64_t, 3> receipt{0, kNativeRunLastUseProvedMagic, run_epoch};
    std::memcpy(storage, receipt.data(), sizeof(receipt));
    if (verdict != nullptr) {
        const NativeRunVerdictReceipt tail{kNativeRunLastUseVerdictMagic, run_epoch, *verdict};
        std::memcpy(static_cast<char *>(storage) + sizeof(receipt), &tail, sizeof(tail));
    }
}

// Only this prepare attempt's result can release its inputs. An old epoch,
// an ordinary destruction tag, or short storage supplies no such proof.
inline bool consume_released_preparation(void *storage, size_t bytes, uint64_t run_epoch) noexcept {
    if (storage == nullptr || bytes < kNativeRunPrepareReleaseBytes) return false;
    std::array<uint64_t, 2> receipt{};
    std::memcpy(receipt.data(), storage, sizeof(receipt));
    if (receipt[0] != kNativeRunPrepareReleasedMagic || receipt[1] != run_epoch) return false;
    std::memset(storage, 0, sizeof(receipt));
    return true;
}

inline bool consume_proved_last_use(
    void *storage, size_t bytes, uint64_t run_epoch, SimplerNativeRunState *verdict = nullptr
) noexcept {
    if (storage == nullptr || bytes < kNativeRunLastUseProvedBytes) return false;
    std::array<uint64_t, 3> receipt{};
    std::memcpy(receipt.data(), storage, sizeof(receipt));
    if (receipt[0] != 0 || receipt[1] != kNativeRunLastUseProvedMagic || receipt[2] != run_epoch) return false;
    if (verdict != nullptr) *verdict = {};
    if (verdict != nullptr && bytes >= sizeof(receipt) + sizeof(NativeRunVerdictReceipt)) {
        NativeRunVerdictReceipt tail{};
        auto *payload = static_cast<char *>(storage) + sizeof(receipt);
        std::memcpy(&tail, payload, sizeof(tail));
        if (tail.magic == kNativeRunLastUseVerdictMagic && tail.run_epoch == run_epoch) {
            *verdict = tail.state;
            std::memset(payload, 0, sizeof(tail));
        }
    }
    std::memset(storage, 0, sizeof(receipt));
    return true;
}
