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

// The shared layout consists of native-endian 64-bit words. A doorbell has
// exactly one writer for the epoch and never shares a sector with another
// doorbell or mutable payload.
enum {
    SIDECAR_SECTOR_BYTES = 128,
    SIDECAR_SECTOR_WORDS = SIDECAR_SECTOR_BYTES / sizeof(uint64_t),
    SIDECAR_SLOT_COUNT = 2,
};

typedef struct SidecarTicket {
    uint64_t epoch;
    uint64_t sequence;
} SidecarTicket;

typedef struct SidecarSlotLayout {
    uint64_t request_sequence;
    uint64_t response_sequence;
    uint64_t consume_ack;
    uint64_t request;
    uint64_t response;
} SidecarSlotLayout;

// Offsets are in 64-bit words from the start of the mapping. The first word
// of each payload region packs its byte length (low 32) and opcode or signed
// status (high 32). Padding is owned by the same writer as the payload.
typedef struct SidecarLayout {
    uint64_t epoch;
    uint64_t request_capacity;
    uint64_t response_capacity;
    SidecarSlotLayout slots[SIDECAR_SLOT_COUNT];
} SidecarLayout;

#ifdef __cplusplus
enum class SidecarResult : uint32_t { READY, PENDING, BUSY, FAILED, CANCELLED, TIMEOUT, INVALID };

static_assert(sizeof(SidecarLayout) <= SIDECAR_SECTOR_BYTES);
inline constexpr uint64_t SIDECAR_CANCEL_WORD = SIDECAR_SECTOR_WORDS;
#endif
