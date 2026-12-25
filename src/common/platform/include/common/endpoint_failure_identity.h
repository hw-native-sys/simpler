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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

/**
 * Identity of one worker-owned endpoint failure, carried after the runtime's
 * error tail in that run's result payload.
 *
 * Magic 0 is the absence of an identity. A record is trusted only when its
 * magic is the constant below, its kind and op are enumerators of
 * WorkerChipEndpointErrorKind and WorkerChipEndpointOp, and `reserved` is 0.
 */
struct EndpointFailureIdentity {
    uint32_t magic{0};
    uint32_t kind{0};
    uint32_t op{0};
    uint32_t reserved{0};
    uint64_t provider_resource_id{0};
};

inline constexpr uint32_t kEndpointFailureIdentityMagic = 0x45504649u;  // "EPFI"
inline constexpr size_t kEndpointFailureIdentityBytes = sizeof(EndpointFailureIdentity);

static_assert(std::is_standard_layout_v<EndpointFailureIdentity>, "EndpointFailureIdentity must be standard layout");
static_assert(
    std::is_trivially_copyable_v<EndpointFailureIdentity>, "EndpointFailureIdentity crosses devices as bytes"
);
static_assert(sizeof(EndpointFailureIdentity) <= 144, "EndpointFailureIdentity exceeds the result-payload slack");
static_assert(alignof(EndpointFailureIdentity) == 8, "EndpointFailureIdentity alignment drift");
static_assert(offsetof(EndpointFailureIdentity, provider_resource_id) == 16, "EndpointFailureIdentity field drift");
static_assert(kEndpointFailureIdentityMagic != 0, "magic 0 is the empty identity");

// WorkerChipEndpointErrorKind: NONE through LOCAL_OPERATION.
// WorkerChipEndpointOp: INIT through SIGNAL_WAIT.
inline bool endpoint_failure_kind_known(uint32_t kind) noexcept {
    switch (kind) {
    case 0:  // NONE
    case 1:  // BAD_DESCRIPTOR
    case 2:  // OUT_OF_BOUNDS
    case 3:  // SIGNAL_TIMEOUT
    case 4:  // SIGNAL_PROTOCOL
    case 5:  // LOCAL_OPERATION
        return true;
    default:
        return false;
    }
}

inline bool endpoint_failure_op_known(uint32_t op) noexcept {
    switch (op) {
    case 1:  // INIT
    case 2:  // COUNTER_ADDR
    case 3:  // PAYLOAD_READ
    case 4:  // PAYLOAD_WRITE
    case 5:  // SIGNAL_NOTIFY
    case 6:  // SIGNAL_TEST
    case 7:  // SIGNAL_WAIT
        return true;
    default:
        return false;
    }
}

inline bool endpoint_failure_identity_trusted(const EndpointFailureIdentity &identity) noexcept {
    return identity.magic == kEndpointFailureIdentityMagic && endpoint_failure_kind_known(identity.kind) &&
           endpoint_failure_op_known(identity.op) && identity.reserved == 0;
}

// What a published result payload contributes. `overlay_bytes` is the error
// tail (`tail_bytes`) for the two accepted lengths, and 0 for every other
// length. `identity` is set only when the extended length carries a trusted
// record.
struct EndpointFailurePayload {
    size_t overlay_bytes{0};
    EndpointFailureIdentity identity{};
};

inline EndpointFailurePayload
endpoint_failure_read_payload(const void *payload, size_t bytes, size_t tail_bytes) noexcept {
    EndpointFailurePayload out;
    if (payload == nullptr) return out;
    if (bytes < tail_bytes) return out;
    const size_t extension = bytes - tail_bytes;
    if (extension != 0 && extension != kEndpointFailureIdentityBytes) return out;
    out.overlay_bytes = tail_bytes;
    if (extension == 0) return out;
    EndpointFailureIdentity identity{};
    std::copy_n(
        static_cast<const uint8_t *>(payload) + tail_bytes, sizeof(identity), reinterpret_cast<uint8_t *>(&identity)
    );
    if (endpoint_failure_identity_trusted(identity)) out.identity = identity;
    return out;
}

// Device-side slot. One run reports, the cleanup owner reads, then the next
// run clears the slot before orchestration starts. The first report stands.
struct EndpointFailureDeviceSlot {
    EndpointFailureIdentity identity{};
    enum class State : uint32_t { Empty, Writing, Published };
    std::atomic<State> state{State::Empty};
};

inline EndpointFailureDeviceSlot &endpoint_failure_device_slot() noexcept {
    static EndpointFailureDeviceSlot slot;
    return slot;
}

inline void endpoint_failure_identity_reset() noexcept {
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    slot.state.store(EndpointFailureDeviceSlot::State::Empty, std::memory_order_relaxed);
    slot.identity = {};
}

inline void endpoint_failure_identity_report(uint64_t provider_resource_id, uint32_t kind, uint32_t op) noexcept {
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    using State = EndpointFailureDeviceSlot::State;
    auto expected = State::Empty;
    if (!slot.state.compare_exchange_strong(expected, State::Writing, std::memory_order_acq_rel)) return;
    EndpointFailureIdentity identity{};
    identity.magic = kEndpointFailureIdentityMagic;
    identity.kind = kind;
    identity.op = op;
    identity.reserved = 0;
    identity.provider_resource_id = provider_resource_id;
    slot.identity = identity;
    slot.state.store(State::Published, std::memory_order_release);
}

inline bool endpoint_failure_identity_load(EndpointFailureIdentity *out) noexcept {
    if (out == nullptr) return false;
    EndpointFailureDeviceSlot &slot = endpoint_failure_device_slot();
    if (slot.state.load(std::memory_order_acquire) != EndpointFailureDeviceSlot::State::Published) return false;
    *out = slot.identity;
    return true;
}

// Copies the error tail and, when a trusted identity is recorded, the record
// after it. Returns `tail_bytes`, `tail_bytes + sizeof(EndpointFailureIdentity)`,
// or 0 when the destination cannot hold the tail.
inline size_t
endpoint_failure_compose_payload(uint8_t *dst, size_t dst_cap, const void *tail, size_t tail_bytes) noexcept {
    if (dst == nullptr || tail == nullptr || dst_cap < tail_bytes) return 0;
    std::copy_n(static_cast<const uint8_t *>(tail), tail_bytes, dst);
    EndpointFailureIdentity identity{};
    if (!endpoint_failure_identity_load(&identity) || !endpoint_failure_identity_trusted(identity)) {
        return tail_bytes;
    }
    if (dst_cap - tail_bytes < kEndpointFailureIdentityBytes) return tail_bytes;
    std::copy_n(reinterpret_cast<const uint8_t *>(&identity), sizeof(identity), dst + tail_bytes);
    return tail_bytes + kEndpointFailureIdentityBytes;
}
