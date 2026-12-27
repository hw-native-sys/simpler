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

#include "async_completion_types.h"
#include "host_build_graph/completion_token.h"
#include "comm/ccu/ccu_native_abi.h"

namespace pto2::resident {

// Local kernel view. Its generation is scoped to the device lifecycle lease.
// Copies share all mutable state, including the first error and reservation.
struct AsyncWriter {
    __gm__ uint8_t *image{nullptr};
    uint64_t image_bytes{0};
    uint64_t generation{0};
    uint64_t group_offset{0};
    uint32_t group_index{ASYNC_INVALID_INDEX};
};

namespace detail {

template <bool ImageChecked = false>
inline __aicore__ bool span_valid(const AsyncWriter &writer, uint64_t offset, uint64_t bytes, uint64_t alignment) {
    return (ImageChecked ||
            (writer.image != nullptr && writer.image_bytes <= UINTPTR_MAX - reinterpret_cast<uintptr_t>(writer.image) &&
             reinterpret_cast<uintptr_t>(writer.image) % ASYNC_RECORD_ALIGNMENT == 0)) &&
           offset % alignment == 0 && offset <= writer.image_bytes && bytes <= writer.image_bytes - offset;
}

// The address is in the writer's image. Its owner can change on reuse.
inline __aicore__ __gm__ AsyncGroupData *matching_group(const AsyncWriter &writer, __gm__ AsyncGroupData *data) {
    if (!data || data->generation != writer.generation || data->group_index != writer.group_index) return nullptr;
    return data;
}

inline __aicore__ __gm__ AsyncGroupData *group(const AsyncWriter &writer) {
    if (writer.generation == 0 || writer.group_index == ASYNC_INVALID_INDEX ||
        !span_valid(writer, writer.group_offset, sizeof(AsyncGroupData), ASYNC_RECORD_ALIGNMENT))
        return nullptr;
    auto *data = reinterpret_cast<__gm__ AsyncGroupData *>(writer.image + writer.group_offset);
    return matching_group(writer, data);
}

inline __aicore__ bool fail_group(__gm__ AsyncGroupData *data, int32_t error) {
    if (data != nullptr && data->state == AsyncPublicationState::OPEN && data->error_code == SIMPLER_ERROR_NONE)
        data->error_code = error;
    return false;
}

inline __aicore__ bool fail(const AsyncWriter &writer, int32_t error) { return fail_group(group(writer), error); }

template <bool ImageChecked = false>
inline __aicore__ bool layout_valid(const AsyncWriter &writer, __gm__ const AsyncGroupData &data) {
    const uint32_t bytes = async_group_entry_bytes(data.capacity);
    return data.task_ref >= 0 && data.subtask_slot < 3 && bytes != 0 && data.entries_bytes == bytes &&
           data.entries_offset >= writer.group_offset + sizeof(AsyncGroupData) &&
           span_valid<ImageChecked>(writer, data.entries_offset, bytes, ASYNC_RECORD_ALIGNMENT);
}

// A cached address is stable for one request. Its owner must match on every operation.
template <bool Cached>
inline __aicore__ bool fail_registration(const AsyncWriter &writer, __gm__ AsyncGroupData *data, int32_t error) {
    if constexpr (Cached) return fail_group(data, error);
    return fail(writer, error);
}

template <bool Cached>
inline __aicore__ bool valid_group(const AsyncWriter &writer, __gm__ AsyncGroupData *data) {
    if (data == nullptr) return false;
    if (!layout_valid<Cached>(writer, *data))
        return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    if (data->state != AsyncPublicationState::OPEN || data->error_code != SIMPLER_ERROR_NONE) return false;
    if (data->count > data->capacity) return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    return true;
}

inline __aicore__ bool valid(const AsyncWriter &writer) { return valid_group<false>(writer, group(writer)); }

// The caller has validated the group's address/identity and observed OPEN.
// One execution owns its registration state until sealing completes.
template <bool LayoutValidated = false>
inline __aicore__ bool seal_open_conditions(const AsyncWriter &writer, __gm__ AsyncGroupData &data, uint32_t count) {
    const int32_t first_error = data.error_code;
    int32_t error = first_error;
    if (error == SIMPLER_ERROR_NONE) {
        if constexpr (!LayoutValidated)
            if (!layout_valid(writer, data)) error = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
        if (error == SIMPLER_ERROR_NONE) {
            if (count > data.capacity) error = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
            else if (data.reservation_limit != 0) error = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
        }
    }
    if (error != SIMPLER_ERROR_NONE) {
        if (first_error == SIMPLER_ERROR_NONE) data.error_code = error;
        data.state = AsyncPublicationState::FAILED;
        return false;
    }
    data.state = AsyncPublicationState::SEALED;
    return true;
}

// Like the existing kernel API, the caller supplies a live completion address.
// The runtime validates the record format; existing run/communication owners
// retain its storage until all accepted work has retired.
inline __aicore__ bool token_valid(const CompletionToken &token) {
    if (token.addr == 0) return false;
    if (token.engine == COMPLETION_ENGINE_CCU && token.completion_type == COMPLETION_TYPE_CCU)
        return token.addr % alignof(uint64_t) == 0 && token.expected_value == 0 &&
               token.backend_cookie == SIMPLER_CCU_EVENT_MASK;
    if (token.engine != COMPLETION_ENGINE_SDMA) return false;
    if (token.completion_type == COMPLETION_TYPE_COUNTER)
        return token.addr % sizeof(uint32_t) == 0 && token.backend_cookie == 0 && token.expected_value <= INT32_MAX;
    if (token.completion_type == COMPLETION_TYPE_SDMA_EVENT_RECORD)
        return token.addr % sizeof(uint64_t) == 0 && token.expected_value == 0 && token.backend_cookie != 0;
    return false;
}

template <bool Cached>
inline __aicore__ bool
reservation_valid(const AsyncWriter &writer, const AsyncReservation &reservation, __gm__ AsyncGroupData *data) {
    if (reservation.generation != writer.generation || reservation.group_index != writer.group_index ||
        reservation.serial == 0 || reservation.serial != data->reservation_serial || reservation.capacity == 0 ||
        reservation.capacity != data->reservation_limit || data->reservation_begin > data->capacity ||
        (Cached ? reservation.capacity : data->reservation_limit) > data->capacity - data->reservation_begin ||
        data->reservation_written > (Cached ? reservation.capacity : data->reservation_limit) ||
        data->count != data->reservation_begin + data->reservation_written)
        return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
    return true;
}

template <bool Cached>
inline __aicore__ __gm__ AsyncGroupData *
checked_reservation(const AsyncWriter &writer, const AsyncReservation &reservation, __gm__ AsyncGroupData *data) {
    if constexpr (Cached) {
        if (!valid_group<true>(writer, data) || !reservation_valid<true>(writer, reservation, data)) return nullptr;
        return data;
    } else {
        if (!valid(writer) || !reservation_valid<false>(writer, reservation, group(writer))) return nullptr;
        return group(writer);
    }
}

template <bool Cached>
inline __aicore__ void reject_reservation(const AsyncWriter &writer, __gm__ AsyncGroupData *data, int32_t code) {
    if constexpr (Cached) fail_group(matching_group(writer, data), code);
    else fail(writer, code);
}

// The caller has validated this open group and bounded its count by capacity.
template <bool Cached = false>
inline __aicore__ AsyncReservation
reserve_open_conditions(const AsyncWriter &writer, __gm__ AsyncGroupData *data, uint32_t upper_bound) {
    AsyncReservation reservation{};
    const uint32_t serial = Cached ? data->reservation_serial : 0;
    if (data->reservation_limit != 0 || upper_bound == 0 ||
        (Cached ? serial : data->reservation_serial) == UINT32_MAX) {
        reject_reservation<Cached>(writer, data, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        return reservation;
    }
    if (upper_bound > data->capacity - data->count) {
        reject_reservation<Cached>(writer, data, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
        return reservation;
    }
    data->reservation_begin = data->count;
    data->reservation_written = 0;
    data->reservation_limit = upper_bound;
    const uint32_t next_serial = (Cached ? serial : data->reservation_serial) + 1;
    data->reservation_serial = next_serial;
    reservation.generation = writer.generation;
    reservation.group_index = writer.group_index;
    reservation.serial = Cached ? next_serial : data->reservation_serial;
    reservation.capacity = upper_bound;
    return reservation;
}

inline __aicore__ AsyncReservation
reserve_in_group(const AsyncWriter &writer, __gm__ AsyncGroupData *data, uint32_t upper_bound) {
    if (!valid_group<true>(writer, data)) return {};
    return reserve_open_conditions<true>(writer, data, upper_bound);
}

// The writer owns an unused slot in this reservation and has checked the token.
inline __aicore__ void
append_reserved_condition(const AsyncWriter &writer, __gm__ AsyncGroupData *data, const CompletionToken &token) {
    const uint32_t index = data->count;
    auto *entries = reinterpret_cast<__gm__ volatile DeferredCompletionEntry *>(writer.image + data->entries_offset);
    entries[index].addr = token.addr;
    entries[index].backend_cookie = token.backend_cookie;
    entries[index].expected_value = token.expected_value;
    entries[index].engine = token.engine;
    entries[index].completion_type = token.completion_type;
    entries[index]._pad = 0;
    data->reservation_written = data->reservation_written + 1;
    data->count = index + 1;
}

inline __aicore__ void close_reservation(__gm__ AsyncGroupData *data) {
    data->reservation_limit = 0;
    data->reservation_begin = 0;
    data->reservation_written = 0;
}

// A null token denotes finish. Only finish consumes actual_count.
template <bool Cached>
inline __aicore__ bool update_reservation(
    __gm__ AsyncGroupData *current, const AsyncWriter &writer, const AsyncReservation &reservation,
    const CompletionToken *token, bool token_is_valid, uint32_t actual_count
) {
    auto *data = checked_reservation<Cached>(writer, reservation, current);
    if (data == nullptr) return false;
    if (token == nullptr) {
        if (actual_count != data->reservation_written)
            return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
        close_reservation(data);
        return true;
    }
    if (data->reservation_written == data->reservation_limit)
        return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
    if (!token_is_valid) return fail_registration<Cached>(writer, data, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    append_reserved_condition(writer, data, *token);
    return true;
}

// All default-writer appends and the final count check share this device function.
inline __aicore__ __attribute__((noinline)) bool update_in_group(
    __gm__ AsyncGroupData *current, const AsyncWriter &writer, const AsyncReservation &reservation,
    const CompletionToken *token, bool token_is_valid, uint32_t actual_count
) {
    return update_reservation<true>(
        matching_group(writer, current), writer, reservation, token, token_is_valid, actual_count
    );
}

inline __aicore__ bool commit_validated_condition(
    const AsyncWriter &writer, const AsyncReservation &reservation, const CompletionToken &token, bool token_is_valid
) {
    return update_reservation<false>(nullptr, writer, reservation, &token, token_is_valid, 0);
}

}  // namespace detail

inline __aicore__ AsyncReservation reserve_conditions(const AsyncWriter &writer, uint32_t upper_bound) {
    if (!detail::valid(writer)) return {};
    return detail::reserve_open_conditions(writer, detail::group(writer), upper_bound);
}

inline __aicore__ bool
commit_condition(const AsyncWriter &writer, const AsyncReservation &reservation, const CompletionToken &token) {
    return detail::commit_validated_condition(writer, reservation, token, detail::token_valid(token));
}

inline __aicore__ bool
finish_reservation(const AsyncWriter &writer, const AsyncReservation &reservation, uint32_t actual_count) {
    return detail::update_reservation<false>(nullptr, writer, reservation, nullptr, false, actual_count);
}

inline __aicore__ bool register_completion_condition(const AsyncWriter &writer, const CompletionToken &token) {
    const auto reservation = reserve_conditions(writer, 1);
    return reservation.serial != 0 && commit_condition(writer, reservation, token) &&
           finish_reservation(writer, reservation, 1);
}

// The caller publishes the changed header fields and registered entries before
// activating a nonzero group's lease/directory. This function
// never grants scheduler ownership and never discharges a join obligation.
inline __aicore__ bool seal_conditions(const AsyncWriter &writer) {
    auto *data = detail::group(writer);
    if (data == nullptr || data->state != AsyncPublicationState::OPEN) return false;
    return detail::seal_open_conditions(writer, *data, data->count);
}

}  // namespace pto2::resident
