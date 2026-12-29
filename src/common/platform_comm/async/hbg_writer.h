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

#include <type_traits>
#include "platform_comm/async/writer.h"

namespace simpler::comm::async {

struct HbgTokenCheck {
    __aicore__ bool operator()(const CompletionToken &token) const {
        return pto2::resident::detail::token_valid(token);
    }
};

// Wraps the resident group's existing reserve, commit, and finish calls.
// The executor flushes and seals the group.
template <typename Ctx, typename TokenCheck = HbgTokenCheck>
struct HbgCompletionWriter {
    // The default writer reuses the group address. URMA has a separate queue-row checker.
    static constexpr bool kReuseGroup = std::is_same_v<TokenCheck, HbgTokenCheck>;

    Ctx &ctx;
    TokenCheck token_check{};
    uint32_t written{0};
    int32_t local_error{SIMPLER_ERROR_NONE};
    pto2::resident::AsyncReservation reservation{};
    // One request keeps the same image and group offset. Errors belong to the current owner.
    __gm__ pto2::resident::AsyncGroupData *group = pto2::resident::detail::group(ctx.resident);

    __aicore__ __gm__ pto2::resident::AsyncGroupData *current_group() const {
        return pto2::resident::detail::matching_group(ctx.resident, group);
    }

    __aicore__ bool fail_registration() {
        if (local_error == SIMPLER_ERROR_NONE) local_error = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
        return false;
    }

    __aicore__ int32_t error_code() const {
        const auto *data = current_group();
        const int32_t error = data ? data->error_code : SIMPLER_ERROR_NONE;
        return error != SIMPLER_ERROR_NONE ? error : local_error;
    }

    __aicore__ void fail(int32_t error) {
        if (local_error == SIMPLER_ERROR_NONE) local_error = error;
        pto2::resident::detail::fail_group(current_group(), error);
    }

    __aicore__ bool check_completion_capacity(uint64_t required) {
        if (required == 0 || !pto2::resident::detail::valid(ctx.resident)) return false;
        const auto *data = pto2::resident::detail::group(ctx.resident);
        if (data->reservation_limit != 0) return false;
        if (required <= data->capacity - data->count) return true;
        fail(SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
        return false;
    }

    __aicore__ bool reserve(uint32_t upper_bound, CompletionReservation &out) {
        out = {};
        written = 0;
        if constexpr (kReuseGroup) {
            reservation = pto2::resident::detail::reserve_in_group(ctx.resident, current_group(), upper_bound);
        } else {
            reservation = pto2::resident::reserve_conditions(ctx.resident, upper_bound);
        }
        if (reservation.serial == 0) {
            if (local_error == SIMPLER_ERROR_NONE) local_error = error_code();
            if (local_error == SIMPLER_ERROR_NONE) local_error = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
            return false;
        }
        out.opaque0 = reservation.serial;
        out.capacity = upper_bound;
        out.valid = true;
        return true;
    }

    __aicore__ bool commit(CompletionReservation &out, const CompletionToken &token) {
        if (!out.valid || written >= out.capacity) {
            pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
            return fail_registration();
        }
        if (!commit_reserved(token)) return fail_registration();
        ++written;
        return true;
    }

    __aicore__ bool finish(CompletionReservation &out, uint32_t actual_count) {
        if (!out.valid || !finish_reserved(actual_count)) return fail_registration();
        out.valid = false;
        return true;
    }

    // The executor flushes and seals the group.
    __aicore__ void publish() {}

private:
    __aicore__ bool commit_reserved(const CompletionToken &token) {
        if constexpr (kReuseGroup) {
            return pto2::resident::detail::update_in_group(
                group, ctx.resident, reservation, &token, token_check(token), 0
            );
        }
        return pto2::resident::detail::commit_validated_condition(ctx.resident, reservation, token, token_check(token));
    }

    __aicore__ bool finish_reserved(uint32_t actual_count) {
        if constexpr (kReuseGroup) {
            return pto2::resident::detail::update_in_group(
                group, ctx.resident, reservation, nullptr, false, actual_count
            );
        }
        return pto2::resident::finish_reservation(ctx.resident, reservation, actual_count);
    }
};

}  // namespace simpler::comm::async
