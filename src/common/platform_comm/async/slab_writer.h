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

#include "platform_comm/async/writer.h"

// Included from a runtime translation unit that has already declared defer_flush,
// defer_error, and register_completion_condition.
namespace simpler::comm::async {

template <typename Ctx>
struct SlabCompletionWriter {
    Ctx &ctx;
    uint32_t written{0};
    int32_t local_error{SIMPLER_ERROR_NONE};

    __aicore__ int32_t error_code() const {
        if (ctx.completion_error_code != nullptr && *ctx.completion_error_code != SIMPLER_ERROR_NONE) {
            return *ctx.completion_error_code;
        }
        return local_error;
    }

    __aicore__ void fail(int32_t error) {
        local_error = error;
        if (ctx.task_token.is_valid() && ctx.completion_error_code != nullptr &&
            *ctx.completion_error_code == SIMPLER_ERROR_NONE) {
            *ctx.completion_error_code = error;
        }
    }

    __aicore__ bool reserve(uint32_t upper_bound, CompletionReservation &reservation) {
        reservation = {};
        written = 0;
        if (!ctx.task_token.is_valid() || ctx.completion_count == nullptr || ctx.completion_entries == nullptr ||
            upper_bound == 0) {
            local_error = SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
            return false;
        }
        const uint32_t count = *ctx.completion_count;
        if (count > ctx.completion_capacity || upper_bound > ctx.completion_capacity - count) {
            fail(SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
            return false;
        }
        reservation.opaque0 = count;
        reservation.capacity = upper_bound;
        reservation.valid = true;
        return true;
    }

    __aicore__ bool commit(CompletionReservation &reservation, const CompletionToken &token) {
        if (!reservation.valid || written >= reservation.capacity) {
            fail(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
            return false;
        }
        if (!register_completion_condition(ctx, token)) {
            if (local_error == SIMPLER_ERROR_NONE) local_error = SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
            return false;
        }
        ++written;
        return true;
    }

    __aicore__ bool finish(CompletionReservation &reservation, uint32_t actual_count) {
        if (!reservation.valid || actual_count != written) {
            fail(SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED);
            return false;
        }
        reservation.valid = false;
        return true;
    }

    // Slots still free in the deferred slab. Zero when the context cannot register.
    __aicore__ uint32_t completion_remaining() const {
        if (!ctx.task_token.is_valid() || ctx.completion_count == nullptr || ctx.completion_entries == nullptr) {
            return 0;
        }
        if (ctx.completion_error_code != nullptr && *ctx.completion_error_code != SIMPLER_ERROR_NONE) return 0;
        const uint32_t count = *ctx.completion_count;
        if (count > ctx.completion_capacity) return 0;
        return ctx.completion_capacity - count;
    }

    __aicore__ void publish() { pto2::detail::defer_flush(ctx); }
};

}  // namespace simpler::comm::async
