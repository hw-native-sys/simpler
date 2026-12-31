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

#include <pto/comm/comm_types.hpp>
#include <pto/comm/pto_comm_inst.hpp>

#include "async_context.h"

#include "comm/async/backends/ccu/submit.h"
#include "platform_comm/async/backends/counter/submit.h"
#include "platform_comm/async/hbg_writer.h"

template <typename Args>
inline __aicore__ bool
send_request_entry(AsyncCtx &ctx, const simpler::comm::async::ccu::MissionRequest<Args> &request) {
    if (ctx.resident_enabled != 1) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        return false;
    }
    simpler::comm::async::HbgCompletionWriter<AsyncCtx> writer{ctx};
    return !simpler::comm::async::submit_request(writer, request).failed();
}

inline __aicore__ void
send_notification(volatile __gm__ void *remote_counter_addr, int32_t value, pto::comm::NotifyOp notify_op) {
    __gm__ int32_t *counter = reinterpret_cast<__gm__ int32_t *>(const_cast<__gm__ void *>(remote_counter_addr));
    pto::comm::Signal signal(counter);
    pto::comm::TNOTIFY(signal, value, notify_op);
}

inline __aicore__ void
save_expected_notification_counter(AsyncCtx &ctx, volatile __gm__ void *counter_addr, uint32_t expected_value) {
    simpler::comm::async::HbgCompletionWriter<AsyncCtx> writer{ctx};
    (void)simpler::comm::async::counter::submit_request(
        writer, simpler::comm::async::counter::wait(reinterpret_cast<uint64_t>(counter_addr), expected_value)
    );
}
