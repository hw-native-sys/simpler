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

#include <pto/comm/async/rdma/backends/in_die/in_die_types.hpp>
#include <pto/comm/async/rdma/rdma_async_intrin.hpp>
#include <pto/comm/async_common/async_event_impl.hpp>
#include <pto/pto-inst.hpp>

#include "async_kernel_api.h"
#include "comm/async/backends/rdma_in_die/submit.h"
#include "platform_comm/comm_context.h"

namespace simpler::rdma {

inline __aicore__ bool fail_request(AsyncCtx &ctx) {
    if (ctx.completion_error_code != nullptr && *ctx.completion_error_code == SIMPLER_ERROR_NONE)
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    pto2::detail::defer_flush(ctx);
    return false;
}

template <bool Put, typename Scratch>
inline __aicore__ bool
submit_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    if (!async_ctx_is_deferred(ctx) || !ctx.task_token.is_valid() || ctx.completion_count == nullptr ||
        ctx.completion_entries == nullptr || ctx.completion_error_code == nullptr ||
        ctx.completion_capacity > MAX_COMPLETIONS_PER_TASK || request.comm_context == 0 ||
        request.comm_context % alignof(CommContext) != 0 || sync_id > 7)
        return fail_request(ctx);
    if (*ctx.completion_error_code != SIMPLER_ERROR_NONE) return fail_request(ctx);
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    const auto result = simpler::comm::async::submit_request(
        writer, simpler::comm::async::rdma_in_die::Request<Scratch>{request, scratch, sync_id, Put}
    );
    return result.state == simpler::comm::async::SubmitState::ACCEPTED;
}

template <typename Scratch>
inline __aicore__ bool
rdma_put_async_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    return submit_checked<true>(ctx, request, scratch, sync_id);
}

template <typename Scratch>
inline __aicore__ bool
rdma_get_async_checked(AsyncCtx &ctx, const RdmaTransferArgsV1 &request, Scratch &scratch, uint32_t sync_id) {
    return submit_checked<false>(ctx, request, scratch, sync_id);
}

}  // namespace simpler::rdma
