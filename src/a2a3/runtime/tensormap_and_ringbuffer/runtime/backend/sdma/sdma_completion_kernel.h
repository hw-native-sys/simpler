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

#include <pto/comm/async_common/async_event_impl.hpp>
#include <pto/comm/async/sdma/sdma_async_intrin.hpp>

#include "async_kernel_api.h"
#include "aicore_completion_mailbox_types.h"
#include "platform_comm/async/backends/sdma/submit.h"
#include "platform_comm/async/slab_writer.h"
#include "runtime_status.h"

#ifndef __aicore__
#define __aicore__
#endif
#ifndef __gm__
#define __gm__
#endif

// Re-exposed PTO-ISA constant so examples / callers don't need to include
// <pto/comm/async/sdma/sdma_types.hpp> just to spell their scratch tile.
inline constexpr uint32_t SDMA_SCRATCH_ALIGNMENT = pto::comm::sdma::UB_ALIGN_SIZE;

enum class SdmaOp : uint8_t {
    TGET = 0,
    TPUT = 1,
};

// SdmaRequestDescriptor bundles everything send_request_entry needs to drive
// one SDMA transfer + completion registration. It is a template because the
// destination / source / scratch types carry tensor shape & stride at compile
// time; the SdmaTget() / SdmaTput() helpers below let callers skip the
// template arguments.
//
// sync_id is forwarded to PTO-ISA's session builder for its internal pipe
// synchronization. Today every caller submits one request per kernel
// invocation, so passing 0 is safe.
template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
struct SdmaRequestDescriptor {
    SdmaOp op;
    DstTensor dst;
    SrcTensor src;
    ScratchTileT scratch;
    __gm__ uint8_t *workspace;
    uint32_t sync_id;
};

template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline __aicore__ SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> SdmaTget(
    const DstTensor &dst, const SrcTensor &src, const ScratchTileT &scratch, __gm__ uint8_t *workspace,
    uint32_t sync_id = 0
) {
    return SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT>{SdmaOp::TGET, dst,       src,
                                                                     scratch,      workspace, sync_id};
}

template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline __aicore__ SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> SdmaTput(
    const DstTensor &dst, const SrcTensor &src, const ScratchTileT &scratch, __gm__ uint8_t *workspace,
    uint32_t sync_id = 0
) {
    return SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT>{SdmaOp::TPUT, dst,       src,
                                                                     scratch,      workspace, sync_id};
}

namespace pto2::detail {

// Synchronous (non-deferred) posts still wait here. Deferred posts register
// through the common SDMA submit and do not decode the event handle.
template <typename PtoAsyncEvent, typename PtoAsyncSession>
inline __aicore__ bool
register_pto_async_event(AsyncCtx &ctx, const PtoAsyncEvent &event, const PtoAsyncSession &session) {
    if (event.handle == 0 ||
        static_cast<uint32_t>(event.engine) != static_cast<uint32_t>(::pto::comm::DmaEngine::SDMA)) {
        defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        return false;
    }
    if (!ctx.task_token.is_valid()) return event.Wait(session);
    defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return false;
}

}  // namespace pto2::detail

// SDMA overload of the runtime's send_request_entry. Submits the descriptor
// to PTO-ISA, then registers the resulting AsyncEvent's GM post-done records into the
// AsyncCtx deferred-wait slab and flushes. Admission reserves enough slab capacity
// before submission. Returns false on admission, session, submit or registration
// failure (also records the error in a deferred ctx).
template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline __aicore__ bool
send_request_entry(AsyncCtx &ctx, SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> desc) {
    if (!ctx.task_token.is_valid()) {
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession(desc.scratch, desc.workspace, session, desc.sync_id)) {
            pto2::detail::defer_flush(ctx);
            return false;
        }
        if (desc.src.GetShape(pto::GlobalTensorDim::DIM_4) == 0) {
            pto2::detail::defer_flush(ctx);
            return true;
        }
        pto::comm::AsyncEvent event = desc.op == SdmaOp::TGET ? pto::comm::TGET_ASYNC(desc.dst, desc.src, session) :
                                                                pto::comm::TPUT_ASYNC(desc.dst, desc.src, session);
        const bool waited = pto2::detail::register_pto_async_event(ctx, event, session);
        pto2::detail::defer_flush(ctx);
        return waited;
    }
    if (ctx.completion_error_code != nullptr && *ctx.completion_error_code != 0) {
        pto2::detail::defer_flush(ctx);
        return false;
    }
    if (ctx.completion_count == nullptr || ctx.completion_entries == nullptr || ctx.completion_error_code == nullptr) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        pto2::detail::defer_flush(ctx);
        return false;
    }

    // A nonempty A2/A3 transfer that finishes with no record was rejected by the
    // queue. A zero handle is not a synchronous TPUT completion on this platform.
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    const auto request =
        desc.op == SdmaOp::TPUT ?
            simpler::comm::async::sdma::tput(
                desc.dst, desc.src, desc.scratch, desc.workspace, desc.sync_id,
                simpler::comm::async::sdma::TputCompletion::ASYNC_POST
            ) :
            simpler::comm::async::sdma::tget(desc.dst, desc.src, desc.scratch, desc.workspace, desc.sync_id);
    const auto result = simpler::comm::async::submit_request(writer, request);
    return !result.failed();
}
