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
#include "host_build_graph/runtime_status.h"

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

// SDMA overload of the runtime's send_request_entry. Deferred posts register
// through the common SDMA submit. A context that cannot store a completion
// still posts and waits, and the wait result is not the send result.
template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
inline __aicore__ bool
send_request_entry(AsyncCtx &ctx, SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> desc) {
    const bool can_defer =
        ctx.task_token.is_valid() && ctx.completion_count != nullptr && ctx.completion_entries != nullptr;
    if (!can_defer) {
        pto::comm::AsyncSession session;
        if (!pto::comm::BuildAsyncSession(desc.scratch, desc.workspace, session, desc.sync_id)) {
            pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
            return false;
        }
        pto::comm::AsyncEvent event = desc.op == SdmaOp::TGET ? pto::comm::TGET_ASYNC(desc.dst, desc.src, session) :
                                                                pto::comm::TPUT_ASYNC(desc.dst, desc.src, session);
        (void)event.Wait(session);
        pto2::detail::defer_flush(ctx);
        return true;
    }

    // A nonempty A2/A3 transfer that finishes with no record was rejected by the queue.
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
