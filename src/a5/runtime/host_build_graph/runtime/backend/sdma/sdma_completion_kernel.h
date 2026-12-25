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
#include "sdma_completion_registration.h"
#include "comm/async/backends/sdma/submit.h"
#include "host_build_graph/completion_types.h"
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

// SdmaRequestDescriptor bundles everything send_request_entry needs to drive
// one SDMA transfer + completion registration. It is a template because the
// destination / source / scratch types carry tensor shape & stride at compile
// time; the SdmaTget() / SdmaTput() helpers below let callers skip the
// template arguments.
//
// sync_id is forwarded to PTO-ISA's session builder for its internal pipe
// synchronization. Each call finishes temporary-pipe use before returning;
// the SDMA transfer itself is tracked by the registered completion records.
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

// SDMA overload of the runtime's send_request_entry. Submits the descriptor
// to PTO-ISA, then registers the resulting AsyncEvent's GM post-done records into the
// resident async group. Returns false on submit/session
// failure (also records the error in ctx.completion_error_code).
template <typename DstTensor, typename SrcTensor, typename ScratchTileT>
static inline __aicore__ bool
send_request_entry(AsyncCtx &ctx, SdmaRequestDescriptor<DstTensor, SrcTensor, ScratchTileT> desc) {
    if (!async_ctx_is_deferred(ctx)) return false;
    uint64_t source_bytes = 0;
    uint64_t destination_bytes = 0;
    if ((desc.op != SdmaOp::TGET && desc.op != SdmaOp::TPUT) ||
        !pto2::detail::flat_transfer_bytes(desc.src, source_bytes) ||
        !pto2::detail::flat_transfer_bytes(desc.dst, destination_bytes) || destination_bytes < source_bytes) {
        pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        return false;
    }
    if (source_bytes == 0) return true;
    if (!pto2::resident::detail::valid(ctx.resident)) return false;
    simpler::comm::async::HbgCompletionWriter<AsyncCtx> writer{ctx};
    // A5 SDMA TPUT copies through the MTE fallback and returns no record, so it
    // must not be held back by resident-group condition capacity.
    const auto request =
        desc.op == SdmaOp::TPUT ?
            simpler::comm::async::sdma::tput(
                desc.dst, desc.src, desc.scratch, desc.workspace, desc.sync_id,
                simpler::comm::async::sdma::TputCompletion::SYNCHRONOUS
            ) :
            simpler::comm::async::sdma::tget(desc.dst, desc.src, desc.scratch, desc.workspace, desc.sync_id);
    // The ISA builds a fresh session on the issuing AIV's queue, shared with its local prefetches.
    return !simpler::comm::async::submit_request(writer, request).failed();
}
