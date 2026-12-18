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

#if !defined(__CPU_SIM)
#include "async_kernel_api.h"
#endif
#include "aicore_completion_mailbox_types.h"
#include "intrinsic.h"
#include "completion_token.h"
#include "runtime_status.h"
#include "comm/async/backends/urma/submit.h"

#if defined(__CPU_SIM)
#include "platform_comm/async/io.h"
inline __aicore__ AsyncCtx get_async_ctx(__gm__ int64_t *args) {
    __gm__ LocalContext *lc =
        reinterpret_cast<__gm__ LocalContext *>(static_cast<uintptr_t>(args[PAYLOAD_LOCAL_CONTEXT_INDEX]));
    AsyncCtx ctx{};
    ctx.completion_count = lc->async_ctx.completion_count;
    ctx.completion_error_code = lc->async_ctx.completion_error_code;
    ctx.completion_entries = lc->async_ctx.completion_entries;
    ctx.completion_capacity = lc->async_ctx.completion_capacity;
    TaskId::assign(ctx.task_token, lc->async_ctx.task_token);
    return ctx;
}

inline __aicore__ bool register_completion_condition(AsyncCtx &ctx, const CompletionToken &token) {
    if (!ctx.task_token.is_valid() || ctx.completion_count == nullptr || ctx.completion_entries == nullptr) {
        return false;
    }

    uint32_t idx = *ctx.completion_count;
    if (idx >= ctx.completion_capacity) {
        if (ctx.completion_error_code != nullptr) {
            *ctx.completion_error_code = SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW;
        }
        return false;
    }

    volatile __gm__ DeferredCompletionEntry *slot = &ctx.completion_entries[idx];
    slot->addr = token.addr;
    slot->backend_cookie = token.backend_cookie;
    slot->expected_value = token.expected_value;
    slot->engine = token.engine;
    slot->completion_type = token.completion_type;
    slot->_pad = 0;
    *ctx.completion_count = idx + 1;
    return true;
}

namespace pto2::detail {

inline __aicore__ void defer_load_slab(AsyncCtx & /*ctx*/) { __asm__ __volatile__("" ::: "memory"); }

inline __aicore__ void defer_error(AsyncCtx &ctx, int32_t error_code) {
    if (ctx.task_token.is_valid() && ctx.completion_error_code != nullptr) {
        *ctx.completion_error_code = error_code;
    }
}

inline __aicore__ void defer_flush(AsyncCtx & /*ctx*/) { __asm__ __volatile__("" ::: "memory"); }

}  // namespace pto2::detail

// slab_writer.h calls register_completion_condition and pto2::detail::defer_flush.
#include "platform_comm/async/slab_writer.h"
#endif

namespace pto2::detail {

inline __aicore__ void set_urma_error(AsyncCtx &ctx, int32_t error_code) {
    if (ctx.completion_error_code != nullptr && *ctx.completion_error_code == SIMPLER_ERROR_NONE) {
        defer_error(ctx, error_code);
    }
}

}  // namespace pto2::detail

// Kernel callers use this namespace for remote MR addressing.
namespace pto2::urma_backend {
using simpler::urma::peer_mr_base_addr;
using simpler::urma::peer_mr_ptr;
}  // namespace pto2::urma_backend

template <typename DstTensor, typename SrcTensor>
inline __aicore__ bool send_request_entry(AsyncCtx &ctx, UrmaRequestDescriptor<DstTensor, SrcTensor> desc) {
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    auto request = desc.op == UrmaOp::TPUT ?
                       simpler::comm::async::urma::tput(desc.dst, desc.src, desc.workspace, desc.remote_rank) :
                       simpler::comm::async::urma::tget(desc.dst, desc.src, desc.workspace, desc.remote_rank);
    request.domain = desc.domain;
    const auto result = simpler::comm::async::submit_request(writer, request);
    return !result.failed();
}

#if defined(PTO_URMA_SUPPORTED)
namespace simpler::urma {

#if !defined(__CPU_SIM)
struct LaneCqIo {
    __aicore__ uint32_t load_u32(uint64_t address) const {
        return ld_dev(reinterpret_cast<__gm__ uint32_t *>(address), 0);
    }
    __aicore__ uint64_t load_u64(uint64_t address) const {
        return ld_dev(reinterpret_cast<__gm__ uint64_t *>(address), 0);
    }
    __aicore__ void store_u32(uint64_t address, uint32_t value) const {
        __builtin_cce_st_dev(value, reinterpret_cast<__gm__ uint32_t *>(address), 0);
        dsb(DSB_DDR);
    }
};
#endif

// The lane must be the sole consumer until FIN publishes its deferred entries.
inline __aicore__ bool
wait_native_event(AsyncCtx &, const pto::comm::AsyncSession &session, const pto::comm::AsyncEvent &event) {
#if defined(__CPU_SIM)
    comm::async::HostAtomicIo io;
#else
    LaneCqIo io;
#endif
    return wait_native_rows(session, event, [&](const CompletionToken &token) __aicore__ {
        return comm::async::urma::poll(token, io);
    });
}

}  // namespace simpler::urma

template <typename DstTensor, typename SrcTensor>
inline __aicore__ bool
send_request_entry(AsyncCtx &ctx, UrmaRequestDescriptor<DstTensor, SrcTensor> desc, pto::comm::AsyncSession &session) {
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    auto request = desc.op == UrmaOp::TPUT ?
                       simpler::comm::async::urma::tput(desc.dst, desc.src, desc.workspace, desc.remote_rank) :
                       simpler::comm::async::urma::tget(desc.dst, desc.src, desc.workspace, desc.remote_rank);
    request.domain = desc.domain;
    const auto result = simpler::comm::async::submit_request(writer, request, session);
    return !result.failed();
}

inline __aicore__ bool send_request_entry(AsyncCtx &ctx, UrmaGatherRequest desc, pto::comm::AsyncSession &session) {
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    const simpler::comm::async::urma::GatherRequest request{
        desc.dst, desc.segments, desc.segment_count, desc.remote_rank
    };
    const auto result = simpler::comm::async::submit_request(writer, request, session);
    return !result.failed();
}

template <typename Request>
inline __aicore__ bool send_request_entry(AsyncCtx &ctx, Request desc, const __gm__ CommWorkspace &workspace) {
    pto::comm::AsyncSession session;
    auto *root = reinterpret_cast<__gm__ uint8_t *>(workspace.addr);
    if (simpler::urma::valid_domain_workspace(workspace) &&
        pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(root, session)) {
        return send_request_entry(ctx, desc, session);
    }
    simpler::comm::async::SlabCompletionWriter<AsyncCtx> writer{ctx};
    writer.fail(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    writer.publish();
    return false;
}
#endif
