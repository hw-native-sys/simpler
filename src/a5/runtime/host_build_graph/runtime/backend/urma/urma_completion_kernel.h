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
#include <pto/pto-inst.hpp>
#endif

#include "async_context.h"

#include "backend/urma/urma_completion.h"
#include "platform_comm/async/hbg_writer.h"
#include "scheduler/wire_types.h"
#include "urma/urma_request.h"

#if defined(PTO_URMA_SUPPORTED)
namespace simpler::urma {

using comm::async::HbgCompletionWriter;

struct PercounterUrmaTokenCheck {
    const __gm__ UrmaRunBinding *domain;
    inline __aicore__ bool operator()(const CompletionToken &token) const {
        return simpler::percounter::urma_token_row_valid(token, *domain);
    }
};

class PercounterRequestAdapter {
public:
    explicit __aicore__ PercounterRequestAdapter(AsyncCtx &ctx) :
        ctx_(ctx) {}

    template <typename Dst, typename Src>
    inline __aicore__ bool submit(
        UrmaRequestDescriptor<Dst, Src> desc, pto::comm::AsyncSession *bound, const __gm__ CommWorkspace *workspace
    ) {
        if (desc.op != UrmaOp::TGET && desc.op != UrmaOp::TPUT) return invalid();
        if (desc.domain && workspace && (desc.domain->addr != workspace->addr || desc.domain->size != workspace->size))
            return invalid();
        if (!select_domain(desc.workspace, desc.remote_rank, workspace ? workspace : desc.domain)) return false;
        HbgCompletionWriter<AsyncCtx, PercounterUrmaTokenCheck> writer{ctx_, PercounterUrmaTokenCheck{domain_}};
        auto request = desc.op == UrmaOp::TPUT ?
                           comm::async::urma::tput(desc.dst, desc.src, desc.workspace, desc.remote_rank) :
                           comm::async::urma::tget(desc.dst, desc.src, desc.workspace, desc.remote_rank);
        request.domain = workspace ? workspace : desc.domain;
        const auto result =
            bound ? comm::async::submit_request(writer, request, *bound) : comm::async::submit_request(writer, request);
        return !result.failed();
    }

    template <typename Remote, typename Local>
    inline __aicore__ bool submit(
        UrmaSegmentedRequest<Remote, Local> desc, pto::comm::AsyncSession *bound, const __gm__ CommWorkspace *workspace
    ) {
        if (desc.remote_count != 1 || desc.remote == nullptr || (!bound && !workspace)) return invalid();
        auto *root = bound ? bound->contextGm : reinterpret_cast<__gm__ uint8_t *>(workspace->addr);
        if (!can_access_submission_workspace(root)) return invalid();
        const uint32_t peer = load_urma_counter(reinterpret_cast<uint64_t>(&desc.remote->peer));
        if (!select_domain(root, peer, workspace)) return false;
        if (!valid_domain_workspace(domain_->workspace, domain_->workspace_bytes)) return invalid();
        pto::comm::AsyncSession session;
        if (!bound && !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(root, peer, session)) return invalid();
        HbgCompletionWriter<AsyncCtx, PercounterUrmaTokenCheck> writer{ctx_, PercounterUrmaTokenCheck{domain_}};
        const comm::async::urma::SegmentedRequest<Remote, Local> request{
            desc.remote, desc.remote_count, desc.local, desc.local_count
        };
        return !comm::async::submit_request(writer, request, bound ? *bound : session).failed();
    }

private:
    inline __aicore__ bool invalid() {
        pto2::detail::defer_error(ctx_, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        return false;
    }

    inline __aicore__ bool select_domain(__gm__ uint8_t *workspace, uint32_t peer, const __gm__ CommWorkspace *desc) {
        using simpler::percounter::PercounterControl;
        if (!can_access_submission_workspace(workspace) || !async_ctx_is_deferred(ctx_) ||
            ctx_.resident.image_bytes < sizeof(PercounterControl))
            return invalid();
        const auto *control = reinterpret_cast<const __gm__ PercounterControl *>(ctx_.resident.image);
        if (control->image_bytes != ctx_.resident.image_bytes) return invalid();
        const uint64_t address = reinterpret_cast<uint64_t>(workspace);
        domain_ = simpler::percounter::find_urma_binding(*control, address);
        if (!domain_ || (desc && (desc->addr != address || desc->size != domain_->workspace_bytes)) ||
            peer >= domain_->rank_count || peer == domain_->local_rank ||
            !simpler::percounter::urma_workspace_valid(*domain_))
            return invalid();
        return true;
    }

    AsyncCtx &ctx_;
    const __gm__ UrmaRunBinding *domain_{};
};

}  // namespace simpler::urma
#endif

template <typename Dst, typename Src>
inline __aicore__ bool send_request_entry(AsyncCtx &ctx, UrmaRequestDescriptor<Dst, Src> desc) {
#if defined(PTO_URMA_SUPPORTED)
    simpler::urma::PercounterRequestAdapter runtime(ctx);
    return runtime.submit(desc, nullptr, nullptr);
#else
    (void)desc;
    pto2::detail::defer_error(ctx, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    return false;
#endif
}

template <typename Request>
inline __aicore__ bool send_request_entry(AsyncCtx &ctx, Request desc, pto::comm::AsyncSession &session) {
#if defined(PTO_URMA_SUPPORTED)
    simpler::urma::PercounterRequestAdapter runtime(ctx);
    return runtime.submit(desc, &session, nullptr);
#else
    (void)session;
    return send_request_entry(ctx, desc);
#endif
}

template <typename Request>
inline __aicore__ bool send_request_entry(AsyncCtx &ctx, Request desc, const __gm__ CommWorkspace &workspace) {
#if defined(PTO_URMA_SUPPORTED)
    simpler::urma::PercounterRequestAdapter runtime(ctx);
    return runtime.submit(desc, nullptr, &workspace);
#else
    (void)workspace;
    return send_request_entry(ctx, desc);
#endif
}
