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
#include "comm/async/backends/urma/submit.h"

#if defined(PTO_URMA_SUPPORTED)
namespace simpler::urma {

using comm::async::HbgCompletionWriter;

struct PercounterUrmaTokenCheck {
    const __gm__ UrmaRunBinding *domain;
    inline __aicore__ bool operator()(const CompletionToken &token) const {
        return simpler::percounter::urma_token_row_valid(token, *domain);
    }
};

using UrmaTensorBase = HbgCompletionWriter<AsyncCtx, PercounterUrmaTokenCheck>;
struct UrmaTensorWriter : UrmaTensorBase {
    __aicore__ __attribute__((noinline)) void fail(int32_t code) { UrmaTensorBase::fail(code); }
};

struct PerPeerRuntime : comm::async::urma::WriterRuntime<UrmaTensorWriter> {
    explicit __aicore__ PerPeerRuntime(UrmaTensorWriter &writer) :
        comm::async::urma::WriterRuntime<UrmaTensorWriter>(writer, UINT32_MAX) {}
};

// select_domain checks the peer, PER_PEER layout and queue tables before
// construction. Both bound and private sessions use that same workspace.
template <>
inline constexpr bool kCheckedPeerRows<PerPeerRuntime> = true;

// The chunk loop starts after reserve and ends before finish. Every target
// still goes through the original writer's serial, ownership and token checks.
struct ReservedUrmaRuntime {
    PerPeerRuntime &owner;

    __aicore__ bool capacity_available(uint64_t required) const {
        return owner.writer.error_code() == SIMPLER_ERROR_NONE && owner.pending_error == SIMPLER_ERROR_NONE &&
               owner.open && static_cast<uint64_t>(owner.registered) + required <= owner.reservation.capacity;
    }

    __aicore__ bool register_target(const CompletionTarget &target) { return owner.register_target(target); }

    __aicore__ void set_error(RequestError error) { owner.set_error(error); }
};

inline __aicore__ ReservedUrmaRuntime reserved_urma_runtime(PerPeerRuntime &runtime) { return {runtime}; }

// The HBG submitter closes the reservation through finish_submit.
inline __aicore__ bool complete_chunks(PerPeerRuntime &, bool submitted) { return submitted; }

// One AIV owns the validated group until the kernel returns. WriterRuntime bounds
// the registered prefix and closes the reservation before reporting a post error.
struct UrmaPutWriter {
    using Reservation = comm::async::CompletionReservation;
    AsyncCtx &ctx;
    __gm__ pto2::resident::AsyncGroupData *group;
    uint32_t first_row;
    uint32_t row_count;

    __aicore__ int32_t error_code() const { return group->error_code; }
    __aicore__ void fail(int32_t code) {
        if (group->error_code == SIMPLER_ERROR_NONE) group->error_code = code;
    }
    __aicore__ void publish() {}

    __aicore__ bool check_completion_capacity(uint64_t required) {
        const uint32_t count = group->count;
        if (count <= group->capacity) {
            if (group->reservation_limit != 0) return false;
            if (required <= group->capacity - count) return true;
        }
        fail(SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
        return false;
    }

    __aicore__ bool reserve(uint32_t upper_bound, Reservation &out) {
        const auto r = pto2::resident::detail::reserve_open_conditions(ctx.resident, group, upper_bound);
        out.opaque0 = r.serial;
        out.valid = r.serial != 0;
        out.capacity = r.capacity;
        return r.serial != 0;
    }

    __aicore__ bool commit(Reservation &, const CompletionToken &token) {
        const uint32_t row = static_cast<uint32_t>(token.addr >> 32);
        if (row - first_row >= row_count) {
            fail(SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
            return false;
        }
        pto2::resident::detail::append_reserved_condition(ctx.resident, group, token);
        return true;
    }

    __aicore__ bool finish(Reservation &out, uint32_t) {
        out.valid = false;
        pto2::resident::detail::close_reservation(group);
        return true;
    }
};

class PercounterRequestAdapter {
public:
    explicit __aicore__ PercounterRequestAdapter(AsyncCtx &ctx) :
        ctx_(ctx) {}

    template <typename PutOps = NativePutOps, typename Dst, typename Src>
    inline __aicore__ bool submit(
        UrmaRequestDescriptor<Dst, Src> desc, pto::comm::AsyncSession *bound, const __gm__ CommWorkspace *workspace
    ) {
        if (desc.op != UrmaOp::TGET && desc.op != UrmaOp::TPUT) return invalid();
        if (desc.domain && workspace && (desc.domain->addr != workspace->addr || desc.domain->size != workspace->size))
            return invalid();
        if (!select_domain(desc.workspace, desc.remote_rank, workspace ? workspace : desc.domain)) return false;
        if (!bound && desc.op == UrmaOp::TPUT) {
            UrmaPutWriter writer{ctx_, group_, desc.remote_rank * domain_->rows_per_peer, domain_->rows_per_peer};
            if (workspace) desc.domain = workspace;
            comm::async::urma::WriterRuntime<UrmaPutWriter> runtime{writer, UINT32_MAX};
            const bool submitted = submit_chunked_urma_request<PutOps>(runtime, desc);
            return !comm::async::urma::finish_submit(writer, runtime, submitted).failed();
        }
        if (workspace) desc.domain = workspace;
        UrmaTensorWriter writer{{ctx_, PercounterUrmaTokenCheck{domain_}}};
        PerPeerRuntime runtime{writer};
        const bool submitted = submit_chunked_urma_request(runtime, desc, bound);
        return !comm::async::urma::finish_submit(writer, runtime, submitted).failed();
    }

    inline __aicore__ bool
    submit(UrmaGatherRequest desc, pto::comm::AsyncSession *bound, const __gm__ CommWorkspace *workspace) {
        if (desc.dst == nullptr || desc.segments == nullptr || desc.segment_count != 1 || (!bound && !workspace))
            return invalid();
        auto *root = bound ? bound->contextGm : reinterpret_cast<__gm__ uint8_t *>(workspace->addr);
        const uint32_t peer = desc.remote_rank;
        if (!select_domain(root, peer, workspace)) return false;
        if (!valid_domain_workspace(domain_->workspace, domain_->workspace_bytes)) return invalid();
        pto::comm::AsyncSession session;
        if (!bound && !pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(root, peer, session)) return invalid();
        HbgCompletionWriter<AsyncCtx, PercounterUrmaTokenCheck> writer{ctx_, PercounterUrmaTokenCheck{domain_}};
        const comm::async::urma::GatherRequest request{desc.dst, desc.segments, desc.segment_count, peer};
        return !comm::async::submit_request(writer, request, bound ? *bound : session).failed();
    }

    inline __aicore__ bool wait(const pto::comm::AsyncSession &session, const pto::comm::AsyncEvent &event) {
        if (!bind_domain(session.contextGm, nullptr)) return false;
        // Empty native events have no peer encoded in their handle.
        if (event.handle && !valid_peer(static_cast<uint32_t>(event.handle >> pto::comm::urma::kUrmaHandleRankShift)))
            return invalid();
        const uint64_t sender = session.qpIdxBase / domain_->jetties_per_core;
        return wait_native_rows(session, event, [&](const CompletionToken &token) __aicore__ {
            return percounter::poll_urma(token, *domain_, sender + 1);
        });
    }

private:
    inline __aicore__ bool invalid() {
        pto2::detail::defer_error(ctx_, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        return false;
    }

    inline __aicore__ bool select_domain(__gm__ uint8_t *workspace, uint32_t peer, const __gm__ CommWorkspace *desc) {
        if (!bind_domain(workspace, desc)) return false;
        if (!valid_peer(peer)) return invalid();
        return true;
    }

    inline __aicore__ bool valid_peer(uint32_t peer) const {
        return peer < domain_->rank_count && peer != domain_->local_rank;
    }

    inline __aicore__ bool bind_domain(__gm__ uint8_t *workspace, const __gm__ CommWorkspace *desc) {
        using simpler::percounter::PercounterControl;
        group_ = pto2::detail::live_group(ctx_);
        if (!can_access_submission_workspace(workspace) || !group_ ||
            ctx_.resident.image_bytes < sizeof(PercounterControl))
            return invalid();
        const auto *control = reinterpret_cast<const __gm__ PercounterControl *>(ctx_.resident.image);
        if (control->image_bytes != ctx_.resident.image_bytes) return invalid();
        const uint64_t address = reinterpret_cast<uint64_t>(workspace);
        domain_ = simpler::percounter::find_urma_binding(*control, address);
        if (!domain_ || (desc && (desc->addr != address || desc->size != domain_->workspace_bytes)) ||
            !simpler::percounter::urma_workspace_valid(*domain_))
            return invalid();
        return true;
    }

    AsyncCtx &ctx_;
    __gm__ pto2::resident::AsyncGroupData *group_{};
    const __gm__ UrmaRunBinding *domain_{};
};

inline __aicore__ bool
wait_native_event(AsyncCtx &ctx, const pto::comm::AsyncSession &session, const pto::comm::AsyncEvent &event) {
    return PercounterRequestAdapter(ctx).wait(session, event);
}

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
