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

#include "comm/async/backends/urma/detail/request.h"
#include "comm/async/backends/urma/completion.h"
#include "platform_comm/async/writer.h"

namespace simpler::urma {

inline __aicore__ bool queue_row_for(__gm__ uint8_t *workspace, uint32_t peer, uint32_t jetty, uint32_t &row) {
    if (workspace == nullptr) return false;
    auto *info = reinterpret_cast<__gm__ UrmaInfo *>(workspace);
    if (peer >= info->rankCount || info->jettiesPerCore == 0 ||
        info->jettiesPerCore > pto::comm::urma::kUrmaMaxJettiesPerCore || info->rowsPerPeer == 0)
        return false;
    if (info->layout == UrmaLayout::PER_PEER) {
        if (jetty >= info->rowsPerPeer || info->rowsPerPeer % info->jettiesPerCore != 0 ||
            static_cast<uint64_t>(info->rankCount) * info->rowsPerPeer != info->jettyCount)
            return false;
        row = peer * info->rowsPerPeer + jetty;
    } else if (info->layout == UrmaLayout::SHARED_POOL) {
        if (info->rowsPerPeer != 1 || info->jettyCount % info->jettiesPerCore != 0) return false;
        row = jetty;
    } else {
        return false;
    }
    return row < info->jettyCount && info->sqPtr != 0 && info->scqPtr != 0;
}

inline __aicore__ uint32_t load_urma_counter(uint64_t addr) {
    auto *ptr = reinterpret_cast<__gm__ uint32_t *>(addr);
#if defined(__CPU_SIM)
    return *reinterpret_cast<volatile uint32_t *>(ptr);
#else
    return ld_dev(ptr, 0);
#endif
}

struct UrmaQueuePosition {
    uint32_t head;
    uint32_t submitted;
    uint32_t completed_bb;
    uint32_t completed_cqe;
};

inline __aicore__ bool
urma_queue_has_room(__gm__ UrmaInfo *info, uint32_t row, uint64_t required, UrmaQueuePosition &position) {
    auto *wq = reinterpret_cast<__gm__ UrmaWQCtx *>(info->sqPtr) + row;
    auto *cq = reinterpret_cast<__gm__ UrmaCqCtx *>(info->scqPtr) + row;
    if (!wq->bufAddr || !wq->headAddr || !wq->dbAddr || wq->wqeShiftSize != 6 ||
        cq->dbMode != pto::comm::urma::UrmaDbMode::SW_DB ||
        !comm::async::urma::valid_row(
            cq->bufAddr, cq->tailAddr, cq->dbAddr, cq->cqeShiftSize, cq->depth, wq->tailAddr, wq->depth
        ) ||
        required > wq->depth || required > cq->depth) {
        return false;
    }
    const uint32_t head = load_urma_counter(wq->headAddr);
    const uint32_t cqe_tail = load_urma_counter(cq->tailAddr);
    const uint32_t bb_tail = load_urma_counter(wq->tailAddr);
    position = {head, wq->submittedWqeCount, bb_tail, cqe_tail};
    return static_cast<uint64_t>(head - bb_tail) + required <= wq->depth &&
           static_cast<uint64_t>(position.submitted - cqe_tail) + required <= cq->depth;
}

inline __aicore__ bool urma_queue_has_room(__gm__ UrmaInfo *info, uint32_t row, uint64_t required) {
    UrmaQueuePosition position;
    return urma_queue_has_room(info, row, required, position);
}

// Number of WQE sequence numbers in [0, end) selecting this jetty.
inline __aicore__ uint64_t jetty_prefix_count(uint64_t end, uint32_t jetties, uint32_t jetty) {
    return end / jetties + (jetty < end % jetties);
}

// Only a backend that has validated this peer and both complete queue tables
// for the same workspace may reuse the layout during preflight.
template <typename Runtime>
inline constexpr bool kCheckedPeerRows = false;

template <typename Runtime>
inline __aicore__ bool preflight_queue_row(__gm__ uint8_t *workspace, uint32_t peer, uint32_t jetty, uint32_t &row) {
    if constexpr (!kCheckedPeerRows<Runtime>) {
        return queue_row_for(workspace, peer, jetty, row);
    } else {
        const auto rows = reinterpret_cast<const __gm__ UrmaInfo *>(workspace)->rowsPerPeer;
        if (jetty >= rows) return false;
        row = peer * rows + jetty;
        return true;
    }
}

template <typename Runtime, typename Session>
inline __aicore__ bool
preflight_urma_request(Runtime &runtime, const Session &session, uint64_t chunks, uint32_t peer) {
    const uint32_t jetties = session.cfg.urma.qpCount;
    if (jetties == 0 || jetties > pto::comm::urma::kUrmaMaxJettiesPerCore || chunks > UINT32_MAX ||
        !runtime.capacity_available(chunks)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    if (!session.valid || session.engine != pto::comm::DmaEngine::URMA || session.contextGm == nullptr) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    auto *info = reinterpret_cast<__gm__ UrmaInfo *>(session.contextGm);
    const bool per_peer = kCheckedPeerRows<Runtime> || info->layout == UrmaLayout::PER_PEER;
    // At most UINT32_MAX chunks and eight jetties keep the product below 2^35.
    if (!per_peer && !runtime.capacity_available(chunks * jetties)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    // The ISA round-robin cursor wraps at 2^32, including for non-power-of-two widths.
    // A single per-peer queue receives every chunk even across sequence wrap.
    const uint64_t first = session.rt.urma.nextWqeSeq;
    const uint64_t end = first + chunks;
    constexpr uint64_t wrap = uint64_t{1} << 32;
    const uint64_t split = end < wrap ? end : wrap;
    for (uint32_t j = 0; j < jetties; ++j) {
        const uint64_t required = (kCheckedPeerRows<Runtime> ? jetties != 1 : per_peer) ?
                                      jetty_prefix_count(split, jetties, j) - jetty_prefix_count(first, jetties, j) +
                                          jetty_prefix_count(end - split, jetties, j) :
                                      chunks;
        uint32_t row = 0;
        if (session.qpIdxBase > UINT32_MAX - j ||
            !preflight_queue_row<Runtime>(session.contextGm, peer, session.qpIdxBase + j, row)) {
            runtime.set_error(RequestError::INVALID);
            return false;
        }
        if (!urma_queue_has_room(info, row, required)) {
            runtime.set_error(RequestError::INVALID);
            return false;
        }
    }
    return true;
}

template <typename Runtime, typename Event, typename Session>
inline __aicore__ bool register_urma_async_event_slot(
    Runtime &runtime, const Event &event, const Session &session, __gm__ uint8_t *workspace, uint32_t peer,
    uint32_t slot
) {
    const uint32_t count = event.urmaJettyCount;
    uint32_t row = 0;
    if (!session.valid || workspace == nullptr || session.contextGm != workspace ||
        event.engine != pto::comm::DmaEngine::URMA || event.engine != session.engine ||
        count != session.cfg.urma.qpCount || count > pto::comm::urma::kUrmaMaxJettiesPerCore ||
        event.urmaJettyBase != session.qpIdxBase || slot >= count || event.urmaActiveSlotMask != (1U << slot) ||
        !queue_row_for(workspace, peer, event.urmaJettyBase + slot, row)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (!runtime.capacity_available(1) ||
        !runtime.register_target(
            {workspace, row, event.urmaTargetBbPerJetty[slot], event.urmaTargetCqePerJetty[slot]}
        )) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    if (event.postFailed) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    return true;
}

#if defined(PTO_URMA_SUPPORTED)
#if !defined(__CPU_SIM)
inline __aicore__ pto::comm::AsyncEvent post_urma_gather(
    __gm__ uint8_t *dst, __gm__ const pto::comm::GatherSegment *segments, uint32_t count,
    pto::comm::AsyncSession &session, uint32_t peer
) {
    return pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(dst, segments, count, session, peer);
}
#endif

inline __aicore__ bool owns_queue_group(const pto::comm::AsyncSession &session) {
    if (!session.valid || session.engine != pto::comm::DmaEngine::URMA ||
        !can_access_submission_workspace(session.contextGm)) {
        return false;
    }
    // Building a session claims a new epoch and would invalidate the caller's staged work.
    auto *info = reinterpret_cast<__gm__ UrmaInfo *>(session.contextGm);
    const uint32_t width = info->jettiesPerCore;
    const uint32_t sender = static_cast<uint32_t>(get_block_idx() * get_subblockdim() + get_subblockid());
    const uint32_t bound = info->layout == UrmaLayout::SHARED_POOL ? info->jettyCount : info->rowsPerPeer;
    if (width == 0 || width > pto::comm::urma::kUrmaMaxJettiesPerCore || width != session.cfg.urma.qpCount ||
        width > bound || sender > (bound - width) / width || session.qpIdxBase != sender * width) {
        return false;
    }
    const auto *owner = pto::comm::urma::detail::GetUrmaOwnerHeader(session, info);
    return owner != nullptr && session.rt.urma.sessionEpoch != 0 && owner->activeEpoch == session.rt.urma.sessionEpoch;
}

inline __aicore__ bool can_submit(const pto::comm::AsyncSession &session) {
    return owns_queue_group(session) && session.submitMode == pto::comm::AsyncSubmitMode::IMMEDIATE &&
           session.rt.urma.pendingStateMask == 0 &&
           session.cfg.urma.cqePolicy == pto::comm::urma::UrmaCqePolicy::OneCqe;
}

// ISA Wait on ExternalPoller rows observes published tails. Drive each active
// row through the runtime's normal consumer before asking ISA to observe it.
template <typename Poll>
inline __aicore__ bool
wait_native_rows(const pto::comm::AsyncSession &session, const pto::comm::AsyncEvent &event, Poll poll) {
    using comm::async::CompletionPollState;
    namespace isa = pto::comm::urma;
    if (!owns_queue_group(session) || event.postFailed || event.engine != session.engine) return false;
    if (!event.handle) return event.urmaJettyCount == 0 && event.urmaActiveSlotMask == 0;
    if (event.urmaJettyBase != session.qpIdxBase || event.urmaJettyCount != session.cfg.urma.qpCount ||
        !event.urmaActiveSlotMask || (event.urmaActiveSlotMask >> event.urmaJettyCount) != 0)
        return false;
    const uint32_t peer = static_cast<uint32_t>(event.handle >> isa::kUrmaHandleRankShift);
    const auto *info = reinterpret_cast<const __gm__ UrmaInfo *>(session.contextGm);
    const uint64_t start = isa::detail::UrmaReadSystemCycle();
    uint32_t polls = 0;
    for (uint32_t slot = 0; slot < event.urmaJettyCount; ++slot) {
        if (!(event.urmaActiveSlotMask & (1U << slot))) continue;
        uint32_t row = 0;
        if (!queue_row_for(session.contextGm, peer, session.qpIdxBase + slot, row)) return false;
        const auto &cq = reinterpret_cast<const __gm__ UrmaCqCtx *>(info->scqPtr)[row];
        const auto &sq = reinterpret_cast<const __gm__ UrmaWQCtx *>(info->sqPtr)[row];
        const uint32_t bb = event.urmaTargetBbPerJetty[slot];
        const uint32_t cqe = event.urmaTargetCqePerJetty[slot];
        // The session policy can change after posting. Only published targets have a completion to wait for.
        if (cq.cqConsumer != isa::UrmaCqConsumer::ExternalPoller ||
            !comm::async::urma::has_reached(sq.bbProducer, bb) ||
            !comm::async::urma::has_reached(sq.submittedWqeCount, cqe))
            return false;
        const auto token = comm::async::urma::event_token(row, bb, cqe, reinterpret_cast<uint64_t>(session.contextGm));
        while (true) {
            const auto state = poll(token).state;
            if (state == CompletionPollState::READY) break;
            if (state != CompletionPollState::PENDING || isa::detail::UrmaPollTimedOut(start, ++polls)) return false;
        }
    }
    return event.Wait(session);
}

inline __aicore__ bool can_submit_one_cqe(const pto::comm::AsyncSession &session, uint32_t peer) {
    namespace isa = pto::comm::urma;
    __gm__ UrmaInfo *info = nullptr;
    __gm__ isa::UrmaQueueStage *stages = nullptr;
    return isa::detail::GetUrmaQueueStages(session, info, stages) &&
           isa::detail::ValidateUrmaQueueTransition(session, info, stages, isa::UrmaCqePolicy::OneCqe, peer);
}

template <typename Runtime>
inline __aicore__ bool
submit_gather_request(Runtime &runtime, UrmaGatherRequest desc, pto::comm::AsyncSession &session) {
    if (!can_submit(session) || desc.dst == nullptr || desc.segments == nullptr || desc.segment_count != 1) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    const uint32_t length = load_urma_counter(reinterpret_cast<uint64_t>(&desc.segments->length));
    const uint32_t peer = desc.remote_rank;
    auto *info = reinterpret_cast<__gm__ UrmaInfo *>(session.contextGm);
    const uint32_t width = session.cfg.urma.qpCount;
    if (length == 0 || length > pto::comm::urma::kUrmaMaxWqeTransferBytes || width == 0) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    // The one-WQE reservation covers a single segment with no unpublished prefix.
    const uint32_t slot = session.rt.urma.nextWqeSeq % width;
    const uint32_t jetty = session.qpIdxBase + slot;
    uint32_t row = 0;
    if (jetty < session.qpIdxBase || !queue_row_for(session.contextGm, peer, jetty, row) ||
        !urma_queue_has_room(info, row, 1) || !can_submit_one_cqe(session, peer)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (!runtime.reserve(1)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }

    const auto event = post_urma_gather(desc.dst, desc.segments, desc.segment_count, session, peer);
    const bool registered = register_urma_async_event_slot(runtime, event, session, session.contextGm, peer, slot);
    return runtime.finish() && registered;
}
#endif

template <typename Runtime, typename Event, typename Session>
inline __aicore__ bool register_urma_async_event(
    Runtime &runtime, const Event &event, const Session &session, __gm__ uint8_t *workspace, uint32_t peer
);

template <typename Runtime, typename DstTensor, typename SrcTensor, typename Session>
inline __aicore__ bool submit_urma_request_once(
    Runtime &runtime, UrmaRequestDescriptor<DstTensor, SrcTensor> desc, const Session &session, bool per_peer,
    uint32_t slot
) {
#if defined(PTO_URMA_SUPPORTED)
    pto::comm::AsyncEvent event;
    if (desc.op == UrmaOp::TGET) {
        event = pto::comm::TGET_ASYNC<pto::comm::DmaEngine::URMA>(desc.dst, desc.src, session, desc.remote_rank);
    } else {
        event = pto::comm::TPUT_ASYNC<pto::comm::DmaEngine::URMA>(desc.dst, desc.src, session, desc.remote_rank);
    }
    if (event.urmaJettyCount == 0) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (per_peer)
        return register_urma_async_event_slot(runtime, event, session, desc.workspace, desc.remote_rank, slot);
    return register_urma_async_event(runtime, event, session, desc.workspace, desc.remote_rank);
#else
    (void)desc;
    (void)session;
    (void)per_peer;
    (void)slot;
    runtime.set_error(RequestError::INVALID);
    return false;
#endif
}

#if defined(PTO_URMA_SUPPORTED)
template <typename Runtime>
inline __aicore__ Runtime &reserved_urma_runtime(Runtime &runtime) {
    return runtime;
}

template <typename Runtime>
inline __aicore__ bool complete_chunks(Runtime &runtime, bool submitted) {
    return runtime.finish() && submitted;
}

template <typename Runtime, typename DstTensor, typename SrcTensor, typename Session>
inline __aicore__ bool submit_tensor_chunks(
    Runtime &runtime, UrmaRequestDescriptor<DstTensor, SrcTensor> desc, Session &session, uint64_t elem_count
) {
    using RawDType = typename DstTensor::RawDType;
    const bool per_peer = reinterpret_cast<__gm__ UrmaInfo *>(desc.workspace)->layout == UrmaLayout::PER_PEER;
    const uint64_t chunks = chunk_count(elem_count * sizeof(RawDType));
    if (!preflight_urma_request(runtime, session, chunks, desc.remote_rank)) return false;
    const uint32_t jetties = session.cfg.urma.qpCount;
    const uint64_t capacity = per_peer ? chunks : chunks * jetties;
    if (!can_submit_one_cqe(session, desc.remote_rank)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (!runtime.reserve(capacity)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    auto &&post = reserved_urma_runtime(runtime);
    bool submitted = true;
    const uint64_t chunk_elems = pto::comm::urma::kUrmaMaxWqeTransferBytes / sizeof(RawDType);
    for (uint64_t offset = 0; offset < elem_count;) {
        const uint64_t remaining = elem_count - offset;
        const uint64_t current_elems = remaining < chunk_elems ? remaining : chunk_elems;
        auto dst_slice = make_tensor_slice(desc.dst, offset, current_elems);
        auto src_slice = make_tensor_slice(desc.src, offset, current_elems);
        UrmaRequestDescriptor<decltype(dst_slice), decltype(src_slice)> chunk_desc{
            desc.op, dst_slice, src_slice, desc.workspace, desc.remote_rank
        };
        // The ISA indexes staging with the full group width and advances its own cursor.
        const uint32_t slot = session.rt.urma.nextWqeSeq % jetties;
        if (!submit_urma_request_once(post, chunk_desc, session, per_peer, slot)) {
            submitted = false;
            break;
        }
        offset += current_elems;
    }
    return complete_chunks(runtime, submitted);
}

// The caller has checked a per-peer workspace and built a private, immediate session.
// Only this AIV posts to the row. A concurrent consumer can only increase the free space.
template <typename Ops, typename Runtime, typename Dst, typename Src>
inline __aicore__ bool submit_single_peer_put(
    Runtime &runtime, UrmaRequestDescriptor<Dst, Src> desc, pto::comm::AsyncSession &session, uint64_t count
) {
    using namespace pto::comm::urma;
    const uint64_t bytes = count * sizeof(typename Dst::RawDType);
    if (!runtime.capacity_available(1)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    auto *info = reinterpret_cast<__gm__ UrmaInfo *>(desc.workspace);
    const uint32_t peer = desc.remote_rank;
    const uint32_t row = peer * info->rowsPerPeer + session.qpIdxBase;
    UrmaQueuePosition position;
    __gm__ UrmaQueueStage *stages = nullptr;
    if (desc.dst.data() == nullptr || desc.src.data() == nullptr || !info->memPtr ||
        !urma_queue_has_room(info, row, 1, position) || !Ops::load_stages(session, info, stages) ||
        peer >= info->gatherQueueStageCapacity) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    // For PER_PEER with one jetty the stage index is the peer. Reject pending
    // work before any doorbell write, as in can_submit_one_cqe.
    const auto &stage = stages[peer];
    if (stage.initialized && (stage.nextBbSequence != stage.publishedBbSequence ||
                              stage.state == pto::comm::urma::UrmaQueueState::FinalQueued ||
                              stage.state == pto::comm::urma::UrmaQueueState::OpenNoCqePrefix)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    const auto *tmpl = Ops::checked_template(session, info, desc.dst.data(), bytes);
    if (!tmpl) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (!runtime.reserve(1)) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    // Direct PUT bypasses the ISA room check. Keep its producer-side cursors
    // within one ring of the next post using the tails validated above.
    reinterpret_cast<__gm__ UrmaWQCtx *>(info->sqPtr)[row].completedBb = position.completed_bb;
    reinterpret_cast<__gm__ UrmaCqCtx *>(info->scqPtr)[row].completedCqe = position.completed_cqe;
    Ops::post(session, info, row, *tmpl, desc.dst.data(), desc.src.data(), static_cast<uint32_t>(bytes), position);
    const bool registered = runtime.register_target({desc.workspace, row, position.head + 1, position.submitted + 1});
    return runtime.finish() && registered;
}

#if !defined(__CPU_SIM)
struct DevicePutOps {
    static inline __aicore__ bool load_stages(
        const pto::comm::AsyncSession &session, __gm__ UrmaInfo *&info, __gm__ pto::comm::urma::UrmaQueueStage *&stages
    ) {
        return pto::comm::urma::detail::GetUrmaQueueStages(session, info, stages);
    }

    using SqeTemplate = pto::comm::urma::detail::UrmaSqeTemplate;

    template <typename Dst>
    static inline __aicore__ const SqeTemplate *
    checked_template(const pto::comm::AsyncSession &session, __gm__ UrmaInfo *info, Dst dst, uint64_t bytes) {
        namespace isa = pto::comm::urma::detail;
        const auto &tmpl = isa::ResolveUrmaSqeTemplate(session, info, session.destRankId, session.qpIdxBase);
        return isa::UrmaTemplateCoversRemote(tmpl, reinterpret_cast<__gm__ uint8_t *>(dst), bytes) ? &tmpl : nullptr;
    }

    template <typename Dst, typename Src>
    static inline __aicore__ void post(
        const pto::comm::AsyncSession &session, __gm__ UrmaInfo *info, uint32_t row, const SqeTemplate &tmpl, Dst dst,
        Src src, uint32_t bytes, UrmaQueuePosition position
    ) {
        using namespace pto::comm::urma;
        auto *wq = reinterpret_cast<__gm__ UrmaWQCtx *>(info->sqPtr) + row;
        pto::comm::urma::detail::FillTransferWqeAt(
            wq, tmpl, reinterpret_cast<__gm__ uint8_t *>(dst), reinterpret_cast<__gm__ uint8_t *>(src), bytes,
            UrmaOpcode::WRITE, position.head, session
        );
        pto::comm::urma::detail::CommitPostedWqes(wq, position.head + 1, position.submitted + 1, session);
    }
};
using NativePutOps = DevicePutOps;
#else
using NativePutOps = void;
#endif

#endif

template <typename PutOps = void, typename Runtime, typename DstTensor, typename SrcTensor>
inline __aicore__ bool submit_chunked_urma_request(
    Runtime &runtime, UrmaRequestDescriptor<DstTensor, SrcTensor> desc,
    [[maybe_unused]] pto::comm::AsyncSession *bound = nullptr
) {
    using RawDType = typename DstTensor::RawDType;
    static_assert(std::is_same_v<RawDType, typename SrcTensor::RawDType>, "URMA transfer requires matching dtypes");
    if (!is_flat_contiguous_1d(desc.dst) || !is_flat_contiguous_1d(desc.src) ||
        tensor_element_count(desc.dst) != tensor_element_count(desc.src)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    const uint64_t elem_count = tensor_element_count(desc.dst);
    if (elem_count == 0) return true;
    if (elem_count > UINT64_MAX / sizeof(RawDType)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
#if defined(PTO_URMA_SUPPORTED)
    if (desc.domain && (!valid_domain_workspace(*desc.domain) ||
                        reinterpret_cast<__gm__ uint8_t *>(desc.domain->addr) != desc.workspace)) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (bound == nullptr) {
        pto::comm::AsyncSession session;
        if (can_access_submission_workspace(desc.workspace) &&
            pto::comm::BuildAsyncSession<pto::comm::DmaEngine::URMA>(desc.workspace, desc.remote_rank, session)) {
            if constexpr (!std::is_void_v<PutOps>) {
                if (session.cfg.urma.qpCount == 1 &&
                    elem_count <= pto::comm::urma::kUrmaMaxWqeTransferBytes / sizeof(RawDType))
                    return submit_single_peer_put<PutOps>(runtime, desc, session, elem_count);
            }
            return submit_tensor_chunks(runtime, desc, session, elem_count);
        }
    } else if (bound->contextGm == desc.workspace && can_submit(*bound)) {
        return submit_tensor_chunks(runtime, desc, *bound, elem_count);
    }
#endif
    runtime.set_error(RequestError::INVALID);
    return false;
}

template <typename Runtime, typename PtoAsyncEvent, typename PtoAsyncSession>
inline __aicore__ bool register_urma_async_event(
    Runtime &runtime, const PtoAsyncEvent &event, const PtoAsyncSession &session, __gm__ uint8_t *workspace,
    uint32_t peer
) {
    const uint32_t count = event.urmaJettyCount;
    if (count == 0) {
        if (event.postFailed || event.handle != 0) {
            runtime.set_error(RequestError::INVALID);
            return false;
        }
        return true;
    }
    if (!session.valid || session.contextGm != workspace || workspace == nullptr ||
        static_cast<uint32_t>(event.engine) != static_cast<uint32_t>(::pto::comm::DmaEngine::URMA) ||
        event.engine != session.engine || count > pto::comm::urma::kUrmaMaxJettiesPerCore ||
        event.urmaJettyBase < session.qpIdxBase ||
        static_cast<uint32_t>(event.urmaJettyBase) - session.qpIdxBase + count > session.cfg.urma.qpCount) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    const uint32_t mask = event.urmaActiveSlotMask;
    if (mask == 0 || (mask >> count) != 0) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    if (!runtime.capacity_available(__builtin_popcount(mask))) {
        runtime.set_error(RequestError::REGISTRATION_FAILED);
        return false;
    }
    uint32_t rows[pto::comm::urma::kUrmaMaxJettiesPerCore];
    for (uint32_t j = 0; j < count; ++j) {
        if ((mask & (1U << j)) == 0) continue;
        if (!queue_row_for(workspace, peer, event.urmaJettyBase + j, rows[j])) {
            runtime.set_error(RequestError::INVALID);
            return false;
        }
    }
    for (uint32_t j = 0; j < count; ++j) {
        if ((mask & (1U << j)) == 0) continue;
        CompletionTarget target{workspace, rows[j], event.urmaTargetBbPerJetty[j], event.urmaTargetCqePerJetty[j]};
        if (!runtime.register_target(target)) {
            runtime.set_error(RequestError::REGISTRATION_FAILED);
            return false;
        }
    }
    if (event.postFailed) {
        runtime.set_error(RequestError::INVALID);
        return false;
    }
    return true;
}

// Existing event consumers use the peer bound at session creation.
template <typename Runtime, typename Event, typename Session>
inline __aicore__ bool
register_urma_async_event(Runtime &runtime, const Event &event, const Session &session, __gm__ uint8_t *workspace) {
    return register_urma_async_event(runtime, event, session, workspace, session.destRankId);
}

}  // namespace simpler::urma

namespace simpler::comm::async {
namespace urma {

enum class Operation : uint8_t {
    TGET = 0,
    TPUT = 1,
};

template <typename Dst, typename Src>
struct TensorRequest {
    Operation operation{Operation::TGET};
    Dst dst;
    Src src;
    __gm__ uint8_t *workspace{nullptr};
    uint32_t remote_rank{0};
    const __gm__ CommWorkspace *domain{nullptr};
};

#if defined(PTO_URMA_SUPPORTED)
struct GatherRequest {
    __gm__ uint8_t *dst{nullptr};
    __gm__ const pto::comm::GatherSegment *segments{nullptr};
    uint32_t segment_count{0};
    uint32_t remote_rank{0};
};
#endif

template <typename Dst, typename Src>
inline __aicore__ TensorRequest<Dst, Src>
tget(const Dst &dst, const Src &src, __gm__ uint8_t *workspace, uint32_t remote_rank) {
    return TensorRequest<Dst, Src>{Operation::TGET, dst, src, workspace, remote_rank, nullptr};
}

template <typename Dst, typename Src>
inline __aicore__ TensorRequest<Dst, Src>
tput(const Dst &dst, const Src &src, __gm__ uint8_t *workspace, uint32_t remote_rank) {
    return TensorRequest<Dst, Src>{Operation::TPUT, dst, src, workspace, remote_rank, nullptr};
}

template <typename Writer>
inline __aicore__ bool check_writer_capacity(Writer &, uint64_t, long) {
    return true;
}

template <typename Writer>
inline __aicore__ auto check_writer_capacity(Writer &writer, uint64_t required, int)
    -> decltype(writer.check_completion_capacity(required)) {
    return writer.check_completion_capacity(required);
}

// Adapts a completion writer to the URMA runtime callbacks. Capacity is checked
// against completion_remaining() before reserve, so a full slab is reported as
// a registration failure rather than a later wait overflow.
template <typename Writer>
struct WriterRuntime {
    Writer &writer;
    uint32_t slab_remaining{UINT32_MAX};
    CompletionReservation reservation{};
    uint32_t registered{0};
    int32_t pending_error{SIMPLER_ERROR_NONE};
    bool open{false};

    __aicore__ WriterRuntime(Writer &writer_in, uint32_t remaining_in) :
        writer(writer_in),
        slab_remaining(remaining_in) {}

    __aicore__ bool capacity_available(uint64_t required) const {
        if (writer.error_code() != SIMPLER_ERROR_NONE || pending_error != SIMPLER_ERROR_NONE) return false;
        if (open) return static_cast<uint64_t>(registered) + required <= reservation.capacity;
        return required <= slab_remaining && check_writer_capacity(writer, required, 0);
    }

    __aicore__ bool reserve(uint64_t required) {
        if (open) return required <= reservation.capacity;
        if (required == 0 || required > slab_remaining || required > UINT32_MAX) return false;
        if (!::simpler::comm::async::reserve(writer, static_cast<uint32_t>(required), reservation)) return false;
        open = true;
        return true;
    }

    __aicore__ bool register_target(const ::simpler::urma::CompletionTarget &target) {
        if (!open || registered >= reservation.capacity) return false;
        const CompletionToken token = event_token(
            target.queue_row, target.target_bb, target.target_cqe, reinterpret_cast<uint64_t>(target.workspace)
        );
        if (!::simpler::comm::async::commit(writer, reservation, token)) return false;
        ++registered;
        return true;
    }

    __aicore__ void set_error(::simpler::urma::RequestError error) {
        const int32_t code = error == ::simpler::urma::RequestError::INVALID ? SIMPLER_ERROR_ASYNC_COMPLETION_INVALID :
                                                                               SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED;
        // The resident writer must finish the accepted prefix before latching a post error.
        if (open) {
            if (pending_error == SIMPLER_ERROR_NONE) pending_error = code;
        } else {
            fail(writer, code);
        }
    }

    __aicore__ bool finish() {
        if (!open) return true;
        const bool accepted = ::simpler::comm::async::finish(writer, reservation, registered);
        open = false;
        if (pending_error != SIMPLER_ERROR_NONE) fail(writer, pending_error);
        return accepted;
    }
};

template <typename Writer>
inline __aicore__ uint32_t writer_remaining(Writer &writer, long) {
    (void)writer;
    return UINT32_MAX;
}

template <typename Writer>
inline __aicore__ auto writer_remaining(Writer &writer, int) -> decltype(writer.completion_remaining()) {
    return writer.completion_remaining();
}

template <typename Writer>
inline __aicore__ SubmitResult finish_submit(Writer &writer, WriterRuntime<Writer> &runtime, bool submitted) {
    if (runtime.open && !runtime.finish()) submitted = false;
    const int32_t error = writer.error_code();
    publish(writer);
    if (error != SIMPLER_ERROR_NONE || !submitted) {
        const SubmitState state = runtime.registered == 0 ? SubmitState::REJECTED : SubmitState::PARTIAL_FAILURE;
        const int32_t code = error != SIMPLER_ERROR_NONE ? error : SIMPLER_ERROR_ASYNC_COMPLETION_INVALID;
        return {state, code, runtime.registered, runtime.registered};
    }
    if (runtime.registered == 0) return {SubmitState::COMPLETED_SYNCHRONOUSLY, SIMPLER_ERROR_NONE, 0, 0};
    return {SubmitState::ACCEPTED, SIMPLER_ERROR_NONE, runtime.registered, runtime.registered};
}

template <typename Writer, typename Dst, typename Src>
inline __aicore__ SubmitResult submit_request(Writer &writer, TensorRequest<Dst, Src> request) {
    WriterRuntime<Writer> runtime{writer, writer_remaining(writer, 0)};
    ::UrmaRequestDescriptor<Dst, Src> desc{
        request.operation == Operation::TPUT ? ::UrmaOp::TPUT : ::UrmaOp::TGET,
        request.dst,
        request.src,
        request.workspace,
        request.remote_rank,
        request.domain
    };
    const bool submitted = ::simpler::urma::submit_chunked_urma_request(runtime, desc, nullptr);
    return finish_submit(writer, runtime, submitted);
}

#if defined(PTO_URMA_SUPPORTED)
template <typename Writer, typename Dst, typename Src>
inline __aicore__
    SubmitResult submit_request(Writer &writer, TensorRequest<Dst, Src> request, pto::comm::AsyncSession &session) {
    WriterRuntime<Writer> runtime{writer, writer_remaining(writer, 0)};
    ::UrmaRequestDescriptor<Dst, Src> desc{
        request.operation == Operation::TPUT ? ::UrmaOp::TPUT : ::UrmaOp::TGET,
        request.dst,
        request.src,
        request.workspace,
        request.remote_rank,
        request.domain
    };
    const bool submitted = ::simpler::urma::submit_chunked_urma_request(runtime, desc, &session);
    return finish_submit(writer, runtime, submitted);
}

template <typename Writer>
inline __aicore__ SubmitResult submit_request(Writer &writer, GatherRequest request, pto::comm::AsyncSession &session) {
    WriterRuntime<Writer> runtime{writer, writer_remaining(writer, 0)};
    const ::UrmaGatherRequest desc{request.dst, request.segments, request.segment_count, request.remote_rank};
    const bool submitted = ::simpler::urma::submit_gather_request(runtime, desc, session);
    return finish_submit(writer, runtime, submitted);
}
#endif

}  // namespace urma

using urma::submit_request;

}  // namespace simpler::comm::async
