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

#include <gtest/gtest.h>

#include <cstddef>

#include "async_condition_writer.h"

#include "inner_kernel.h"
#include "runtime_types.h"
#include "../urma_queue_fixture.h"
#define SIMPLER_URMA_TEST_NO_NATIVE 1
#include "../urma_request_fixture.h"
#include "backend/urma/urma_completion_kernel.h"

namespace {
using simpler::percounter::poll_urma;
using simpler::percounter::urma_token_valid;
using simpler::percounter::UrmaPollCache;

struct CoreObserver : simpler::test::UrmaQueueFixture {
    UrmaRowOwner owners[simpler::test::kRows]{};
    UrmaRunBinding binding{addr(), workspace_size(), reinterpret_cast<uint64_t>(owners), 1, 4, 2, 1};

    CoreObserver() { info.jettiesPerCore = 1; }

    CompletionToken event(uint32_t bb, uint32_t cqe, uint32_t row = 0) {
        return {(uint64_t{row} << 32) | bb, cqe, COMPLETION_ENGINE_URMA, COMPLETION_TYPE_URMA_EVENT_HANDLE, addr()};
    }
};

TEST(HbgUrma, ExclusiveProbeChecksRingPositionBeforeAnyStore) {
    for (uint32_t mode : {0U, 1U, 2U, 3U}) {
        CoreObserver q;
        const uint32_t target = mode == 3 ? 0 : 1;
        q.sq_head[0] = q.sq[0].submittedWqeCount = target;
        q.sq_tail[0] = q.cq_tail[0] = target - 1;
        q.cq_doorbell[0] = 42;
        q.set_cqe(0, target - 1, false);
        UrmaPollCache probe{};
        bool exclusive = false;
        ASSERT_EQ(
            poll_urma(q.event(target, target), q.binding, 1, &probe, &exclusive).state, CompletionPollState::PENDING
        );
        ASSERT_TRUE(exclusive);
        ASSERT_EQ(probe.poll_exclusive_inline([] {}), CompletionPollState::PENDING);
        q.set_cqe(0, target - 1, true, mode == 1, 0, mode == 3 ? 15 : (mode == 2 ? 1 : 8));
        const bool ok = mode == 0 || mode == 3;
        EXPECT_EQ(probe.poll_exclusive_inline([] {}), ok ? CompletionPollState::READY : CompletionPollState::FAILED);
        EXPECT_EQ(q.cq_tail[0], ok ? target : target - 1);
        EXPECT_EQ(q.sq_tail[0], ok ? target : target - 1);
        EXPECT_EQ(q.cq_doorbell[0], ok ? target : 42);
        EXPECT_EQ(q.owners[0].verified_targets, 0U);
        EXPECT_EQ(q.owners[0].value, 0U);
    }
}

TEST(HbgUrma, ExclusiveAdmissionUsesTheSealedCqeAndPublishedSqHead) {
    for (uint32_t head : {1U, 2U}) {
        CoreObserver q;
        // The observer can see the doorbell head before the producer's cached counter.
        q.sq_head[0] = head;
        q.sq[0].submittedWqeCount = 0;
        UrmaPollCache probe{};
        bool exclusive = false;
        ASSERT_EQ(poll_urma(q.event(1, 1), q.binding, 1, &probe, &exclusive).state, CompletionPollState::PENDING);
        ASSERT_TRUE(probe.valid());
        EXPECT_EQ(exclusive, head == 1);
        EXPECT_EQ(q.owners[0].exclusive_span, head == 1 ? 1U : 0U);
        EXPECT_EQ(q.cq_tail[0], 0U);
        EXPECT_EQ(q.sq_tail[0], 0U);
    }
}

TEST(HbgUrma, ExclusiveCandidateUsesLockedPrefixForBusyMultipleAndRetiredRows) {
    CoreObserver q;
    q.sq_head[0] = q.sq[0].submittedWqeCount = 2;
    q.set_cqe(0, 0, true);
    q.set_cqe(0, 1, true);
    UrmaPollCache cache{};
    bool armed = true;
    const auto poll = [&] {
        return poll_urma(q.event(2, 2), q.binding, 1, &cache, &armed).state;
    };
    q.owners[0].value = UrmaRowOwner::inspecting;
    EXPECT_EQ(poll(), CompletionPollState::PENDING);
    EXPECT_FALSE(armed);
    q.owners[0].value = 0;
    EXPECT_EQ(poll(), CompletionPollState::READY);
    EXPECT_FALSE(armed);
    EXPECT_EQ(q.owners[0].verified_targets, (uint64_t{2} << 32) | 2);
    EXPECT_EQ(poll(), CompletionPollState::READY);
    EXPECT_FALSE(armed);
}

struct Invocation {
    alignas(128) pto2::resident::AsyncGroupData group{};
    alignas(128) DeferredCompletionEntry entries[4]{};
    pto2::resident::AsyncWriter writer{reinterpret_cast<uint8_t *>(this), sizeof(*this), 1, 0, 0};

    Invocation() {
        group.generation = writer.generation;
        group.capacity = 4;
        group.entries_offset = offsetof(Invocation, entries);
        group.entries_bytes = pto2::resident::async_group_entry_bytes(group.capacity);
    }
};

#if !defined(PTO_URMA_SUPPORTED)
TEST(HbgUrma, SimWithoutPtoUrmaRejectsTensorRequests) {
    Invocation call;
    AsyncCtx ctx{};
    ctx.resident_enabled = 1;
    ctx.resident = call.writer;
    uint8_t workspace{};
    const auto get = UrmaTget(0, 0, &workspace, 1);
    const auto put = UrmaTput(0, 0, &workspace, 1);
    EXPECT_FALSE(send_request_entry(ctx, get));
    EXPECT_FALSE(send_request_entry(ctx, put, CommWorkspace{}));
    EXPECT_EQ(call.group.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
    EXPECT_EQ(call.group.count, 0u);
    EXPECT_EQ(call.group.reservation_limit, 0u);
}
#endif

TEST(HbgUrma, CountersAndUrmaShareTheFourSlots) {
    using namespace pto2::resident;
    CoreObserver row;
    Invocation call;
    const CompletionToken counter{0x10080, 1, COMPLETION_ENGINE_SDMA, COMPLETION_TYPE_COUNTER, 0};
    for (unsigned i = 0; i < 3; ++i)
        ASSERT_TRUE(register_completion_condition(call.writer, counter));
    const auto last = reserve_conditions(call.writer, 1);
    const auto token = row.event(0, 0);
    ASSERT_TRUE(detail::commit_validated_condition(call.writer, last, token, urma_token_valid(token, row.binding, 1)));
    ASSERT_TRUE(finish_reservation(call.writer, last, 1));
    EXPECT_EQ(call.entries[3].backend_cookie, row.addr());
    EXPECT_EQ(call.entries[3].addr, 0u);
    EXPECT_EQ(reserve_conditions(call.writer, 1).serial, 0u);
    EXPECT_EQ(call.group.count, 4u);
    EXPECT_EQ(call.group.error_code, SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW);
}

TEST(HbgUrma, FailedRegistrationOrFinishKeepsEarlierTarget) {
    using namespace pto2::resident;
    CoreObserver row;
    for (const bool bad_target : {false, true}) {
        Invocation call;
        const auto first = reserve_conditions(call.writer, 1);
        const auto token = row.event(3, 1);
        ASSERT_TRUE(
            detail::commit_validated_condition(call.writer, first, token, urma_token_valid(token, row.binding, 1))
        );
        ASSERT_TRUE(finish_reservation(call.writer, first, 1));
        const auto next = reserve_conditions(call.writer, 1);
        if (bad_target) {
            auto foreign = token;
            ++foreign.backend_cookie;
            EXPECT_FALSE(
                detail::commit_validated_condition(
                    call.writer, next, foreign, urma_token_valid(foreign, row.binding, 1)
                )
            );
        } else {
            EXPECT_FALSE(finish_reservation(call.writer, next, 1));
        }
        EXPECT_FALSE(seal_conditions(call.writer));
        EXPECT_EQ(AsyncPublicationState{call.group.state}, AsyncPublicationState::FAILED);
        EXPECT_EQ(call.group.count, 1u);
        EXPECT_EQ(call.entries[0].addr, token.addr);
        EXPECT_EQ(call.entries[0].backend_cookie, row.addr());
    }
}

TEST(HbgUrma, BusyRowAndPendingPrefixLeaveBothTargetsAlone) {
    CoreObserver row;
    row.owners[0].value = 1;
    row.set_cqe(0, 0, true, 0, 0, 1);
    EXPECT_EQ(poll_urma(row.event(2, 1), row.binding, 1).state, CompletionPollState::PENDING);
    EXPECT_EQ(row.owners[0].value, 1u);
    row.owners[0].value = 0;
    EXPECT_EQ(poll_urma(row.event(3, 2), row.binding, 1).state, CompletionPollState::PENDING);
    EXPECT_EQ(row.cq_tail[0], 0u);
    EXPECT_EQ(row.cq_doorbell[0], 0u);
    EXPECT_EQ(row.sq_tail[0], 0u);
    EXPECT_EQ(row.owners[0].value, 0u);
    row.set_cqe(0, 1, true, 1);
    EXPECT_EQ(poll_urma(row.event(3, 2), row.binding, 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(row.cq_tail[0], 0u);
    EXPECT_EQ(row.sq_tail[0], 0u);
}

TEST(HbgUrma, OnlyTheFirstMissingCqeArmsAProbeAndABusyRetryKeepsIt) {
    CoreObserver row;
    row.binding.jetties_per_core = row.info.jettiesPerCore = 2;
    UrmaPollCache probe{};
    const auto target = row.event(3, 2);
    row.owners[0].value = UrmaRowOwner::inspecting;
    EXPECT_EQ(poll_urma(target, row.binding, 1, &probe).state, CompletionPollState::PENDING);
    EXPECT_FALSE(probe.valid());
    row.owners[0].value = 0;
    row.set_cqe(0, 0, true, 0, 0, 1);
    ASSERT_EQ(poll_urma(target, row.binding, 1, &probe).state, CompletionPollState::PENDING);
    // The same group can have a later condition that is already ready.
    row.set_cqe(1, 0, true);
    ASSERT_EQ(poll_urma(row.event(1, 1, 1), row.binding, 1, &probe).state, CompletionPollState::READY);
    ASSERT_TRUE(probe.valid());
    EXPECT_FALSE(probe.needs_locked_poll());
    EXPECT_FALSE(probe.target_reached());
    row.owners[0].value = UrmaRowOwner::inspecting;
    row.set_cqe(0, 1, true, 0, 0, 2);
    EXPECT_TRUE(probe.needs_locked_poll());
    EXPECT_EQ(probe.poll_locked().state, CompletionPollState::PENDING);
    EXPECT_TRUE(probe.valid());
    EXPECT_EQ(row.owners[0].value, UrmaRowOwner::inspecting);
    EXPECT_EQ(row.cq_tail[0], 0u);
    EXPECT_EQ(row.sq_tail[0], 0u);
    row.owners[0].value = 0;
    ASSERT_EQ(probe.poll_locked().state, CompletionPollState::READY);
    EXPECT_EQ(row.cq_tail[0], 2u);
    EXPECT_EQ(row.sq_tail[0], 3u);
    EXPECT_EQ(row.cq_doorbell[0], 2u);
    EXPECT_EQ(row.owners[0].verified_targets, (uint64_t{2} << 32) | 3);
    EXPECT_EQ(row.owners[0].value, 0u);
}

TEST(HbgUrma, LockedRetryChecksErrorsAcrossTheWholeCqePrefix) {
    for (const uint32_t failed : {0u, 1u}) {
        CoreObserver row;
        UrmaPollCache probe{};
        ASSERT_EQ(poll_urma(row.event(2, 2), row.binding, 1, &probe).state, CompletionPollState::PENDING);
        ASSERT_TRUE(probe.valid());
        if (failed == 1) {
            row.set_cqe(0, 0, true);
            ASSERT_TRUE(probe.needs_locked_poll());
            ASSERT_EQ(probe.poll_locked().state, CompletionPollState::PENDING);
            EXPECT_FALSE(probe.needs_locked_poll());
        }
        row.set_cqe(0, failed, true, 1);
        ASSERT_TRUE(probe.needs_locked_poll());
        const auto result = probe.poll_locked();
        EXPECT_EQ(result.state, CompletionPollState::FAILED);
        EXPECT_EQ(result.error_code, SIMPLER_ERROR_ASYNC_COMPLETION_INVALID);
        EXPECT_EQ(row.cq_tail[0], 0u);
        EXPECT_EQ(row.sq_tail[0], 0u);
        EXPECT_EQ(row.cq_doorbell[0], 0u);
        EXPECT_EQ(row.owners[0].verified_targets, 0u);
        EXPECT_EQ(row.owners[0].value, 0u);
    }
}

TEST(HbgUrma, CqTailCatchesAReusedProbeSlotAfterAnOddLap) {
    CoreObserver row;
    UrmaPollCache probe{};
    ASSERT_EQ(poll_urma(row.event(1, 1), row.binding, 1, &probe).state, CompletionPollState::PENDING);
    ASSERT_TRUE(probe.valid());
    constexpr uint32_t depth = simpler::test::kDepth;
    for (uint32_t seq = 0; seq < depth; ++seq)
        row.set_cqe(0, seq, true);
    ASSERT_EQ(poll_urma(row.event(depth, depth), row.binding, 1).state, CompletionPollState::READY);
    row.set_cqe(0, depth, true);
    constexpr uint32_t newer = depth + 1;
    ASSERT_EQ(poll_urma(row.event(newer, newer), row.binding, 1).state, CompletionPollState::READY);
    EXPECT_FALSE(probe.needs_locked_poll());
    ASSERT_TRUE(probe.target_reached());
    EXPECT_EQ(probe.poll_locked().state, CompletionPollState::READY);
    EXPECT_EQ(row.cq_tail[0], newer);
    EXPECT_EQ(row.sq_tail[0], newer);
    EXPECT_EQ(row.cq_doorbell[0], newer);
    EXPECT_EQ(row.owners[0].verified_targets, (uint64_t{newer} << 32) | newer);
}

TEST(HbgUrma, RejectsHardwareDoorbellWithoutPublishing) {
    CoreObserver row;
    row.cq[0].dbMode = pto::comm::urma::UrmaDbMode::HW_DB;
    row.set_cqe(0, 0, true);
    const auto result = poll_urma(row.event(1, 1), row.binding, 1);
    EXPECT_EQ(result.state, CompletionPollState::FAILED);
    EXPECT_EQ(row.cq_tail[0], 0u);
    EXPECT_EQ(row.cq_doorbell[0], 0u);
    EXPECT_EQ(row.sq_tail[0], 0u);
    EXPECT_EQ(row.owners[0].value, 0u);
}

TEST(HbgUrma, RejectsInconsistentCompletionTargetsWithoutPublishing) {
    CoreObserver row;
    row.set_cqe(0, 2, true);
    row.set_cqe(0, 3, true);
    row.cq_tail[0] = 2;
    row.cq_doorbell[0] = 2;
    row.sq_tail[0] = 5;
    for (const auto token :
         {row.event(5, 3), row.event(6, 2), row.event(6, 4), row.event(5, 1), row.event(4, 2), row.event(4, 0)}) {
        EXPECT_EQ(poll_urma(token, row.binding, 1).state, CompletionPollState::FAILED);
        EXPECT_EQ(row.cq_tail[0], 2u);
        EXPECT_EQ(row.cq_doorbell[0], 2u);
        EXPECT_EQ(row.sq_tail[0], 5u);
        EXPECT_EQ(row.owners[0].value, 0u);
    }
}

TEST(HbgUrma, RejectsBbTargetsNotProvedByTheCqePrefix) {
    struct Target {
        uint32_t bb, cqe, entry_idx;
    };
    for (const auto target : {Target{2, 1, 0}, Target{2, 1, 2}, Target{3, 2, 0}}) {
        CoreObserver row;
        row.set_cqe(0, 0, true, 0, 0, target.entry_idx);
        if (target.cqe == 2) row.set_cqe(0, 1, true);
        EXPECT_EQ(poll_urma(row.event(target.bb, target.cqe), row.binding, 1).state, CompletionPollState::FAILED);
        EXPECT_EQ(row.cq_tail[0], 0u);
        EXPECT_EQ(row.cq_doorbell[0], 0u);
        EXPECT_EQ(row.sq_tail[0], 0u);
        EXPECT_EQ(row.owners[0].value, 0u);
        EXPECT_EQ(row.owners[0].verified_targets, 0u);
    }
}

TEST(HbgUrma, PublishesTheExactMultiblockPrefixAcrossWrap) {
    CoreObserver row;
    row.sq_tail[0] = UINT32_MAX - 1;
    row.cq_tail[0] = UINT32_MAX;
    row.set_cqe(0, UINT32_MAX, true, 0, 0, 0);
    row.set_cqe(0, 0, true, 0, 0, 3);

    EXPECT_EQ(poll_urma(row.event(4, 1), row.binding, 1).state, CompletionPollState::READY);
    EXPECT_EQ(row.cq_tail[0], 1u);
    EXPECT_EQ(row.cq_doorbell[0], 1u);
    EXPECT_EQ(row.sq_tail[0], 4u);
    EXPECT_EQ(row.owners[0].value, 0u);
    EXPECT_EQ(row.owners[0].verified_targets, (uint64_t{1} << 32) | 4);
}

TEST(HbgUrma, WrappedEntryIndexProvesOnlyTheBbPrefixAtTheCurrentTail) {
    for (const uint32_t wrap : {simpler::test::kDepth, uint32_t{1} << 16}) {
        CoreObserver row;
        row.cq_tail[0] = row.cq_doorbell[0] = row.sq_tail[0] = wrap - 1;
        row.set_cqe(0, wrap - 1, true, 0, 0, wrap - 1);
        row.set_cqe(0, wrap, true, 0, 0, wrap);

        EXPECT_EQ(poll_urma(row.event(wrap + 2, wrap + 1), row.binding, 1).state, CompletionPollState::FAILED);
        EXPECT_EQ(row.cq_tail[0], wrap - 1);
        EXPECT_EQ(row.cq_doorbell[0], wrap - 1);
        EXPECT_EQ(row.sq_tail[0], wrap - 1);
        EXPECT_EQ(row.owners[0].verified_targets, 0u);

        ASSERT_EQ(poll_urma(row.event(wrap + 1, wrap + 1), row.binding, 1).state, CompletionPollState::READY);
        EXPECT_EQ(row.cq_tail[0], wrap + 1);
        EXPECT_EQ(row.cq_doorbell[0], wrap + 1);
        EXPECT_EQ(row.sq_tail[0], wrap + 1);
        EXPECT_EQ(row.owners[0].verified_targets, (uint64_t{wrap + 1} << 32) | (wrap + 1));
    }
}

TEST(HbgUrma, NewerObserverCanSettleBeforeOlderObserver) {
    CoreObserver row;
    row.cq_tail[0] = 8;
    row.sq_tail[0] = 8;
    row.sq_doorbell[0] = 123;
    for (uint32_t seq = 8; seq < 12; ++seq)
        row.set_cqe(0, seq, true);
    EXPECT_EQ(poll_urma(row.event(12, 12), row.binding, 1).state, CompletionPollState::READY);
    EXPECT_EQ(poll_urma(row.event(10, 10), row.binding, 1).state, CompletionPollState::READY);
    EXPECT_EQ(row.cq_tail[0], 12u);
    EXPECT_EQ(row.sq_tail[0], 12u);
    EXPECT_EQ(row.cq_doorbell[0], 12u);
    EXPECT_EQ(row.sq_doorbell[0], 123u);
}

TEST(HbgUrma, ZeroPackedTargetAfterWrapStillRequiresTheBoundPeerAndSender) {
    CoreObserver row;
    const auto token = row.event(0, 0);
    ASSERT_EQ(token.addr, 0u);
    EXPECT_FALSE(urma_token_valid(token, row.binding, 0));
    EXPECT_FALSE(urma_token_valid(token, row.binding, 2));
    auto foreign = row.binding;
    ++foreign.workspace;
    EXPECT_FALSE(urma_token_valid(token, foreign, 1));
    row.cq_tail[0] = row.sq_tail[0] = UINT32_MAX;
    row.set_cqe(0, UINT32_MAX, false);
    EXPECT_EQ(poll_urma(token, row.binding, 1).state, CompletionPollState::PENDING);
    row.set_cqe(0, UINT32_MAX, true);
    EXPECT_EQ(poll_urma(token, row.binding, 1).state, CompletionPollState::READY);
    EXPECT_EQ(row.sq_tail[0], 0u);
    EXPECT_EQ(row.cq_tail[0], 0u);
}

TEST(HbgUrma, AProbeCanTrackZeroTargetsAcrossSequenceWrap) {
    CoreObserver row;
    const auto token = row.event(0, 0);
    row.cq_tail[0] = row.sq_tail[0] = UINT32_MAX;
    row.set_cqe(0, UINT32_MAX, false);
    UrmaPollCache probe{};
    ASSERT_EQ(poll_urma(token, row.binding, 1, &probe).state, CompletionPollState::PENDING);
    ASSERT_TRUE(probe.valid());
    EXPECT_FALSE(probe.needs_locked_poll());
    EXPECT_FALSE(probe.target_reached());
    row.set_cqe(0, UINT32_MAX, true);
    EXPECT_TRUE(probe.needs_locked_poll());
    EXPECT_EQ(probe.poll_locked().state, CompletionPollState::READY);
    EXPECT_EQ(row.sq_tail[0], 0u);
    EXPECT_EQ(row.cq_tail[0], 0u);
}

TEST(HbgUrma, IndependentJettyCanRetireWhileFirstRowIsBusy) {
    CoreObserver row;
    row.binding.jetties_per_core = row.info.jettiesPerCore = 2;
    row.owners[0].value = 1;
    row.set_cqe(1, 0, true, 0, 0, 1);
    EXPECT_EQ(poll_urma(row.event(2, 1, 0), row.binding, 1).state, CompletionPollState::PENDING);
    EXPECT_EQ(poll_urma(row.event(2, 1, 1), row.binding, 1).state, CompletionPollState::READY);
    EXPECT_EQ(row.sq_tail[1], 2u);
    EXPECT_EQ(row.cq_tail[1], 1u);
    EXPECT_EQ(row.cq_doorbell[1], 1u);
    EXPECT_EQ(row.sq_tail[0], 0u);
    EXPECT_EQ(row.owners[0].value, 1u);
    EXPECT_EQ(row.owners[1].value, 0u);
}

TEST(HbgUrma, RefusesMisalignedOwnerAndOutOfBoundsNativeQueueTable) {
    CoreObserver row;
    const auto token = row.event(1, 1);
    row.set_cqe(0, 0, true);

    auto invalid = row.binding;
    ++invalid.row_owner;
    EXPECT_EQ(poll_urma(token, invalid, 1).state, CompletionPollState::FAILED);

    invalid = row.binding;
    --invalid.workspace_bytes;
    EXPECT_EQ(poll_urma(token, invalid, 1).state, CompletionPollState::FAILED);
    EXPECT_EQ(row.cq_tail[0], 0u);
    EXPECT_EQ(row.owners[0].value, 0u);
}

TEST(HbgUrma, ResolveDomainAndValidatePeerSenderAndJettyBeforePolling) {
    CoreObserver a, b;
    b.binding.rank_count = 4;
    b.binding.rows_per_peer = 8;
    b.binding.jetties_per_core = 2;
    struct Image {
        simpler::percounter::PercounterControl control;
        UrmaRunBinding domains[2];
    } image{{}, {a.binding, b.binding}};
    image.control.image_bytes = sizeof(image);
    image.control.urma = {offsetof(Image, domains), 2};
    auto relocated = image;
    using simpler::percounter::find_urma_binding;
    EXPECT_EQ(find_urma_binding(image.control, a.addr()), image.domains);
    EXPECT_EQ(find_urma_binding(relocated.control, b.addr()), relocated.domains + 1);
    EXPECT_EQ(find_urma_binding(image.control, 42), nullptr);
    for (const uint64_t invalid : {uint64_t{0}, uint64_t{offsetof(Image, domains) + 1}, UINT64_MAX}) {
        relocated.control.urma.offset = invalid;
        EXPECT_EQ(find_urma_binding(relocated.control, a.addr()), nullptr);
    }
    relocated.control.urma.offset = offsetof(Image, domains);
    relocated.control.image_bytes = offsetof(Image, domains) + 2 * sizeof(UrmaRunBinding) - 1;
    EXPECT_EQ(find_urma_binding(relocated.control, a.addr()), nullptr);
    relocated.control.image_bytes = UINT64_MAX;
    relocated.control.urma.offset = UINT64_MAX - 127;
    EXPECT_EQ(find_urma_binding(relocated.control, a.addr()), nullptr);
    relocated.control.image_bytes = sizeof(relocated);
    relocated.control.urma.offset = offsetof(Image, domains);
    relocated.control.urma.count = UINT32_MAX;
    EXPECT_EQ(find_urma_binding(relocated.control, a.addr()), nullptr);
    // Local rank 1, physical AIV 2: jetties 0 and 1 to remote rank 3 own rows 28 and 29.
    for (uint32_t index : {28u, 29u})
        EXPECT_TRUE(urma_token_valid(b.event(2, 1, index), b.binding, 3));
    for (uint32_t invalid : {12u, 27u, 30u, 36u})
        EXPECT_FALSE(urma_token_valid(b.event(2, 1, invalid), b.binding, 3));
    EXPECT_FALSE(urma_token_valid(b.event(2, 1, 28), a.binding, 3));
    EXPECT_FALSE(urma_token_valid(b.event(2, 1, 28), b.binding, 5));
    // A mismatch between the retained geometry and the published workspace must not reach the queue arrays.
    EXPECT_EQ(poll_urma(b.event(2, 1, 28), b.binding, 3).state, CompletionPollState::FAILED);
}
}  // namespace
