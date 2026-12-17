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
#include <limits>
#include <utility>

#include "calendar_group.h"

namespace {
CalendarGroupSpec spec() { return {1, {3, 7}, 12, 23, {{4, 8, 1, 0, true, 1}}, true}; }

TEST(CalendarGroup, SlotRetirementSignalsRegisteredSchedulersAndQuarantine) {
    CalendarStoragePool pool;
    auto left = std::make_shared<SchedulerWake>();
    auto right = std::make_shared<SchedulerWake>();
    auto now = CalendarExchange::Clock::now();
    CalendarAttempt owner(spec(), pool), a(spec(), pool), b(spec(), pool);
    ASSERT_TRUE(owner.reserve(now));
    ASSERT_FALSE(a.reserve(now, left));
    ASSERT_FALSE(a.reserve(now, left));
    ASSERT_FALSE(b.reserve(now, right));
    EXPECT_EQ(a.deadline(), now + CalendarExchange::timeout);
    owner.retire(true);
    EXPECT_EQ(left->generation, 1u);
    EXPECT_EQ(right->generation, 1u);
    ASSERT_TRUE(a.reserve(now, left));
    ASSERT_FALSE(b.reserve(now, right));
    a.cancel(true);
    a.retire(true);
    EXPECT_EQ(right->generation, 2u);
    EXPECT_THROW(b.reserve(now, right), std::runtime_error);
}

TEST(CalendarGroup, RetiringBeforeSubscriptionOrAfterWaiterShutdownDoesNotLoseAvailability) {
    CalendarStoragePool pool;
    CalendarAttempt owner(spec(), pool), next(spec(), pool), abandoned(spec(), pool);
    auto now = CalendarExchange::Clock::now();
    ASSERT_TRUE(owner.reserve(now));
    EXPECT_FALSE(abandoned.reserve(now, std::make_shared<SchedulerWake>()));
    abandoned.cancel();
    owner.retire(true);
    auto signal = std::make_shared<SchedulerWake>();
    EXPECT_TRUE(next.reserve(now, signal));
    EXPECT_EQ(signal->generation, 0u);
    next.retire(true);
}

TEST(CalendarGroup, ValidatesBeforeReservation) {
    CalendarStoragePool pool;
    auto s = spec();
    EXPECT_THROW(s.validate({7, 3}), std::invalid_argument);
    s.workers[1] = 3;
    EXPECT_THROW(s.validate(s.workers), std::invalid_argument);
    s = spec();
    s.storage[0].allocation = 0;
    EXPECT_THROW(s.validate(s.workers), std::invalid_argument);
    s = spec();
    s.storage[0].epoch = std::numeric_limits<uint64_t>::max();
    EXPECT_THROW(s.validate(s.workers), std::invalid_argument);
    s = spec();
    s.storage.resize(CalendarGroupSpec::max_storage_uses + 1, s.storage.front());
    EXPECT_THROW(s.validate(s.workers), std::length_error);
    s = spec();
    s.completion_covers_reset = false;
    EXPECT_THROW(s.validate(s.workers), std::invalid_argument);
}

TEST(CalendarGroup, AdmissionRequiresWholeGroupAndEachPermitIsConsumedOnce) {
    CalendarStoragePool pool;
    CalendarAttempt a(spec(), pool);
    ASSERT_TRUE(a.reserve());
    auto first = a.member(0);
    auto last = a.member(1);
    first.bind_template(1, first.attempt);
    last.bind_template(1, last.attempt);
    a.prepared(0, first);
    a.prepared(0, first);
    EXPECT_FALSE(a.committed());
    EXPECT_FALSE(first.consume());
    a.prepared(1, last);
    ASSERT_TRUE(a.committed());
    a.authorize(0, first);
    a.authorize(1, last);
    EXPECT_TRUE(first.consume());
    EXPECT_FALSE(first.consume());
    EXPECT_TRUE(last.consume());
    EXPECT_FALSE(last.consume());
    a.retire(true);
    a.retire(true);
}

TEST(CalendarGroup, EquivalentStorageSetsReusePublishedPlan) {
    CalendarStoragePool pool;
    auto original = spec();
    original.storage.push_back({4, 9, 1, 0, false, 1});
    CalendarAttempt first(original, pool);
    ASSERT_TRUE(first.reserve());
    const auto layout = first.member(0).storage_identity;
    for (uint32_t rank : {0u, 1u}) {
        auto member = first.member(rank);
        member.bind_template(1, member.attempt);
        first.prepared(rank, member);
    }
    ASSERT_TRUE(first.committed());
    first.retire(true);

    auto same = original;
    std::swap(same.storage[0], same.storage[1]);
    same.storage.push_back(same.storage[1]);
    same.storage[1].write = false;
    for (auto &use : same.storage)
        ++use.epoch;
    CalendarAttempt again(same, pool);
    ASSERT_TRUE(again.reserve());
    EXPECT_EQ(again.member(0).storage_identity, layout);
    EXPECT_EQ(again.member(0).previous_plan, 1u);
    again.retire(true);

    original.storage[0].write = false;
    CalendarAttempt readers(original, pool);
    ASSERT_TRUE(readers.reserve());
    EXPECT_NE(readers.member(0).storage_identity, layout);
    EXPECT_EQ(readers.member(0).previous_plan, 0u);
    readers.retire(true);
}

TEST(CalendarGroup, StaleReportIgnoredConflictOrCancellationAborts) {
    CalendarStoragePool pool;
    CalendarAttempt old(spec(), pool);
    ASSERT_TRUE(old.reserve());
    auto previous = old.member(1);
    old.cancel();
    old.retire(true);
    for (int error = 0; error < 6; ++error) {
        CalendarAttempt a(spec(), pool);
        ASSERT_TRUE(a.reserve());
        auto first = a.member(0);
        auto last = a.member(1);
        first.bind_template(1, first.attempt);
        last.bind_template(1, last.attempt);
        a.prepared(0, first);
        a.prepared(1, previous);
        EXPECT_FALSE(a.committed());
        EXPECT_FALSE(a.failed());
        if (error == 0) ++last.generation;
        if (error == 1) ++last.plan;
        if (error == 2) {
            ++first.template_id;
            a.prepared(0, first);
        }
        if (error == 3) a.cancel();
        if (error == 4) ++last.coordinator;
        if (error == 5) ++last.mapping_id;
        a.prepared(1, last);
        EXPECT_TRUE(a.failed());
        EXPECT_FALSE(a.committed());
        EXPECT_FALSE(first.consume());
        a.retire(true);
    }
}

TEST(CalendarGroup, PhysicalAliasesShareAcrossDomainsAndWaitForReset) {
    CalendarStoragePool pool;
    auto s = spec();
    s.storage[0].write = false;
    CalendarAttempt a(s, pool);
    ASSERT_TRUE(a.reserve());
    ++s.domain;
    ++s.storage[0].epoch;
    CalendarAttempt b(s, pool);
    ASSERT_TRUE(b.reserve());
    s.storage[0].write = true;
    CalendarAttempt c(s, pool);
    EXPECT_FALSE(c.reserve());
    s.storage[0].slot++;
    CalendarAttempt independent(s, pool);
    EXPECT_TRUE(independent.reserve());
    a.cancel();
    b.cancel();
    b.retire(true);
    EXPECT_FALSE(c.reserve());
    a.retire(true);
    ASSERT_TRUE(c.reserve());
    b.retire(true);
    a.retire(true);
    --s.storage[0].slot;
    CalendarAttempt d(s, pool);
    EXPECT_FALSE(d.reserve());
}

TEST(CalendarGroup, UncertainRetirementRequiresDistinctPhysicalStorage) {
    CalendarStoragePool pool;
    auto s = spec();
    CalendarAttempt a(s, pool);
    ASSERT_TRUE(a.reserve());
    auto first = a.member(0);
    auto last = a.member(1);
    first.bind_template(1, first.attempt);
    last.bind_template(1, last.attempt);
    a.prepared(0, first);
    a.prepared(1, last);
    ASSERT_TRUE(a.committed());
    ++last.template_id;
    a.prepared(1, last);
    EXPECT_TRUE(a.failed());
    a.retire(false);
    CalendarAttempt stale(s, pool);
    EXPECT_THROW(stale.reserve(), std::runtime_error);
    ++s.storage[0].generation;
    ++s.generation;
    CalendarAttempt recreated(s, pool);
    EXPECT_THROW(recreated.reserve(), std::runtime_error);
    ++s.domain;
    CalendarAttempt alias(s, pool);
    EXPECT_THROW(alias.reserve(), std::runtime_error);
    ++s.storage[0].allocation;
    CalendarAttempt fresh(s, pool);
    ASSERT_TRUE(fresh.reserve());
    fresh.retire(true);
    EXPECT_THROW(stale.reserve(), std::runtime_error);
}
}  // namespace

#include <future>

#include "ring.h"
#include "worker_manager.h"

TEST(CalendarGroup, SynchronousExchangeSeparatesRoundsAndCancelsWithoutMissingMember) {
    CalendarStoragePool pool;
    CalendarAttempt a(spec(), pool);
    ASSERT_TRUE(a.reserve());
    auto collect = [&](size_t rank) {
        CalendarExchange exchange(a.member(rank));
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        for (uint32_t round = 1; round <= 32; ++round) {
            uint32_t local = 2 * round + rank;
            uint32_t peers[2]{};
            ASSERT_EQ(group.allgather(group.context, &local, sizeof(local), peers, sizeof(peers)), 0);
            EXPECT_EQ(peers[0], 2 * round);
            EXPECT_EQ(peers[1], 2 * round + 1);
            peers[1] = 0;
            ASSERT_EQ(
                group.gather(group.context, &local, sizeof(local), rank ? nullptr : peers, rank ? 0 : sizeof(peers)), 0
            );
            EXPECT_EQ(peers[1], rank ? 0u : 2 * round + 1);
        }
        auto report = a.member(rank);
        exchange.report(report);
        EXPECT_EQ(report.allgather_bytes, 32 * sizeof(uint32_t));
        EXPECT_EQ(report.gather_bytes, 32 * sizeof(uint32_t));
    };
    auto first = std::async(std::launch::async, collect, 0);
    collect(1);
    first.get();
    CalendarExchange exchange(a.member(1));
    CalendarPreparedPlan result{};
    auto group = exchange.descriptor(result);
    a.cancel();
    uint32_t peers[2]{};
    EXPECT_NE(group.allgather(group.context, &result.flags, sizeof(uint32_t), peers, sizeof(peers)), 0);
    a.retire(true);
}

TEST(CalendarGroup, OneLateSenderWakesAllReadersAndFencesTheNextRound) {
    CalendarStoragePool pool;
    auto members = spec();
    members.workers = {0, 1, 2, 3, 4, 5, 6, 7};
    CalendarAttempt attempt(members, pool);
    ASSERT_TRUE(attempt.reserve());
    constexpr unsigned ranks = 8;
    std::array<std::promise<void>, ranks> attached;
    auto send = [&](unsigned rank) {
        CalendarExchange exchange(attempt.member(rank));
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        exchange.on_first_wait = [&] {
            attached[rank].set_value();
        };
        for (unsigned round = 0; round < 32; ++round) {
            unsigned payload = ranks * round + rank;
            unsigned peers[ranks]{};
            ASSERT_EQ(group.allgather(group.context, &payload, sizeof(payload), peers, sizeof(peers)), 0);
            for (unsigned r = 0; r < ranks; ++r)
                EXPECT_EQ(peers[r], ranks * round + r);
        }
    };
    std::vector<std::future<void>> readers;
    for (unsigned r = 1; r < ranks; ++r)
        readers.push_back(std::async(std::launch::async, send, r));
    for (unsigned r = 1; r < ranks; ++r)
        EXPECT_EQ(attached[r].get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    send(0);
    for (auto &reader : readers)
        reader.get();
    attempt.cancel();
    attempt.retire(true);
}

TEST(CalendarGroup, PresencePublicationDoesNotAwaitReadAcknowledgements) {
    CalendarStoragePool pool;
    CalendarAttempt seed(spec(), pool);
    ASSERT_TRUE(seed.reserve());
    for (auto rank : {0u, 1u}) {
        auto report = seed.member(rank);
        report.bind_template(1, report.attempt);
        seed.prepared(rank, report);
    }
    ASSERT_TRUE(seed.committed());
    seed.retire(true);

    CalendarAttempt attempt(spec(), pool);
    ASSERT_TRUE(attempt.reserve());
    std::promise<void> published, resume;
    auto peer = std::async(std::launch::async, [&] {
        CalendarExchange exchange(attempt.member(1));
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        exchange.on_first_wait = [&] {
            published.set_value();
            EXPECT_EQ(resume.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
        };
        uint8_t local = 3, peers[2]{};
        ASSERT_EQ(group.allgather(group.context, &local, 1, peers, sizeof(peers)), 0);
        EXPECT_EQ(peers[0], 1);
        EXPECT_EQ(peers[1], 3);
    });
    ASSERT_EQ(published.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    CalendarExchange exchange(attempt.member(0));
    CalendarPreparedPlan result{};
    auto group = exchange.descriptor(result);
    bool waited = false;
    exchange.on_first_wait = [&] {
        waited = true;
        resume.set_value();
    };
    uint8_t local = 1, peers[2]{};
    EXPECT_EQ(group.allgather(group.context, &local, 1, peers, sizeof(peers)), 0);
    EXPECT_FALSE(waited);
    EXPECT_EQ(peers[1], 3);
    if (!waited) resume.set_value();
    peer.get();
    attempt.retire(true);
}

TEST(CalendarGroup, MappingReuseRequiresRetirementAndRejectsStaleAttempts) {
    CalendarStoragePool pool;
    std::array<CalendarExchange::MappingCache, 2> mappings;
    CalendarPermit stale{};
    for (unsigned step = 0; step != 4; ++step) {
        CalendarAttempt attempt(spec(), pool);
        ASSERT_TRUE(attempt.reserve());
        if (step == 0) stale = attempt.member(0);
        else {
            ASSERT_EQ(attempt.member(0).mapping_id, stale.mapping_id);
            ASSERT_NE(attempt.member(0).attempt, stale.attempt);
            EXPECT_THROW(CalendarExchange(stale, mappings[0]), std::runtime_error);
        }
        const auto send = [&](unsigned rank) {
            auto report = attempt.member(rank);
            CalendarExchange exchange(report, mappings[rank]);
            CalendarPreparedPlan result{};
            auto group = exchange.descriptor(result);
            if (step != 0) {
                uint8_t local = (step == 2 && rank == 1) ? 0 : 1, peers[2]{};
                ASSERT_EQ(group.allgather(group.context, &local, 1, peers, sizeof(peers)), 0);
                EXPECT_EQ(peers[0], 1);
                EXPECT_EQ(peers[1], step == 2 ? 0 : 1);
            }
            const bool cold = step == 0 || step == 2;
            if (cold) {
                uint32_t local = 2 * step + rank, peers[2]{};
                ASSERT_EQ(group.allgather(group.context, &local, sizeof(local), peers, sizeof(peers)), 0);
                EXPECT_EQ(peers[0], 2 * step);
                EXPECT_EQ(peers[1], 2 * step + 1);
            }
            exchange.report(report);
            EXPECT_EQ(report.mappings, step == 0 ? (rank == 0 ? 2u : 1u) : 0u);
            EXPECT_EQ(report.sync_points, (step != 0) + (cold ? 2u : 0u));
            report.bind_template(1, cold ? report.attempt : report.expected_identity);
            attempt.prepared(rank, report);
        };
        auto peer = std::async(std::launch::async, send, 1);
        send(0);
        peer.get();
        ASSERT_TRUE(attempt.committed());
        attempt.retire(true);
        EXPECT_THROW(CalendarExchange(stale, mappings[0]), std::runtime_error);
    }

    CalendarAttempt holding(spec(), pool);
    ASSERT_TRUE(holding.reserve());
    auto live = holding.member(0);
    CalendarExchange attached(live, mappings[0]);
    for (unsigned rank : {0u, 1u}) {
        auto report = holding.member(rank);
        report.bind_template(1, report.expected_identity);
        holding.prepared(rank, report);
    }
    ASSERT_TRUE(holding.committed());
    holding.retire(true);
    CalendarAttempt next(spec(), pool);
    ASSERT_TRUE(next.reserve());
    EXPECT_NE(next.member(0).mapping_id, live.mapping_id);
    EXPECT_THROW(CalendarExchange(live, mappings[0]), std::runtime_error);
}

TEST(CalendarGroup, ReattachedMemberCannotReuseConsumedPeerPacket) {
    CalendarStoragePool pool;
    CalendarAttempt attempt(spec(), pool);
    ASSERT_TRUE(attempt.reserve());
    const auto exchange_one = [&](unsigned rank, uint32_t value) {
        CalendarExchange exchange(attempt.member(rank));
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        uint32_t peers[2]{};
        return group.allgather(group.context, &value, sizeof(value), peers, sizeof(peers));
    };
    auto peer = std::async(std::launch::async, exchange_one, 1, 42);
    EXPECT_EQ(exchange_one(0, 23), 0);
    ASSERT_EQ(peer.get(), 0);
    // A second handle for rank zero has no corresponding rank-one send.
    EXPECT_NE(exchange_one(0, 99), 0);
    attempt.cancel();
    attempt.retire(true);
}

TEST(CalendarGroup, CancellationInterruptsLiveExchangeWithoutAnotherSend) {
    CalendarStoragePool pool;
    CalendarAttempt attempt(spec(), pool);
    ASSERT_TRUE(attempt.reserve());
    std::promise<void> attached;
    auto peer = std::async(std::launch::async, [&] {
        CalendarExchange exchange(attempt.member(1));
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        uint32_t payload = 23, peers[2]{};
        exchange.on_first_wait = [&] {
            attached.set_value();
        };
        return group.allgather(group.context, &payload, sizeof(payload), peers, sizeof(peers));
    });
    EXPECT_EQ(attached.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    attempt.cancel();
    EXPECT_EQ(peer.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_NE(peer.get(), 0);
    attempt.retire(true);
}

TEST(CalendarGroup, InconsistentCollectiveCancelsAllMembers) {
    CalendarStoragePool pool;
    CalendarAttempt attempt(spec(), pool);
    ASSERT_TRUE(attempt.reserve());
    std::promise<void> attached;
    auto exchange_one = [&](unsigned rank) {
        CalendarExchange exchange(attempt.member(rank));
        if (rank)
            exchange.on_first_wait = [&] {
                attached.set_value();
            };
        CalendarPreparedPlan result{};
        auto group = exchange.descriptor(result);
        uint32_t payload = rank, peers[2]{};
        if (rank) return group.gather(group.context, &payload, sizeof(payload), nullptr, 0);
        return group.allgather(group.context, &payload, sizeof(payload), peers, sizeof(peers));
    };
    auto peer = std::async(std::launch::async, exchange_one, 1);
    EXPECT_EQ(attached.get_future().wait_for(std::chrono::seconds(5)), std::future_status::ready);
    EXPECT_NE(exchange_one(0), 0);
    EXPECT_EQ(peer.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    EXPECT_NE(peer.get(), 0);
    attempt.cancel();
    attempt.retire(true);
}

TEST(CalendarGroup, ActiveMailboxCannotForceReleaseBeforeLastNativePreparation) {
    for (bool cancel : {false, true}) {
        CalendarStoragePool pool;
        Ring ring;
        ring.init(0);
        auto slot = ring.alloc(0, 0).slot;
        auto &s = *ring.slot_state(slot);
        s.reset();
        s.run_id = 13;
        s.pipeline_lease = {0, 0, 7};
        s.is_group_ = true;
        s.task_args_list.resize(2);
        s.remote_sidecars.resize(2);
        s.target_worker_ids = {3, 7};
        s.calendar = std::make_shared<CalendarAttempt>(spec(), pool);
        ASSERT_TRUE(s.calendar->reserve());
        alignas(8) std::array<char, MAILBOX_SIZE> mailbox[2]{};
        LocalMailboxEndpoint left(3, mailbox[0].data(), MAILBOX_SIZE, -1, 1, true);
        LocalMailboxEndpoint right(7, mailbox[1].data(), MAILBOX_SIZE, -1, 1, true);
        WorkerEndpointProgress progress;
        EXPECT_THROW(left.submit_progress(&ring, {slot, 0, 15, false, false}), std::invalid_argument);
        left.submit_progress(&ring, {slot, 0, 16, false, true});
        right.submit_progress(&ring, {slot, 1, 17, false, true});
        auto &a = *mailbox_run_entry(mailbox[0].data(), 0);
        auto &b = *mailbox_run_entry(mailbox[1].data(), 0);
        auto staged = static_cast<int32_t>(MailboxState::FRAME_STAGED);
        auto activated = static_cast<int32_t>(MailboxState::ACTIVATE);
        a.calendar.bind_template(1, a.calendar.attempt);
        a.preparation_disposition = static_cast<int32_t>(MailboxPreparationDisposition::NATIVE_PREPARED);
        b.preparation_disposition = static_cast<int32_t>(MailboxPreparationDisposition::VALIDATED_ONLY);
        a.state = b.state = staged;
        left.activate_progress(13);
        right.activate_progress(13);
        left.poll_progress(progress);
        right.poll_progress(progress);
        EXPECT_EQ(a.state, staged);
        EXPECT_EQ(b.state, staged);
        EXPECT_FALSE(a.calendar.consume());
        if (cancel) right.request_peer_cancel(13);
        b.calendar.bind_template(1, b.calendar.attempt);
        b.preparation_disposition = a.preparation_disposition;
        right.poll_progress(progress);
        left.poll_progress(progress);
        EXPECT_EQ(a.state, activated);
        EXPECT_EQ(b.state, activated);
        EXPECT_EQ(a.calendar.consume(), !cancel);
        EXPECT_EQ(b.calendar.consume(), !cancel);
        EXPECT_EQ(a.peer_cancel_requested, cancel);
        EXPECT_EQ(b.peer_cancel_requested, cancel);
        s.calendar->retire(true);
        ring.shutdown();
    }
}

TEST(CalendarGroup, TrainingPublishedCohortHitInvalidationAndStorageLayout) {
    CalendarStoragePool pool;
    auto s = spec();
    s.samples = 3;
    CalendarAttempt first(s, pool);
    ASSERT_TRUE(first.reserve());
    auto left = first.member(0);
    auto right = first.member(1);
    left.bind_template(1, left.attempt);
    right.bind_template(1, right.attempt);
    left.flags = CALENDAR_PLAN_TRAIN_NEXT;
    first.prepared(0, left);
    first.prepared(1, right);
    ASSERT_TRUE(first.committed());
    first.retire(true);
    ++s.storage[0].epoch;
    CalendarAttempt train(s, pool);
    ASSERT_TRUE(train.reserve());
    auto rank = train.member(0);
    EXPECT_EQ(rank.storage_identity, left.storage_identity);
    EXPECT_NE(rank.attempt, left.attempt);
    EXPECT_EQ(rank.mapping_id, left.mapping_id);
    CalendarPreparedPlan result{};
    CalendarExchange mapping(rank);
    auto group = mapping.descriptor(result);
    EXPECT_EQ(group.samples, 3u);
    EXPECT_EQ(group.plan_version, 1u);
    ASSERT_TRUE(group.capabilities & CALENDAR_GROUP_TRAIN);
    rank.bind_template(2, left.attempt);
    auto other = train.member(1);
    other.bind_template(2, left.attempt);
    train.prepared(0, rank);
    train.prepared(1, other);
    ASSERT_TRUE(train.committed());
    train.retire(true);
    CalendarAttempt hit(s, pool);
    ASSERT_TRUE(hit.reserve());
    EXPECT_EQ(hit.member(0).previous_plan, 2u);
    EXPECT_EQ(hit.member(1).train, 0u);
    hit.cancel();
    hit.retire(true);
    CalendarAttempt cold(s, pool);
    ASSERT_TRUE(cold.reserve());
    EXPECT_EQ(cold.member(0).previous_plan, 0u);
    cold.cancel();
    cold.retire(true);
    ++s.storage[0].slot;
    CalendarAttempt new_slot(s, pool);
    ASSERT_TRUE(new_slot.reserve());
    EXPECT_NE(new_slot.member(0).storage_identity, rank.storage_identity);
}

TEST(CalendarGroup, PublicationHistoryEvictsOldestAndRejectsExpiredIdentity) {
    CalendarStoragePool pool;
    uint64_t oldest = 0;
    for (int step = 0; step <= CALENDAR_MAX_PUBLICATIONS; ++step) {
        CalendarAttempt attempt(spec(), pool);
        ASSERT_TRUE(attempt.reserve());
        if (!step) oldest = attempt.member(0).attempt;
        for (unsigned rank : {0u, 1u}) {
            auto report = attempt.member(rank);
            report.bind_template(1, report.attempt);
            attempt.prepared(rank, report);
        }
        ASSERT_TRUE(attempt.committed());
        attempt.retire(true);
    }
    CalendarAttempt stale(spec(), pool);
    ASSERT_TRUE(stale.reserve());
    auto report = stale.member(0);
    report.bind_template(1, oldest);
    stale.prepared(0, report);
    EXPECT_TRUE(stale.failed());
    EXPECT_FALSE(stale.committed());
    EXPECT_FALSE(report.consume());
    stale.retire(true);
}

TEST(CalendarGroup, RepeatingAuthorizationCannotIssueAnotherPermit) {
    CalendarStoragePool pool;
    CalendarAttempt attempt(spec(), pool);
    ASSERT_TRUE(attempt.reserve());
    auto first = attempt.member(0), last = attempt.member(1);
    first.bind_template(1, first.attempt);
    last.bind_template(1, last.attempt);
    attempt.prepared(0, first);
    attempt.prepared(1, last);
    ASSERT_TRUE(attempt.authorize(0, first));
    ASSERT_TRUE(first.consume());
    EXPECT_FALSE(attempt.authorize(0, first));
    EXPECT_FALSE(first.consume());
    EXPECT_TRUE(attempt.failed());
    EXPECT_FALSE(attempt.authorize(1, last));
}

TEST(CalendarGroup, AuthorizationRequiresOriginalSampleBinding) {
    for (bool change_count : {false, true}) {
        CalendarStoragePool pool;
        CalendarAttempt a(spec(), pool);
        ASSERT_TRUE(a.reserve());
        auto left = a.member(0), right = a.member(1);
        left.bind_template(1, left.attempt);
        right.bind_template(1, right.attempt);
        a.prepared(0, left);
        a.prepared(1, right);
        ASSERT_TRUE(a.committed());
        if (change_count) ++left.samples;
        else left.flags = CALENDAR_PLAN_TRAIN_NEXT;
        EXPECT_FALSE(a.authorize(0, left));
        EXPECT_TRUE(a.failed());
        EXPECT_FALSE(a.authorize(1, right));
        EXPECT_FALSE(left.consume());
        EXPECT_FALSE(right.consume());
    }
}

TEST(CalendarGroup, PrepareTimeoutCancelsWithoutAnyPermit) {
    CalendarStoragePool pool;
    CalendarAttempt a(spec(), pool);
    ASSERT_TRUE(a.reserve());
    auto first = a.member(0);
    first.bind_template(1, first.attempt);
    a.prepared(0, first);
    EXPECT_TRUE(a.failed(CalendarExchange::Clock::time_point::max()));
    auto late = a.member(1);
    late.bind_template(1, late.attempt);
    a.prepared(1, late);
    EXPECT_FALSE(a.committed());
    EXPECT_FALSE(a.authorize(0, first));
    EXPECT_FALSE(a.authorize(1, late));
    a.retire(true);
}

TEST(CalendarGroup, ConflictRetryHasBoundAndNoPartialReservation) {
    CalendarStoragePool pool;
    CalendarAttempt a(spec(), pool);
    ASSERT_TRUE(a.reserve());
    auto two = spec();
    two.storage.push_back({2, 3, 1, 0, true, 1});
    CalendarAttempt blocked(two, pool);
    EXPECT_FALSE(blocked.reserve());
    EXPECT_THROW(blocked.reserve(CalendarExchange::Clock::time_point::max()), std::runtime_error);
    two.storage.erase(two.storage.begin());
    CalendarAttempt independent(two, pool);
    ASSERT_TRUE(independent.reserve());
    a.cancel();
    a.retire(true);
    independent.cancel();
    independent.retire(true);
}
