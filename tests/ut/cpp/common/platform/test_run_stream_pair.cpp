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

#include <chrono>
#include <cstdint>
#include <future>
#include <thread>
#include <utility>
#include <vector>

#include "host/device_health_state.h"
#include "host/run_stream_pair.h"
#include "host/run_stream_pair_pool.h"

namespace {

using CompletionStatus = RunStreamPair::CompletionStatus;

// Stand-ins for the PreparedExecution addresses the runner passes as owners.
// Distinct values so no linker's identical-data folding can give the two
// constants one address — the tests compare owners by address.
const int kRunA = 1;
const int kRunB = 2;
const void *const kOwnerA = &kRunA;
const void *const kOwnerB = &kRunB;

// Distinct fake handles allow a destroy failure to target either stream.
class FakeStreams {
public:
    RunStreamIdentities ids;

    int create(void **out) {
        if (create_failures_ > 0) {
            --create_failures_;
            return -7;
        }
        *out = reinterpret_cast<void *>(++next_handle_);
        live_.push_back(*out);
        return 0;
    }

    std::vector<int> destroy_rcs;
    size_t destroy_calls{0};

    int destroy(void *stream) {
        ++destroy_calls;
        if (!destroy_rcs.empty()) {
            const int rc = destroy_rcs.front();
            destroy_rcs.erase(destroy_rcs.begin());
            if (rc != 0) return rc;
        }
        if (fail_destroy_once_ && stream == fail_destroy_once_) {
            fail_destroy_once_ = nullptr;
            return -13;
        }
        if (destroy_failures_ > 0) {
            --destroy_failures_;
            return -13;
        }
        for (auto it = live_.begin(); it != live_.end(); ++it) {
            if (*it == stream) {
                live_.erase(it);
                return 0;
            }
        }
        ADD_FAILURE() << "destroyed a handle that was not live";
        return -1;
    }

    void record_boundaries(const RunStreamPair &pair) {
        for (void *stream : {pair.aicpu(), pair.aicore()}) {
            const auto id = static_cast<int32_t>(reinterpret_cast<uintptr_t>(stream));
            ids.note(id, pair.identity_slot(stream));
        }
    }

    void fail_next_destroys(int n) { destroy_failures_ = n; }
    void fail_destroy_once(void *stream) { fail_destroy_once_ = stream; }
    void fail_next_creates(int n) { create_failures_ = n; }
    size_t live_count() const { return live_.size(); }

private:
    std::vector<void *> live_;
    uintptr_t next_handle_{0};
    void *fail_destroy_once_{nullptr};
    int destroy_failures_{0};
    int create_failures_{0};
};

RunStreamPair make_pair(FakeStreams &fake) {
    return RunStreamPair(
        [&fake](void **out) {
            return fake.create(out);
        },
        [&fake](void *s) {
            return fake.destroy(s);
        }
    );
}

// Ready, submit and complete one run, the shape every reuse test starts from.
void run_once(RunStreamPair &pair, const void *owner) {
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(owner), 0);
    ASSERT_EQ(pair.retire(CompletionStatus::Complete, owner), 0);
}

TEST(RunStreamPair, ProvenRetirementRemovesOnlyNamedOwnerAndRetainsObserverLease) {
    FakeStreams fake;
    auto pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    auto lease = pair.retain();
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    const std::chrono::milliseconds timeout(100);
    RunStreamPair::RetirementReceipt first, second;
    EXPECT_EQ(pair.retire_proven(kOwnerB, timeout, second), PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_EQ(pair.mark_submitted(kOwnerB), 0);
    ASSERT_EQ(pair.retire_proven(kOwnerA, timeout, first), 0);
    EXPECT_EQ(pair.live_owner_count(), 1u);
    auto pending = [](void *, void *) {
        return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
    };
    EXPECT_EQ(pair.poll(kOwnerA, pending), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_EQ(pair.poll(kOwnerB, pending), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    ASSERT_EQ(pair.retire_proven(kOwnerB, timeout, second), 0);
    EXPECT_EQ(pair.poll(kOwnerA, pending), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_EQ(pair.poll(kOwnerA, pending, &second), SIMPLER_NATIVE_RUN_POLL_ERROR);
    EXPECT_EQ(pair.poll(kOwnerA, pending, &first), SIMPLER_NATIVE_RUN_POLL_COMPLETE);
    EXPECT_FALSE(pair.exclusive_available());
    EXPECT_EQ(lease->aicore, pair.aicore());
    lease.reset();
    EXPECT_TRUE(pair.exclusive_available());
}

TEST(RunStreamPair, RetiredPairIsReusedWithoutCodePublication) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *aicpu = pair.aicpu();
    void *first_aicore = pair.aicore();
    ASSERT_NE(aicpu, nullptr);
    ASSERT_NE(first_aicore, nullptr);
    EXPECT_EQ(pair.created_count(), 1u);

    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    ASSERT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);
    EXPECT_EQ(pair.aicore(), first_aicore);

    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.aicpu(), aicpu) << "the AICPU stream must not be recreated";
    EXPECT_EQ(pair.aicore(), first_aicore) << "a retired stream stays warm until code publication";
    EXPECT_EQ(pair.created_count(), 1u);
}

// Successive runs share one pair: the count is per publication, not per slot.
TEST(RunStreamPair, ConsecutiveRunsShareOneAicoreStream) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    run_once(pair, kOwnerA);
    void *aicore = pair.aicore();
    run_once(pair, kOwnerB);
    run_once(pair, kOwnerA);

    EXPECT_EQ(pair.aicore(), aicore);
    EXPECT_EQ(pair.created_count(), 1u);
    EXPECT_EQ(fake.live_count(), 2u) << "one AICPU and one AICore stream, no per-run churn";
}

TEST(RunStreamPair, CodePublicationInvalidatesTheAicoreStreamOnly) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    run_once(pair, kOwnerA);
    void *aicpu = pair.aicpu();
    void *first_aicore = pair.aicore();

    pair.mark_stale();
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.aicpu(), aicpu) << "the AICPU stream carries no instruction state";
    EXPECT_NE(pair.aicore(), first_aicore);
    EXPECT_EQ(pair.created_count(), 2u);
    EXPECT_EQ(fake.live_count(), 2u) << "the replaced stream is destroyed, not leaked";

    // One publication invalidates once, not every run after it.
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    ASSERT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.created_count(), 2u);
}

TEST(RunStreamPair, CodePublicationDuringARunRebuildsAfterRetirement) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *active_aicore = pair.aicore();
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    // A registration lands while the run is on the device. Its own code was
    // never overwritten, so it finishes on the stream it launched with.
    pair.mark_stale();
    EXPECT_EQ(pair.aicore(), active_aicore);
    ASSERT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);

    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_NE(pair.aicore(), active_aicore);
    EXPECT_EQ(pair.created_count(), 2u);
}

// The invariant a shared pair needs that per-slot streams did not: a prepared
// successor overlaps its predecessor's execution, so its cleanup must not
// destroy the stream the predecessor is still running on.
TEST(RunStreamPair, ANonSubmittingOwnerRetiresNothing) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *active_aicore = pair.aicore();
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    // The successor prepared, failed after preparation, and cleans up.
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerB), 0);
    EXPECT_EQ(pair.aicore(), active_aicore) << "the predecessor's live stream must survive";
    EXPECT_EQ(fake.live_count(), 2u);

    // The predecessor's own poll and retirement still work.
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );
    ASSERT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);
    EXPECT_EQ(pair.aicore(), active_aicore);
}

TEST(RunStreamPair, RetirementAfterCompletionIsIgnored) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    run_once(pair, kOwnerA);
    void *aicore = pair.aicore();

    // Cleanup runs after drain already published the terminal state.
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.aicore(), aicore) << "a second retirement must not destroy the warm stream";
    EXPECT_EQ(fake.live_count(), 2u);
}

TEST(RunStreamPair, CompleteRetirementWithoutAHandleIsBenign) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    EXPECT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.created_count(), 0u);
}

// A device-complete poll is not a retirement, so that run still owns the pair.
// Readying it for a successor that joins the live run must leave the owner's
// stream and its recorded completion alone; only *replacing* the AICore stream
// has to wait for the retirement.
TEST(RunStreamPair, ReadyingUnderALiveOwnerKeepsItsStreamAndCompletion) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *aicore = pair.aicore();
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    ASSERT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );

    ASSERT_EQ(pair.ensure(), 0) << "a successor joins the stream its predecessor is still on";
    EXPECT_EQ(pair.aicore(), aicore);
    EXPECT_EQ(pair.created_count(), 1u);
    EXPECT_EQ(pair.live_owner_count(), 1u);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                ADD_FAILURE() << "readying must not discard the live owner's recorded completion";
                return SIMPLER_NATIVE_RUN_POLL_ERROR;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );

    // A publication now needs the stream replaced, and that live owner forbids
    // it: a device-complete run is not a finalized one.
    pair.mark_stale();
    EXPECT_NE(pair.ensure(), 0);
    EXPECT_EQ(pair.aicore(), aicore) << "the replacement must not strand the live submission";
    EXPECT_EQ(fake.live_count(), 2u);

    ASSERT_EQ(pair.retire(CompletionStatus::Complete, kOwnerA), 0);
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_NE(pair.aicore(), aicore);
    EXPECT_EQ(pair.created_count(), 2u);
}

TEST(RunStreamPair, UnprovenRunDestroysTheAicoreStreamAndKeepsTheAicpuOne) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *aicpu = pair.aicpu();
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    ASSERT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.aicore(), nullptr);
    EXPECT_EQ(pair.aicpu(), aicpu);

    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.aicpu(), aicpu);
    EXPECT_EQ(pair.created_count(), 2u);
}

// A launch that never reached submission owns nothing, so its cleanup is a
// no-op and the next launch reuses what is already there.
TEST(RunStreamPair, AnUnsubmittedReadyingIsReusedByTheNextLaunch) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    ASSERT_EQ(pair.ensure(), 0);
    void *aicore = pair.aicore();
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.aicore(), aicore);

    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.aicore(), aicore);
    EXPECT_EQ(pair.created_count(), 1u);
}

TEST(RunStreamPair, AFailedStaleDestroyReportsAndKeepsTheHandle) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    run_once(pair, kOwnerA);
    void *stranded = pair.aicore();

    // 1. the image transition reports the destroy error
    pair.mark_stale();
    fake.fail_next_destroys(1);
    EXPECT_EQ(pair.ensure(), -13);

    // 2. the handle survives, so teardown still has something to reclaim
    EXPECT_EQ(pair.aicore(), stranded);
    EXPECT_EQ(pair.created_count(), 1u) << "a failed readying must not create anything";

    // 3. the stream stays stale, so the next launch retries the destroy rather
    //    than running on a stream that may hold the previous image
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_NE(pair.aicore(), stranded);
    EXPECT_EQ(pair.created_count(), 2u);
    EXPECT_EQ(fake.live_count(), 2u);

    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_EQ(pair.aicore(), nullptr);
    EXPECT_EQ(fake.live_count(), 0u);
}

TEST(RunStreamPair, AHandleThatSurvivedTeardownStaysStale) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    run_once(pair, kOwnerA);
    void *stranded_aicpu = pair.aicpu();
    void *stranded_aicore = pair.aicore();

    // Teardown fails on both handles and keeps them for a later retry.
    fake.fail_next_destroys(2);
    EXPECT_EQ(pair.destroy(), -13);
    EXPECT_EQ(pair.aicpu(), stranded_aicpu);
    EXPECT_EQ(pair.aicore(), stranded_aicore);
    EXPECT_EQ(fake.live_count(), 2u);

    // A reused runner must not launch on the surviving AICore stream: readying
    // replaces it first. The AICPU stream carries no instruction state, so it
    // is kept.
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_EQ(pair.aicpu(), stranded_aicpu);
    EXPECT_NE(pair.aicore(), stranded_aicore);
    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_EQ(fake.live_count(), 0u);
}

TEST(RunStreamPair, UnprovenRetirementClearsAnEarlyCompletion) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );

    // A later stream-sync error is authoritative even if a concurrent query
    // reached COMPLETE first. Error-path cleanup must not preserve that fence.
    ASSERT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                ADD_FAILURE() << "an unproven retired stream must not be queried";
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_ERROR
    );
}

TEST(RunStreamPair, PollRequiresSubmissionAndPropagatesQueryErrors) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);

    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_ERROR
    );
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_ERROR;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_ERROR
    );
}

TEST(RunStreamPair, SubmissionRequiresBothStreamsAndAnOwner) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    EXPECT_NE(pair.mark_submitted(kOwnerA), 0) << "nothing is created yet";
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_NE(pair.mark_submitted(nullptr), 0) << "an anonymous run could never retire";
    EXPECT_EQ(pair.mark_submitted(kOwnerA), 0);
}

TEST(RunStreamPair, RetireWaitsForAnInFlightPoll) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    std::promise<void> query_entered;
    std::promise<void> release_query;
    std::shared_future<void> release = release_query.get_future().share();
    auto poll = std::async(std::launch::async, [&]() {
        return pair.poll(kOwnerA, [&](void *, void *) {
            query_entered.set_value();
            release.wait();
            return SIMPLER_NATIVE_RUN_POLL_NOT_READY;
        });
    });
    query_entered.get_future().wait();

    std::promise<void> retire_started;
    auto retire = std::async(std::launch::async, [&]() {
        retire_started.set_value();
        return pair.retire(CompletionStatus::Unproven, kOwnerA);
    });
    retire_started.get_future().wait();
    EXPECT_EQ(retire.wait_for(std::chrono::seconds(0)), std::future_status::timeout);

    release_query.set_value();
    EXPECT_EQ(poll.get(), SIMPLER_NATIVE_RUN_POLL_NOT_READY);
    EXPECT_EQ(retire.get(), 0);
    EXPECT_EQ(fake.live_count(), 1u);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                return SIMPLER_NATIVE_RUN_POLL_ERROR;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_ERROR
    );
}

TEST(RunStreamPair, PollDoesNotWaitBehindRetirement) {
    FakeStreams fake;
    std::promise<void> destroy_entered;
    std::promise<void> release_destroy;
    std::shared_future<void> release = release_destroy.get_future().share();
    RunStreamPair pair(
        [&fake](void **out) {
            return fake.create(out);
        },
        [&](void *stream) {
            destroy_entered.set_value();
            release.wait();
            return fake.destroy(stream);
        }
    );
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    auto retire = std::async(std::launch::async, [&]() {
        return pair.retire(CompletionStatus::Unproven, kOwnerA);
    });
    destroy_entered.get_future().wait();

    // The destroy holds the pair's mutex. Poll reports NOT_READY rather than
    // blocking a progress thread behind a driver call.
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                ADD_FAILURE() << "poll must not run its query while retirement holds the pair";
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_NOT_READY
    );

    release_destroy.set_value();
    EXPECT_EQ(retire.get(), 0);
}

TEST(RunStreamPair, DestroyReportsFailureAndRetriesWhatSurvived) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);

    fake.fail_next_destroys(1);
    EXPECT_EQ(pair.destroy(), -13);
    EXPECT_EQ(fake.live_count(), 1u);

    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_EQ(fake.live_count(), 0u);
    EXPECT_FALSE(pair.ready());
}

TEST(RunStreamPair, AbandonClearsHandlesWithoutDestroyingThem) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);

    pair.abandon();

    EXPECT_EQ(pair.aicpu(), nullptr);
    EXPECT_EQ(pair.aicore(), nullptr);
    EXPECT_FALSE(pair.ready());
    EXPECT_EQ(fake.live_count(), 2u) << "a reset device invalidated them; destroy must not be called";
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [](void *, void *) {
                ADD_FAILURE() << "an abandoned pair has nothing to query";
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_ERROR
    );
    EXPECT_EQ(pair.destroy(), 0);
}

TEST(RunStreamPair, AFailedCreateLeavesThePairEmpty) {
    FakeStreams fake;
    RunStreamPair pair = make_pair(fake);

    fake.fail_next_creates(1);
    EXPECT_NE(pair.ensure(), 0);
    EXPECT_EQ(pair.aicpu(), nullptr);
    EXPECT_EQ(pair.aicore(), nullptr);
    EXPECT_EQ(pair.created_count(), 0u);

    // The AICPU stream lands, the AICore one fails: the pair stays unusable
    // rather than half-ready.
    fake.fail_next_creates(0);
    ASSERT_EQ(pair.ensure(), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerA), 0);
    ASSERT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    fake.fail_next_creates(1);
    EXPECT_NE(pair.ensure(), 0);
    EXPECT_FALSE(pair.ready());
}

TEST(RunStreamPair, RetainedPreparationKeepsItsStreamAcrossReplacement) {
    FakeStreams fake;
    auto pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    auto old = pair.retain();
    const auto old_core = old->aicore;
    pair.mark_stale();
    ASSERT_EQ(pair.ensure(), 0);
    EXPECT_NE(pair.aicore(), old_core);
    EXPECT_EQ(fake.live_count(), 3u);
    ASSERT_EQ(pair.mark_submitted(kOwnerA, old_core), 0);
    ASSERT_EQ(pair.mark_submitted(kOwnerB, pair.aicore()), 0);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [&](void *cpu, void *core) {
                EXPECT_EQ(cpu, old->aicpu);
                EXPECT_EQ(core, old_core);
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.live_owner_count(), 1u);
    EXPECT_FALSE(pair.aicore_replacement_pending());
    EXPECT_EQ(pair.destroy(), PTO_RUNTIME_ERR_INVALID_STATE);
    EXPECT_EQ(pair.retire(CompletionStatus::Complete, kOwnerB), 0);
    old.reset();
    fake.fail_next_destroys(1);
    EXPECT_EQ(pair.reclaim(), -13);
    EXPECT_EQ(fake.live_count(), 3u);
    EXPECT_EQ(pair.reclaim(), 0);
    EXPECT_EQ(fake.live_count(), 2u);
    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_TRUE(pair.retired());
}

TEST(RunStreamPair, FailedRetiredDestroyStillCountsAsLive) {
    FakeStreams fake;
    auto pair = make_pair(fake);
    ASSERT_EQ(pair.ensure(), 0);
    auto old = pair.retain();
    pair.mark_stale();
    ASSERT_EQ(pair.ensure(), 0);
    old.reset();
    fake.fail_next_destroys(1);
    EXPECT_EQ(pair.destroy(), -13);
    EXPECT_FALSE(pair.retired());
    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_TRUE(pair.retired());
}

TEST(RunStreamPair, BorrowedStreamsAreTrackedWithoutCreatingOrDestroyingOwnedStreams) {
    FakeStreams fake;
    auto pair = make_pair(fake);
    void *cpu = reinterpret_cast<void *>(101);
    void *core = reinterpret_cast<void *>(102);
    ASSERT_EQ(pair.mark_submitted(kOwnerA, core, cpu), 0);
    EXPECT_EQ(
        pair.poll(
            kOwnerA,
            [&](void *actual_cpu, void *actual_core) {
                EXPECT_EQ(actual_cpu, cpu);
                EXPECT_EQ(actual_core, core);
                return SIMPLER_NATIVE_RUN_POLL_COMPLETE;
            }
        ),
        SIMPLER_NATIVE_RUN_POLL_COMPLETE
    );
    EXPECT_EQ(pair.retire(CompletionStatus::Unproven, kOwnerA), 0);
    EXPECT_EQ(pair.destroy(), 0);
    EXPECT_EQ(fake.live_count(), 0u);
    EXPECT_EQ(pair.created_count(), 0u);
}

RunStreamPairPool make_pool(FakeStreams &fake, RunStreamPairPool::InitializeFn initialize = {}) {
    return RunStreamPairPool(
        fake.ids,
        [&fake](void **out) {
            return fake.create(out);
        },
        [&fake](void *s) {
            return fake.destroy(s);
        },
        std::move(initialize)
    );
}

TEST(RunStreamPairPool, ExclusiveInitializationRunsOnlyOnCreationAndReplacement) {
    FakeStreams fake;
    int calls = 0;
    auto pool = make_pool(fake, [&](void *cpu, void *core) {
        EXPECT_NE(cpu, nullptr);
        EXPECT_NE(core, nullptr);
        ++calls;
        return 0;
    });
    ASSERT_EQ(pool.shared_pair().ensure(), 0);
    EXPECT_EQ(calls, 0);
    for (int run = 0; run < 3; ++run) {
        if (run == 2) pool.mark_stale();
        RunStreamPair *pair = nullptr;
        std::shared_ptr<void> lease;
        ASSERT_EQ(pool.acquire_exclusive(pair, lease), 0);
        EXPECT_EQ(calls, run == 2 ? 2 : 1);
    }
    EXPECT_EQ(pool.destroy(), 0);
    EXPECT_EQ(fake.live_count(), 0u);
}

TEST(RunStreamPairPool, FailedExclusiveInitializationKeepsUnreleasedHandlesForRetry) {
    enum class Failure { Aicpu, Aicore, Both };
    for (auto failure : {Failure::Aicpu, Failure::Aicore, Failure::Both}) {
        SCOPED_TRACE(failure == Failure::Both ? "both" : failure == Failure::Aicpu ? "AICPU" : "AICore");
        FakeStreams fake;
        int calls = 0;
        void *first_cpu = nullptr;
        void *first_core = nullptr;
        auto pool = make_pool(fake, [&](void *cpu, void *core) {
            if (++calls != 1) return 0;
            first_cpu = cpu;
            first_core = core;
            if (failure == Failure::Both) {
                fake.fail_next_destroys(2);
            } else {
                fake.fail_destroy_once(failure == Failure::Aicpu ? cpu : core);
            }
            return -19;
        });
        RunStreamPair *pair = nullptr;
        std::shared_ptr<void> lease;
        EXPECT_EQ(pool.acquire_exclusive(pair, lease), -13);
        EXPECT_EQ(pair, nullptr);
        EXPECT_FALSE(lease);
        EXPECT_EQ(fake.live_count(), failure == Failure::Both ? 2u : 1u);
        ASSERT_EQ(pool.acquire_exclusive(pair, lease), 0);
        ASSERT_NE(pair, nullptr);
        EXPECT_TRUE(lease);
        EXPECT_EQ(calls, 2);
        EXPECT_EQ(fake.live_count(), 2u);
        if (failure == Failure::Aicore) {
            EXPECT_NE(pair->aicpu(), first_cpu);
        } else {
            EXPECT_EQ(pair->aicpu(), first_cpu);
        }
        EXPECT_NE(pair->aicore(), first_core);
        lease.reset();
        EXPECT_EQ(pool.destroy(), 0);
        EXPECT_EQ(fake.live_count(), 0u);
    }
}

TEST(RunStreamPairPool, ADeviceFaultOnAnyLivePairStopsAdmissionBeyondTheHistoryLimit) {
    FakeStreams fake;
    auto &ids = fake.ids;
    auto pool = make_pool(fake);
    constexpr size_t kPairs = 17;
    std::vector<std::shared_ptr<void>> observers(kPairs);
    RunStreamPair *last = nullptr;
    for (auto &observer : observers) {
        last = nullptr;
        ASSERT_EQ(pool.acquire_exclusive(last, observer), 0);
        fake.record_boundaries(*last);
    }
    using Attribution = RunStreamIdentities::Attribution;
    DeviceHealthState health;
    EXPECT_EQ(fake.live_count(), 2 * kPairs);
    EXPECT_EQ(record_device_fault_notice(health, ids, true, 100, 507018), Attribution::NotMine);
    EXPECT_EQ(record_device_fault_notice(health, ids, false, 34, 507018), Attribution::NotMine);
    EXPECT_TRUE(device_admits_new_run(false, health));
    observers.back().reset();
    RunStreamPair *reused = nullptr;
    ASSERT_EQ(pool.acquire_exclusive(reused, observers.back()), 0);
    EXPECT_EQ(reused, last);
    EXPECT_EQ(pool.created_count(), kPairs);
    ASSERT_EQ(ids.attribute(33), Attribution::Mine);
    ASSERT_EQ(ids.attribute(34), Attribution::Mine);
    for (int32_t id = 100; id <= 100 + static_cast<int32_t>(RunStreamIdentities::kCapacity); ++id) {
        ids.note(id);
    }
    ASSERT_FALSE(ids.complete());
    ASSERT_EQ(record_device_fault_notice(health, ids, true, 999, 507018), Attribution::Undecided);
    EXPECT_TRUE(device_admits_new_run(false, health));
    ASSERT_EQ(record_device_fault_notice(health, ids, true, 34, 507018), Attribution::Mine);
    EXPECT_FALSE(device_admits_new_run(false, health));
    observers.clear();
    ASSERT_EQ(pool.destroy(), 0);
    EXPECT_FALSE(ids.complete());
    EXPECT_EQ(ids.size(), RunStreamIdentities::kCapacity);
    EXPECT_EQ(ids.attribute(34), Attribution::Undecided);
}

TEST(RunStreamPairPool, StalePairKeepsLiveIdsUntilSuccessfulReplacement) {
    using Attribution = RunStreamIdentities::Attribution;
    FakeStreams fake;
    auto pool = make_pool(fake);
    RunStreamPair *first = nullptr;
    std::shared_ptr<void> lease;
    ASSERT_EQ(pool.acquire_exclusive(first, lease), 0);
    fake.record_boundaries(*first);
    pool.mark_stale();

    RunStreamPair *second = nullptr;
    std::shared_ptr<void> other;
    ASSERT_EQ(pool.acquire_exclusive(second, other), 0);
    fake.record_boundaries(*second);
    EXPECT_NE(first, second);
    EXPECT_EQ(fake.ids.attribute(2), Attribution::Mine);
    lease.reset();
    RunStreamPair *replacement = nullptr;
    fake.fail_next_destroys(1);
    ASSERT_EQ(pool.acquire_exclusive(replacement, lease), -13);
    EXPECT_EQ(fake.ids.attribute(2), Attribution::Mine);
    EXPECT_EQ(fake.ids.size(), 0u);

    ASSERT_EQ(pool.acquire_exclusive(replacement, lease), 0);
    ASSERT_EQ(first, replacement);
    fake.record_boundaries(*replacement);
    EXPECT_EQ(fake.ids.size(), 1u);
    EXPECT_EQ(fake.ids.attribute(2), Attribution::Mine);
    EXPECT_EQ(fake.ids.attribute(5), Attribution::Mine);
    lease.reset();
    other.reset();
    pool.abandon();
    fake.ids.retire_generation();
    EXPECT_EQ(fake.ids.attribute(2), Attribution::NotMine);
    EXPECT_EQ(fake.ids.attribute(5), Attribution::NotMine);
}

TEST(RunStreamPairPool, PhysicalRetirementDoesNotReleaseObserverStreams) {
    FakeStreams fake;
    auto pool = make_pool(fake);
    RunStreamPair *first = nullptr;
    std::shared_ptr<void> first_lease;
    ASSERT_EQ(pool.acquire_exclusive(first, first_lease), 0);
    ASSERT_EQ(first->mark_submitted(kOwnerA), 0);
    ASSERT_EQ(first->retire(CompletionStatus::Complete, kOwnerA), 0);
    const auto cpu = first->aicpu();
    const auto core = first->aicore();

    RunStreamPair *second = nullptr;
    std::shared_ptr<void> second_lease;
    ASSERT_EQ(pool.acquire_exclusive(second, second_lease), 0);
    EXPECT_NE(second->aicpu(), cpu);
    EXPECT_NE(second->aicore(), core);
    ASSERT_EQ(second->mark_submitted(kOwnerB), 0);
    EXPECT_FALSE(pool.grant_is_replaceable());

    first_lease.reset();
    RunStreamPair *refill = nullptr;
    std::shared_ptr<void> refill_lease;
    ASSERT_EQ(pool.acquire_exclusive(refill, refill_lease), 0);
    EXPECT_EQ(refill, first);
    EXPECT_EQ(refill->aicpu(), cpu);
    EXPECT_EQ(refill->aicore(), core);
    EXPECT_EQ(pool.created_count(), 2u);
    EXPECT_EQ(pool.destroy(), PTO_RUNTIME_ERR_INVALID_STATE);
    ASSERT_EQ(second->retire(CompletionStatus::Complete, kOwnerB), 0);
    second_lease.reset();
    refill_lease.reset();
    EXPECT_EQ(pool.destroy(), 0);
    EXPECT_TRUE(pool.retired());
    EXPECT_EQ(fake.live_count(), 0u);
}

TEST(RunStreamPairPool, TwoOutstandingObserversReuseTwoPairs) {
    FakeStreams fake;
    auto pool = make_pool(fake);
    std::vector<std::shared_ptr<void>> observers(2);
    for (size_t run = 0; run < 12; ++run) {
        auto &observer = observers[run % observers.size()];
        observer.reset();
        RunStreamPair *pair = nullptr;
        ASSERT_EQ(pool.acquire_exclusive(pair, observer), 0);
        ASSERT_EQ(pair->mark_submitted(&observer), 0);
        ASSERT_EQ(pair->retire(CompletionStatus::Complete, &observer), 0);
        EXPECT_EQ(pool.created_count(), run == 0 ? 1u : 2u);
        EXPECT_EQ(fake.live_count(), run == 0 ? 2u : 4u);
    }
    observers.clear();
    ASSERT_EQ(pool.destroy(), 0);
    EXPECT_EQ(fake.live_count(), 0u);
}

TEST(RunStreamPairPool, CodePublicationDoesNotChangeHeldPair) {
    FakeStreams fake;
    auto pool = make_pool(fake);
    RunStreamPair *first = nullptr;
    std::shared_ptr<void> first_lease;
    ASSERT_EQ(pool.acquire_exclusive(first, first_lease), 0);
    void *old_core = first->aicore();
    pool.mark_stale();
    RunStreamPair *second = nullptr;
    std::shared_ptr<void> second_lease;
    ASSERT_EQ(pool.acquire_exclusive(second, second_lease), 0);
    EXPECT_EQ(first->aicore(), old_core);
    EXPECT_NE(second->aicore(), old_core);
    first_lease.reset();
    RunStreamPair *next = nullptr;
    std::shared_ptr<void> next_lease;
    ASSERT_EQ(pool.acquire_exclusive(next, next_lease), 0);
    EXPECT_EQ(next, first);
    EXPECT_NE(next->aicore(), old_core);
    EXPECT_EQ(pool.created_count(), 3u);
    second_lease.reset();
    next_lease.reset();
    EXPECT_EQ(pool.destroy(), 0);
}

TEST(RunStreamPairPool, FailedOperationsKeepOwnershipForRetry) {
    FakeStreams fake;
    auto pool = make_pool(fake);
    RunStreamPair *pair = nullptr;
    std::shared_ptr<void> lease;
    fake.fail_next_creates(1);
    EXPECT_EQ(pool.acquire_exclusive(pair, lease), -7);
    EXPECT_EQ(pair, nullptr);
    EXPECT_FALSE(lease);
    ASSERT_EQ(pool.acquire_exclusive(pair, lease), 0);
    EXPECT_EQ(pool.created_count(), 1u);
    lease.reset();
    fake.fail_next_destroys(1);
    EXPECT_EQ(pool.destroy(), -13);
    EXPECT_FALSE(pool.retired());
    EXPECT_EQ(pool.destroy(), 0);
    EXPECT_TRUE(pool.retired());
}

TEST(RunStreamPairPool, DestroyStopsOnDeviceResetAndPrioritizesResetOverOrdinaryError) {
    constexpr int kResetFaultRc = 507899;

    // [507899, ...] stops immediately on the first stream destroy.
    {
        FakeStreams fake;
        auto pool = make_pool(fake);
        RunStreamPair *p1 = nullptr;
        RunStreamPair *p2 = nullptr;
        std::shared_ptr<void> l1, l2;
        ASSERT_EQ(pool.acquire_exclusive(p1, l1), 0);
        ASSERT_EQ(pool.acquire_exclusive(p2, l2), 0);
        l1.reset();
        l2.reset();
        fake.destroy_rcs = {kResetFaultRc, 0, 0, 0};
        fake.destroy_calls = 0;
        EXPECT_EQ(pool.destroy(), kResetFaultRc);
        EXPECT_EQ(fake.destroy_calls, 1u);
        pool.abandon();
    }

    // [-44, 507899, ...] stops at 507899 without destroying pair 2 and returns 507899.
    {
        FakeStreams fake;
        auto pool = make_pool(fake);
        RunStreamPair *p1 = nullptr;
        RunStreamPair *p2 = nullptr;
        std::shared_ptr<void> l1, l2;
        ASSERT_EQ(pool.acquire_exclusive(p1, l1), 0);
        ASSERT_EQ(pool.acquire_exclusive(p2, l2), 0);
        l1.reset();
        l2.reset();
        fake.destroy_rcs = {-44, kResetFaultRc, 0, 0};
        fake.destroy_calls = 0;
        EXPECT_EQ(pool.destroy(), kResetFaultRc);
        EXPECT_EQ(fake.destroy_calls, 2u);
        pool.abandon();
    }
}

TEST(RunStreamPairPool, ExclusiveInitializeResetSkipsRollbackDestroy) {
    constexpr int kResetFaultRc = 507899;
    FakeStreams fake;
    auto pool = make_pool(fake, [](void *, void *) {
        return kResetFaultRc;
    });
    RunStreamPair *pair = nullptr;
    std::shared_ptr<void> lease;
    fake.destroy_calls = 0;
    EXPECT_EQ(pool.acquire_exclusive(pair, lease), kResetFaultRc);
    EXPECT_EQ(pair, nullptr);
    EXPECT_FALSE(lease);
    EXPECT_EQ(fake.destroy_calls, 0u);
    pool.abandon();
}

TEST(RunStreamPairPool, ExclusiveInitializeStoppedSkipsRollbackDestroyAndDestroyPreservesFirstError) {
    constexpr int kResetFaultRc = 507899;

    // Non-reset INVALID_STATE combined with should_stop=true skips rollback destroy.
    {
        FakeStreams fake;
        bool poisoned = false;
        RunStreamPairPool pool(
            fake.ids,
            [&fake](void **out) {
                return fake.create(out);
            },
            [&fake](void *s) {
                return fake.destroy(s);
            },
            [&](void *, void *) {
                poisoned = true;
                return static_cast<int>(PTO_RUNTIME_ERR_INVALID_STATE);
            },
            [](void *ctx) -> bool {
                return *static_cast<bool *>(ctx);
            },
            &poisoned
        );
        RunStreamPair *pair = nullptr;
        std::shared_ptr<void> lease;
        fake.destroy_calls = 0;
        EXPECT_EQ(pool.acquire_exclusive(pair, lease), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(pair, nullptr);
        EXPECT_FALSE(lease);
        EXPECT_EQ(fake.destroy_calls, 0u);
        pool.abandon();
    }

    // destroy(&outcome) preserves both first ordinary error (-44) and reset (507899),
    // and mid-loop should_stop halts after 1st successful destroy.
    {
        FakeStreams fake;
        bool poisoned = false;
        RunStreamPairPool pool(
            fake.ids,
            [&fake](void **out) {
                return fake.create(out);
            },
            [&fake](void *s) {
                return fake.destroy(s);
            },
            {},
            [](void *ctx) -> bool {
                return *static_cast<bool *>(ctx);
            },
            &poisoned
        );
        RunStreamPair *p1 = nullptr;
        RunStreamPair *p2 = nullptr;
        std::shared_ptr<void> l1, l2;
        ASSERT_EQ(pool.acquire_exclusive(p1, l1), 0);
        ASSERT_EQ(pool.acquire_exclusive(p2, l2), 0);
        l1.reset();
        l2.reset();
        fake.destroy_rcs = {-44, kResetFaultRc, 0, 0};
        fake.destroy_calls = 0;
        simpler::DeviceReleaseOutcome outcome;
        EXPECT_EQ(pool.destroy(&outcome), kResetFaultRc);
        EXPECT_EQ(outcome.first_error, -44);
        EXPECT_EQ(outcome.reset_error, kResetFaultRc);
        EXPECT_EQ(fake.destroy_calls, 2u);
        pool.abandon();
    }
    {
        FakeStreams fake;
        bool poisoned = false;
        RunStreamPairPool pool(
            fake.ids,
            [&fake](void **out) {
                return fake.create(out);
            },
            [&](void *s) {
                poisoned = true;
                return fake.destroy(s);
            },
            {},
            [](void *ctx) -> bool {
                return *static_cast<bool *>(ctx);
            },
            &poisoned
        );
        RunStreamPair *p1 = nullptr;
        std::shared_ptr<void> l1;
        ASSERT_EQ(pool.acquire_exclusive(p1, l1), 0);
        l1.reset();
        fake.destroy_calls = 0;
        EXPECT_EQ(pool.destroy(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(fake.destroy_calls, 1u);
        pool.abandon();
    }

    // When stopped() triggers on an already-retired exclusive pair, reclaim()
    // and destroy() must still scan remaining exclusive pairs without SDK calls
    // and return INVALID_STATE if any later pair still holds live streams.
    for (const bool call_destroy : {false, true}) {
        SCOPED_TRACE(testing::Message() << "call_destroy=" << call_destroy);
        FakeStreams fake;
        bool poisoned = false;
        RunStreamPairPool pool(
            fake.ids,
            [&fake](void **out) {
                return fake.create(out);
            },
            [&fake](void *s) {
                return fake.destroy(s);
            },
            {},
            [](void *ctx) -> bool {
                return *static_cast<bool *>(ctx);
            },
            &poisoned
        );
        RunStreamPair *p1 = nullptr;
        RunStreamPair *p2 = nullptr;
        std::shared_ptr<void> l1, l2;
        ASSERT_EQ(pool.acquire_exclusive(p1, l1), 0);
        ASSERT_EQ(pool.acquire_exclusive(p2, l2), 0);
        l1.reset();
        // Retire p1 completely while p2 remains live.
        ASSERT_EQ(p1->destroy(), 0);
        ASSERT_TRUE(p1->retired());
        ASSERT_FALSE(p2->retired());

        l2.reset();
        pool.mark_stale();
        poisoned = true;
        fake.destroy_calls = 0;
        EXPECT_EQ(call_destroy ? pool.destroy() : pool.reclaim(), PTO_RUNTIME_ERR_INVALID_STATE);
        EXPECT_EQ(fake.destroy_calls, 0u);
        pool.abandon();
    }
}

}  // namespace
