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

#include "chip_run_lane_joined_launch_test_support.h"

namespace {
int g_domain_release_calls;
int g_domain_destroy_calls;
int g_domain_backend_rc;
class ChipWorkerDomainOwnersTest : public ::testing::Test {
protected:
    CallerDeviceBuffers owners;
    ChipWorker worker;
    static constexpr uint64_t session = 7;
    void SetUp() override {
        g_domain_release_calls = g_domain_destroy_calls = g_domain_backend_rc = 0;
        prime_worker(worker);
        worker.device_ctx_ = &owners;
        worker.comm_alloc_domain_windows_fn_ = [](void *, uint64_t, const uint32_t *, size_t, uint32_t, size_t,
                                                  uint32_t, uint64_t *ctx, uint64_t *base, size_t *size,
                                                  const CommWorkspaceConfig *) {
            *ctx = 0x8000;
            *base = 0xA000;
            *size = 4096;
            return 0;
        };
        worker.comm_query_domain_allocation_fn_ = [](CommHandle, uint64_t, CommAllocationSpan *spans, size_t capacity,
                                                     size_t *count) {
            *count = 2;
            if (spans == nullptr && capacity == 0) return 0;
            if (capacity < 2) return -1;
            spans[0] = {0x8000, 128};
            spans[1] = {0xA000, 4096};
            return 0;
        };
        worker.device_register_domain_owner_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a,
                                                         const CallerBufferSpan *spans, uint32_t count) {
            std::vector<CallerDeviceBuffers::Span> views;
            for (uint32_t i = 0; i < count; ++i)
                views.push_back({spans[i].addr, spans[i].bytes});
            return static_cast<CallerDeviceBuffers *>(ctx)->register_domain_owner(s, a, views.data(), views.size()) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_domain_owner_registered_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<CallerDeviceBuffers *>(ctx)->has_domain_owner(s, a) ? 1 : 0;
        };
        worker.device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<CallerDeviceBuffers *>(ctx)->begin_domain_release(s, a) ? 0 :
                                                                                         PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a, int outcome) {
            auto *owners = static_cast<CallerDeviceBuffers *>(ctx);
            bool settled = false;
            if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED) settled = owners->defer_domain_release(s, a);
            else if (outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED) settled = owners->finish_domain_release(s, a);
            else settled = owners->mark_domain_release_unconfirmed(s, a);
            return settled ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s) {
            return static_cast<CallerDeviceBuffers *>(ctx)->begin_domain_session_release(s) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s, int outcome) {
            auto *owners = static_cast<CallerDeviceBuffers *>(ctx);
            const bool settled =
                outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED ?
                    owners->defer_domain_session_release(s) :
                    owners->finish_domain_session_release(s, outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED);
            return settled ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        worker.comm_release_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) {
            ++g_domain_release_calls;
            return g_domain_backend_rc;
        };
        worker.comm_destroy_fn_ = [](void *) {
            ++g_domain_destroy_calls;
            return g_domain_backend_rc;
        };
    }
    void TearDown() override {
        worker.comm_sessions_.clear();
        worker.comm_session_index_.clear();
        worker.device_ctx_ = nullptr;
        worker.initialized_ = false;
    }
    void allocate() { worker.comm_alloc_domain_windows(session, 11, {0}, 0, 4096, 0); }
    void grant() {
        const CallerDeviceBuffers::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
        ASSERT_TRUE(owners.register_domain_owner(session, 11, spans, 2));
    }
};

TEST_F(ChipWorkerDomainOwnersTest, AllocationEnrollsBackendAttestedViews) {
    allocate();
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    EXPECT_TRUE(owners.resolve(0x8000, 128, nullptr));
    EXPECT_TRUE(owners.resolve(0xA000, 4096, nullptr));
    EXPECT_EQ(owners.caller_allocation_count(), 0u);
}

TEST_F(ChipWorkerDomainOwnersTest, LoanWithoutNativeTokenStillBlocksExplicitRelease) {
    grant();
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 0);
    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ImplicitSessionCloseRevokesAndForgetsEnrolledViews) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, UrmaBackendRefusalKeepsDomainReleaseRetryable) {
    grant();
    const CallerDeviceBuffers::Span span{0xA000, 1};
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 2);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, UrmaBackendRefusalKeepsSessionCloseRetryable) {
    grant();
    ASSERT_NE(worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false), nullptr);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 2);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, FailedBackendReleaseCannotBeRetriedOrReminted) {
    grant();
    g_domain_backend_rc = -77;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
}

TEST_F(ChipWorkerDomainOwnersTest, FailedBackendCloseQuarantinesViews) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    static thread_local int publish_calls = 0;
    publish_calls = 0;
    worker.comm_publish_cleanup_failure_fn_ = [](void *) {
        ++publish_calls;
    };
    g_domain_backend_rc = -77;
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    EXPECT_TRUE(worker.comm_sessions_.empty());
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy_all(), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_EQ(publish_calls, 0);
}

TEST_F(ChipWorkerDomainOwnersTest, UnenrolledLegacyDomainKeepsItsOriginalReleasePath) {
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, ThrowingBackendCloseQuarantinesSession) {
    grant();
    worker.create_comm_session(reinterpret_cast<void *>(session), nullptr, false);
    worker.comm_destroy_fn_ = [](void *) -> int {
        ++g_domain_destroy_calls;
        throw std::runtime_error("backend close raised after partial cleanup");
    };
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);
    EXPECT_THROW(worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(g_domain_destroy_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, InitializationAbortRetiresPublishedOwnerGrants) {
    grant();
    worker.comm_abort_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) {
        ++g_domain_release_calls;
        return 0;
    };
    EXPECT_NO_THROW(worker.comm_abort_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
    const CallerDeviceBuffers::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
    EXPECT_TRUE(owners.register_domain_owner(session, 12, spans, 2));
}

TEST_F(ChipWorkerDomainOwnersTest, ThrowingBackendReleaseQuarantinesDomain) {
    grant();
    worker.comm_release_domain_windows_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ++g_domain_release_calls;
        throw std::runtime_error("backend release raised after partial cleanup");
    };
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(g_domain_release_calls, 1);
}

TEST_F(ChipWorkerDomainOwnersTest, DeferredBackendReleaseKeepsRevokedViewsAndRetrySucceeds) {
    grant();
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(g_domain_release_calls, 1);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 2);
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, DeferredBackendSessionCloseKeepsSessionAndStreamIntactForRetry) {
    grant();
    int stream_marker = 0;
    worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    g_domain_backend_rc = COMM_DOMAIN_ADMISSION_STOPPED;
    EXPECT_THROW(worker.comm_destroy(session), CommTeardownDeferred);
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(worker.comm_reclamation_unconfirmed_);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(reinterpret_cast<uint64_t>(worker.comm_sessions_.front().handle), session);
    EXPECT_EQ(worker.comm_sessions_.front().stream, &stream_marker);
    EXPECT_TRUE(owners.has_domain_owner(session, 11));

    g_domain_backend_rc = 0;
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 2);
    EXPECT_TRUE(worker.comm_sessions_.empty());
    EXPECT_FALSE(owners.has_domain_owner(session, 11));
}

TEST_F(ChipWorkerDomainOwnersTest, ActiveBorrowParticipatesInCollectiveDeferralVoteBeforeThrowing) {
    grant();
    int stream_marker = 0;
    worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    static int release_votes = 0;
    static int destroy_votes = 0;
    release_votes = 0;
    destroy_votes = 0;
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ++release_votes;
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };
    worker.comm_defer_destroy_vote_fn_ = [](void *) -> int {
        ++destroy_votes;
        return COMM_DOMAIN_ADMISSION_STOPPED;
    };

    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), CommTeardownDeferred);
    EXPECT_EQ(release_votes, 1);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);

    owners.release(23, false);
    EXPECT_NO_THROW(worker.comm_release_domain_windows(session, 11, 1, 0));
    EXPECT_EQ(g_domain_release_calls, 1);

    const CallerDeviceBuffers::Span span2{0xB000, 1};
    const CallerDeviceBuffers::Span views2[] = {{0xB000, 128}};
    ASSERT_TRUE(owners.register_domain_owner(session, 12, views2, 1));
    ASSERT_TRUE(owners.borrow(24, &span2, 1));
    EXPECT_THROW(worker.comm_destroy(session), CommTeardownDeferred);
    EXPECT_EQ(destroy_votes, 1);
    EXPECT_EQ(g_domain_destroy_calls, 0);
    EXPECT_FALSE(worker.comm_cleanup_unconfirmed_);

    owners.release(24, false);
    EXPECT_NO_THROW(worker.comm_destroy(session));
    EXPECT_EQ(g_domain_destroy_calls, 1);
    EXPECT_FALSE(owners.has_domain_owner(session, 12));
}

TEST_F(ChipWorkerDomainOwnersTest, BeginRefusalWithoutDeferralVotePublishesCleanupFailure) {
    grant();
    static int published_failures = 0;
    published_failures = 0;
    worker.comm_publish_cleanup_failure_fn_ = [](void *) {
        ++published_failures;
    };
    const CallerDeviceBuffers::Span span{0xA000, 1};
    ASSERT_TRUE(owners.borrow(23, &span, 1));
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(published_failures, 1);
    owners.release(23, false);
}

struct TeardownVoter {
    int rank{0};
    int nranks{2};
    uint64_t token{0};
    std::string rootinfo_path;
    uint64_t release_attempt{0};
    uint64_t destroy_attempt{0};
    bool cleaned{false};

    file_marker_handshake::TeardownVoteOutcome vote_release(uint64_t allocation_id, bool ready) {
        return vote("alloc_" + std::to_string(allocation_id) + "_release_vote_", release_attempt++, ready);
    }

    file_marker_handshake::TeardownVoteOutcome vote_destroy(bool ready) {
        return vote("destroy_vote_", destroy_attempt++, ready);
    }

private:
    file_marker_handshake::TeardownVoteOutcome vote(const std::string &tag, uint64_t attempt, bool ready) const {
        file_marker_handshake::WaitOptions opts;
        opts.poll_interval = std::chrono::milliseconds(5);
        opts.timeout = std::chrono::milliseconds(2000);
        return file_marker_handshake::coordinate_teardown_vote(
            rootinfo_path, rank, nranks, token, tag, attempt, ready, opts
        );
    }
};

template <class Handle>
void install_deferred_teardown_votes(ChipWorker &worker) {
    worker.comm_defer_domain_release_vote_fn_ = [](void *ptr, uint64_t allocation_id, size_t, uint32_t) -> int {
        const auto outcome = static_cast<Handle *>(ptr)->vote_release(allocation_id, false);
        return outcome == file_marker_handshake::TeardownVoteOutcome::DEFERRED ?
                   static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED) :
                   static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
    };
    worker.comm_defer_destroy_vote_fn_ = [](void *ptr) -> int {
        const auto outcome = static_cast<Handle *>(ptr)->vote_destroy(false);
        return outcome == file_marker_handshake::TeardownVoteOutcome::DEFERRED ?
                   static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED) :
                   static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
    };
}

TEST(ChipWorkerCollectiveTeardownTest, ActiveRunAndLoanDeferAcrossRanksAndRetryCleanly) {
    char dir_template[] = "/tmp/simpler-collective-defer-XXXXXX";
    char *dir = mkdtemp(dir_template);
    ASSERT_NE(dir, nullptr);
    const std::string root = std::string(dir) + "/root";

    std::array<CallerDeviceBuffers, 2> owners;
    std::array<ChipWorker, 2> workers;
    std::array<TeardownVoter, 2> handles;
    for (int r = 0; r < 2; ++r) {
        prime_worker(workers[r]);
        handles[r].rank = r;
        handles[r].token = 0x9191ULL;
        handles[r].rootinfo_path = root;
        workers[r].device_ctx_ = &owners[r];
        workers[r].device_domain_owner_registered_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<CallerDeviceBuffers *>(ctx)->has_domain_owner(s, a) ? 1 : 0;
        };
        workers[r].device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a) {
            return static_cast<CallerDeviceBuffers *>(ctx)->begin_domain_release(s, a) ? 0 :
                                                                                         PTO_RUNTIME_ERR_INVALID_STATE;
        };
        workers[r].device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t s, uint64_t a, int outcome) {
            auto *bufs = static_cast<CallerDeviceBuffers *>(ctx);
            bool ok = false;
            if (outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED) ok = bufs->defer_domain_release(s, a);
            else if (outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED) ok = bufs->finish_domain_release(s, a);
            else ok = bufs->mark_domain_release_unconfirmed(s, a);
            return ok ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        workers[r].device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s) {
            return static_cast<CallerDeviceBuffers *>(ctx)->begin_domain_session_release(s) ?
                       0 :
                       PTO_RUNTIME_ERR_INVALID_STATE;
        };
        workers[r].device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t s, int outcome) {
            auto *bufs = static_cast<CallerDeviceBuffers *>(ctx);
            const bool ok = outcome == SIMPLER_DOMAIN_RELEASE_DEFERRED ?
                                bufs->defer_domain_session_release(s) :
                                bufs->finish_domain_session_release(s, outcome == SIMPLER_DOMAIN_RELEASE_CONFIRMED);
            return ok ? 0 : PTO_RUNTIME_ERR_INVALID_STATE;
        };
        workers[r].comm_release_domain_windows_fn_ = [](void *hp, uint64_t alloc_id, size_t, uint32_t) -> int {
            auto *h = static_cast<TeardownVoter *>(hp);
            const auto out = h->vote_release(alloc_id, true);
            if (out == file_marker_handshake::TeardownVoteOutcome::DEFERRED)
                return static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
            return out == file_marker_handshake::TeardownVoteOutcome::READY ?
                       0 :
                       static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
        };
        workers[r].comm_destroy_fn_ = [](void *hp) -> int {
            auto *h = static_cast<TeardownVoter *>(hp);
            const auto out = h->vote_destroy(true);
            if (out == file_marker_handshake::TeardownVoteOutcome::DEFERRED)
                return static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
            if (out != file_marker_handshake::TeardownVoteOutcome::READY)
                return static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
            h->cleaned = true;
            return 0;
        };
        install_deferred_teardown_votes<TeardownVoter>(workers[r]);
    }

    const CallerDeviceBuffers::Span spans[] = {{0x8000, 128}, {0xA000, 4096}};
    const uint64_t h0 = reinterpret_cast<uint64_t>(&handles[0]);
    const uint64_t h1 = reinterpret_cast<uint64_t>(&handles[1]);
    ASSERT_TRUE(owners[0].register_domain_owner(h0, 11, spans, 2));
    ASSERT_TRUE(owners[1].register_domain_owner(h1, 11, spans, 2));
    ASSERT_NE(workers[0].create_comm_session(&handles[0], nullptr, false), nullptr);
    ASSERT_NE(workers[1].create_comm_session(&handles[1], nullptr, false), nullptr);

    // Part 1: Rank 0 holds an unfinished native run while rank 1 is idle.
    ChipRunLane lane0(workers[0]);
    ChipRun active_run = lane0.submit(1, host_args(), CallConfig{});
    ASSERT_EQ(workers[0].unproven_native_run_count(), 1u);
    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[0].comm_release_domain_windows(h0, 11, 2, 0), CommTeardownDeferred);
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[1].comm_release_domain_windows(h1, 11, 2, 1), CommTeardownDeferred);
        });
        f0.get();
        f1.get();
    }
    EXPECT_TRUE(owners[0].has_domain_owner(h0, 11));
    EXPECT_TRUE(owners[1].has_domain_owner(h1, 11));
    EXPECT_FALSE(workers[0].comm_reclamation_unconfirmed_);
    EXPECT_FALSE(workers[1].comm_reclamation_unconfirmed_);
    EXPECT_THROW(owners[0].borrow(55, &spans[0], 1), std::runtime_error);
    EXPECT_THROW(owners[1].borrow(56, &spans[0], 1), std::runtime_error);

    // Finalize the run on rank 0 and retry collective domain release.
    g_complete[0] = true;
    EXPECT_TRUE(active_run.wait_until(ChipRun::Deadline::max()));
    lane0.close();
    ASSERT_EQ(workers[0].unproven_native_run_count(), 0u);
    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[0].comm_release_domain_windows(h0, 11, 2, 0));
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[1].comm_release_domain_windows(h1, 11, 2, 1));
        });
        f0.get();
        f1.get();
    }
    EXPECT_FALSE(owners[0].has_domain_owner(h0, 11));
    EXPECT_FALSE(owners[1].has_domain_owner(h1, 11));

    // Part 2: Re-enroll domain 12 and hold a buffer loan on rank 0 during comm_destroy.
    ASSERT_TRUE(owners[0].register_domain_owner(h0, 12, spans, 2));
    ASSERT_TRUE(owners[1].register_domain_owner(h1, 12, spans, 2));
    const CallerDeviceBuffers::Span loan{0xA000, 1};
    ASSERT_TRUE(owners[0].borrow(77, &loan, 1));
    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[0].comm_destroy(h0), CommTeardownDeferred);
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[1].comm_destroy(h1), CommTeardownDeferred);
        });
        f0.get();
        f1.get();
    }
    EXPECT_EQ(workers[0].comm_sessions_.size(), 1u);
    EXPECT_EQ(workers[1].comm_sessions_.size(), 1u);
    EXPECT_TRUE(owners[0].has_domain_owner(h0, 12));
    EXPECT_TRUE(owners[1].has_domain_owner(h1, 12));
    EXPECT_FALSE(handles[0].cleaned);
    EXPECT_FALSE(handles[1].cleaned);
    EXPECT_THROW(owners[0].borrow(78, &loan, 1), std::runtime_error);
    EXPECT_TRUE(owners[0].borrowed(reinterpret_cast<void *>(0xA000)));

    owners[0].release(77, false);
    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[0].comm_destroy(h0));
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[1].comm_destroy(h1));
        });
        f0.get();
        f1.get();
    }
    EXPECT_TRUE(handles[0].cleaned);
    EXPECT_TRUE(handles[1].cleaned);
    EXPECT_FALSE(owners[0].has_domain_owner(h0, 12));
    EXPECT_FALSE(owners[1].has_domain_owner(h1, 12));
    for (int r = 0; r < 2; ++r) {
        workers[r].comm_sessions_.clear();
        workers[r].comm_session_index_.clear();
        workers[r].device_ctx_ = nullptr;
        workers[r].initialized_ = false;
    }
    std::filesystem::remove_all(dir);
}

TEST(ChipRunLaneJoinedLaunchTest, TrackedAndUntrackedDestroyDetachHandleBeforeFinalMarkerFailure) {
    struct DestroyMockState {
        int destroy_calls{0};
        int publish_calls{0};
        int finish_calls{0};
        void *tracked_handle{reinterpret_cast<void *>(0x1111)};
        void *untracked_handle{reinterpret_cast<void *>(0x2222)};
        void *guarded_handle{reinterpret_cast<void *>(0x3333)};
        void *guarded_stream{reinterpret_cast<void *>(0x4444)};
        void *last_destroy_arg{nullptr};
        void *last_publish_arg{nullptr};
    };
    static thread_local DestroyMockState *g_destroy_state = nullptr;
    DestroyMockState state;
    g_destroy_state = &state;

    ChipWorker worker;
    prime_worker(worker, 1);
    worker.comm_destroy_fn_ = [](void *handle) -> int {
        ++g_destroy_state->destroy_calls;
        g_destroy_state->last_destroy_arg = handle;
        return -1;  // Consumes/deletes communicator even though final marker cleanup fails.
    };
    worker.comm_publish_cleanup_failure_fn_ = [](void *handle) {
        ++g_destroy_state->publish_calls;
        g_destroy_state->last_publish_arg = handle;
    };

    ASSERT_NE(worker.create_comm_session(state.tracked_handle, nullptr, true), nullptr);
    worker.base_comm_handle_ = reinterpret_cast<uint64_t>(state.tracked_handle);
    EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(state.tracked_handle)), std::runtime_error);
    EXPECT_EQ(state.destroy_calls, 1);
    EXPECT_EQ(worker.base_comm_handle_, 0u);
    EXPECT_NO_THROW(worker.comm_destroy_all());
    EXPECT_EQ(state.destroy_calls, 1);
    EXPECT_EQ(state.publish_calls, 0);

    // Untracked handle returning -1 must likewise not be re-registered or touched by comm_destroy_all().
    EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(state.untracked_handle)), std::runtime_error);
    EXPECT_EQ(state.destroy_calls, 2);
    EXPECT_NO_THROW(worker.comm_destroy_all());
    EXPECT_EQ(state.destroy_calls, 2);
    EXPECT_EQ(state.publish_calls, 0);

    // Guarded session returning -1 with a retained stream detaches handle before latching unconfirmed cleanup.
    worker.device_begin_domain_session_release_ctx_fn_ = [](void *, uint64_t) -> int {
        return 0;
    };
    worker.device_finish_domain_session_release_ctx_fn_ = [](void *, uint64_t, int outcome) -> int {
        ++g_destroy_state->finish_calls;
        EXPECT_EQ(outcome, SIMPLER_DOMAIN_RELEASE_UNCONFIRMED);
        return 0;
    };
    ASSERT_NE(worker.create_comm_session(state.guarded_handle, state.guarded_stream, false), nullptr);
    EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(state.guarded_handle)), std::runtime_error);
    EXPECT_EQ(state.destroy_calls, 3);
    EXPECT_EQ(state.finish_calls, 1);
    ASSERT_EQ(worker.comm_sessions_.size(), 1u);
    EXPECT_EQ(worker.comm_sessions_.front().handle, nullptr);
    EXPECT_EQ(worker.comm_sessions_.front().stream, state.guarded_stream);
    EXPECT_THROW(worker.comm_destroy(reinterpret_cast<uint64_t>(state.guarded_handle)), std::runtime_error);
    EXPECT_THROW(worker.comm_destroy_all(), std::runtime_error);
    EXPECT_EQ(state.destroy_calls, 3);
    EXPECT_EQ(state.publish_calls, 0);

    worker.comm_sessions_.clear();
    worker.comm_session_index_.clear();
    g_destroy_state = nullptr;
    worker.initialized_ = false;
}

TEST(ChipRunLaneJoinedLaunchTest, TwoWorkersPendingCcuAbortDefersTeardownAndSucceedsAfterStop) {
    const auto dir = std::filesystem::temp_directory_path() / "simpler_ut_two_worker_ccu_abort";
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    const std::string root = (dir / "root.bin").string();

    struct CcuVoteHandle : TeardownVoter {
        bool abort_pending{false};
        int publish_failures{0};
    };
    CcuVoteHandle handles[2];
    ChipWorker workers[2];
    for (int r = 0; r < 2; ++r) {
        prime_worker(workers[r], 1);
        handles[r].rank = r;
        handles[r].token = 409;
        handles[r].rootinfo_path = root;
        workers[r].comm_publish_cleanup_failure_fn_ = [](void *hp) {
            ++static_cast<CcuVoteHandle *>(hp)->publish_failures;
        };
        workers[r].comm_control_ccu_run_set_fn_ = [](void *hp, uint64_t, uint32_t op) -> int {
            auto *h = static_cast<CcuVoteHandle *>(hp);
            if (op == 1) return 0;
            if (op == 4) return h->abort_pending ? 1 : 0;
            return 0;
        };
        workers[r].comm_release_domain_windows_fn_ = [](void *hp, uint64_t alloc_id, size_t, uint32_t) -> int {
            auto *h = static_cast<CcuVoteHandle *>(hp);
            const auto out = h->vote_release(alloc_id, !h->abort_pending);
            if (out == file_marker_handshake::TeardownVoteOutcome::DEFERRED) {
                return h->abort_pending ? static_cast<int>(COMM_RECLAMATION_UNCONFIRMED) :
                                          static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
            }
            return out == file_marker_handshake::TeardownVoteOutcome::READY ?
                       0 :
                       static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
        };
        workers[r].comm_destroy_fn_ = [](void *hp) -> int {
            auto *h = static_cast<CcuVoteHandle *>(hp);
            const auto out = h->vote_destroy(!h->abort_pending);
            if (out == file_marker_handshake::TeardownVoteOutcome::DEFERRED) {
                return h->abort_pending ? static_cast<int>(COMM_RECLAMATION_UNCONFIRMED) :
                                          static_cast<int>(COMM_DOMAIN_ADMISSION_STOPPED);
            }
            if (out != file_marker_handshake::TeardownVoteOutcome::READY)
                return static_cast<int>(COMM_RECLAMATION_UNCONFIRMED);
            h->cleaned = true;
            return 0;
        };
        install_deferred_teardown_votes<CcuVoteHandle>(workers[r]);
    }

    const uint64_t h0 = reinterpret_cast<uint64_t>(&handles[0]);
    const uint64_t h1 = reinterpret_cast<uint64_t>(&handles[1]);
    ASSERT_NE(workers[0].create_comm_session(&handles[0], nullptr, false), nullptr);
    ASSERT_NE(workers[1].create_comm_session(&handles[1], nullptr, false), nullptr);

    handles[0].abort_pending = true;
    EXPECT_EQ(workers[0].control_ccu_run_set(h0, 9, 1), 0);
    EXPECT_EQ(workers[0].control_ccu_run_set(h0, 9, 4), 1);

    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[0].comm_release_domain_windows(h0, 11, 2, 0), CommTeardownDeferred);
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[1].comm_release_domain_windows(h1, 11, 2, 1), CommTeardownDeferred);
        });
        f0.get();
        f1.get();
    }
    EXPECT_EQ(handles[0].publish_failures, 0);
    EXPECT_EQ(handles[1].publish_failures, 0);
    EXPECT_FALSE(workers[0].comm_reclamation_unconfirmed_);
    EXPECT_FALSE(workers[1].comm_reclamation_unconfirmed_);

    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[0].comm_destroy(h0), CommTeardownDeferred);
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_THROW(workers[1].comm_destroy(h1), CommTeardownDeferred);
        });
        f0.get();
        f1.get();
    }
    EXPECT_EQ(handles[0].publish_failures, 0);
    EXPECT_EQ(handles[1].publish_failures, 0);

    handles[0].abort_pending = false;
    EXPECT_EQ(workers[0].control_ccu_run_set(h0, 9, 4), 0);
    EXPECT_EQ(workers[0].control_ccu_run_set(h0, 9, 7), 0);
    EXPECT_EQ(workers[0].unconfirmed_ccu_run_count_, 0u);
    EXPECT_FALSE(workers[0].terminal_reclamation_fenced_);

    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[0].comm_release_domain_windows(h0, 11, 2, 0));
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[1].comm_release_domain_windows(h1, 11, 2, 1));
        });
        f0.get();
        f1.get();
    }
    {
        auto f0 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[0].comm_destroy(h0));
        });
        auto f1 = std::async(std::launch::async, [&] {
            EXPECT_NO_THROW(workers[1].comm_destroy(h1));
        });
        f0.get();
        f1.get();
    }
    EXPECT_TRUE(handles[0].cleaned);
    EXPECT_TRUE(handles[1].cleaned);
    for (int r = 0; r < 2; ++r) {
        workers[r].comm_sessions_.clear();
        workers[r].comm_session_index_.clear();
        workers[r].initialized_ = false;
    }
    std::filesystem::remove_all(dir);
}

TEST_F(ChipWorkerDomainOwnersTest, DeferredVoteUnconfirmedWhileGuardedLatchesQuarantine) {
    grant();
    int stream_marker = 0;
    worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    worker.terminal_reclamation_fenced_ = true;  // Forces deferred == true while begin() succeeds (guarded == true).
    static int vote_calls = 0;
    vote_calls = 0;
    worker.comm_defer_domain_release_vote_fn_ = [](void *, uint64_t, size_t, uint32_t) -> int {
        ++vote_calls;
        return -1;
    };
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(vote_calls, 1);
    EXPECT_EQ(g_domain_release_calls, 0);
    EXPECT_TRUE(worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(worker.comm_cleanup_unconfirmed_);
    const CallerDeviceBuffers::Span span{0xA000, 1};
    EXPECT_THROW(owners.borrow(23, &span, 1), std::runtime_error);
    EXPECT_THROW(worker.comm_release_domain_windows(session, 11, 1, 0), std::runtime_error);
    EXPECT_EQ(vote_calls, 1);

    // Same invariant on comm_destroy when guarded == true and deferred destroy vote returns -1.
    ChipWorker destroy_worker;
    CallerDeviceBuffers destroy_owners;
    prime_worker(destroy_worker);
    destroy_worker.device_ctx_ = &destroy_owners;
    destroy_worker.device_begin_domain_session_release_ctx_fn_ = worker.device_begin_domain_session_release_ctx_fn_;
    destroy_worker.device_finish_domain_session_release_ctx_fn_ = worker.device_finish_domain_session_release_ctx_fn_;
    const CallerDeviceBuffers::Span spans2[] = {{0x8000, 128}, {0xA000, 4096}};
    ASSERT_TRUE(destroy_owners.register_domain_owner(session, 11, spans2, 2));
    destroy_worker.create_comm_session(reinterpret_cast<void *>(session), &stream_marker, false);
    destroy_worker.terminal_reclamation_fenced_ = true;
    static int destroy_vote_calls = 0;
    destroy_vote_calls = 0;
    destroy_worker.comm_defer_destroy_vote_fn_ = [](void *) -> int {
        ++destroy_vote_calls;
        return -1;
    };
    EXPECT_THROW(destroy_worker.comm_destroy(session), std::runtime_error);
    EXPECT_EQ(destroy_vote_calls, 1);
    EXPECT_TRUE(destroy_worker.comm_reclamation_unconfirmed_);
    EXPECT_TRUE(destroy_worker.comm_cleanup_unconfirmed_);
    EXPECT_THROW(destroy_owners.borrow(23, &span, 1), std::runtime_error);
    destroy_worker.comm_sessions_.clear();
    destroy_worker.comm_session_index_.clear();
    destroy_worker.device_ctx_ = nullptr;
    destroy_worker.initialized_ = false;
}
}  // namespace
