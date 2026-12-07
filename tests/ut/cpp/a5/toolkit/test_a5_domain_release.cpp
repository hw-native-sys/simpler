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

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <new>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#if defined(__SANITIZE_ADDRESS__)
#define SIMPLER_TEST_HAS_ASAN 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer)
#define SIMPLER_TEST_HAS_ASAN 1
#endif
#endif

#if !defined(SIMPLER_TEST_HAS_ASAN)
namespace {
thread_local bool g_fail_next_scan_alloc = false;
}  // namespace

void *operator new(std::size_t bytes) {
    if (g_fail_next_scan_alloc) throw std::bad_alloc();
    if (void *ptr = std::malloc(bytes == 0 ? 1 : bytes)) return ptr;
    throw std::bad_alloc();
}
void *operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void *ptr) noexcept { std::free(ptr); }
void operator delete(void *ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void *ptr) noexcept { std::free(ptr); }
void operator delete[](void *ptr, std::size_t) noexcept { std::free(ptr); }
#endif

#include "a5/platform/onboard/host/comm_hccl.cpp"
#include "host/caller_device_buffers.h"

TEST(A5DomainReleaseHelper, QueueControlRejectsInvalidPrefixWithoutDeviceAccess) {
    struct Memory {
        bool read64(uint64_t, uint64_t &) const {
            ADD_FAILURE() << "invalid command read device memory";
            return false;
        }
        bool write(uint64_t, uint32_t) const {
            ADD_FAILURE() << "invalid command wrote device memory";
            return false;
        }
    };
    using namespace simpler::urma;
    for (const auto &command : {
             QueueCommand{QueueAction::CheckPrefix, 0, 8, 0, 1, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 0, 0, 1, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 1ull << 32, 0, 1, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 3, 0, 1, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 9, 0, 16, 0, 9},
             QueueCommand{QueueAction::CheckPrefix, 0x1004, 8, 0, 1, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 0, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 3, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 1ull << 31, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 8, 1ull << 32, (1ull << 32) + 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 8, 0, 9},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 2, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 0, 0, 8, 0, 1},
             QueueCommand{QueueAction::CheckPrefix, UINT64_MAX - 64 * 2 + 1, 2, 1, 2, 0, 8, 1, 2},
             QueueCommand{QueueAction::RingDoorbell, 0, 0, 0, 1, 0, 0, 0, 0},
             QueueCommand{QueueAction::RingDoorbell, 0x1001, 0, 0, 1, 0, 0, 0, 0},
         }) {
        EXPECT_EQ(execute_queue_command(Memory{}, command), UrmaQueueState::FAILED);
    }
}

TEST(A5DomainReleaseHelper, QueueControlVerifiesEntryIdxAndAcceptsCrossLapIndices) {
    struct Memory {
        uint64_t base{};
        uint64_t head{};
        bool read64(uint64_t address, uint64_t &word) const {
            if (address != base) return false;
            word = head;
            return true;
        }
        bool write(uint64_t, uint32_t) const { return true; }
    };
    using namespace simpler::urma;
    const uint64_t ready_dw0 = uint64_t{1u << 2};
    // Premature SQ return: 1 CQE with entryIdx=0 when 2 BBs were submitted.
    EXPECT_EQ(
        execute_queue_command(
            Memory{0x1000, ready_dw0 | (uint64_t{0} << 32)},
            QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 8, 0, 2}
        ),
        UrmaQueueState::FAILED
    );
    // Cross-lap entryIdx >= sq_depth (9 >= 8) advancing from BB 6 to BB 10 must succeed.
    EXPECT_EQ(
        execute_queue_command(
            Memory{0x1000, ready_dw0 | (uint64_t{9} << 32)},
            QueueCommand{QueueAction::CheckPrefix, 0x1000, 8, 0, 1, 0, 8, 6, 10}
        ),
        UrmaQueueState::READY
    );
}

namespace simpler::ccu {
bool HcommMissionStreamPool::close() {
    if (!entries_.empty()) return false;
    closed_ = true;
    return true;
}
bool HcommDomainChannels::close() { return communicator == nullptr; }
bool query_window_token(uint64_t, uint64_t, uint64_t &) {
    ADD_FAILURE() << "refused allocation reached CCU window lookup";
    return false;
}
void create_hcomm_domain_channels(
    HcclComm, uint64_t, const std::vector<uint32_t> &, uint32_t, std::shared_ptr<HcommDomainChannels> &, CommCcuMode
) {
    ADD_FAILURE() << "refused allocation reached CCU channel creation";
}
}  // namespace simpler::ccu

namespace {
std::vector<int> calls;
int fail_call = -1;
int destroyed_comms = 0;
aclError injected(int operation) {
    calls.push_back(operation);
    if (fail_call == 0) return static_cast<aclError>(40 + calls.size());
    return static_cast<int>(calls.size()) == fail_call ? 42 : ACL_SUCCESS;
}
}  // namespace

extern "C" aclError aclrtSetCurrentContext(aclrtContext) { return ACL_SUCCESS; }
extern "C" aclError aclrtUnmapMem(void *) { return injected(1); }
extern "C" aclError aclrtReleaseMemAddress(void *) { return injected(2); }
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle) { return injected(3); }
extern "C" aclError aclrtFree(void *) { return injected(4); }
extern "C" HcclResult HcclCommDestroy(HcclComm) {
    ++destroyed_comms;
    return HCCL_SUCCESS;
}

TEST(A5DomainReleaseHelper, MarkerUnlinkFailureAllowsBaseTeardownButKeepsAdmissionStopped) {
    const auto directory = std::filesystem::temp_directory_path() / ("simpler_a5_unlink_" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    auto *handle = new CommHandle_{};
    handle->rootinfo_path = (directory / "root.bin").string();
    handle->run_token = 1;
    handle->nranks = 1;
    handle->hccl_comm = reinterpret_cast<HcclComm>(1);
    for (int id : {7, 8}) {
        auto allocation = std::make_unique<DomainAllocation>();
        allocation->rank = 0;
        allocation->nranks = 1;
        allocation->initialized = id == 7;
        handle->domain_allocations.emplace(id, std::move(allocation));
    }
    const auto blocked = file_marker_handshake::marker_path(handle->rootinfo_path, 1, "alloc_7_ipc_announce", 0);
    ASSERT_TRUE(std::filesystem::create_directory(blocked));
    std::ofstream(blocked + "/entry") << "occupied";
    fail_call = -1;
    EXPECT_EQ(comm_release_domain_windows(handle, 7, 1, 0), -1);
    EXPECT_FALSE(handle->cleanup_failed);
    EXPECT_EQ(handle->domain_allocations.count(7), 0U);
    EXPECT_TRUE(handle->domain_admission_stopped);
    EXPECT_EQ(comm_abort_domain_windows(handle, 8, 1, 0), 0);
    EXPECT_TRUE(handle->domain_admission_stopped);
    const uint32_t rank = 0;
    uint64_t ctx = 0, base = 0;
    size_t bytes = 0;
    EXPECT_EQ(
        comm_alloc_domain_windows(handle, 9, &rank, 1, 0, 4096, 0, &ctx, &base, &bytes), COMM_DOMAIN_ADMISSION_STOPPED
    );
    const auto before = destroyed_comms;
    EXPECT_NE(comm_destroy(handle), COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_EQ(destroyed_comms, before + 1);
    std::filesystem::remove_all(directory);
}

class A5DomainRelease : public testing::TestWithParam<int> {};

TEST(A5DomainReleaseHelper, AbortOfAnotherAllocationKeepsFailedInitializerBlocked) {
    CommHandle_ handle{};
    for (uint64_t id : {1, 2}) {
        auto allocation = std::make_unique<DomainAllocation>();
        allocation->nranks = 1;
        allocation->initialized = id == 1;
        handle.domain_allocations.emplace(id, std::move(allocation));
    }
    handle.last_allocation_id = 2;
    handle.domain_admission_stopped = true;
    EXPECT_EQ(comm_abort_domain_windows(&handle, 1, 1, 0), 0);
    EXPECT_TRUE(handle.domain_admission_stopped);
    EXPECT_EQ(comm_abort_domain_windows(&handle, 2, 1, 0), 0);
    EXPECT_FALSE(handle.domain_admission_stopped);
}

TEST_P(A5DomainRelease, ErrorsBlockRetirementAndAdmission) {
    const auto directory = std::filesystem::temp_directory_path() /
                           ("simpler_a5_release_" + std::to_string(getpid()) + "_" + std::to_string(GetParam()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    CommHandle_ handle{};
    handle.rootinfo_path = (directory / "root.bin").string();
    handle.run_token = 1;
    auto allocation = std::make_unique<DomainAllocation>();
    allocation->rank = 0;
    allocation->nranks = 1;
    allocation->initialized = true;
    allocation->local_mapped = true;
    int local{}, peer{};
    allocation->local_buf = &local;
    allocation->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&local);
    allocation->peer_windows.push_back({&peer, reinterpret_cast<aclrtDrvMemHandle>(&peer), true});
    handle.domain_allocations.emplace(7, std::move(allocation));
    calls.clear();
    fail_call = GetParam();
    const int result = comm_release_domain_windows(&handle, 7, 1, 0);
    const std::vector<int> all_calls{1, 2, 3, 1, 2, 3};
    EXPECT_EQ(
        calls, (GetParam() > 0 ? std::vector<int>(all_calls.begin(), all_calls.begin() + GetParam()) : all_calls)
    );
    const auto arrival = file_marker_handshake::marker_path(handle.rootinfo_path, 1, "alloc_7_release", 0);
    if (GetParam() > 0) {
        EXPECT_NE(result, 0);
        EXPECT_EQ(handle.domain_allocations.size(), 1U);
        EXPECT_TRUE(handle.cleanup_failed);
        EXPECT_TRUE(handle.domain_admission_stopped);
        EXPECT_TRUE(std::filesystem::exists(arrival));
        EXPECT_FALSE(
            std::filesystem::exists(
                file_marker_handshake::marker_path(handle.rootinfo_path, 1, "alloc_7_release_consumed", 0)
            )
        );
    } else {
        EXPECT_EQ(result, 0);
        EXPECT_TRUE(handle.domain_allocations.empty());
        EXPECT_FALSE(handle.domain_admission_stopped);
        EXPECT_FALSE(std::filesystem::exists(arrival));
    }
    std::filesystem::remove_all(directory);
}

INSTANTIATE_TEST_SUITE_P(AclFailures, A5DomainRelease, testing::Values(-1, 1, 2, 3, 4, 5, 6));

TEST(A5DomainReleaseHelper, LocalAclAllocationPropagatesFreeStatus) {
    for (int failure : {-1, 1}) {
        SCOPED_TRACE(failure);
        int buffer{};
        DomainAllocation allocation{};
        allocation.local_buf = &buffer;
        calls.clear();
        fail_call = failure;
        EXPECT_EQ(
            release_domain_window(allocation.local_buf, allocation.own_handle, allocation.local_mapped), failure < 0
        );
        EXPECT_EQ(calls, (std::vector<int>{4}));
        EXPECT_EQ(allocation.local_buf, failure > 0 ? &buffer : nullptr);
        EXPECT_EQ(allocation.own_handle, nullptr);
    }
}

namespace {
class TwoRankRelease {
public:
    TwoRankRelease(
        const char *name, uint64_t run_token, uint64_t allocation_id, std::chrono::milliseconds vote_timeout
    ) :
        directory_(std::filesystem::temp_directory_path() / name),
        run_token_(run_token),
        allocation_id_(allocation_id),
        vote_timeout_(vote_timeout) {
        std::filesystem::remove_all(directory_);
        std::filesystem::create_directories(directory_);
    }

    std::unique_ptr<CommHandle_> make_handle(int rank) const {
        auto handle = std::make_unique<CommHandle_>();
        handle->rank = rank;
        handle->nranks = 2;
        handle->rootinfo_path = (directory_ / "root.bin").string();
        handle->run_token = run_token_;
        handle->teardown_vote_timeout_for_test = vote_timeout_;
        auto allocation = std::make_shared<DomainAllocation>();
        allocation->rank = rank;
        allocation->nranks = 2;
        allocation->initialized = true;
        handle->domain_allocations.emplace(allocation_id_, std::move(allocation));
        return handle;
    }

    void remove_markers() const { std::filesystem::remove_all(directory_); }

private:
    std::filesystem::path directory_;
    uint64_t run_token_;
    uint64_t allocation_id_;
    std::chrono::milliseconds vote_timeout_;
};

template <typename CheckFn>
UrmaRunLease make_test_urma_lease(
    std::shared_ptr<detail::HbgStoppedQueueScan> scan, const std::shared_ptr<DomainAllocation> &owner_alloc,
    const std::shared_ptr<std::atomic<int>> &released, CheckFn check_fn
) {
    UrmaRunLease lease;
    lease.stopped_scan = std::move(scan);
    lease.domains.push_back(
        UrmaDomainLease{
            UrmaRunBinding{},
            owner_alloc,
            std::shared_ptr<void>(
                owner_alloc.get(),
                [released](void *) {
                    released->fetch_add(1);
                }
            ),
            check_fn,
        }
    );
    return lease;
}

template <typename Fn0, typename Fn1>
std::pair<int, int> run_two_rank(Fn0 &&fn0, Fn1 &&fn1) {
    auto f0 = std::async(std::launch::async, std::forward<Fn0>(fn0));
    auto f1 = std::async(std::launch::async, std::forward<Fn1>(fn1));
    return {f0.get(), f1.get()};
}
}  // namespace

TEST(A5DomainReleaseHelper, CoordinateTeardownVoteRejectsMissedRoundAndPropagatesFailure) {
    TwoRankRelease release("simpler_ut_missed_vote_round", 17, 7, std::chrono::milliseconds(60));
    auto h0 = release.make_handle(0);
    auto h1 = release.make_handle(1);
    EXPECT_EQ(comm_defer_domain_release_vote(h0.get(), 7, 2, 0), COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_TRUE(h0->cleanup_failed);
    EXPECT_TRUE(std::filesystem::exists(host_cleanup_failure_path(h0.get())));
    EXPECT_EQ(comm_release_domain_windows(h1.get(), 7, 2, 1), COMM_RECLAMATION_UNCONFIRMED);
    release.remove_markers();
}

TEST(A5DomainReleaseHelper, CoordinateTeardownVoteRejectsSimultaneousFatalAndDeferredPair) {
    TwoRankRelease release("simpler_ut_fatal_deferred_vote", 19, 9, std::chrono::milliseconds(500));
    auto h0 = release.make_handle(0);
    comm_publish_cleanup_failure(h0.get());

    auto h1 = release.make_handle(1);
    EXPECT_EQ(comm_defer_domain_release_vote(h1.get(), 9, 2, 1), COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_TRUE(h1->cleanup_failed);
    release.remove_markers();
}

TEST(A5DomainReleaseHelper, CoordinateTeardownVoteConvergesAcrossTwoRanksAfterDeferral) {
    TwoRankRelease release("simpler_ut_two_rank_vote_retry", 23, 5, std::chrono::milliseconds(1000));
    auto h0 = release.make_handle(0);
    auto h1 = release.make_handle(1);
    const auto deferred = run_two_rank(
        [&] {
            return comm_defer_domain_release_vote(h0.get(), 5, 2, 0);
        },
        [&] {
            return comm_release_domain_windows(h1.get(), 5, 2, 1);
        }
    );
    EXPECT_EQ(deferred.first, COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_EQ(deferred.second, COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_EQ(h0->domain_allocations.at(5)->release_vote_attempt, 1u);
    EXPECT_EQ(h1->domain_allocations.at(5)->release_vote_attempt, 1u);
    const auto released = run_two_rank(
        [&] {
            return comm_release_domain_windows(h0.get(), 5, 2, 0);
        },
        [&] {
            return comm_release_domain_windows(h1.get(), 5, 2, 1);
        }
    );
    EXPECT_EQ(released.first, 0);
    EXPECT_EQ(released.second, 0);
    EXPECT_TRUE(h0->domain_allocations.empty());
    EXPECT_TRUE(h1->domain_allocations.empty());
    release.remove_markers();
}

TEST(A5DomainReleaseHelper, HbgStoppedQueueScanSurfacesPersistentThreadStartFailure) {
    std::atomic<int> thread_attempts{0};
    auto scan = std::make_shared<detail::HbgStoppedQueueScan>(nullptr, [&](std::function<void()>) -> std::thread {
        ++thread_attempts;
        throw std::system_error(std::make_error_code(std::errc::resource_unavailable_try_again));
    });
    auto owner_alloc = std::make_shared<DomainAllocation>();
    auto released = std::make_shared<std::atomic<int>>(0);
    UrmaRunLease lease = make_test_urma_lease(
        scan, owner_alloc, released, [](void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
            ADD_FAILURE() << "drain callback should not run when thread factory fails";
            return UrmaScanState::READY;
        }
    );

    EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::poll()), UrmaScanState::PENDING);
    EXPECT_EQ(thread_attempts.load(), 1);
    EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::poll()), UrmaScanState::PENDING);
    EXPECT_EQ(thread_attempts.load(), 2);
    const auto pending = lease.last_pending_snapshot();
    ASSERT_TRUE(pending.has_value() && pending->valid);
    EXPECT_STREQ(pending->reason, "scan-thread-start-failed");
    EXPECT_NE(lease.last_scan_error(), 0);
    EXPECT_EQ(released->load(), 0);

    // The third start failure ends the wait without a timer or a worker to wake it.
    EXPECT_EQ(lease.check_stopped_queues(UrmaWait::for_ms(500)), UrmaScanState::FAILED);
    EXPECT_EQ(thread_attempts.load(), 3);
    EXPECT_NE(lease.last_scan_error(), 0);
    EXPECT_EQ(released->load(), 0);

    // An outage still reports failure, with one new attempt per subsequent check.
    EXPECT_EQ(lease.check_stopped_queues(UrmaWait::for_ms(500)), UrmaScanState::FAILED);
    EXPECT_EQ(thread_attempts.load(), 4);
    EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::poll()), UrmaScanState::FAILED);
    EXPECT_EQ(thread_attempts.load(), 5);
    EXPECT_EQ(released->load(), 0);

    lease = {};
    scan.reset();
    EXPECT_EQ(released->load(), 1);
}

TEST(A5DomainReleaseHelper, HbgStoppedQueueScanRetriesAfterReportedThreadStartFailure) {
    int thread_attempts = 0;
    const auto error = std::make_error_code(std::errc::resource_unavailable_try_again);
    auto scan = std::make_shared<detail::HbgStoppedQueueScan>(nullptr, [&](std::function<void()> task) -> std::thread {
        if (++thread_attempts <= 3) throw std::system_error(error);
        return std::thread(std::move(task));
    });
    auto owner = std::make_shared<DomainAllocation>();
    auto released = std::make_shared<std::atomic<int>>(0);
    UrmaRunLease lease = make_test_urma_lease(
        scan, owner, released, [](void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
            return UrmaScanState::READY;
        }
    );

    ASSERT_EQ(lease.check_stopped_queues(UrmaWait::for_ms(500)), UrmaScanState::FAILED);
    EXPECT_EQ(lease.last_scan_error(), error.value());
    EXPECT_EQ(thread_attempts, 3);
    EXPECT_EQ(released->load(), 0);

    ASSERT_EQ(lease.check_stopped_queues(UrmaWait::for_ms(500)), UrmaScanState::READY);
    EXPECT_EQ(thread_attempts, 4);
    EXPECT_EQ(released->load(), 0);
    lease.retire_queues();
    EXPECT_EQ(released->load(), 1);
    EXPECT_FALSE(owner->urma_scan_abandoned.load());
}

namespace {
struct ImmediateAdvanceState {
    std::atomic<bool> ready{false};
    std::atomic<int> calls{0};
};
ImmediateAdvanceState *g_immediate_advance_state = nullptr;

UrmaScanState drain_immediate_advance_probe(void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
    if (g_immediate_advance_state == nullptr) return UrmaScanState::FAILED;
    g_immediate_advance_state->calls.fetch_add(1, std::memory_order_acq_rel);
    return g_immediate_advance_state->ready.load(std::memory_order_acquire) ? UrmaScanState::READY :
                                                                              UrmaScanState::PENDING;
}
}  // namespace

TEST(A5DomainReleaseHelper, UrmaRunLeaseAdvancesImmediatelyAfterRepeatedPendingScans) {
    ImmediateAdvanceState probe;
    g_immediate_advance_state = &probe;
    auto owner_alloc = std::make_shared<DomainAllocation>();
    auto released = std::make_shared<std::atomic<int>>(0);
    UrmaRunLease lease = make_test_urma_lease(nullptr, owner_alloc, released, drain_immediate_advance_probe);

    for (int i = 0; i < 24; ++i) {
        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::poll()), UrmaScanState::PENDING);
    }
    EXPECT_EQ(probe.calls.load(), 24);
    EXPECT_EQ(released->load(), 0);

    probe.ready.store(true, std::memory_order_release);
    EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::poll()), UrmaScanState::READY);
    EXPECT_EQ(probe.calls.load(), 25);

    lease = {};
    g_immediate_advance_state = nullptr;
    EXPECT_EQ(released->load(), 1);
}

#if !defined(SIMPLER_TEST_HAS_ASAN)
TEST(A5DomainReleaseHelper, HbgStoppedQueueScanSurfacesPersistentAllocationFailure) {
    auto scan = std::make_shared<detail::HbgStoppedQueueScan>(nullptr);
    auto owner_alloc = std::make_shared<DomainAllocation>();
    auto released = std::make_shared<std::atomic<int>>(0);
    UrmaRunLease lease = make_test_urma_lease(
        scan, owner_alloc, released, [](void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) {
            ADD_FAILURE() << "drain callback should not run when domain setup copy fails";
            return UrmaScanState::READY;
        }
    );

    g_fail_next_scan_alloc = true;
    const UrmaScanState state = lease.check_stopped_queues(UrmaWait::for_ms(500));
    g_fail_next_scan_alloc = false;
    EXPECT_EQ(state, UrmaScanState::FAILED);
    EXPECT_EQ(lease.last_scan_error(), ENOMEM);
    const auto pending = lease.last_pending_snapshot();
    ASSERT_TRUE(pending.has_value() && pending->valid);
    EXPECT_NE(pending->reason, nullptr);
    EXPECT_EQ(released->load(), 0);

    lease = {};
    scan.reset();
    EXPECT_EQ(released->load(), 1);
}
#endif

namespace {
std::atomic<int> g_inner_drain_attempts{0};
}  // namespace

TEST(A5DomainReleaseHelper, StoppedQueueScanInnerDrainBadAllocRetentionAndReset) {
    // Persistent bad_alloc across 3 attempts latches FAILED with ENOMEM.
    {
        g_inner_drain_attempts.store(0);
        auto scan = std::make_shared<detail::HbgStoppedQueueScan>(reinterpret_cast<aclrtContext>(0x1));
        auto owner_alloc = std::make_shared<DomainAllocation>();
        auto released = std::make_shared<std::atomic<int>>(0);
        UrmaRunLease lease = make_test_urma_lease(
            scan, owner_alloc, released,
            [](void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) -> UrmaScanState {
                g_inner_drain_attempts.fetch_add(1);
                throw std::bad_alloc();
            }
        );

        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::for_ms(200)), UrmaScanState::PENDING);
        EXPECT_EQ(lease.last_scan_error(), ENOMEM);
        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::for_ms(200)), UrmaScanState::PENDING);
        EXPECT_EQ(lease.last_scan_error(), ENOMEM);
        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::for_ms(200)), UrmaScanState::FAILED);
        EXPECT_EQ(lease.last_scan_error(), ENOMEM);
        EXPECT_EQ(g_inner_drain_attempts.load(), 3);
        EXPECT_EQ(released->load(), 0);

        lease = {};
        scan.reset();
        EXPECT_TRUE(owner_alloc->urma_scan_abandoned.load());
        EXPECT_EQ(released->load(), 1);
    }

    // A non-throwing FAILED after a transient bad_alloc clears the earlier ENOMEM.
    {
        g_inner_drain_attempts.store(0);
        auto scan = std::make_shared<detail::HbgStoppedQueueScan>(reinterpret_cast<aclrtContext>(0x1));
        auto owner_alloc = std::make_shared<DomainAllocation>();
        auto released = std::make_shared<std::atomic<int>>(0);
        UrmaRunLease lease = make_test_urma_lease(
            scan, owner_alloc, released,
            [](void *, UrmaQueueDrainProgress &, UrmaWait, const UrmaLaunchPermission &) -> UrmaScanState {
                if (g_inner_drain_attempts.fetch_add(1) == 0) throw std::bad_alloc();
                return UrmaScanState::FAILED;
            }
        );

        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::for_ms(200)), UrmaScanState::PENDING);
        EXPECT_EQ(lease.last_scan_error(), ENOMEM);
        EXPECT_EQ(lease.check_stopped_queues_once(UrmaWait::for_ms(200)), UrmaScanState::FAILED);
        EXPECT_EQ(lease.last_scan_error(), 0);
        EXPECT_EQ(g_inner_drain_attempts.load(), 2);
        EXPECT_EQ(released->load(), 0);

        lease = {};
        scan.reset();
        EXPECT_TRUE(owner_alloc->urma_scan_abandoned.load());
        EXPECT_EQ(released->load(), 1);
    }
}

TEST(A5DomainReleaseHelper, PendingCcuAbortParticipatesInVoteAndRetriesCleanly) {
    TwoRankRelease release("simpler_ut_ccu_abort_vote", 77, 5, std::chrono::milliseconds(1000));
    auto h0 = release.make_handle(0);
    auto h1 = release.make_handle(1);
    h0->ccu_abort_pending_registrations.insert(1);
    const auto first_release = run_two_rank(
        [&] {
            return comm_release_domain_windows(h0.get(), 5, 2, 0);
        },
        [&] {
            return comm_release_domain_windows(h1.get(), 5, 2, 1);
        }
    );
    EXPECT_EQ(first_release.first, COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_EQ(first_release.second, COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_FALSE(h0->cleanup_failed);
    EXPECT_FALSE(h1->cleanup_failed);
    EXPECT_FALSE(std::filesystem::exists(host_cleanup_failure_path(h0.get())));

    const auto second_destroy = run_two_rank(
        [&] {
            return comm_destroy(h0.get());
        },
        [&] {
            return comm_destroy(h1.get());
        }
    );
    EXPECT_EQ(second_destroy.first, COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_EQ(second_destroy.second, COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_FALSE(h0->cleanup_failed);
    EXPECT_FALSE(h1->cleanup_failed);
    EXPECT_FALSE(std::filesystem::exists(host_cleanup_failure_path(h0.get())));

    h0->ccu_abort_pending_registrations.clear();
    const auto final_release = run_two_rank(
        [&] {
            return comm_release_domain_windows(h0.get(), 5, 2, 0);
        },
        [&] {
            return comm_release_domain_windows(h1.get(), 5, 2, 1);
        }
    );
    EXPECT_EQ(final_release.first, 0);
    EXPECT_EQ(final_release.second, 0);
    EXPECT_TRUE(h0->domain_allocations.empty());
    EXPECT_TRUE(h1->domain_allocations.empty());
    release.remove_markers();
}

TEST(A5DomainReleaseHelper, PrepareCcuRunRefusedAfterDeferredAllocationReleaseOrDestroy) {
    CommHandle_ h{};
    h.rank = 0;
    h.nranks = 1;
    auto alloc = std::make_shared<DomainAllocation>();
    alloc->rank = 0;
    alloc->nranks = 1;
    alloc->initialized = true;
    alloc->ccu_workspace_addr = reinterpret_cast<void *>(0x10000);
    alloc->rank_ids = {0};
    alloc->release_requested = true;
    h.domain_allocations.emplace(7, alloc);

    struct NoopCcuBackend final : simpler::ccu::DomainResourceBackend {
        bool drained() const override { return true; }
        bool close() override { return true; }
    };
    auto reg = std::make_unique<CcuCallableRegistration>();
    reg->allocation_id = 7;
    reg->ccu_id = 0;
    reg->rank_ids = {0};
    reg->owner = std::make_unique<simpler::ccu::DomainCcuOwner>(std::make_unique<NoopCcuBackend>());
    h.ccu_registrations.emplace(1, std::move(reg));

    uint64_t ids[] = {1};
    uint64_t set_id = 0;
    uint64_t workspace = 0;
    EXPECT_EQ(comm_prepare_ccu_run_set(&h, ids, 1, 1, &set_id, &workspace), COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_EQ(comm_prepare_ccu_run(&h, 1, 1, 7, &workspace), COMM_DOMAIN_ADMISSION_STOPPED);

    alloc->release_requested = false;
    h.destroy_requested = true;
    EXPECT_EQ(comm_prepare_ccu_run_set(&h, ids, 1, 1, &set_id, &workspace), COMM_DOMAIN_ADMISSION_STOPPED);
    EXPECT_EQ(comm_prepare_ccu_run(&h, 1, 1, 7, &workspace), COMM_DOMAIN_ADMISSION_STOPPED);
    h.ccu_registrations.clear();
}

TEST(A5DomainReleaseHelper, HbgStoppedQueueScanDroppedBeforeCheckOncePoisonsDomain) {
    for (bool stop_early : {false, true}) {
        SCOPED_TRACE(stop_early);
        auto owner_alloc = std::make_shared<DomainAllocation>();
        owner_alloc->urma_run_active.store(true);
        owner_alloc->active_urma_leases.store(1);
        std::atomic<bool> abandoned_before_active_release{false};
        std::vector<UrmaDomainLease> domains;
        domains.push_back(
            UrmaDomainLease{
                UrmaRunBinding{},
                std::shared_ptr<void>(
                    owner_alloc.get(),
                    [owner_alloc](void *) noexcept {
                        owner_alloc->active_urma_leases.fetch_sub(1, std::memory_order_release);
                    }
                ),
                std::shared_ptr<void>(
                    owner_alloc.get(),
                    [&abandoned_before_active_release](void *p) {
                        auto *alloc = static_cast<DomainAllocation *>(p);
                        abandoned_before_active_release.store(alloc->urma_scan_abandoned.load());
                        alloc->urma_run_active.store(false);
                    }
                ),
                nullptr,
            }
        );
        auto scan = std::make_shared<detail::HbgStoppedQueueScan>(nullptr, domains);
        UrmaRunLease lease;
        lease.domains = std::move(domains);
        lease.stopped_scan = std::move(scan);
        if (stop_early) {
            lease.stopped_scan->thread->stop();
        }
        lease = {};
        EXPECT_TRUE(abandoned_before_active_release.load());
        EXPECT_TRUE(owner_alloc->urma_scan_abandoned.load());
        EXPECT_FALSE(owner_alloc->urma_run_active.load());
        EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 0u);
    }
}

TEST(A5DomainReleaseHelper, ActiveUrmaLeasesTrackAcquireRetireAndDestruction) {
    auto owner_alloc = std::make_shared<DomainAllocation>();
    owner_alloc->active_urma_leases.store(1);
    owner_alloc->urma_run_active.store(true);
    std::shared_ptr<void> owner(owner_alloc.get(), [keep = owner_alloc](void *) noexcept {
        keep->active_urma_leases.fetch_sub(1, std::memory_order_release);
    });
    std::shared_ptr<void> claim(owner_alloc.get(), [](void *p) {
        static_cast<DomainAllocation *>(p)->urma_run_active.store(false);
    });
    UrmaRunLease lease;
    lease.domains.push_back(UrmaDomainLease{UrmaRunBinding{}, owner, claim, nullptr});
    lease.stopped_scan = std::make_shared<detail::HbgStoppedQueueScan>(nullptr, lease.domains);
    owner.reset();
    claim.reset();

    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 1u);
    EXPECT_TRUE(owner_alloc->urma_run_active.load());

    // Retire clears queue_claim (if run already cleared held_.domains or after drop) while owner stays live.
    lease.stopped_scan->retire();
    for (auto &d : lease.domains)
        d.queue_claim.reset();
    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 1u);

    lease = {};
    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 0u);
    EXPECT_FALSE(owner_alloc->urma_run_active.load());
    EXPECT_FALSE(owner_alloc->urma_scan_abandoned.load());
}
