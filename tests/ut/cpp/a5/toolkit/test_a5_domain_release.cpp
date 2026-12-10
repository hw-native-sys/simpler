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
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "a5/platform/onboard/host/comm_hccl.cpp"

#define private public
#define protected public
#include "chip_run_lane.h"
#include "chip_worker.h"
#include "runtime_module.h"
#undef private
#undef protected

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
std::mutex stub_mu;
std::vector<int> calls;
int fail_call = -1;
std::atomic<int> destroyed_comms{0};
std::function<void(HcclComm)> on_hccl_destroy;
aclError injected(int operation) {
    std::lock_guard<std::mutex> lock(stub_mu);
    calls.push_back(operation);
    if (fail_call == 0) return static_cast<aclError>(40 + calls.size());
    return static_cast<int>(calls.size()) == fail_call ? 42 : ACL_SUCCESS;
}
}  // namespace

extern "C" aclError aclrtUnmapMem(void *) { return injected(1); }
extern "C" aclError aclrtReleaseMemAddress(void *) { return injected(2); }
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle) { return injected(3); }
extern "C" aclError aclrtFree(void *) { return injected(4); }
extern "C" HcclResult HcclCommDestroy(HcclComm comm) {
    ++destroyed_comms;
    if (on_hccl_destroy) on_hccl_destroy(comm);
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
    EXPECT_EQ(comm_release_domain_windows(handle, 7, 1, 0), COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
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
    const auto before = destroyed_comms.load();
    EXPECT_EQ(comm_destroy(handle), COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
    EXPECT_EQ(destroyed_comms.load(), before + 1);
    std::filesystem::remove_all(directory);
}

TEST(A5DomainReleaseHelper, TwoRankMarkerUnlinkFailureThroughChipWorkerAllowsDestroy) {
    const auto directory =
        std::filesystem::temp_directory_path() / ("simpler_a5_worker_unlink_" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    const std::string rootinfo = (directory / "root.bin").string();
    constexpr uint64_t token = 0xa7;
    constexpr uint64_t allocation_id = 7;

    struct EnrolledState {
        std::mutex mu;
        bool release_begun{false};
        int release_confirmed{-1};
        bool session_begun{false};
        int session_confirmed{-1};
        std::vector<int> dummy_local{};
        int dummy_ctx{0};
    };
    static EnrolledState *enrolled_states[2]{nullptr, nullptr};
    EnrolledState states[2];
    enrolled_states[0] = &states[0];
    enrolled_states[1] = &states[1];

    ChipWorker workers[2];
    CommHandle_ *handles[2]{nullptr, nullptr};
    uint64_t comm_keys[2]{0, 0};
    int dummy_local_bufs[2]{};
    int dummy_peer_bufs[2]{};
    for (int rank = 0; rank < 2; ++rank) {
        auto *handle = new CommHandle_{};
        handle->rank = rank;
        handle->nranks = 2;
        handle->rootinfo_path = rootinfo;
        handle->run_token = token;
        handle->hccl_comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x100 + rank));
        auto allocation = std::make_unique<DomainAllocation>();
        allocation->rank = rank;
        allocation->nranks = 2;
        allocation->initialized = true;
        allocation->local_mapped = true;
        allocation->local_buf = &dummy_local_bufs[rank];
        allocation->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&dummy_local_bufs[rank]);
        allocation->peer_windows.push_back(
            {&dummy_peer_bufs[rank], reinterpret_cast<aclrtDrvMemHandle>(&dummy_peer_bufs[rank]), true}
        );
        handle->domain_allocations.emplace(allocation_id, std::move(allocation));
        handles[rank] = handle;
        comm_keys[rank] = reinterpret_cast<uint64_t>(handle);

        ChipWorker &w = workers[rank];
        w.initialized_ = true;
        w.device_ctx_ = &states[rank].dummy_ctx;
        w.destroy_device_context_fn_ = [](void *) {};
        w.finalize_device_fn_ = [](void *) {
            return 0;
        };
        ASSERT_NE(w.create_comm_session(handle, nullptr, false), nullptr);
        w.comm_release_domain_windows_fn_ = [](void *h, uint64_t id, size_t n, uint32_t r) {
            return comm_release_domain_windows(static_cast<CommHandle>(h), id, n, r);
        };
        w.comm_abort_domain_windows_fn_ = [](void *h, uint64_t id, size_t n, uint32_t r) {
            return comm_abort_domain_windows(static_cast<CommHandle>(h), id, n, r);
        };
        w.comm_destroy_fn_ = [](void *h) {
            return comm_destroy(static_cast<CommHandle>(h));
        };
        w.comm_notify_cleanup_failed_fn_ = [](void *h) {
            comm_notify_cleanup_failed(static_cast<CommHandle>(h));
        };
        w.device_domain_owner_registered_ctx_fn_ = [](void *, uint64_t, uint64_t id) -> int {
            return id == allocation_id ? 1 : 0;
        };
        w.device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t, uint64_t) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->release_begun = true;
            return 0;
        };
        w.device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t, uint64_t, int confirmed) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->release_confirmed = confirmed;
            return 0;
        };
        w.device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->session_begun = true;
            return 0;
        };
        w.device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t, int confirmed) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->session_confirmed = confirmed;
            return 0;
        };
    }

    // Only rank 0 sees a marker-unlink failure in Stage::CLEANUP after both ranks
    // exchange release_consumed and reclaim their device domain resources.
    const auto blocked = file_marker_handshake::marker_path(rootinfo, token, "alloc_7_ipc_announce", 0);
    ASSERT_TRUE(std::filesystem::create_directory(blocked));
    std::ofstream(blocked + "/entry") << "occupied";

    {
        std::lock_guard<std::mutex> lock(stub_mu);
        calls.clear();
    }
    fail_call = -1;
    const auto before_destroyed = destroyed_comms.load();

    auto run_release = [&](int rank) -> std::pair<bool, std::string> {
        try {
            workers[rank].comm_release_domain_windows(comm_keys[rank], allocation_id, 2, rank);
            return {false, {}};
        } catch (const CommMarkerCleanupError &e) {
            return {true, e.what()};
        } catch (const std::exception &e) {
            return {false, e.what()};
        }
    };
    auto r0 = std::async(std::launch::async, [&] {
        return run_release(0);
    });
    auto r1 = std::async(std::launch::async, [&] {
        return run_release(1);
    });
    const auto [is_marker_err0, err0] = r0.get();
    const auto [is_marker_err1, err1] = r1.get();

    EXPECT_TRUE(err1.empty()) << err1;
    EXPECT_FALSE(is_marker_err1);
    EXPECT_TRUE(is_marker_err0) << err0;
    EXPECT_NE(err0.find(std::to_string(COMM_RECLAMATION_MARKER_CLEANUP_FAILED)), std::string::npos) << err0;
    EXPECT_EQ(err0.find("unconfirmed"), std::string::npos) << err0;

    for (int rank = 0; rank < 2; ++rank) {
        EXPECT_TRUE(states[rank].release_begun);
        EXPECT_EQ(states[rank].release_confirmed, 1);
        EXPECT_FALSE(workers[rank].comm_reclamation_unconfirmed_);
        EXPECT_FALSE(workers[rank].comm_cleanup_unconfirmed_);
        EXPECT_FALSE(handles[rank]->cleanup_failed);
        EXPECT_EQ(handles[rank]->domain_allocations.count(allocation_id), 0U);
    }
    EXPECT_TRUE(handles[0]->domain_admission_stopped);
    {
        const uint32_t ranks[] = {0, 1};
        uint64_t ctx = 0, base = 0;
        size_t bytes = 0;
        EXPECT_EQ(
            comm_alloc_domain_windows(handles[0], 8, ranks, 2, 0, 4096, 0, &ctx, &base, &bytes),
            COMM_DOMAIN_ADMISSION_STOPPED
        );
    }
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));

    size_t release_calls = 0;
    {
        std::lock_guard<std::mutex> lock(stub_mu);
        release_calls = calls.size();
    }
    EXPECT_GT(release_calls, 0U);

    auto run_destroy = [&](int rank) -> std::string {
        try {
            workers[rank].comm_destroy(comm_keys[rank]);
            return {};
        } catch (const std::exception &e) {
            return e.what();
        }
    };
    auto d0 = std::async(std::launch::async, [&] {
        return run_destroy(0);
    });
    auto d1 = std::async(std::launch::async, [&] {
        return run_destroy(1);
    });
    const std::string derr0 = d0.get();
    const std::string derr1 = d1.get();

    EXPECT_TRUE(derr1.empty()) << derr1;
    EXPECT_TRUE(
        derr0.empty() || derr0.find(std::to_string(COMM_RECLAMATION_MARKER_CLEANUP_FAILED)) != std::string::npos
    ) << derr0;
    EXPECT_EQ(derr0.find("unconfirmed"), std::string::npos) << derr0;
    EXPECT_EQ(destroyed_comms.load(), before_destroyed + 2);
    for (int rank = 0; rank < 2; ++rank) {
        EXPECT_TRUE(states[rank].session_begun);
        EXPECT_EQ(states[rank].session_confirmed, 1);
        EXPECT_FALSE(workers[rank].comm_reclamation_unconfirmed_);
        EXPECT_FALSE(workers[rank].comm_cleanup_unconfirmed_);
        EXPECT_TRUE(workers[rank].comm_sessions_.empty());
    }
    {
        std::lock_guard<std::mutex> lock(stub_mu);
        EXPECT_EQ(calls.size(), release_calls);
    }
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));

    enrolled_states[0] = nullptr;
    enrolled_states[1] = nullptr;
    std::filesystem::remove_all(directory);
}

TEST(A5DomainReleaseHelper, TwoRankFinalReleasePreservesPublishFailureAndFollowerRemoveError) {
    struct SessionState {
        int dummy_ctx{0};
        bool begun{false};
        int confirmed{-1};
    };
    static SessionState *session_states[2]{nullptr, nullptr};
    auto setup_workers = [&](ChipWorker workers[2], CommHandle_ *handles[2], uint64_t keys[2], SessionState states[2],
                             const std::string &rootinfo, uint64_t token) {
        session_states[0] = &states[0];
        session_states[1] = &states[1];
        for (int rank = 0; rank < 2; ++rank) {
            auto *h = new CommHandle_{};
            h->rank = rank;
            h->nranks = 2;
            h->rootinfo_path = rootinfo;
            h->run_token = token;
            h->hccl_comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x200 + rank));
            handles[rank] = h;
            keys[rank] = reinterpret_cast<uint64_t>(h);

            ChipWorker &w = workers[rank];
            w.initialized_ = true;
            w.device_ctx_ = &states[rank].dummy_ctx;
            w.destroy_device_context_fn_ = [](void *) {};
            w.finalize_device_fn_ = [](void *) {
                return 0;
            };
            ASSERT_NE(w.create_comm_session(h, nullptr, false), nullptr);
            w.comm_destroy_fn_ = [](void *handle) {
                return comm_destroy(static_cast<CommHandle>(handle));
            };
            w.comm_notify_cleanup_failed_fn_ = [](void *handle) {
                comm_notify_cleanup_failed(static_cast<CommHandle>(handle));
            };
            w.device_begin_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t) -> int {
                SessionState *state = (ctx == &session_states[0]->dummy_ctx) ? session_states[0] : session_states[1];
                state->begun = true;
                return 0;
            };
            w.device_finish_domain_session_release_ctx_fn_ = [](void *ctx, uint64_t, int confirmed) -> int {
                SessionState *state = (ctx == &session_states[0]->dummy_ctx) ? session_states[0] : session_states[1];
                state->confirmed = confirmed;
                return 0;
            };
        }
    };

    // Case A: rank 0 sees both a cleanup error and a release publish error.
    {
        const auto directory =
            std::filesystem::temp_directory_path() / ("simpler_a5_final_pub_fail_" + std::to_string(getpid()));
        ASSERT_TRUE(std::filesystem::create_directory(directory));
        const std::string rootinfo = (directory / "root.bin").string();
        { std::ofstream(rootinfo) << "generation"; }
        constexpr uint64_t token = 0xc1;
        const auto blocked_cleanup = file_marker_handshake::marker_path(rootinfo, token, "alloc_1_ipc_announce", 0);
        ASSERT_TRUE(std::filesystem::create_directory(blocked_cleanup));
        std::ofstream(blocked_cleanup + "/entry") << "occupied";
        const std::string blocked_publish = file_marker_handshake::release_path(rootinfo, token, 1) + ".tmp";
        ASSERT_TRUE(std::filesystem::create_directory(blocked_publish));
        std::ofstream(blocked_publish + "/entry") << "occupied";

        SessionState states[2];
        ChipWorker workers[2];
        CommHandle_ *handles[2]{};
        uint64_t keys[2]{};
        setup_workers(workers, handles, keys, states, rootinfo, token);

        auto run_destroy = [&](int rank) -> std::string {
            try {
                workers[rank].comm_destroy(keys[rank]);
                return {};
            } catch (const std::exception &e) {
                return e.what();
            }
        };
        auto f0 = std::async(std::launch::async, [&] {
            return run_destroy(0);
        });
        auto f1 = std::async(std::launch::async, [&] {
            return run_destroy(1);
        });
        const std::string err0 = f0.get();
        const std::string err1 = f1.get();
        EXPECT_FALSE(err0.empty());
        EXPECT_EQ(err0.find(std::to_string(COMM_RECLAMATION_MARKER_CLEANUP_FAILED)), std::string::npos) << err0;
        EXPECT_NE(err0.find(std::to_string(COMM_RECLAMATION_UNCONFIRMED)), std::string::npos) << err0;
        EXPECT_FALSE(err1.empty());
        EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));
        EXPECT_EQ(states[0].confirmed, 0);
        EXPECT_EQ(states[1].confirmed, 0);
        EXPECT_TRUE(workers[0].comm_reclamation_unconfirmed_);
        EXPECT_TRUE(workers[1].comm_reclamation_unconfirmed_);
        session_states[0] = nullptr;
        session_states[1] = nullptr;
        std::filesystem::remove_all(directory);
    }

    // Case B: rank 0 succeeds; follower observes release marker then fails only RELEASE_REMOVE.
    if (geteuid() != 0) {
        const auto directory =
            std::filesystem::temp_directory_path() / ("simpler_a5_final_remove_fail_" + std::to_string(getpid()));
        ASSERT_TRUE(std::filesystem::create_directory(directory));
        const std::string rootinfo = (directory / "root.bin").string();
        { std::ofstream(rootinfo) << "generation"; }
        constexpr uint64_t token = 0xc2;
        const std::string release1 = file_marker_handshake::release_path(rootinfo, token, 1);

        SessionState states[2];
        ChipWorker workers[2];
        CommHandle_ *handles[2]{};
        uint64_t keys[2]{};
        setup_workers(workers, handles, keys, states, rootinfo, token);

        on_hccl_destroy = [&](HcclComm comm) {
            if (comm == reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x201))) {
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (!std::filesystem::exists(release1)) {
                    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
                ASSERT_EQ(chmod(directory.c_str(), 0555), 0);
            }
        };
        auto run_destroy = [&](int rank) -> std::string {
            try {
                workers[rank].comm_destroy(keys[rank]);
                return {};
            } catch (const std::exception &e) {
                return e.what();
            }
        };
        auto f0 = std::async(std::launch::async, [&] {
            return run_destroy(0);
        });
        auto f1 = std::async(std::launch::async, [&] {
            return run_destroy(1);
        });
        const std::string err0 = f0.get();
        const std::string err1 = f1.get();
        on_hccl_destroy = nullptr;
        EXPECT_EQ(chmod(directory.c_str(), 0755), 0);

        EXPECT_TRUE(err0.empty()) << err0;
        EXPECT_NE(err1.find(std::to_string(COMM_RECLAMATION_MARKER_CLEANUP_FAILED)), std::string::npos) << err1;
        EXPECT_EQ(err1.find("unconfirmed"), std::string::npos) << err1;
        EXPECT_EQ(states[0].confirmed, 1);
        EXPECT_EQ(states[1].confirmed, 1);
        EXPECT_FALSE(workers[0].comm_reclamation_unconfirmed_);
        EXPECT_FALSE(workers[1].comm_reclamation_unconfirmed_);
        EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));
        session_states[0] = nullptr;
        session_states[1] = nullptr;
        std::filesystem::remove_all(directory);
    }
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

TEST(A5DomainReleaseHelper, PeerCleanupFailureAbortsReleaseAndDestroyBarriersWithoutReclaimingWindows) {
    const auto directory =
        std::filesystem::temp_directory_path() / ("simpler_a5_peer_abort_" + std::to_string(getpid()));
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    const std::string rootinfo = (directory / "root.bin").string();
    const auto wait_for_file = [](const std::string &path) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!std::filesystem::exists(path)) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
        }
        return true;
    };

    constexpr uint64_t release_token = 0x99;
    CommHandle_ failed_release_peer{};
    failed_release_peer.rank = 1;
    failed_release_peer.nranks = 2;
    failed_release_peer.rootinfo_path = rootinfo;
    failed_release_peer.run_token = release_token;

    CommHandle_ healthy_release_peer{};
    healthy_release_peer.rank = 0;
    healthy_release_peer.nranks = 2;
    healthy_release_peer.rootinfo_path = rootinfo;
    healthy_release_peer.run_token = release_token;
    healthy_release_peer.hccl_comm = reinterpret_cast<HcclComm>(1);
    auto allocation = std::make_unique<DomainAllocation>();
    allocation->rank = 0;
    allocation->nranks = 2;
    allocation->initialized = true;
    allocation->local_mapped = true;
    int local{}, peer{};
    allocation->local_buf = &local;
    allocation->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&local);
    allocation->peer_windows.push_back({&peer, reinterpret_cast<aclrtDrvMemHandle>(&peer), true});
    healthy_release_peer.domain_allocations.emplace(7, std::move(allocation));

    calls.clear();
    fail_call = -1;
    const auto before_destroyed = destroyed_comms.load();
    auto release_future = std::async(std::launch::async, [&] {
        return comm_release_domain_windows(&healthy_release_peer, 7, 2, 0);
    });
    const bool release_entered =
        wait_for_file(barrier_marker_path(rootinfo, release_token, domain_barrier_tag(7, "release"), 0));
    if (!release_entered) comm_notify_cleanup_failed(&failed_release_peer);
    ASSERT_TRUE(release_entered);
    const auto release_start = std::chrono::steady_clock::now();
    comm_notify_cleanup_failed(&failed_release_peer);
    EXPECT_TRUE(failed_release_peer.cleanup_failed);
    EXPECT_TRUE(failed_release_peer.domain_admission_stopped);
    EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, release_token)));
    EXPECT_EQ(release_future.get(), COMM_RECLAMATION_UNCONFIRMED);
    const auto release_elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - release_start).count();
    EXPECT_LT(release_elapsed_ms, 1000);
    EXPECT_TRUE(calls.empty());
    EXPECT_EQ(healthy_release_peer.domain_allocations.count(7), 1U);
    EXPECT_TRUE(healthy_release_peer.cleanup_failed);

    constexpr uint64_t destroy_token = 0x9a;
    CommHandle_ failed_destroy_peer{};
    failed_destroy_peer.rank = 1;
    failed_destroy_peer.nranks = 2;
    failed_destroy_peer.rootinfo_path = rootinfo;
    failed_destroy_peer.run_token = destroy_token;

    auto healthy_destroy_peer = std::make_unique<CommHandle_>();
    healthy_destroy_peer->rank = 0;
    healthy_destroy_peer->nranks = 2;
    healthy_destroy_peer->rootinfo_path = rootinfo;
    healthy_destroy_peer->run_token = destroy_token;
    healthy_destroy_peer->hccl_comm = reinterpret_cast<HcclComm>(2);
    auto destroy_alloc = std::make_unique<DomainAllocation>();
    destroy_alloc->rank = 0;
    destroy_alloc->nranks = 2;
    destroy_alloc->initialized = true;
    destroy_alloc->local_mapped = true;
    destroy_alloc->local_buf = &local;
    destroy_alloc->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&local);
    destroy_alloc->peer_windows.push_back({&peer, reinterpret_cast<aclrtDrvMemHandle>(&peer), true});
    healthy_destroy_peer->domain_allocations.emplace(8, std::move(destroy_alloc));
    ASSERT_FALSE(healthy_destroy_peer->cleanup_failed);

    auto destroy_future = std::async(std::launch::async, [&] {
        return comm_destroy(healthy_destroy_peer.get());
    });
    const bool destroy_entered =
        wait_for_file(file_marker_handshake::marker_path(rootinfo, destroy_token, "destroy", 0));
    if (!destroy_entered) comm_notify_cleanup_failed(&failed_destroy_peer);
    ASSERT_TRUE(destroy_entered);
    const auto destroy_start = std::chrono::steady_clock::now();
    comm_notify_cleanup_failed(&failed_destroy_peer);
    EXPECT_EQ(destroy_future.get(), COMM_RECLAMATION_UNCONFIRMED);
    const auto destroy_elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - destroy_start).count();
    EXPECT_LT(destroy_elapsed_ms, 1000);
    EXPECT_TRUE(calls.empty());
    EXPECT_EQ(destroyed_comms.load(), before_destroyed);
    EXPECT_EQ(healthy_destroy_peer->domain_allocations.count(8), 1U);
    EXPECT_TRUE(healthy_destroy_peer->cleanup_failed);

    constexpr uint64_t retire_token = 0x9b;
    CommHandle_ failed_retire_peer{};
    failed_retire_peer.rank = 1;
    failed_retire_peer.nranks = 2;
    failed_retire_peer.rootinfo_path = rootinfo;
    failed_retire_peer.run_token = retire_token;

    CommHandle_ healthy_retire_peer{};
    healthy_retire_peer.rank = 0;
    healthy_retire_peer.nranks = 2;
    healthy_retire_peer.rootinfo_path = rootinfo;
    healthy_retire_peer.run_token = retire_token;
    healthy_retire_peer.hccl_comm = reinterpret_cast<HcclComm>(3);
    auto retire_alloc = std::make_unique<DomainAllocation>();
    retire_alloc->rank = 0;
    retire_alloc->nranks = 2;
    retire_alloc->initialized = true;
    retire_alloc->local_mapped = true;
    retire_alloc->local_buf = &local;
    retire_alloc->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&local);
    retire_alloc->peer_windows.push_back({&peer, reinterpret_cast<aclrtDrvMemHandle>(&peer), true});
    healthy_retire_peer.domain_allocations.emplace(9, std::move(retire_alloc));
    ASSERT_TRUE(
        file_marker_handshake::publish_marker(
            barrier_marker_path(rootinfo, retire_token, domain_barrier_tag(9, "release"), 1)
        )
    );

    calls.clear();
    auto retire_future = std::async(std::launch::async, [&] {
        return comm_release_domain_windows(&healthy_retire_peer, 9, 2, 0);
    });
    const bool retire_entered =
        wait_for_file(barrier_marker_path(rootinfo, retire_token, "alloc_9_release_consumed", 0));
    if (!retire_entered) comm_notify_cleanup_failed(&failed_retire_peer);
    ASSERT_TRUE(retire_entered);
    const auto retire_start = std::chrono::steady_clock::now();
    comm_notify_cleanup_failed(&failed_retire_peer);
    EXPECT_EQ(retire_future.get(), COMM_RECLAMATION_UNCONFIRMED);
    const auto retire_elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - retire_start).count();
    EXPECT_LT(retire_elapsed_ms, 1000);
    EXPECT_FALSE(calls.empty());
    EXPECT_TRUE(healthy_retire_peer.cleanup_failed);

    std::filesystem::remove_all(directory);
}

TEST(A5DomainReleaseHelper, WorkerPreBackendRejectionNotifiesProductionA5AndAbortsHealthyPeerRelease) {
    const auto directory =
        std::filesystem::temp_directory_path() / ("simpler_a5_worker_reject_" + std::to_string(getpid()));
    std::filesystem::remove_all(directory);
    ASSERT_TRUE(std::filesystem::create_directory(directory));
    const std::string rootinfo = (directory / "root.bin").string();
    const auto wait_for_file = [](const std::string &path) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (!std::filesystem::exists(path)) {
            if (std::chrono::steady_clock::now() >= deadline) return false;
        }
        return true;
    };

    constexpr uint64_t token = 0x9c;
    constexpr uint64_t allocation_id = 7;

    struct EnrolledState {
        std::mutex mu;
        int dummy_ctx{0};
        bool release_begun{false};
        int release_confirmed{-1};
    };
    static EnrolledState *enrolled_states[2]{nullptr, nullptr};
    EnrolledState states[2];
    enrolled_states[0] = &states[0];
    enrolled_states[1] = &states[1];

    int dummy_local_bufs[2]{0, 0};
    int dummy_peer_bufs[2]{0, 0};
    CommHandle_ *handles[2]{nullptr, nullptr};
    uint64_t comm_keys[2]{0, 0};
    ChipWorker workers[2];

    for (int rank = 0; rank < 2; ++rank) {
        auto *handle = new CommHandle_{};
        handle->rank = rank;
        handle->nranks = 2;
        handle->rootinfo_path = rootinfo;
        handle->run_token = token;
        handle->hccl_comm = reinterpret_cast<HcclComm>(static_cast<uintptr_t>(0x300 + rank));
        auto allocation = std::make_unique<DomainAllocation>();
        allocation->rank = rank;
        allocation->nranks = 2;
        allocation->initialized = true;
        allocation->local_mapped = true;
        allocation->local_buf = &dummy_local_bufs[rank];
        allocation->own_handle = reinterpret_cast<aclrtDrvMemHandle>(&dummy_local_bufs[rank]);
        allocation->peer_windows.push_back(
            {&dummy_peer_bufs[rank], reinterpret_cast<aclrtDrvMemHandle>(&dummy_peer_bufs[rank]), true}
        );
        handle->domain_allocations.emplace(allocation_id, std::move(allocation));
        handles[rank] = handle;
        comm_keys[rank] = reinterpret_cast<uint64_t>(handle);

        ChipWorker &w = workers[rank];
        w.initialized_ = true;
        w.device_ctx_ = &states[rank].dummy_ctx;
        w.destroy_device_context_fn_ = [](void *) {};
        w.finalize_device_fn_ = [](void *) {
            return 0;
        };
        ASSERT_NE(w.create_comm_session(handle, nullptr, true), nullptr);
        w.base_comm_handle_ = comm_keys[rank];
        w.comm_release_domain_windows_fn_ = [](void *h, uint64_t id, size_t n, uint32_t r) {
            return comm_release_domain_windows(static_cast<CommHandle>(h), id, n, r);
        };
        w.comm_destroy_fn_ = [](void *h) {
            return comm_destroy(static_cast<CommHandle>(h));
        };
        w.comm_notify_cleanup_failed_fn_ = [](void *h) {
            comm_notify_cleanup_failed(static_cast<CommHandle>(h));
        };
        w.device_domain_owner_registered_ctx_fn_ = [](void *, uint64_t, uint64_t id) -> int {
            return id == allocation_id ? 1 : 0;
        };
        w.device_begin_domain_release_ctx_fn_ = [](void *ctx, uint64_t, uint64_t) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->release_begun = true;
            return 0;
        };
        w.device_finish_domain_release_ctx_fn_ = [](void *ctx, uint64_t, uint64_t, int confirmed) -> int {
            EnrolledState *state = (ctx == &enrolled_states[0]->dummy_ctx) ? enrolled_states[0] : enrolled_states[1];
            std::lock_guard<std::mutex> lock(state->mu);
            state->release_confirmed = confirmed;
            return 0;
        };
    }

    auto bad_run = std::make_unique<ChipWorker::NativeRunEntry>();
    bad_run->run_epoch = 1;
    bad_run->phase = ChipWorker::NativeRunPhase::LAUNCHED;
    bad_run->destruction_unknown = true;
    workers[1].native_runs_.emplace(1, std::move(bad_run));
    ASSERT_TRUE(workers[1].has_isolated_native_run());
    ASSERT_GT(workers[1].unproven_native_run_count(), 0U);

    {
        std::lock_guard<std::mutex> lock(stub_mu);
        calls.clear();
    }
    fail_call = -1;

    auto healthy_future = std::async(std::launch::async, [&]() -> std::string {
        try {
            workers[0].comm_release_domain_windows(comm_keys[0], allocation_id, 2, 0);
            return {};
        } catch (const std::exception &e) {
            return e.what();
        }
    });

    const bool healthy_entered =
        wait_for_file(barrier_marker_path(rootinfo, token, domain_barrier_tag(allocation_id, "release"), 0));
    if (!healthy_entered) comm_notify_cleanup_failed(handles[1]);
    ASSERT_TRUE(healthy_entered);

    const auto start = std::chrono::steady_clock::now();
    std::string failed_err;
    try {
        workers[1].comm_release_domain_windows(comm_keys[1], allocation_id, 2, 1);
    } catch (const std::exception &e) {
        failed_err = e.what();
    }
    EXPECT_NE(failed_err.find("communication resource reclamation is unconfirmed"), std::string::npos) << failed_err;
    EXPECT_FALSE(
        std::filesystem::exists(barrier_marker_path(rootinfo, token, domain_barrier_tag(allocation_id, "release"), 1))
    );
    EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::failure_path(rootinfo, token)));

    const std::string healthy_err = healthy_future.get();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - start).count();
    EXPECT_LT(elapsed_ms, 1000);
    EXPECT_NE(healthy_err.find("comm allocation release is unconfirmed"), std::string::npos) << healthy_err;
    EXPECT_TRUE(states[0].release_begun);
    EXPECT_EQ(states[0].release_confirmed, 0);
    EXPECT_FALSE(states[1].release_begun);
    EXPECT_TRUE(calls.empty());
    EXPECT_EQ(handles[0]->domain_allocations.count(allocation_id), 1U);
    EXPECT_EQ(handles[1]->domain_allocations.count(allocation_id), 1U);
    EXPECT_TRUE(handles[0]->cleanup_failed);
    EXPECT_TRUE(handles[1]->cleanup_failed);

    for (int rank = 0; rank < 2; ++rank) {
        workers[rank].native_runs_.clear();
        workers[rank].comm_sessions_.clear();
        workers[rank].finalized_ = true;
        delete handles[rank];
    }
    std::filesystem::remove_all(directory);
}
