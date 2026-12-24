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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <new>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <system_error>
#include <thread>
#include <type_traits>
#include <unistd.h>
#include <vector>

#include <acl/acl.h>

#define private public
#include "a5/platform/onboard/host/sdma_cmo_workspace.h"
#undef private
#include "a5/platform/onboard/host/sdma_cmo_workspace.cpp"
#include "a5/platform/onboard/host/comm_hccl.cpp"
#include "comm_teardown_error.h"
#include "host/caller_device_buffers.h"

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

extern "C" aclError aclrtSetCurrentContext(aclrtContext) { return ACL_SUCCESS; }
extern "C" aclError aclrtUnmapMem(void *) { return injected(1); }
extern "C" aclError aclrtReleaseMemAddress(void *) { return injected(2); }
extern "C" aclError aclrtFreePhysical(aclrtDrvMemHandle) { return injected(3); }
extern "C" aclError aclrtFree(void *) { return injected(4); }
extern "C" aclError aclrtMemcpy(void *dst, size_t capacity, const void *src, size_t bytes, aclrtMemcpyKind) {
    if (bytes > capacity) return ACL_ERROR_INVALID_PARAM;
    std::memcpy(dst, src, bytes);
    return ACL_SUCCESS;
}
extern "C" aclError aclrtDestroyStream(aclrtStream) { return injected(5); }
extern "C" aclError aclrtSynchronizeStreamWithTimeout(aclrtStream, int32_t timeout_ms) {
    return injected(timeout_ms) == ACL_SUCCESS ? ACL_SUCCESS : 507018;
}
extern "C" HcclResult HcclCommDestroy(HcclComm comm) {
    ++destroyed_comms;
    if (on_hccl_destroy) on_hccl_destroy(comm);
    return HCCL_SUCCESS;
}

namespace {
using namespace std::chrono_literals;

class A5DomainStartup : public ::testing::Test {
protected:
    struct Clock {
        std::vector<std::chrono::microseconds> &delays;
        std::function<void(std::chrono::steady_clock::duration)> on_wake;
        std::chrono::steady_clock::time_point current{};

        auto now() const { return current; }
        void sleep_until(std::chrono::steady_clock::time_point wake) {
            if (wake <= current) throw std::logic_error("poll did not advance the clock");
            delays.push_back(std::chrono::duration_cast<std::chrono::microseconds>(wake - current));
            current = wake;
            on_wake(current.time_since_epoch());
        }
    };

    std::vector<std::chrono::microseconds> delays;
    std::string root;
    static constexpr uint64_t token = 17;
    static constexpr uint64_t allocation = 3;

    void SetUp() override {
        auto path = (std::filesystem::temp_directory_path() / "simpler_a5_startup_XXXXXX").string();
        ASSERT_NE(mkdtemp(path.data()), nullptr);
        root = path + "/root.bin";
    }
    void TearDown() override {
        if (!root.empty()) std::filesystem::remove_all(std::filesystem::path(root).parent_path());
    }
};

TEST_F(A5DomainStartup, ProbeReadyAnnouncementBeforeTimeout) {
    IpcAnnounceFile peer{};
    ASSERT_TRUE(domain_write_announce(root, allocation, 1, token, getpid(), 1, 42));
    EXPECT_TRUE(domain_read_announce(root, allocation, 1, token, &peer, 0));
    EXPECT_EQ(peer.shareable_handle, 42U);
    EXPECT_FALSE(domain_read_announce(root, allocation, 2, token, &peer, 0));
}

TEST_F(A5DomainStartup, AnnouncementPublishedDuringLastWaitIsObserved) {
    IpcAnnounceFile peer{};
    Clock clock{delays, [&](auto elapsed) {
                    if (elapsed == 1s) {
                        ASSERT_TRUE(domain_write_announce(root, allocation, 1, token, getpid(), 1, 42));
                    }
                }};
    ASSERT_TRUE(domain_read_announce(root, allocation, 1, token, &peer, 1, {}, clock));
    EXPECT_EQ(peer.shareable_handle, 42U);
    ASSERT_GE(delays.size(), 3U);
    EXPECT_EQ(delays[0], 200us);
    EXPECT_EQ(delays[1], 400us);
    EXPECT_EQ(*std::max_element(delays.begin(), delays.end()), 100ms);
    EXPECT_LT(delays.back(), 100ms);
}

TEST_F(A5DomainStartup, FailureTakesPriorityOverReadyPeer) {
    const auto failure = root + ".failed";
    IpcAnnounceFile peer{};
    Clock clock{delays, [&](auto) {
                    ASSERT_TRUE(domain_write_announce(root, allocation, 1, token, getpid(), 1, 42));
                    ASSERT_TRUE(file_marker_handshake::publish_failure(failure));
                }};
    EXPECT_FALSE(domain_read_announce(root, allocation, 1, token, &peer, 1, failure, clock));
    EXPECT_EQ(delays.size(), 1U);
}

TEST_F(A5DomainStartup, BackoffRestartsPerPeerButBarrierDeadlineIsShared) {
    const auto tag = domain_barrier_tag(allocation, "p2p_ready");
    Clock clock{delays, [&](auto elapsed) {
                    if (elapsed >= 100ms && !std::filesystem::exists(barrier_marker_path(root, token, tag, 1))) {
                        ASSERT_TRUE(file_marker_handshake::publish_marker(barrier_marker_path(root, token, tag, 1)));
                    }
                }};
    EXPECT_FALSE(file_barrier(root, 0, 3, tag, token, 1, {}, BarrierPoll::DeviceStartup, clock));
    ASSERT_FALSE(delays.empty());
    EXPECT_EQ(*std::max_element(delays.begin(), delays.end()), 50ms);
    EXPECT_EQ(std::count(delays.begin(), delays.end(), 200us), 2);
    EXPECT_EQ(std::accumulate(delays.begin(), delays.end(), 0us), 1s);
}

TEST_F(A5DomainStartup, OtherBarriersKeepFixedInterval) {
    Clock clock{delays, [](auto) {}};
    EXPECT_FALSE(file_barrier(root, 0, 2, "rootinfo_ready", token, 1, {}, BarrierPoll::Fixed, clock));
    EXPECT_EQ(delays, std::vector<std::chrono::microseconds>(20, 50ms));
}
}  // namespace

TEST(A5DomainReleaseHelper, CmoPublishesOnlyDistinctEmptyStarsQueues) {
    struct Response {
        sdma_cmo::Header header;
        sdma_cmo::Channel channels[2];
    };
    static_assert(std::is_trivially_copyable_v<Response> && std::is_standard_layout_v<Response>);
    static_assert(offsetof(Response, channels) == sizeof(sdma_cmo::Header));
    Response valid{};
    valid.header.total_queue_num = 2;
    std::vector<StreamInfo> streams(2);
    for (uint32_t i = 0; i < 2; ++i) {
        auto &channel = valid.channels[i];
        streams[i].sq_id = 10 + i;
        channel.sq_id = streams[i].sq_id;
        channel.sq_base = 0x100000 + i * 0x20000;
        channel.sq_reg_base = 0x400000 + i * 0x1000;
        channel.sq_depth = 2048;
    }
    auto ready = valid;
    ASSERT_TRUE(publish(&ready, streams));
    EXPECT_EQ(ready.header.magic, sdma_cmo::kMagic);
    EXPECT_EQ(ready.header.version, sdma_cmo::kVersion);
    EXPECT_EQ(ready.header.channel_count, 2U);
    EXPECT_EQ(std::memcmp(ready.channels, valid.channels, sizeof(valid.channels)), 0);

    auto reject = [&](const char *reason, Response response) {
        SCOPED_TRACE(reason);
        const auto original = response;
        EXPECT_FALSE(publish(&response, streams));
        EXPECT_EQ(std::memcmp(&response, &original, sizeof(response)), 0);
    };
    auto bad = valid;
    bad.header.total_queue_num = 1;
    reject("queue count", bad);
    bad = valid;
    bad.channels[1].sq_id = 12;
    reject("stream and queue mismatch", bad);
    bad = valid;
    bad.channels[1].sq_head = 1;
    reject("nonzero head", bad);
    bad = valid;
    bad.channels[1].sq_tail = 1;
    reject("nonzero tail", bad);
    bad = valid;
    bad.channels[1].sq_base = bad.channels[0].sq_base;
    reject("shared queue storage", bad);
    bad = valid;
    bad.channels[1].sq_reg_base = bad.channels[0].sq_reg_base;
    reject("shared doorbell", bad);
    bad = valid;
    streams[1].sq_id = streams[0].sq_id;
    bad.channels[1].sq_id = streams[1].sq_id;
    reject("duplicate queue ID matching both descriptors", bad);
}

TEST(A5DomainReleaseHelper, CmoQueryUsesWorkerTimeoutAndRetainsUnconfirmedResources) {
    for (int32_t budget : {6000, 50000, 75000}) {
        SdmaCmoWorkspaceManager cmo;
        int query = 0;
        cmo.query_ = &query;
        cmo.reclamation_unconfirmed_ = true;
        calls.clear();
        fail_call = 1;
        EXPECT_EQ(cmo.synchronize_query(budget), 507018);
        fail_call = -1;
        EXPECT_FALSE(cmo.finalize());
        EXPECT_EQ(calls, (std::vector<int>{budget}));
    }
}

TEST(A5DomainReleaseHelper, CmoConfirmedResetDiscardsOnlyHostState) {
    int backing = 0;
    int stream = 0;
    auto *owner = new A5SdmaOwner;
    owner->cmo.streams_.push_back(&stream);
    owner->cmo.storage_ = &backing;
    owner->cmo.reclamation_unconfirmed_ = true;
    calls.clear();
    dma_workspace_abandon_after_reset(owner);
    EXPECT_TRUE(calls.empty());
}

TEST(A5DomainReleaseHelper, CmoFailureDoesNotRetryDeviceTeardown) {
    for (int failure : {1, 2, 3}) {
        auto *owner = new A5SdmaOwner;
        int storage = 0;
        int query = 0;
        int stream = 0;
        owner->cmo.storage_ = &storage;
        owner->cmo.query_ = &query;
        owner->cmo.streams_.push_back(&stream);
        calls.clear();
        fail_call = failure;
        ASSERT_EQ(dma_workspace_release(owner), COMM_RECLAMATION_UNCONFIRMED);
        EXPECT_EQ(owner->cmo.storage_, &storage);
        EXPECT_EQ(calls.size(), static_cast<size_t>(failure));
        fail_call = -1;
        const int again = dma_workspace_release(owner);
        EXPECT_EQ(again, COMM_RECLAMATION_UNCONFIRMED);
        EXPECT_EQ(calls.size(), static_cast<size_t>(failure));
        if (again != 0) delete owner;
    }
}

TEST(A5DomainReleaseHelper, CmoFinalizeClearsQueuesAndDoesNotRepeatDeviceCalls) {
    sdma_workspace_onboard::SdmaWorkspaceOwner isa;
    A5SdmaOwner owner;
    owner.isa = &isa;
    int stream = 0;
    int storage = 0;
    int query = 0;
    owner.cmo.streams_.push_back(&stream);
    owner.cmo.storage_ = &storage;
    owner.cmo.workspace_ = &storage;
    owner.cmo.query_ = &query;
    EXPECT_EQ(dma_workspace_channel_count(&owner), pto::comm::sdma::kSdmaMaxChannelGroups + 1U);
    calls.clear();
    fail_call = -1;
    ASSERT_TRUE(owner.cmo.finalize());
    EXPECT_FALSE(owner.cmo.reclamation_unconfirmed());
    EXPECT_EQ(owner.cmo.address(), 0U);
    EXPECT_EQ(owner.cmo.channel_count(), 0U);
    EXPECT_EQ(calls, (std::vector<int>{5, 5, 4}));
    EXPECT_TRUE(owner.cmo.finalize());
    EXPECT_EQ(calls, (std::vector<int>{5, 5, 4}));
}

TEST(A5DomainReleaseHelper, AllocationQueryIncludesMappedHostPeerDeviceAddress) {
    CommHandle_ handle{};
    auto owner = std::make_unique<DomainAllocation>();
    CommContext ctx{};
    auto *const local_window = reinterpret_cast<void *>(0x1000000);
    auto *const peer_host = reinterpret_cast<void *>(0x2000000);
    auto *const peer_device = reinterpret_cast<void *>(0x3000000);
    owner->nranks = 2;
    owner->initialized = true;
    owner->device_ctx = &ctx;
    owner->local_buf = local_window;
    owner->mapping_size = 4096;
    owner->host_peer_windows.push_back({reinterpret_cast<uint64_t>(peer_device), peer_host, true});
    ctx.windowsIn[1] = reinterpret_cast<uint64_t>(peer_device);
    handle.domain_allocations.emplace(7, std::move(owner));

    size_t count = 0;
    ASSERT_EQ(comm_query_domain_allocation(&handle, 7, nullptr, 0, &count), 0);
    ASSERT_EQ(count, 3u);
    std::vector<CommAllocationSpan> spans(count);
    ASSERT_EQ(comm_query_domain_allocation(&handle, 7, spans.data(), spans.size(), &count), 0);
    EXPECT_EQ(spans.back().addr, ctx.windowsIn[1]);
    EXPECT_EQ(spans.back().bytes, 4096u);
    CallerDeviceBuffers owners;
    std::vector<CallerDeviceBuffers::Span> views;
    for (const auto &span : spans)
        views.push_back({span.addr, span.bytes});
    ASSERT_TRUE(owners.register_domain_owner(1, 7, views.data(), views.size()));
    const CallerDeviceBuffers::Span peer_only{ctx.windowsIn[1], 64};
    ASSERT_TRUE(owners.borrow(11, &peer_only, 1));
    EXPECT_FALSE(owners.begin_domain_release(1, 7));
    owners.release(11, false);
    EXPECT_TRUE(owners.begin_domain_release(1, 7));
    EXPECT_TRUE(owners.finish_domain_release(1, 7));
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

TEST(A5DomainReleaseHelper, SessionMarkerErrorSurvivesAnotherSessionsDeferredDestroy) {
    ChipWorker worker;
    int retry_session{}, marker_session{};
    static void *marker_handle = nullptr;
    static std::vector<void *> destroyed;
    marker_handle = &marker_session;
    destroyed.clear();
    ASSERT_NE(worker.create_comm_session(&retry_session, nullptr, false), nullptr);
    ASSERT_NE(worker.create_comm_session(marker_handle, nullptr, false), nullptr);
    worker.comm_destroy_fn_ = [](void *handle) -> int {
        destroyed.push_back(handle);
        if (handle == marker_handle) return COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
        return destroyed.size() == 2 ? COMM_DOMAIN_ADMISSION_STOPPED : 0;
    };

    EXPECT_THROW(worker.comm_destroy_all(), CommTeardownDeferred);
    EXPECT_TRUE(worker.communication_cleanup_confirmed());
    EXPECT_EQ(worker.clear_comm_sessions(), COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
    EXPECT_EQ(destroyed, (std::vector<void *>{marker_handle, &retry_session, &retry_session}));
    EXPECT_EQ(worker.clear_comm_sessions(), 0);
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
    ASSERT_TRUE(
        file_marker_handshake::publish_marker(
            barrier_marker_path(rootinfo, release_token, domain_barrier_tag(7, "release_vote_0"), 1), "R"
        )
    );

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
    ASSERT_TRUE(
        file_marker_handshake::publish_marker(barrier_marker_path(rootinfo, destroy_token, "destroy_vote_0", 1), "R")
    );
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
            barrier_marker_path(rootinfo, retire_token, domain_barrier_tag(9, "release_vote_0"), 1), "R"
        )
    );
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

    auto bad_run = std::make_shared<ChipWorker::NativeRunEntry>(workers[1], 0, 1, 1);
    bad_run->phase = ChipWorker::NativeRunPhase::ISOLATED;
    workers[1].native_runs_.insert(std::move(bad_run));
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
        wait_for_file(barrier_marker_path(rootinfo, token, domain_barrier_tag(allocation_id, "release_vote_0"), 0));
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

namespace {
class TwoRankRelease {
public:
    TwoRankRelease(
        const char *name, uint64_t run_token, uint64_t allocation_id, std::chrono::milliseconds vote_timeout
    ) :
        directory_(std::filesystem::temp_directory_path() / (std::string(name) + "_" + std::to_string(getpid()))),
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
    comm_notify_cleanup_failed(h0.get());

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

TEST(A5DomainReleaseHelper, FailedCcuRegistrationCloseSignalsPeerAlreadyVoting) {
    struct RefusedClose final : simpler::ccu::DomainResourceBackend {
        bool drained() const override { return true; }
        bool close() override { return false; }
    };
    TwoRankRelease release("simpler_ut_ccu_failed_close_vote", 81, 5, std::chrono::seconds(5));
    auto h0 = release.make_handle(0);
    auto h1 = release.make_handle(1);
    auto registration = std::make_unique<CcuCallableRegistration>();
    registration->allocation_id = 5;
    registration->owner = std::make_unique<simpler::ccu::DomainCcuOwner>(std::make_unique<RefusedClose>());
    h0->ccu_registrations.emplace(1, std::move(registration));

    auto vote = std::async(std::launch::async, [&] {
        return comm_defer_destroy_vote(h1.get());
    });
    const auto arrival = barrier_marker_path(h1->rootinfo_path, h1->run_token, "destroy_vote_0", 1);
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (!std::filesystem::exists(arrival) && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    EXPECT_TRUE(std::filesystem::exists(arrival));

    EXPECT_EQ(comm_release_ccu_registration(h0.get(), 1), COMM_RECLAMATION_UNCONFIRMED);
    EXPECT_TRUE(h0->cleanup_failed);
    EXPECT_EQ(h0->ccu_registrations.count(1), 1u);
    const bool notified = std::filesystem::exists(host_cleanup_failure_path(h0.get()));
    EXPECT_TRUE(notified);
    if (!notified) comm_notify_cleanup_failed(h0.get());
    EXPECT_EQ(vote.get(), COMM_RECLAMATION_UNCONFIRMED);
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
    lease.domains.push_back(UrmaDomainLease{UrmaRunBinding{}, owner, claim});
    owner_alloc->initialized = true;
    owner.reset();
    claim.reset();

    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 1u);
    EXPECT_TRUE(owner_alloc->urma_run_active.load());
    EXPECT_FALSE(domain_drained(*owner_alloc));

    lease.retire_queues();
    EXPECT_FALSE(owner_alloc->urma_run_active.load());
    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 1u);
    EXPECT_FALSE(domain_drained(*owner_alloc));

    lease = {};
    EXPECT_EQ(owner_alloc->active_urma_leases.load(std::memory_order_acquire), 0u);
    EXPECT_FALSE(owner_alloc->urma_run_active.load());
    EXPECT_TRUE(domain_drained(*owner_alloc));
}
