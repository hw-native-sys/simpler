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
/**
 * Registering a mailbox: the grant is a claim, the byte extent is the fact.
 *
 * An endpoint addresses `mailbox_run_entry_count(granted_sets)` entries and
 * clears every one of them in its constructor, so a registration whose region
 * is smaller than the grant implies writes past the mapping. The Python facade
 * sizes region and grant from the same place and cannot produce that pair, but
 * the C++ and nanobind registration surfaces are reachable directly, and a
 * direct caller's grant is nothing but an assertion until it is checked against
 * what it says it mapped.
 *
 * Every case here uses a heap region filled with a byte no endpoint ever
 * writes, so "refused before any access" is an assertion about the bytes and
 * not about the order of the source.
 */

#include <gtest/gtest.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "platform_comm/comm.h"
#include "ring.h"
#include "worker/chip_worker.h"
#include "worker_manager.h"

namespace {

// Not 0: a zeroed entry is what a successful construction leaves behind, so a
// zero-filled region could not tell an untouched table from a cleared one.
constexpr char kCanary = static_cast<char>(0xAB);

std::vector<char> canary_region(size_t bytes) { return std::vector<char>(bytes, kCanary); }

bool all_canary(const char *begin, const char *end) {
    return std::all_of(begin, end, [](char byte) {
        return byte == kCanary;
    });
}

}  // namespace

TEST(MailboxRegistration, RunEntryPacksIdentityAfterTheTwoGenerationWords) {
    EXPECT_EQ(offsetof(MailboxRunEntry, entry_generation), 16u);
    EXPECT_EQ(offsetof(MailboxRunEntry, frame_consumed_generation), 24u);
    EXPECT_EQ(offsetof(MailboxRunEntry, protocol), 32u);
    EXPECT_EQ(offsetof(MailboxRunEntry, error_text), 96u);
    EXPECT_EQ(offsetof(MailboxRunEntry, peer_cancel_requested), 360u);
    EXPECT_EQ(MAILBOX_RUN_ENTRY_STRIDE, 384u);
}

TEST(MailboxRegistration, AGrantPastTheMappedRegionIsRefusedBeforeAnyWrite) {
    // One set mapped, two claimed: the second set's entry starts inside the last
    // 384 bytes of nothing.
    std::vector<char> region = canary_region(mailbox_size(1));
    EXPECT_THROW(
        { LocalMailboxEndpoint endpoint(0, region.data(), region.size(), /*child_pid=*/-1, /*granted_sets=*/2); },
        std::invalid_argument
    );
    EXPECT_TRUE(all_canary(region.data(), region.data() + region.size()))
        << "the constructor wrote into the region it had just been told was too small";
}

TEST(MailboxRegistration, TheExactRegionAGrantNeedsIsAcceptedAndOnlyTheTableIsCleared) {
    constexpr uint32_t kGrantedSets = 4;
    std::vector<char> region = canary_region(mailbox_size(kGrantedSets));
    EXPECT_NO_THROW({
        LocalMailboxEndpoint endpoint(0, region.data(), region.size(), /*child_pid=*/-1, kGrantedSets);
    });
    // The frames are the caller's to initialize and the entry table is the
    // endpoint's, so the boundary between them is where the canary stops.
    EXPECT_TRUE(all_canary(region.data(), region.data() + MAILBOX_RUN_ENTRY_TABLE_OFFSET))
        << "the control and request frames are not the constructor's to clear";
    const char *table = region.data() + MAILBOX_RUN_ENTRY_TABLE_OFFSET;
    EXPECT_FALSE(all_canary(table, region.data() + region.size())) << "the entry table was never cleared";
    for (size_t index = 0; index < mailbox_run_entry_count(kGrantedSets); ++index) {
        const MailboxRunEntry *entry = mailbox_run_entry(region.data(), index);
        EXPECT_EQ(entry->entry_generation, 0u) << "entry " << index << " starts at an odd generation";
        EXPECT_EQ(entry->state, 0) << "entry " << index << " starts non-free";
    }
}

TEST(MailboxRegistration, AGrantAboveTheSizingCapIsRefusedWhateverExtentIsClaimed) {
    // Above `MAILBOX_MAX_GRANTED_SETS`. Larger grants are rejected by this
    // conservative sizing policy; their computed size is still representable in
    // a 64-bit `size_t`. Refusing this one on the grant rather than on the
    // extent is the point, which is why the extent claimed is the largest there
    // is.
    constexpr uint32_t kAboveSizingCap = 3'000'000'000u;
    static_assert(static_cast<uint64_t>(kAboveSizingCap) > MAILBOX_MAX_GRANTED_SETS, "pick a grant past the cap");
    std::vector<char> region = canary_region(mailbox_size(1));
    EXPECT_THROW(
        {
            LocalMailboxEndpoint endpoint(
                0, region.data(), std::numeric_limits<size_t>::max(), /*child_pid=*/-1, kAboveSizingCap
            );
        },
        std::invalid_argument
    );
    EXPECT_TRUE(all_canary(region.data(), region.data() + region.size()));
    EXPECT_EQ(mailbox_size_for_grant(kAboveSizingCap), 0u);
}

TEST(MailboxRegistration, TheSizingCapIsTheLastGrantWithAMailboxSize) {
    EXPECT_EQ(mailbox_size_for_grant(0), 0u) << "a grant of nothing has no mailbox";
    EXPECT_GT(mailbox_size_for_grant(MAILBOX_MAX_GRANTED_SETS), 0u);
    EXPECT_EQ(mailbox_size_for_grant(MAILBOX_MAX_GRANTED_SETS + 1), 0u);
    EXPECT_EQ(mailbox_size_for_grant(MAILBOX_DEFAULT_GRANTED_SETS), mailbox_size(MAILBOX_DEFAULT_GRANTED_SETS))
        << "the capped and uncapped sizes disagree inside the admitted range";
}

TEST(MailboxRegistration, ANullMailboxIsStillRefused) {
    EXPECT_THROW(
        { LocalMailboxEndpoint endpoint(0, nullptr, mailbox_size(1), /*child_pid=*/-1, /*granted_sets=*/1); },
        std::invalid_argument
    );
}

TEST(MailboxRegistration, AnUndersizedRegistrationInstallsNoNextLevelWorker) {
    Ring allocator;
    allocator.init(/*heap_bytes=*/1ULL << 20);
    WorkerManager manager;

    std::vector<char> too_small = canary_region(mailbox_size(1));
    EXPECT_THROW(
        manager.add_next_level_at(/*worker_id=*/7, too_small.data(), too_small.size(), /*child_pid=*/-1,
                                  /*granted_sets=*/2),
        std::invalid_argument
    );
    EXPECT_TRUE(all_canary(too_small.data(), too_small.data() + too_small.size()));

    // The proof that the refusal installed nothing: worker_id 7 is still free.
    // Had the rejected registration been recorded, `start` would refuse the pair
    // as a duplicate NEXT_LEVEL worker_id instead of standing one lane up.
    std::vector<char> region(mailbox_size(2), 0);
    manager.add_next_level_at(/*worker_id=*/7, region.data(), region.size(), /*child_pid=*/-1, /*granted_sets=*/2);
    manager.start(&allocator, [](WorkerCompletion) {}, [](WorkerDispatch) {});
    EXPECT_EQ(manager.next_level_worker_ids(), std::vector<int32_t>{7});
    manager.stop();
}

TEST(MailboxRegistration, AnUndersizedSubRegistrationIsRefused) {
    WorkerManager manager;
    // A SUB endpoint takes the default grant of one set, and its entry table
    // sits at the same offset, so one byte short of `mailbox_size(1)` is short.
    std::vector<char> region = canary_region(mailbox_size(1) - 1);
    EXPECT_THROW(manager.add_sub(region.data(), region.size()), std::invalid_argument);
    EXPECT_TRUE(all_canary(region.data(), region.data() + region.size()));
}

namespace {
void wait_for_control_request(char *region) {
    auto *state = reinterpret_cast<const volatile int32_t *>(region + MAILBOX_OFF_STATE);
    while (static_cast<MailboxState>(__atomic_load_n(state, __ATOMIC_ACQUIRE)) != MailboxState::CONTROL_REQUEST) {
        std::this_thread::yield();
    }
}

void publish_control_reply(char *region, int32_t err) {
    std::memcpy(region + MAILBOX_OFF_ERROR, &err, sizeof(err));
    if (err == COMM_RECLAMATION_MARKER_CLEANUP_FAILED) {
        std::snprintf(region + MAILBOX_OFF_ERROR_MSG, MAILBOX_ERROR_MSG_SIZE, "marker cleanup failed");
    }
    auto *state = reinterpret_cast<volatile int32_t *>(region + MAILBOX_OFF_STATE);
    __atomic_store_n(state, static_cast<int32_t>(MailboxState::CONTROL_DONE), __ATOMIC_RELEASE);
}
}  // namespace

#ifdef __linux__
// Publish between the parent's CONTROL_REQUEST observation and its successful reap.
struct ReapReply {
    char *region;
    int32_t error;
};
static thread_local ReapReply reply_during_reap{};
extern "C" pid_t __real_waitpid(pid_t, int *, int);
extern "C" pid_t __wrap_waitpid(pid_t pid, int *status, int options) {
    if (reply_during_reap.region == nullptr || pid != getpid()) return __real_waitpid(pid, status, options);
    auto *state = reinterpret_cast<const volatile int32_t *>(reply_during_reap.region + MAILBOX_OFF_STATE);
    EXPECT_EQ(static_cast<MailboxState>(__atomic_load_n(state, __ATOMIC_ACQUIRE)), MailboxState::CONTROL_REQUEST);
    publish_control_reply(reply_during_reap.region, reply_during_reap.error);
    *status = 0;
    return pid;
}

TEST(MailboxRegistration, ReplyPublishedDuringReapSettlesOnlyTheCurrentRequest) {
    std::vector<char> region(mailbox_size(1), 0);
    LocalMailboxEndpoint endpoint(0, region.data(), region.size(), getpid(), 1);
    reply_during_reap = {region.data(), COMM_RECLAMATION_MARKER_CLEANUP_FAILED};
    EXPECT_THROW(endpoint.control_release_domain("req-shm"), CommMarkerCleanupError);
    reply_during_reap = {};

    EXPECT_THROW(endpoint.control_free(1), std::runtime_error);
    const auto *state = reinterpret_cast<const volatile int32_t *>(region.data() + MAILBOX_OFF_STATE);
    EXPECT_EQ(static_cast<MailboxState>(__atomic_load_n(state, __ATOMIC_ACQUIRE)), MailboxState::SHUTDOWN);
}

TEST(MailboxRegistration, SuccessfulDomainReleaseDuringReapSettlesReclamation) {
    std::vector<char> region(mailbox_size(1), 0);
    LocalMailboxEndpoint endpoint(0, region.data(), region.size(), getpid(), 1);
    reply_during_reap = {region.data(), 0};
    EXPECT_NO_THROW(endpoint.control_release_domain("req-shm"));
    reply_during_reap = {};

    EXPECT_THROW(endpoint.control_malloc(64), std::runtime_error);
}

TEST(MailboxRegistration, SuccessfulMallocReplyDuringReapCannotGrantDeviceMemory) {
    std::vector<char> region(mailbox_size(1), 0);
    LocalMailboxEndpoint endpoint(0, region.data(), region.size(), getpid(), 1);
    const uint64_t device_address = 0x12340000;
    std::memcpy(region.data() + CTRL_OFF_RESULT, &device_address, sizeof(device_address));
    reply_during_reap = {region.data(), 0};
    try {
        const auto ptr = endpoint.control_malloc(64);
        ADD_FAILURE() << "malloc returned " << ptr << " from an exited child";
    } catch (const std::runtime_error &exc) {
        EXPECT_NE(std::string(exc.what()).find("exited"), std::string::npos) << exc.what();
    }
    reply_during_reap = {};

    EXPECT_THROW(endpoint.control_free(device_address), std::runtime_error);
}
#endif

TEST(MailboxRegistration, ControlReleaseDomainMarkerCleanupErrorRequiresControlDone) {
    const size_t bytes = mailbox_size(1);
    std::vector<char> region(bytes, 0);
    LocalMailboxEndpoint endpoint(0, region.data(), region.size(), /*child_pid=*/-1, /*granted_sets=*/1);

    const uint64_t device_address = 0x12340000;
    std::thread child([&]() {
        wait_for_control_request(region.data());
        publish_control_reply(region.data(), COMM_RECLAMATION_MARKER_CLEANUP_FAILED);
        wait_for_control_request(region.data());
        std::memcpy(region.data() + CTRL_OFF_RESULT, &device_address, sizeof(device_address));
        publish_control_reply(region.data(), 0);
    });

    EXPECT_THROW(endpoint.control_release_domain("req-shm"), CommMarkerCleanupError);
    const auto *state = reinterpret_cast<const volatile int32_t *>(region.data() + MAILBOX_OFF_STATE);
    EXPECT_EQ(static_cast<MailboxState>(__atomic_load_n(state, __ATOMIC_ACQUIRE)), MailboxState::IDLE);
    EXPECT_EQ(endpoint.control_malloc(64), device_address);
    child.join();
}

TEST(MailboxRegistration, ControlReleaseDomainChildExitBeforeControlDoneThrowsPlainRuntimeError) {
    const size_t bytes = mailbox_size(1);
    void *mapped = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapped, MAP_FAILED);
    char *region = static_cast<char *>(mapped);

    const pid_t child_pid = fork();
    ASSERT_GE(child_pid, 0);
    if (child_pid == 0) {
        auto *state = reinterpret_cast<volatile int32_t *>(region + MAILBOX_OFF_STATE);
        while (static_cast<MailboxState>(__atomic_load_n(state, __ATOMIC_ACQUIRE)) != MailboxState::CONTROL_REQUEST) {
            usleep(100);
        }
        int32_t err = COMM_RECLAMATION_MARKER_CLEANUP_FAILED;
        std::memcpy(region + MAILBOX_OFF_ERROR, &err, sizeof(err));
        std::snprintf(region + MAILBOX_OFF_ERROR_MSG, MAILBOX_ERROR_MSG_SIZE, "marker cleanup failed");
        _exit(1);
    }

    struct Cleanup {
        pid_t pid;
        void *addr;
        size_t len;
        ~Cleanup() {
            int status = 0;
            waitpid(pid, &status, 0);
            munmap(addr, len);
        }
    } cleanup{child_pid, mapped, bytes};

    LocalMailboxEndpoint endpoint(0, region, bytes, child_pid, /*granted_sets=*/1);
    try {
        endpoint.control_release_domain("req-shm");
        FAIL() << "expected plain std::runtime_error on child exit";
    } catch (const CommMarkerCleanupError &) {
        FAIL() << "child exit before CONTROL_DONE must not throw CommMarkerCleanupError";
    } catch (const std::runtime_error &exc) {
        const std::string msg(exc.what());
        EXPECT_TRUE(msg.find("exited") != std::string::npos || msg.find("child") != std::string::npos) << msg;
    }
}

TEST(MailboxRegistration, ControlMallocAlwaysWritesFull16ByteRequestAcrossReuse) {
    std::vector<char> region(mailbox_size(1), 0);
    std::memset(region.data() + CTRL_OFF_ARG0, 0xCC, sizeof(ControlMallocRequest));
    LocalMailboxEndpoint endpoint(0, region.data(), region.size(), /*child_pid=*/-1, /*granted_sets=*/1);

    std::vector<ControlMallocRequest> observed;
    std::thread child([&]() {
        for (int i = 0; i < 3; ++i) {
            wait_for_control_request(region.data());
            ControlMallocRequest req{};
            std::memcpy(&req, region.data() + CTRL_OFF_ARG0, sizeof(req));
            observed.push_back(req);
            const uint64_t ptr = 0x100000ULL + static_cast<uint64_t>(i) * 0x1000ULL;
            std::memcpy(region.data() + CTRL_OFF_RESULT, &ptr, sizeof(ptr));
            publish_control_reply(region.data(), 0);
        }
    });

    EXPECT_EQ(endpoint.control_malloc(1024, DevicePagePolicy::DEFAULT), 0x100000ULL);
    EXPECT_EQ(endpoint.control_malloc(512 * 1024, DevicePagePolicy::HUGE_ONLY), 0x101000ULL);
    EXPECT_EQ(endpoint.control_malloc(2048, DevicePagePolicy::DEFAULT), 0x102000ULL);
    child.join();

    ASSERT_EQ(observed.size(), 3u);
    EXPECT_EQ(observed[0].logical_bytes, 1024u);
    EXPECT_EQ(observed[0].page_policy, static_cast<uint32_t>(DevicePagePolicy::DEFAULT));
    EXPECT_EQ(observed[0].reserved, 0u);
    EXPECT_EQ(observed[1].logical_bytes, 512u * 1024u);
    EXPECT_EQ(observed[1].page_policy, static_cast<uint32_t>(DevicePagePolicy::HUGE_ONLY));
    EXPECT_EQ(observed[1].reserved, 0u);
    EXPECT_EQ(observed[2].logical_bytes, 2048u);
    EXPECT_EQ(observed[2].page_policy, static_cast<uint32_t>(DevicePagePolicy::DEFAULT));
    EXPECT_EQ(observed[2].reserved, 0u);

    EXPECT_THROW(endpoint.control_malloc(4096, static_cast<DevicePagePolicy>(99)), std::invalid_argument);
}
