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

#include "host_domain_registration.h"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <limits>
#include <set>
#include <string>

namespace {

TEST(HostDomainRegistrationTest, RingPeerStaggerCoversAllPeersWithoutStepCollisions) {
    for (const int nranks : {2, 3, 4, 5, 7, 8}) {
        for (int rank = 0; rank < nranks; ++rank) {
            std::set<int> visited;
            for (int step = 1; step < nranks; ++step) {
                const int peer = comm_domain_onboard::host_domain_ring_peer(rank, nranks, step);
                ASSERT_GE(peer, 0);
                ASSERT_LT(peer, nranks);
                EXPECT_NE(peer, rank);
                EXPECT_TRUE(visited.insert(peer).second);
            }
            EXPECT_EQ(visited.size(), static_cast<size_t>(nranks - 1));
        }

        // At every ring step, all ranks select pairwise-distinct target peers.
        for (int step = 1; step < nranks; ++step) {
            std::set<int> step_targets;
            for (int rank = 0; rank < nranks; ++rank) {
                const int peer = comm_domain_onboard::host_domain_ring_peer(rank, nranks, step);
                EXPECT_TRUE(step_targets.insert(peer).second);
            }
            EXPECT_EQ(step_targets.size(), static_cast<size_t>(nranks));
        }
    }
}

TEST(HostDomainRegistrationTest, RingPeerHandlesLargeRanksAndRejectsOutOfRangeInputs) {
    constexpr int max_ranks = std::numeric_limits<int>::max();
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(max_ranks - 1, max_ranks, max_ranks - 1), max_ranks - 2);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(max_ranks - 1, max_ranks, 1), 0);

    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(0, 1, 1), -1);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(0, 0, 1), -1);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(-1, 4, 1), -1);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(4, 4, 1), -1);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(0, 4, 0), -1);
    EXPECT_EQ(comm_domain_onboard::host_domain_ring_peer(0, 4, 4), -1);
}

TEST(HostDomainRegistrationTest, ApplyNohugepageHonorsThresholdAndPropagatesAdviseStatus) {
    using comm_domain_onboard::HostDomainNohugepageStatus;

    int calls = 0;
    int advise_rc = 0;
    int advise_errno = 0;
#if defined(MADV_NOHUGEPAGE)
    void *seen_addr = nullptr;
    size_t seen_len = 0;
    int seen_advice = -1;
#endif
    const auto fake_advise = [&](void *addr, size_t len, int advice) {
        ++calls;
#if defined(MADV_NOHUGEPAGE)
        seen_addr = addr;
        seen_len = len;
        seen_advice = advice;
#else
        (void)addr;
        (void)len;
        (void)advice;
#endif
        if (advise_rc != 0) errno = advise_errno;
        return advise_rc;
    };

    int dummy = 0;
    const size_t min_bytes = comm_domain_onboard::kHostDomainNohugepageMinBytes;
    const auto null_res = comm_domain_onboard::apply_host_domain_nohugepage_with(nullptr, min_bytes, fake_advise);
    const auto failed_res = comm_domain_onboard::apply_host_domain_nohugepage_with(MAP_FAILED, min_bytes, fake_advise);
    const auto small_res =
        comm_domain_onboard::apply_host_domain_nohugepage_with(&dummy, min_bytes - 4096, fake_advise);
    const auto zero_res = comm_domain_onboard::apply_host_domain_nohugepage_with(&dummy, 0, fake_advise, 0);
    EXPECT_FALSE(null_res.applied());
    EXPECT_FALSE(null_res.failed());
    EXPECT_FALSE(failed_res.applied());
    EXPECT_FALSE(failed_res.failed());
    EXPECT_FALSE(small_res.applied());
    EXPECT_FALSE(small_res.failed());
    EXPECT_FALSE(zero_res.applied());
    EXPECT_FALSE(zero_res.failed());
    EXPECT_EQ(calls, 0);

#if defined(MADV_NOHUGEPAGE)
    EXPECT_EQ(null_res.status, HostDomainNohugepageStatus::SKIPPED_INVALID_OR_SMALL);
    EXPECT_EQ(failed_res.status, HostDomainNohugepageStatus::SKIPPED_INVALID_OR_SMALL);
    EXPECT_EQ(small_res.status, HostDomainNohugepageStatus::SKIPPED_INVALID_OR_SMALL);
    EXPECT_EQ(zero_res.status, HostDomainNohugepageStatus::SKIPPED_INVALID_OR_SMALL);

    const auto ok_res = comm_domain_onboard::apply_host_domain_nohugepage_with(&dummy, min_bytes, fake_advise);
    EXPECT_TRUE(ok_res.applied());
    EXPECT_FALSE(ok_res.failed());
    EXPECT_EQ(ok_res.status, HostDomainNohugepageStatus::APPLIED);
    EXPECT_EQ(ok_res.error_code, 0);
    EXPECT_EQ(calls, 1);
    EXPECT_EQ(seen_addr, &dummy);
    EXPECT_EQ(seen_len, min_bytes);
    EXPECT_EQ(seen_advice, MADV_NOHUGEPAGE);

    advise_rc = -1;
    advise_errno = EINVAL;
    const auto err_res = comm_domain_onboard::apply_host_domain_nohugepage_with(&dummy, min_bytes, fake_advise);
    EXPECT_FALSE(err_res.applied());
    EXPECT_TRUE(err_res.failed());
    EXPECT_EQ(err_res.status, HostDomainNohugepageStatus::FAILED);
    EXPECT_EQ(err_res.error_code, EINVAL);
    EXPECT_EQ(calls, 2);

    advise_rc = 0;
    const auto custom_res = comm_domain_onboard::apply_host_domain_nohugepage_with(&dummy, 4096, fake_advise, 4096);
    EXPECT_TRUE(custom_res.applied());
    EXPECT_EQ(calls, 3);
    EXPECT_EQ(seen_len, size_t{4096});
#endif
}

TEST(HostDomainRegistrationTest, AllocTimingsDefaultsAndElapsedMsAreDeterministic) {
    comm_domain_onboard::HostDomainAllocTimings single_rank{};
    EXPECT_DOUBLE_EQ(single_rank.local_prep_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.local_reg_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.local_ms(), 0.0);
    EXPECT_DOUBLE_EQ(single_rank.peer_wait_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.peer_reg_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.peer_import_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.barrier_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.urma_init_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.upload_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.total_ms, 0.0);

    single_rank.local_prep_ms = 12.5;
    single_rank.local_reg_ms = 3.25;
    single_rank.upload_ms = 1.5;
    single_rank.total_ms = 17.25;
    EXPECT_DOUBLE_EQ(single_rank.local_ms(), 15.75);
    EXPECT_DOUBLE_EQ(single_rank.peer_wait_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.peer_reg_ms, 0.0);
    EXPECT_DOUBLE_EQ(single_rank.peer_import_ms, 0.0);

    const auto t0 = std::chrono::steady_clock::time_point{std::chrono::milliseconds(100)};
    const auto t1 = std::chrono::steady_clock::time_point{std::chrono::milliseconds(225)};
    EXPECT_DOUBLE_EQ(comm_domain_onboard::host_domain_elapsed_ms(t0, t1), 125.0);
    EXPECT_DOUBLE_EQ(comm_domain_onboard::host_domain_elapsed_ms(t0, t0), 0.0);
    EXPECT_DOUBLE_EQ(comm_domain_onboard::host_domain_elapsed_ms(t1, t0), 0.0);
}

#if defined(MADV_NOHUGEPAGE)
TEST(HostDomainRegistrationTest, ApplyNohugepageRealMappingSmoke) {
    const size_t bytes = comm_domain_onboard::kHostDomainNohugepageMinBytes;
    void *mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    ASSERT_NE(mapping, MAP_FAILED);
    // madvise(MADV_NOHUGEPAGE) is advisory; on kernels without transparent
    // hugepage support it may return EINVAL, so assert only that the call was attempted safely.
    const auto res = comm_domain_onboard::apply_host_domain_nohugepage(mapping, bytes);
    EXPECT_TRUE(res.applied() || res.failed());
    EXPECT_EQ(munmap(mapping, bytes), 0);
}

TEST(HostDomainRegistrationTest, ApplyNohugepageRealSharedShmMappingSmoke) {
    const size_t bytes = comm_domain_onboard::kHostDomainNohugepageMinBytes;
    const std::string shm_name = "/simpler_ut_nohp_" + std::to_string(getpid());
    shm_unlink(shm_name.c_str());
    const int fd = shm_open(shm_name.c_str(), O_CREAT | O_EXCL | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0 && (errno == EACCES || errno == EPERM || errno == ENOSYS)) {
        GTEST_SKIP() << "POSIX shared memory is unavailable in this environment: errno=" << errno;
    }
    ASSERT_GE(fd, 0) << "shm_open failed: errno=" << errno;
    // Sparse resize exercises MAP_SHARED shmem VMA handling without committing 64 MiB of tmpfs pages.
    const int trunc_rc = ftruncate(fd, static_cast<off_t>(bytes));
    void *mapping = trunc_rc == 0 ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0) : MAP_FAILED;
    close(fd);
    EXPECT_EQ(shm_unlink(shm_name.c_str()), 0);
    ASSERT_EQ(trunc_rc, 0);
    ASSERT_NE(mapping, MAP_FAILED);

    const auto res = comm_domain_onboard::apply_host_domain_nohugepage(mapping, bytes);
    EXPECT_TRUE(res.applied() || res.failed());
    EXPECT_EQ(munmap(mapping, bytes), 0);
}
#endif

}  // namespace
