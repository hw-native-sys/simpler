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

#include <cerrno>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <unistd.h>

namespace {
int unlink_calls = 0;
int unlink_failures = 0;
int unmap_calls = 0;
int unmap_failures = 0;
int open_calls = 0;
int open_error = 0;

int fault_shm_open(const char *name, int flags, mode_t mode) {
    ++open_calls;
    if (open_error != 0) {
        errno = open_error;
        return -1;
    }
    return shm_open(name, flags, mode);
}

int fault_shm_unlink(const char *name) {
    ++unlink_calls;
    if (unlink_failures > 0) {
        --unlink_failures;
        errno = EACCES;
        return -1;
    }
    return shm_unlink(name);
}

int fault_munmap(void *address, size_t size) {
    ++unmap_calls;
    if (unmap_failures > 0) {
        --unmap_failures;
        errno = EINVAL;
        return -1;
    }
    return munmap(address, size);
}
}  // namespace

// The backing is real POSIX shm; faults affect only the selected syscall.
#define shm_open fault_shm_open
#define shm_unlink fault_shm_unlink
#define munmap fault_munmap
#include "platform_comm/comm_sim.cpp"
#undef shm_open
#undef munmap
#undef shm_unlink

namespace {
TEST(CommSimConfig, ThreeFieldNativeConfigAllocatesWithoutRdmaOptions) {
    const auto identity = "native-config-" + std::to_string(getpid());
    auto *handle = comm_init(0, 1, nullptr, identity.c_str());
    ASSERT_NE(handle, nullptr);
    const uint32_t ranks[]{0};
    const CommWorkspaceConfig config{1, 0, COMM_CCU_MODE_SCHED};
    uint64_t context = 0, base = 0;
    size_t size = 0;
    EXPECT_EQ(comm_alloc_domain_windows(handle, 1, ranks, 1, 0, 128, 0, &context, &base, &size, &config), 0);
    EXPECT_NE(context, 0U);
    EXPECT_NE(base, 0U);
    EXPECT_EQ(size, 128U);
    EXPECT_EQ(comm_release_domain_windows(handle, 1, 1, 0), 0);
    EXPECT_EQ(comm_destroy(handle), 0);
}

TEST(CommSimGlobalDomain, FreshAllocationExportsItsBackingAndReclaimsIt) {
    CommGlobalDomainDescriptor descriptor{};
    uint64_t base = 0;
    ASSERT_EQ(comm_global_domain_prepare(0x4011, 0, 1, 64, COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM, &descriptor, &base), 0);
    const std::string name(reinterpret_cast<const char *>(descriptor.handle), descriptor.handle_size);
    const int fd = shm_open(name.c_str(), O_RDONLY, 0600);
    ASSERT_GE(fd, 0);
    *reinterpret_cast<char *>(base) = 'd';
    char observed = 0;
    EXPECT_EQ(pread(fd, &observed, 1, 0), 1);
    EXPECT_EQ(observed, 'd');
    close(fd);
    EXPECT_EQ(comm_global_domain_release(0x4011), 0);
    EXPECT_EQ(shm_open(name.c_str(), O_RDONLY, 0600), -1);
    EXPECT_EQ(errno, ENOENT);
}

TEST(CommSimGlobalDomain, ExistingNameDoesNotPreventAllocationOrLoseItsBacking) {
    constexpr uint64_t domain = 0x4012;
    const std::string identity = std::to_string(domain) + ":0";
    const auto occupied = make_shm_name(static_cast<uint32_t>(getpid()), hash_id(identity.c_str()));
    const int fd = shm_open(occupied.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    ASSERT_GE(fd, 0);
    ASSERT_EQ(ftruncate(fd, 1), 0);
    const char marker = 'x';
    ASSERT_EQ(pwrite(fd, &marker, 1, 0), 1);

    CommGlobalDomainDescriptor descriptor{};
    uint64_t base = 0;
    const int rc = comm_global_domain_prepare(domain, 0, 1, 64, COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM, &descriptor, &base);
    EXPECT_EQ(rc, 0);
    if (rc == 0) {
        const std::string allocated(reinterpret_cast<const char *>(descriptor.handle), descriptor.handle_size);
        EXPECT_NE(allocated, occupied);
        EXPECT_NE(base, 0U);
        EXPECT_EQ(comm_global_domain_release(domain), 0);
    }
    char observed = 0;
    EXPECT_EQ(pread(fd, &observed, 1, 0), 1);
    EXPECT_EQ(observed, marker);
    const int reopened = shm_open(occupied.c_str(), O_RDWR, 0600);
    EXPECT_GE(reopened, 0);
    if (reopened >= 0) close(reopened);
    close(fd);
    EXPECT_EQ(shm_unlink(occupied.c_str()), 0);
}

TEST(CommSimGlobalDomain, PermissionFailureDoesNotRetryOrRemoveAnyBacking) {
    CommGlobalDomainDescriptor descriptor{};
    uint64_t base = 0;
    open_calls = unlink_calls = 0;
    open_error = EACCES;
    const int rc = comm_global_domain_prepare(0x4013, 0, 1, 64, COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM, &descriptor, &base);
    open_error = 0;
    EXPECT_EQ(rc, -1);
    EXPECT_EQ(open_calls, 1);
    EXPECT_EQ(unlink_calls, 0);
    EXPECT_EQ(base, 0U);
    EXPECT_EQ(global_domain_allocations.count(0x4013), 0U);
}

TEST(CommSimGlobalDomain, RepeatedCollisionsStopWithoutClaimingOrRemovingBacking) {
    CommGlobalDomainDescriptor descriptor{};
    uint64_t base = 0;
    open_calls = unlink_calls = 0;
    open_error = EEXIST;
    const int rc = comm_global_domain_prepare(0x4014, 0, 1, 64, COMM_GLOBAL_DOMAIN_PROFILE_SIM_SHM, &descriptor, &base);
    open_error = 0;
    EXPECT_EQ(rc, -1);
    EXPECT_GT(open_calls, 1);
    EXPECT_LE(open_calls, 64);
    EXPECT_EQ(unlink_calls, 0);
    EXPECT_EQ(base, 0U);
    EXPECT_EQ(global_domain_allocations.count(0x4014), 0U);
}

class CommSimDomainCleanupTest : public ::testing::Test {
protected:
    void SetUp() override {
        unlink_calls = unlink_failures = unmap_calls = unmap_failures = 0;
        const auto *info = ::testing::UnitTest::GetInstance()->current_test_info();
        const std::string identity = std::to_string(getpid()) + ":" + info->name();
        handle_ = comm_init(0, 1, nullptr, identity.c_str());
        ASSERT_NE(handle_, nullptr);
        const uint32_t ranks[] = {0};
        uint64_t ctx = 0;
        uint64_t base = 0;
        size_t size = 0;
        ASSERT_EQ(comm_alloc_domain_windows(handle_, 1, ranks, 1, 0, 4096, 0, &ctx, &base, &size), 0);
        name_ = handle_->domain_allocations.at(1)->shm_name;
        ASSERT_TRUE(name_present());
    }

    void TearDown() override {
        // The harness reclaims retained test resources outside the failing production path.
        if (handle_ != nullptr) {
            for (const auto &entry : handle_->domain_allocations) {
                const auto &alloc = *entry.second;
                if (alloc.mmap_base != nullptr) munmap(alloc.mmap_base, alloc.mmap_size);
                shm_unlink(alloc.shm_name.c_str());
            }
            delete handle_;
        }
        if (!name_.empty()) shm_unlink(name_.c_str());
    }

    bool name_present() const {
        const int fd = shm_open(name_.c_str(), O_RDWR, 0600);
        if (fd < 0) return false;
        close(fd);
        return true;
    }

    void destroy_successfully() {
        const int rc = comm_destroy(handle_);
        if (rc == 0) handle_ = nullptr;
        ASSERT_EQ(rc, 0);
    }

    CommHandle handle_ = nullptr;
    std::string name_;
};

TEST_F(CommSimDomainCleanupTest, DestroyUnlinksAfterAbortAlreadyUnmapped) {
    unlink_failures = 1;
    ASSERT_NE(comm_abort_domain_windows(handle_, 1, 1, 0), 0);
    ASSERT_EQ(handle_->domain_allocations.at(1)->mmap_base, nullptr);
    ASSERT_TRUE(name_present());
    destroy_successfully();
    EXPECT_EQ(unmap_calls, 1);
    EXPECT_EQ(unlink_calls, 2);
    EXPECT_FALSE(name_present());
}

TEST_F(CommSimDomainCleanupTest, DestroyRetainsOwnerWhenUnlinkFailsAgain) {
    unlink_failures = 2;
    ASSERT_NE(comm_abort_domain_windows(handle_, 1, 1, 0), 0);
    const int rc = comm_destroy(handle_);
    if (rc != COMM_RECLAMATION_UNCONFIRMED) handle_ = nullptr;
    ASSERT_EQ(rc, COMM_RECLAMATION_UNCONFIRMED);
    ASSERT_EQ(handle_->domain_allocations.count(1), 1u);
    EXPECT_EQ(handle_->domain_allocations.at(1)->mmap_base, nullptr);
    EXPECT_EQ(unmap_calls, 1);
    EXPECT_EQ(unlink_calls, 2);
    EXPECT_TRUE(name_present());
}

TEST_F(CommSimDomainCleanupTest, DestroyCompletesAbortAfterUnmapFailure) {
    unmap_failures = 1;
    ASSERT_NE(comm_abort_domain_windows(handle_, 1, 1, 0), 0);
    ASSERT_NE(handle_->domain_allocations.at(1)->mmap_base, nullptr);
    ASSERT_EQ(unlink_calls, 0);
    destroy_successfully();
    EXPECT_EQ(unmap_calls, 2);
    EXPECT_EQ(unlink_calls, 1);
    EXPECT_FALSE(name_present());
}

TEST_F(CommSimDomainCleanupTest, DestroyAcceptsNameAlreadyUnlinkedByPeer) {
    unlink_failures = 1;
    ASSERT_NE(comm_abort_domain_windows(handle_, 1, 1, 0), 0);
    ASSERT_EQ(shm_unlink(name_.c_str()), 0);
    destroy_successfully();
    EXPECT_EQ(unmap_calls, 1);
    EXPECT_EQ(unlink_calls, 2);
    EXPECT_FALSE(name_present());
}
}  // namespace
