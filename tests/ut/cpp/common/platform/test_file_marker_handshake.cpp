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
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

#include "host/file_marker_handshake.h"

namespace {

class HandshakeDirectory {
public:
    HandshakeDirectory() {
        path_ = std::filesystem::temp_directory_path() /
                ("simpler_file_marker_handshake_" + std::to_string(static_cast<long long>(getpid())));
        std::filesystem::remove_all(path_);
        std::filesystem::create_directories(path_);
    }
    ~HandshakeDirectory() { std::filesystem::remove_all(path_); }

    std::string rootinfo_path() const { return (path_ / "rootinfo.bin").string(); }

private:
    std::filesystem::path path_;
};

bool wait_for_path(const std::string &path, std::chrono::milliseconds timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (!std::filesystem::exists(path)) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
}

}  // namespace

TEST(FileMarkerHandshakeTest, RankZeroWaitsForFollowerDepartureBeforeCleanup) {
    HandshakeDirectory directory;
    constexpr uint64_t kRunToken = 0xA5A3;
    const std::string rootinfo_path = directory.rootinfo_path();
    const std::string rank_zero_arrival = file_marker_handshake::marker_path(rootinfo_path, kRunToken, "destroy", 0);
    const std::string follower_arrival = file_marker_handshake::marker_path(rootinfo_path, kRunToken, "destroy", 1);
    const std::string rank_zero_departure =
        file_marker_handshake::marker_path(rootinfo_path, kRunToken, "destroy_departed", 0);
    const std::string follower_departure =
        file_marker_handshake::marker_path(rootinfo_path, kRunToken, "destroy_departed", 1);

    auto rank_zero = std::async(std::launch::async, [&]() {
        auto result = file_marker_handshake::destroy_barrier(
            rootinfo_path, 0, 2, kRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
        );
        if (result.ok()) (void)file_marker_handshake::cleanup(rootinfo_path);
        return result;
    });

    EXPECT_TRUE(wait_for_path(rank_zero_arrival, std::chrono::seconds(1)));
    EXPECT_TRUE(file_marker_handshake::publish_marker(follower_arrival));
    EXPECT_TRUE(wait_for_path(rank_zero_departure, std::chrono::seconds(1)));

    EXPECT_EQ(rank_zero.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_TRUE(std::filesystem::exists(rank_zero_arrival));
    EXPECT_TRUE(std::filesystem::exists(follower_arrival));

    const auto follower_result = file_marker_handshake::destroy_barrier(
        rootinfo_path, 1, 2, kRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
    );
    const auto result = rank_zero.get();

    EXPECT_TRUE(follower_result.ok());
    EXPECT_TRUE(result.ok());
    EXPECT_FALSE(std::filesystem::exists(rank_zero_arrival));
    EXPECT_FALSE(std::filesystem::exists(follower_arrival));
    EXPECT_FALSE(std::filesystem::exists(rank_zero_departure));
    EXPECT_FALSE(std::filesystem::exists(follower_departure));
}

TEST(FileMarkerHandshakeTest, ThreeRanksCompleteDestroyWithRootConfirmation) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    constexpr uint64_t token = 0x3212;
    const auto participate = [&](int rank) {
        return file_marker_handshake::destroy_barrier(
            root, rank, 3, token, {std::chrono::minutes(1), std::chrono::milliseconds(1)},
            file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
        );
    };
    auto first = std::async(std::launch::async, participate, 1);
    auto second = std::async(std::launch::async, participate, 2);
    EXPECT_TRUE(participate(0).ok());
    EXPECT_TRUE(first.get().ok());
    EXPECT_TRUE(second.get().ok());
    std::string marker;
    std::ifstream(file_marker_handshake::marker_path(root, token, "destroy", 0)) >> marker;
    EXPECT_EQ(marker, "C");
}

TEST(FileMarkerHandshakeTest, RootDepartureTimeoutLeavesFollowerToAbort) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    constexpr uint64_t token = 0x3212;
    const auto arrival = file_marker_handshake::marker_path(root, token, "destroy", 0);
    ASSERT_TRUE(file_marker_handshake::publish_marker(file_marker_handshake::marker_path(root, token, "destroy", 1)));
    const file_marker_handshake::WaitOptions expired{std::chrono::milliseconds(0)};
    const auto leader = file_marker_handshake::destroy_barrier(
        root, 0, 2, token, expired, file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    ASSERT_EQ(leader.stage, file_marker_handshake::Stage::DEPARTURE_WAIT);
    ASSERT_EQ(leader.error, file_marker_handshake::Error::TIMED_OUT);
    EXPECT_EQ(leader.path, file_marker_handshake::marker_path(root, token, "destroy_departed", 1));
    EXPECT_EQ(leader.system_error.value(), ETIMEDOUT);
    ASSERT_EQ(leader.rank, 1);
    EXPECT_EQ(std::ifstream(arrival).get(), '1');

    // The follower reaches its own deadline before the root publishes a separate failure marker.
    const auto follower = file_marker_handshake::destroy_barrier(
        root, 1, 2, token, expired, file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    EXPECT_EQ(follower.stage, file_marker_handshake::Stage::CONFIRMATION);
    EXPECT_EQ(follower.error, file_marker_handshake::Error::TIMED_OUT);
    std::string marker;
    std::ifstream(arrival) >> marker;
    EXPECT_EQ(marker, "A");
}

TEST(FileMarkerHandshakeTest, InvalidDestroyMarkerStopsBeforeDeparture) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    const auto arrival = file_marker_handshake::marker_path(root, 7, "destroy", 0);
    ASSERT_TRUE(file_marker_handshake::publish_marker(arrival, ""));
    const auto result = file_marker_handshake::destroy_barrier(
        root, 1, 2, 7, {}, file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    EXPECT_EQ(result.stage, file_marker_handshake::Stage::CONFIRMATION);
    EXPECT_EQ(result.error, file_marker_handshake::Error::MARKER_READ_FAILED);
    EXPECT_EQ(result.path, arrival);
    EXPECT_EQ(result.system_error.value(), EINVAL);
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::marker_path(root, 7, "destroy_departed", 1)));
}

TEST(FileMarkerHandshakeTest, FollowerTimeoutPreventsLateDestroyConfirmation) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    constexpr uint64_t token = 0x3212;
    // All arrivals are visible, but rank zero has not confirmed any departures.
    for (int rank : {0, 2}) {
        ASSERT_TRUE(
            file_marker_handshake::publish_marker(file_marker_handshake::marker_path(root, token, "destroy", rank))
        );
    }
    file_marker_handshake::WaitOptions options;
    options.timeout = std::chrono::milliseconds(0);
    const auto first = file_marker_handshake::destroy_barrier(
        root, 1, 3, token, options, file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    ASSERT_EQ(first.stage, file_marker_handshake::Stage::CONFIRMATION);
    ASSERT_EQ(first.error, file_marker_handshake::Error::TIMED_OUT);
    // A second participant must observe the failed decision even without a separate abort file.
    options.timeout = std::chrono::minutes(1);
    const auto second = file_marker_handshake::destroy_barrier(
        root, 2, 3, token, options, file_marker_handshake::DestroyWait::ROOT_CONFIRMATION
    );
    EXPECT_EQ(second.error, file_marker_handshake::Error::ABORTED);
    const auto arrival = file_marker_handshake::marker_path(root, token, "destroy", 0);
    file_marker_handshake::DestroyDecision leader;
    ASSERT_EQ(leader.map(arrival), 0);
    const auto late = leader.wait(arrival, 0, std::chrono::steady_clock::now() + options.timeout, options);
    EXPECT_EQ(late.error, file_marker_handshake::Error::ABORTED);
    EXPECT_EQ(std::ifstream(arrival).get(), 'A');
}

TEST(FileMarkerHandshakeTest, FollowerTimeoutDefeatsStalledRootConfirmation) {
    HandshakeDirectory directory;
    const auto arrival = file_marker_handshake::marker_path(directory.rootinfo_path(), 19, "destroy", 0);
    ASSERT_TRUE(file_marker_handshake::publish_marker(arrival));
    file_marker_handshake::DestroyDecision leader, follower;
    ASSERT_EQ(leader.map(arrival), 0);
    ASSERT_EQ(follower.map(arrival), 0);
    // Resume the root at the exchange itself, after it already chose to confirm.
    const auto result = follower.wait(arrival, 1, std::chrono::steady_clock::now(), {});
    ASSERT_EQ(result.error, file_marker_handshake::Error::TIMED_OUT);
    EXPECT_EQ(leader.decide('C'), 'A');
    EXPECT_EQ(std::ifstream(arrival).get(), 'A');
}

TEST(FileMarkerHandshakeTest, ConfirmedDestroySurvivesSweepAndLateFollowerTimeout) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    const auto arrival = file_marker_handshake::marker_path(root, 19, "destroy", 0);
    ASSERT_TRUE(file_marker_handshake::publish_marker(arrival));
    file_marker_handshake::DestroyDecision leader, follower;
    ASSERT_EQ(leader.map(arrival), 0);
    ASSERT_EQ(follower.map(arrival), 0);
    EXPECT_TRUE(leader.wait(arrival, 0, std::chrono::steady_clock::time_point::max(), {}).ok());
    EXPECT_TRUE(file_marker_handshake::cleanup(root).ok());
    EXPECT_FALSE(std::filesystem::exists(arrival));
    EXPECT_EQ(follower.decide('A'), 'C');
    EXPECT_TRUE(follower.wait(arrival, 1, std::chrono::steady_clock::now(), {}).ok());
}

TEST(FileMarkerHandshakeTest, FollowerReturnsOnlyAfterRootinfoRetirement) {
    HandshakeDirectory directory;
    constexpr uint64_t kRunToken = 0x1234;
    const std::string rootinfo_path = directory.rootinfo_path();
    { std::ofstream(rootinfo_path) << "old generation"; }

    auto follower = std::async(std::launch::async, [&]() {
        return file_marker_handshake::release_after_cleanup(
            rootinfo_path, 1, 2, kRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
        );
    });

    EXPECT_EQ(follower.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    EXPECT_TRUE(std::filesystem::exists(rootinfo_path));

    const auto root_result = file_marker_handshake::release_after_cleanup(
        rootinfo_path, 0, 2, kRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
    );
    const auto follower_result = follower.get();

    EXPECT_TRUE(root_result.ok());
    EXPECT_TRUE(follower_result.ok());
    EXPECT_FALSE(std::filesystem::exists(rootinfo_path));
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::release_path(rootinfo_path, kRunToken, 1)));
}

TEST(FileMarkerHandshakeTest, FollowerReleaseSurvivesNextGenerationSweep) {
    HandshakeDirectory directory;
    constexpr uint64_t kOldRunToken = 0x1234;
    constexpr uint64_t kNextRunToken = 0x5678;
    const std::string rootinfo_path = directory.rootinfo_path();
    const std::string old_marker = file_marker_handshake::marker_path(rootinfo_path, kOldRunToken, "destroy", 0);
    const std::string release = file_marker_handshake::release_path(rootinfo_path, kOldRunToken, 1);
    { std::ofstream(rootinfo_path) << "old generation"; }
    ASSERT_TRUE(file_marker_handshake::publish_marker(old_marker));

    const auto root_result = file_marker_handshake::release_after_cleanup(
        rootinfo_path, 0, 2, kOldRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
    );
    ASSERT_TRUE(root_result.ok());
    ASSERT_TRUE(std::filesystem::exists(release));

    // A sequential rank-0 init performs the same broad sweep before writing
    // its new rootinfo. The old follower's private release must survive it.
    ASSERT_TRUE(file_marker_handshake::cleanup(rootinfo_path).ok());
    ASSERT_TRUE(std::filesystem::exists(release));

    const std::string next_marker =
        file_marker_handshake::marker_path(rootinfo_path, kNextRunToken, "rootinfo_ready", 0);
    { std::ofstream(rootinfo_path) << "next generation"; }
    ASSERT_TRUE(file_marker_handshake::publish_marker(next_marker));

    const auto follower_result = file_marker_handshake::release_after_cleanup(
        rootinfo_path, 1, 2, kOldRunToken, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
    );
    EXPECT_TRUE(follower_result.ok());
    EXPECT_FALSE(std::filesystem::exists(release));
    EXPECT_TRUE(std::filesystem::exists(rootinfo_path));
    EXPECT_TRUE(std::filesystem::exists(next_marker));
}

TEST(FileMarkerHandshakeTest, CleanupFailureDoesNotReleaseFollowers) {
    HandshakeDirectory directory;
    constexpr uint64_t kRunToken = 0x1234;
    const std::string rootinfo_path = directory.rootinfo_path();
    std::filesystem::create_directory(rootinfo_path);
    { std::ofstream(std::filesystem::path(rootinfo_path) / "keep") << "not empty"; }

    const auto result = file_marker_handshake::release_after_cleanup(
        rootinfo_path, 0, 2, kRunToken, {std::chrono::milliseconds(20), std::chrono::milliseconds(1)}
    );

    EXPECT_EQ(result.error, file_marker_handshake::Error::CLEANUP_FAILED);
    EXPECT_EQ(result.stage, file_marker_handshake::Stage::CLEANUP);
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::release_path(rootinfo_path, kRunToken, 1)));
}

TEST(FileMarkerHandshakeTest, UnrelatedEntryErrorDoesNotBlockRelease) {
    HandshakeDirectory directory;
    constexpr uint64_t kRunToken = 0x1234;
    const std::string rootinfo_path = directory.rootinfo_path();
    const auto loop = std::filesystem::path(rootinfo_path).parent_path() / "status_loop";
    { std::ofstream(rootinfo_path) << "old generation"; }
    std::filesystem::create_symlink(loop.filename(), loop);

    const auto result = file_marker_handshake::release_after_cleanup(
        rootinfo_path, 0, 2, kRunToken, {std::chrono::milliseconds(20), std::chrono::milliseconds(1)}
    );

    EXPECT_TRUE(result.ok());
    EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::release_path(rootinfo_path, kRunToken, 1)));
}

TEST(FileMarkerHandshakeTest, FailedAtomicPublishLeavesNoVisibleMarker) {
    HandshakeDirectory directory;
    const std::string path = directory.rootinfo_path() + "/missing/marker";

    EXPECT_FALSE(file_marker_handshake::publish_marker(path));
    EXPECT_FALSE(std::filesystem::exists(path));
    EXPECT_FALSE(std::filesystem::exists(path + ".tmp"));
}

TEST(FileMarkerHandshakeTest, DestroyReportsFailedMarkerPublication) {
    for (const auto stage :
         {file_marker_handshake::Stage::ARRIVAL_PUBLISH, file_marker_handshake::Stage::DEPARTURE_PUBLISH}) {
        HandshakeDirectory directory;
        const auto root = directory.rootinfo_path();
        const auto tag = stage == file_marker_handshake::Stage::ARRIVAL_PUBLISH ? "destroy" : "destroy_departed";
        const auto tmp = file_marker_handshake::marker_path(root, 7, tag, 0) + ".tmp";
        ASSERT_TRUE(std::filesystem::create_directory(tmp));
        const auto result = file_marker_handshake::destroy_barrier(root, 0, 1, 7);
        EXPECT_EQ(result.stage, stage);
        EXPECT_EQ(result.error, file_marker_handshake::Error::MARKER_WRITE_FAILED);
        EXPECT_EQ(result.path, tmp);
        EXPECT_EQ(result.system_error.value(), EISDIR);
    }
}

TEST(FileMarkerHandshakeTest, FinalReleaseObservesAbort) {
    HandshakeDirectory directory;
    const std::string root = directory.rootinfo_path();
    const std::string failure = root + ".failed";
    ASSERT_TRUE(file_marker_handshake::publish_marker(failure));
    const auto result = file_marker_handshake::release_after_cleanup(
        root, 1, 2, 7, {std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure}
    );
    EXPECT_EQ(result.error, file_marker_handshake::Error::ABORTED);
    EXPECT_EQ(result.stage, file_marker_handshake::Stage::RELEASE_WAIT);
    EXPECT_EQ(result.path, failure);
    EXPECT_EQ(result.system_error.value(), ECANCELED);
}

TEST(FileMarkerHandshakeTest, FinalReleasePublishFailureNotifiesOtherFollowers) {
    HandshakeDirectory directory;
    const std::string root = directory.rootinfo_path();
    const std::string failure = root + ".failed";
    const auto blocked = file_marker_handshake::release_path(root, 7, 1);
    std::filesystem::create_directory(blocked);
    const file_marker_handshake::WaitOptions options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure
    };
    const auto result = file_marker_handshake::release_after_cleanup(root, 0, 3, 7, options);
    EXPECT_EQ(result.error, file_marker_handshake::Error::MARKER_WRITE_FAILED);
    EXPECT_EQ(result.path, blocked);
    EXPECT_EQ(result.system_error.value(), EISDIR);
    EXPECT_TRUE(std::filesystem::exists(failure));
    const auto follower = file_marker_handshake::release_after_cleanup(root, 1, 3, 7, options);
    EXPECT_EQ(follower.error, file_marker_handshake::Error::ABORTED);
    const auto healthy_follower = file_marker_handshake::release_after_cleanup(root, 2, 3, 7, options);
    EXPECT_EQ(healthy_follower.error, file_marker_handshake::Error::ABORTED);
    EXPECT_TRUE(std::filesystem::is_regular_file(file_marker_handshake::release_path(root, 7, 2)));
}

TEST(FileMarkerHandshakeTest, FinalCleanupFailureNotifiesFollowers) {
    HandshakeDirectory directory;
    const std::string root = directory.rootinfo_path();
    const std::string failure = root + ".failed";
    std::filesystem::create_directory(root);
    { std::ofstream(std::filesystem::path(root) / "keep") << "not empty"; }
    const file_marker_handshake::WaitOptions options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure
    };
    const auto result = file_marker_handshake::release_after_cleanup(root, 0, 2, 7, options);
    EXPECT_EQ(result.error, file_marker_handshake::Error::CLEANUP_FAILED);
    EXPECT_TRUE(std::filesystem::exists(failure));
    const auto follower = file_marker_handshake::release_after_cleanup(root, 1, 2, 7, options);
    EXPECT_EQ(follower.error, file_marker_handshake::Error::ABORTED);
}

TEST(FileMarkerHandshakeTest, FailureSurvivesCleanupWithoutAbortingNextGeneration) {
    HandshakeDirectory directory;
    const std::string root = directory.rootinfo_path();
    const std::string failure = file_marker_handshake::failure_path(root, 7);
    ASSERT_TRUE(file_marker_handshake::publish_failure(failure));
    ASSERT_TRUE(file_marker_handshake::publish_failure(failure));
    ASSERT_TRUE(file_marker_handshake::cleanup(root).ok());
    const auto old_result = file_marker_handshake::release_after_cleanup(
        root, 1, 2, 7, {std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure}
    );
    EXPECT_EQ(old_result.error, file_marker_handshake::Error::ABORTED);
    const file_marker_handshake::WaitOptions next_options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), file_marker_handshake::failure_path(root, 8)
    };
    ASSERT_TRUE(file_marker_handshake::release_after_cleanup(root, 0, 2, 8, next_options).ok());
    EXPECT_TRUE(file_marker_handshake::release_after_cleanup(root, 1, 2, 8, next_options).ok());
}

TEST(FileMarkerHandshakeTest, DirectoryIterationFailureIsReported) {
    HandshakeDirectory directory;
    const auto result = file_marker_handshake::cleanup(directory.rootinfo_path() + "/missing/root.bin");
    EXPECT_FALSE(result.ok());
}

TEST(FileMarkerHandshakeTest, MatchingEntryErrorIsReportedAfterFollowerRelease) {
    HandshakeDirectory directory;
    const std::string rootinfo = directory.rootinfo_path();
    const auto marker = file_marker_handshake::marker_path(rootinfo, 9, "release", 0);
    std::filesystem::create_symlink(std::filesystem::path(marker).filename(), marker);
    { std::ofstream(rootinfo) << "generation"; }
    const file_marker_handshake::WaitOptions options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), file_marker_handshake::failure_path(rootinfo, 9)
    };
    const auto result = file_marker_handshake::release_after_cleanup(rootinfo, 0, 2, 9, options);
    EXPECT_FALSE(result.ok());
    EXPECT_FALSE(result.release_publish_failed);
    EXPECT_TRUE(result.is_final_release_cleanup_only_error());
    EXPECT_FALSE(std::filesystem::exists(rootinfo));
    EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::release_path(rootinfo, 9, 1)));
    EXPECT_TRUE(file_marker_handshake::release_after_cleanup(rootinfo, 1, 2, 9, options).ok());
    EXPECT_FALSE(std::filesystem::exists(file_marker_handshake::release_path(rootinfo, 9, 1)));
}

TEST(FileMarkerHandshakeTest, RepeatedAllocationsRetireExactlyTheirFiles) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    const auto unrelated = file_marker_handshake::marker_path(root, 19, "alloc_99_release", 0);
    ASSERT_TRUE(file_marker_handshake::publish_marker(unrelated));
    const std::array<std::string, 4> retained{
        file_marker_handshake::marker_path(root, 19, "alloc_0_rdma_0", 0),
        file_marker_handshake::marker_path(root, 17, "alloc_99_rdma_0", 0),
        file_marker_handshake::marker_path(root, 17, "alloc_0_rdma_0", 2),
        file_marker_handshake::marker_path(root, 17, "alloc_0_rdma_other", 0)
    };
    for (const auto &path : retained)
        ASSERT_TRUE(file_marker_handshake::publish_marker(path));
    for (uint64_t allocation = 0; allocation < 8; ++allocation) {
        const auto prefix = "alloc_" + std::to_string(allocation) + "_";
        for (int rank = 0; rank < 2; ++rank) {
            for (const auto *phase :
                 {"fabric_announce", "fabric_ready", "host_ready", "host_failed", "host_window", "host_mapped",
                  "release", "rdma_0", "rdma_1", "rdma_2", "rdma_failed", "device_failed"}) {
                ASSERT_TRUE(
                    file_marker_handshake::publish_marker(
                        file_marker_handshake::marker_path(root, 17, prefix + phase, rank)
                    )
                );
            }
        }
        auto leader = std::async(std::launch::async, [&]() {
            return file_marker_handshake::retire_allocation(
                root, 0, 2, 17, allocation, {std::chrono::seconds(2), std::chrono::milliseconds(1)}
            );
        });
        ASSERT_TRUE(wait_for_path(
            file_marker_handshake::marker_path(root, 17, prefix + "release_consumed", 0), std::chrono::seconds(1)
        ));
        EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::marker_path(root, 17, prefix + "release", 0)));
        EXPECT_TRUE(std::filesystem::exists(file_marker_handshake::marker_path(root, 17, prefix + "rdma_2", 1)));
        ASSERT_TRUE(file_marker_handshake::retire_allocation(root, 1, 2, 17, allocation).ok());
        ASSERT_TRUE(leader.get().ok());
        size_t remaining = 0;
        for (const auto &entry : std::filesystem::directory_iterator(std::filesystem::path(root).parent_path())) {
            (void)entry;
            ++remaining;
        }
        EXPECT_EQ(remaining, 1U + retained.size());
        EXPECT_TRUE(std::filesystem::exists(unrelated));
        for (const auto &path : retained)
            EXPECT_TRUE(std::filesystem::exists(path));
    }
}

TEST(FileMarkerHandshakeTest, MissingConsumptionPreservesReleaseMarkers) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    const auto marker = file_marker_handshake::marker_path(root, 17, "alloc_2_release", 1);
    ASSERT_TRUE(file_marker_handshake::publish_marker(marker));
    const auto result = file_marker_handshake::retire_allocation(
        root, 0, 2, 17, 2, {std::chrono::milliseconds(5), std::chrono::milliseconds(1)}
    );
    EXPECT_EQ(result.error, file_marker_handshake::Error::TIMED_OUT);
    EXPECT_EQ(result.rank, 1);
    EXPECT_TRUE(std::filesystem::exists(marker));
}

TEST(FileMarkerHandshakeTest, FailedConsumptionPublicationIsReported) {
    HandshakeDirectory directory;
    const auto result =
        file_marker_handshake::retire_allocation(directory.rootinfo_path() + "/missing/root", 0, 2, 1, 1);
    EXPECT_EQ(result.error, file_marker_handshake::Error::MARKER_WRITE_FAILED);
    EXPECT_EQ(result.stage, file_marker_handshake::Stage::DEPARTURE_PUBLISH);
}

TEST(FileMarkerHandshakeTest, ExactRetirementReportsUnlinkFailure) {
    HandshakeDirectory directory;
    const auto root = directory.rootinfo_path();
    const auto marker = file_marker_handshake::marker_path(root, 1, "alloc_1_fabric_ready", 0);
    std::filesystem::create_directory(marker);
    { std::ofstream(std::filesystem::path(marker) / "keep") << "busy"; }
    const auto result = file_marker_handshake::retire_allocation(root, 0, 1, 1, 1);
    EXPECT_FALSE(result.ok());
    EXPECT_EQ(result.path, marker);
    EXPECT_TRUE(result.system_error);
    EXPECT_EQ(result.failure_count, 1U);
}

#include "host/comm_generation_lease.h"

TEST(FileMarkerHandshakeTest, NativeLeaseProtectsGenerationAndRefusesRemovedPath) {
    HandshakeDirectory directory;
    const auto registry =
        std::filesystem::path(directory.rootinfo_path()).parent_path() / ("simpler-comm-" + std::to_string(getuid()));
    const auto generation = registry / "gen-0123456789abcdef0123456789abcdef";
    std::filesystem::create_directories(generation);
    const auto lease = generation / ".lease";
    { std::ofstream(lease) << ""; }
    const auto root = (generation / "rootinfo.bin").string();
    const int fd = open(lease.c_str(), O_RDWR);
    ASSERT_GE(fd, 0);
    {
        file_marker_handshake::GenerationLease rank;
        ASSERT_TRUE(rank.acquire(root));
        EXPECT_NE(flock(fd, LOCK_EX | LOCK_NB), 0);
    }
    ASSERT_EQ(flock(fd, LOCK_EX | LOCK_NB), 0);
    auto late = std::async(std::launch::async, [&]() {
        file_marker_handshake::GenerationLease rank;
        return rank.acquire(root);
    });
    EXPECT_EQ(late.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    ASSERT_TRUE(std::filesystem::remove(lease));
    close(fd);
    EXPECT_FALSE(late.get());
}

TEST(FileMarkerHandshakeTest, FinalCleanupAndPublishFailurePreservesPublishAbort) {
    HandshakeDirectory directory;
    const std::string rootinfo = directory.rootinfo_path();
    const std::string failure = file_marker_handshake::failure_path(rootinfo, 11);
    const auto marker = file_marker_handshake::marker_path(rootinfo, 11, "release", 0);
    std::filesystem::create_symlink(std::filesystem::path(marker).filename(), marker);
    { std::ofstream(rootinfo) << "generation"; }
    std::filesystem::create_directory(file_marker_handshake::release_path(rootinfo, 11, 1));
    const file_marker_handshake::WaitOptions options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure
    };
    const auto result = file_marker_handshake::release_after_cleanup(rootinfo, 0, 3, 11, options);
    EXPECT_FALSE(result.ok());
    EXPECT_TRUE(result.rootinfo_retired);
    EXPECT_TRUE(result.release_publish_failed);
    EXPECT_FALSE(result.is_final_release_cleanup_only_error());
    EXPECT_TRUE(std::filesystem::exists(failure));
    EXPECT_EQ(
        file_marker_handshake::release_after_cleanup(rootinfo, 1, 3, 11, options).error,
        file_marker_handshake::Error::ABORTED
    );
    EXPECT_EQ(
        file_marker_handshake::release_after_cleanup(rootinfo, 2, 3, 11, options).error,
        file_marker_handshake::Error::ABORTED
    );
}

TEST(FileMarkerHandshakeTest, FollowerReleaseRemoveFailureIsCleanupOnlyAfterReleaseObserved) {
    file_marker_handshake::Result synthetic{};
    synthetic.error = file_marker_handshake::Error::MARKER_REMOVE_FAILED;
    synthetic.stage = file_marker_handshake::Stage::RELEASE_REMOVE;
    synthetic.rank = 1;
    EXPECT_TRUE(synthetic.is_final_release_cleanup_only_error());

    HandshakeDirectory directory;
    const std::string rootinfo = directory.rootinfo_path();
    const std::string failure = file_marker_handshake::failure_path(rootinfo, 12);
    { std::ofstream(rootinfo) << "generation"; }
    const file_marker_handshake::WaitOptions options{
        std::chrono::milliseconds(20), std::chrono::milliseconds(1), failure
    };
    ASSERT_TRUE(file_marker_handshake::release_after_cleanup(rootinfo, 0, 2, 12, options).ok());
    if (geteuid() == 0) {
        return;
    }
    const std::string dir = file_marker_handshake::handshake_dir(rootinfo);
    ASSERT_EQ(chmod(dir.c_str(), 0555), 0);
    const auto follower = file_marker_handshake::release_after_cleanup(rootinfo, 1, 2, 12, options);
    EXPECT_EQ(chmod(dir.c_str(), 0755), 0);
    EXPECT_EQ(follower.error, file_marker_handshake::Error::MARKER_REMOVE_FAILED);
    EXPECT_EQ(follower.stage, file_marker_handshake::Stage::RELEASE_REMOVE);
    EXPECT_TRUE(follower.is_final_release_cleanup_only_error());
}
