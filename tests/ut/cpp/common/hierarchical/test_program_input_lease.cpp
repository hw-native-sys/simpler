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

#include <array>
#include <chrono>
#include <memory>
#include <optional>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "types.h"

static_assert(!std::is_copy_constructible_v<ProgramInputLease>);
static_assert(!std::is_copy_assignable_v<ProgramInputLease>);
static_assert(std::is_nothrow_move_constructible_v<ProgramInputLease>);
static_assert(std::is_nothrow_move_assignable_v<ProgramInputLease>);

TEST(ProgramInputLease, EmptyLeaseCanBeQuarantinedAndReleased) {
    ProgramInputLease lease;
    EXPECT_FALSE(lease);
    lease.quarantine();
    lease = ProgramInputLease{};
    EXPECT_FALSE(lease);
}

TEST(ProgramInputLease, RangeRemainsReservedUntilLeaseDestruction) {
    const auto range = std::make_shared<ProgramInputRange>(1024, 2048);
    EXPECT_FALSE(range->reusable());
    {
        ProgramInputLease lease(range);
        EXPECT_TRUE(lease);
        EXPECT_EQ(lease.begin(), 1024u);
        EXPECT_FALSE(range->reusable());
    }
    EXPECT_TRUE(range->reusable());
}

TEST(ProgramInputLease, MoveConstructionTransfersTheReservation) {
    const auto range = std::make_shared<ProgramInputRange>(1024, 2048);
    std::optional<ProgramInputLease> destination;
    {
        ProgramInputLease source(range);
        destination.emplace(std::move(source));
        EXPECT_FALSE(source);
        EXPECT_TRUE(*destination);
        EXPECT_EQ(destination->begin(), 1024u);
    }
    EXPECT_FALSE(range->reusable());
    destination.reset();
    EXPECT_TRUE(range->reusable());
}

TEST(ProgramInputLease, MoveAssignmentReleasesThePreviousReservation) {
    const auto previous = std::make_shared<ProgramInputRange>(0, 1024);
    const auto incoming = std::make_shared<ProgramInputRange>(1024, 2048);
    ProgramInputLease destination(previous);
    {
        ProgramInputLease source(incoming);
        destination = std::move(source);
        EXPECT_FALSE(source);
        EXPECT_TRUE(previous->reusable());
        EXPECT_EQ(destination.begin(), 1024u);
    }
    EXPECT_FALSE(incoming->reusable());
    destination = ProgramInputLease{};
    EXPECT_FALSE(destination);
    EXPECT_TRUE(incoming->reusable());
}

TEST(ProgramInputLease, MoveAssignmentPreservesThePreviousQuarantine) {
    const auto previous = std::make_shared<ProgramInputRange>(0, 1024);
    const auto incoming = std::make_shared<ProgramInputRange>(1024, 2048);
    {
        ProgramInputLease destination(previous);
        destination.quarantine();
        ProgramInputLease source(incoming);
        destination = std::move(source);
        EXPECT_FALSE(source);
        EXPECT_FALSE(previous->reusable());
        EXPECT_FALSE(incoming->reusable());
    }
    EXPECT_FALSE(previous->reusable());
    EXPECT_TRUE(incoming->reusable());
}

TEST(ProgramInputLease, SelfMoveKeepsTheReservation) {
    const auto range = std::make_shared<ProgramInputRange>(0, 1024);
    {
        ProgramInputLease lease(range);
        auto &same = lease;
        lease = std::move(same);
        EXPECT_TRUE(lease);
        EXPECT_FALSE(range->reusable());
    }
    EXPECT_TRUE(range->reusable());
}

TEST(ProgramInputLease, QuarantineSurvivesMovingAndDroppingTheLease) {
    const auto range = std::make_shared<ProgramInputRange>(0, 1024);
    std::optional<ProgramInputLease> destination;
    {
        ProgramInputLease source(range);
        source.quarantine();
        source.quarantine();
        destination.emplace(std::move(source));
        EXPECT_FALSE(source);
    }
    EXPECT_FALSE(range->reusable());
    destination.reset();
    EXPECT_FALSE(range->reusable());
}

TEST(ProgramInputLease, VectorRelocationKeepsTheReservationUntilClear) {
    const auto range = std::make_shared<ProgramInputRange>(0, 1024);
    std::vector<ProgramInputLease> leases;
    leases.emplace_back(range);
    leases.reserve(leases.capacity() + 1);
    EXPECT_TRUE(leases.front());
    EXPECT_FALSE(range->reusable());
    leases.clear();
    EXPECT_TRUE(range->reusable());
}

TEST(ProgramInputLease, ExceptionCleanupReleasesOnlyUnquarantinedReservations) {
    const auto reserved = std::make_shared<ProgramInputRange>(0, 1024);
    const auto failed = std::make_shared<ProgramInputRange>(1024, 2048);
    auto build = [&] {
        std::vector<ProgramInputLease> leases;
        leases.emplace_back(reserved);
        leases.emplace_back(failed);
        leases.back().quarantine();
        throw std::runtime_error("builder failed before publication");
    };
    EXPECT_THROW(build(), std::runtime_error);
    EXPECT_TRUE(reserved->reusable());
    EXPECT_FALSE(failed->reusable());
}

TEST(ProgramInputLease, ReusePublishesLastUseBeforeThreadJoin) {
    const auto range = std::make_shared<ProgramInputRange>(0, 1024);
    std::array<int, 3> payload{};
    std::thread completion([&payload, lease = ProgramInputLease(range)]() mutable {
        payload = {7, 11, 19};
        lease = ProgramInputLease{};
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool reusable = false;
    while (!(reusable = range->reusable()) && std::chrono::steady_clock::now() < deadline) {}
    // Read before join so only the lease's release/acquire publishes last use.
    if (reusable) EXPECT_EQ(payload, (std::array<int, 3>{7, 11, 19}));
    completion.join();
    EXPECT_TRUE(reusable) << "lease did not publish reclamation before the deadline";
}
