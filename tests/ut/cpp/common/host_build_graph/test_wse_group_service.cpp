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
#include "group_service.h"
#include <gtest/gtest.h>
#include <array>
#include <cstddef>
#include <csignal>
#include <cstring>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <new>
#include <pthread.h>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <future>
#include <atomic>
#include <thread>
#include <unistd.h>
#include <sys/wait.h>

#if defined(__linux__)
namespace {
thread_local int allocation_budget = -1;
thread_local bool fail_every_allocation = false;
thread_local bool timeout_without_wait = false;
thread_local std::promise<void> *admission_wait_signal = nullptr;
thread_local bool observe_lock = false;
thread_local pthread_mutex_t *observed_lock = nullptr;
struct DeadlineRace {
    std::mutex mutex;
    std::condition_variable changed;
    bool allow_peer = false, peer_finished = false;
    int64_t deadline_seconds = 0;
};
thread_local DeadlineRace *deadline_race = nullptr;
}  // namespace

void *operator new(std::size_t bytes) {
    if (fail_every_allocation || allocation_budget == 0) {
        allocation_budget = -1;
        throw std::bad_alloc();
    }
    if (allocation_budget > 0) --allocation_budget;
    if (void *p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
extern "C" int __real_pthread_mutex_lock(pthread_mutex_t *);
extern "C" int __wrap_pthread_mutex_lock(pthread_mutex_t *mutex) {
    const int result = __real_pthread_mutex_lock(mutex);
    if (!result && observe_lock && !observed_lock) observed_lock = mutex;
    return result;
}
extern "C" int __real_pthread_cond_timedwait(pthread_cond_t *, pthread_mutex_t *, const timespec *);
extern "C" int __wrap_pthread_cond_timedwait(pthread_cond_t *cv, pthread_mutex_t *mutex, const timespec *end) {
    if (admission_wait_signal) {
        admission_wait_signal->set_value();
        admission_wait_signal = nullptr;
    }
    if (timeout_without_wait) {
        timeout_without_wait = false;
        return ETIMEDOUT;
    }
    auto *race = deadline_race;
    if (!race) return __real_pthread_cond_timedwait(cv, mutex, end);
    deadline_race = nullptr;
    timespec current{};
    clock_gettime(CLOCK_MONOTONIC, &current);
    race->deadline_seconds = end->tv_sec - current.tv_sec;
    pthread_mutex_unlock(mutex);
    {
        std::unique_lock lock(race->mutex);
        race->allow_peer = true;
        race->changed.notify_all();
        race->changed.wait(lock, [&] {
            return race->peer_finished;
        });
    }
    pthread_mutex_lock(mutex);
    return ETIMEDOUT;
}
#endif

namespace {
struct Image {
    WseGraphDescriptor descriptor{};
    WseGroupPlan definition{};
    wse::GroupEndpoint members[4]{};
    WseNodePlan node{};
    WseBlockPlan block[4]{};
    uint32_t group_index = 0;
    explicit Image(uint32_t count = 2, uint32_t device = 0) {
        descriptor.graph.task_count = 1;
        descriptor.nodes_address = reinterpret_cast<uint64_t>(&node);
        descriptor.descriptor_bytes = sizeof(*this);
        descriptor.group_count = 1;
        descriptor.groups_offset = offsetof(Image, definition);
        definition.member_count = count;
        definition.members_offset = offsetof(Image, members);
        node.group_count = 1;
        node.groups_offset = offsetof(Image, group_index);
        node.block_plan_count = count;
        node.block_plans_offset = offsetof(Image, block);
        for (uint32_t i = 0; i < count; ++i) {
            members[i] = {device, i, 0};
            block[i].core_id = i;
            block[i].thread_num = 1;
            block[i].group_count = 1;
        }
    }
};
NativeRunDescriptor identity(uint64_t run, uint32_t rank = 0, uint32_t count = 1) {
    NativeRunDescriptor native{};
    native.run_id = run;
    native.provenance.owner_instance_id[0] = 7;
    native.provenance.group_index = rank;
    native.provenance.group_size = count;
    return native;
}
struct GroupServiceTest : testing::Test {
    std::string directory;
    void SetUp() override {
        std::string name = (std::filesystem::temp_directory_path() / "wse-group-ut-XXXXXX").string();
        ASSERT_NE(mkdtemp(name.data()), nullptr);
        directory = name;
    }
    void TearDown() override {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
};
struct SharedImage {
    WseGraphDescriptor descriptor{};
    WseGroupPlan definition{};
    wse::GroupEndpoint members[4]{};
    WseNodePlan nodes[2]{};
    WseBlockPlan blocks[4]{};
    uint32_t group_index = 0;
    SharedImage() {
        descriptor.graph.task_count = 2;
        descriptor.nodes_address = reinterpret_cast<uint64_t>(nodes);
        descriptor.descriptor_bytes = sizeof(*this);
        descriptor.group_count = 1;
        descriptor.groups_offset = offsetof(SharedImage, definition);
        definition.member_count = 4;
        definition.members_offset = offsetof(SharedImage, members);
        for (uint32_t i = 0; i < 4; ++i) {
            members[i] = {0, i, 0};
            blocks[i].core_id = i;
            blocks[i].thread_num = 1;
            blocks[i].group_count = 1;
        }
        for (uint32_t task = 0; task < 2; ++task) {
            nodes[task].group_count = 1;
            nodes[task].groups_offset = offsetof(SharedImage, group_index);
            nodes[task].block_plan_count = 2;
            nodes[task].block_plans_offset = offsetof(SharedImage, blocks) + 2 * task * sizeof(WseBlockPlan);
        }
    }
};
TEST_F(GroupServiceTest, TasksMayShareOneExplicitGroup) {
    SharedImage image;
    wse::GroupService service(directory, {0}, 4, 0, 4);
    EXPECT_NO_THROW({
        auto run = service.prepare(image.descriptor, identity(1), nullptr);
        run->prepared();
        run->await_ready();
    });
}
TEST_F(GroupServiceTest, SharedTasksCompleteOneBarrierTogether) {
    SharedImage image;
    wse::GroupService service(directory, {0}, 4, 0, 4);
    auto run = service.prepare(image.descriptor, identity(1), nullptr);
    run->prepared();
    run->await_ready();
    auto port = run->port();
    std::vector<std::thread> members;
    std::atomic<uint32_t> contributions{0};
    for (uint32_t core = 0; core < 4; ++core)
        members.emplace_back([&, core] {
            const auto task = core / 2;
            EXPECT_EQ(port.size(port.context, task, 0), 4);
            for (uint32_t round = 1; round <= 3; ++round) {
                ++contributions;
                port.sync(port.context, task, 0, core, 0);
                EXPECT_EQ(contributions.load(), 4 * round);
                port.sync(port.context, task, 0, core, 0);
            }
            port.depart(port.context, task, core, 0);
        });
    for (auto &member : members)
        member.join();
}
TEST_F(GroupServiceTest, DomainGroupSpansTwoTasksOnEachDevice) {
    SharedImage image;
    image.definition.resource = wse::LOCAL_GROUP_COUNT;
    // Both Devices use identical Core/PE coordinates but contribute different ranks.
    for (uint32_t rank = 0; rank < 4; ++rank)
        image.members[rank] = {rank < 2 ? 0u : 3u, rank % 2, 0};
    for (uint32_t task = 0; task < 2; ++task) {
        image.nodes[task].block_plan_count = 1;
        image.nodes[task].block_plans_offset = offsetof(SharedImage, blocks) + task * sizeof(WseBlockPlan);
    }
    wse::GroupService left(directory, {0, 3}, 2, 0, 4), right(directory, {0, 3}, 2, 3, 4);
    auto a = left.prepare(image.descriptor, identity(1, 0, 2), nullptr);
    auto b = right.prepare(image.descriptor, identity(1, 1, 2), nullptr);
    a->prepared();
    b->prepared();
    a->await_ready();
    b->await_ready();
    const auto ports = std::array{a->port(), b->port()};
    std::vector<std::future<void>> peers;
    std::atomic<unsigned> contributions{};
    for (uint32_t rank = 0; rank < 4; ++rank)
        peers.push_back(std::async(std::launch::async, [&, rank] {
            const auto &port = ports[rank / 2];
            const auto task = rank % 2;
            EXPECT_EQ(port.rank(port.context, task, 0, task, 0), rank);
            ++contributions;
            port.sync(port.context, task, 0, task, 0);
            EXPECT_EQ(contributions.load(), 4u);
            port.depart(port.context, task, task, 0);
        }));
    for (auto &peer : peers)
        EXPECT_NO_THROW(peer.get());
}
TEST_F(GroupServiceTest, SharedGroupRejectsTwoTasksOnOneCore) {
    SharedImage image;
    image.blocks[2].core_id = 0;
    image.blocks[2].thread_pes[0] = 1;
    image.members[2] = {0, 0, 1};
    wse::GroupService service(directory, {0}, 4, 0, 4);
    EXPECT_THROW(service.prepare(image.descriptor, identity(1), nullptr), std::invalid_argument);
}
TEST_F(GroupServiceTest, NonmemberDepartureDoesNotReactivateReconfiguredLane) {
    struct Image {
        WseGraphDescriptor descriptor{};
        WseGroupPlan definitions[3]{};
        wse::GroupEndpoint members[3]{{0, 0, 0}, {0, 0, 1}, {0, 1, 0}};
        WseNodePlan nodes[2]{};
        WseBlockPlan blocks[2]{};
        uint32_t indices[3]{0, 1, 2};
        Image() {
            descriptor.graph.task_count = 2;
            descriptor.nodes_address = reinterpret_cast<uint64_t>(nodes);
            descriptor.descriptor_bytes = sizeof(*this);
            descriptor.group_count = 3;
            descriptor.groups_offset = offsetof(Image, definitions);
            for (uint32_t index = 0; index < 3; ++index) {
                definitions[index].id = index == 1 ? 1 : 0;
                definitions[index].resource = definitions[index].id;
                definitions[index].member_count = 1;
                definitions[index].members_offset = offsetof(Image, members) + index * sizeof(wse::GroupEndpoint);
            }
            for (uint32_t task = 0; task < 2; ++task) {
                nodes[task].group_count = task == 0 ? 2 : 1;
                nodes[task].groups_offset = offsetof(Image, indices) + task * 2 * sizeof(uint32_t);
                nodes[task].block_plan_count = 1;
                nodes[task].block_plans_offset = offsetof(Image, blocks) + task * sizeof(WseBlockPlan);
                blocks[task].core_id = task;
                blocks[task].thread_num = task == 0 ? 2 : 1;
                blocks[task].group_count = task == 0 ? 2 : 1;
                blocks[task].thread_pes[1] = 1;
            }
        }
    } image;
    wse::GroupService service(directory, {0}, 2, 0, 4);
    auto run = service.prepare(image.descriptor, identity(1), nullptr);
    run->prepared();
    run->await_ready();
    auto port = run->port();
    port.sync(port.context, 0, 0, 0, 0);
    port.depart(port.context, 0, 0, 0);
    port.sync(port.context, 1, 0, 1, 0);
    // The other lane of task 0 still owns Group 1, but does not belong to its old Group 0.
    port.sync(port.context, 0, 1, 0, 1);
    EXPECT_NO_THROW(port.depart(port.context, 0, 0, 1));
    port.depart(port.context, 1, 1, 0);
}
TEST_F(GroupServiceTest, OrdinaryTopologyDoesNotUseCollectiveMaskLimit) {
    std::vector<int32_t> devices(33);
    std::iota(devices.begin(), devices.end(), 0);
    wse::GroupService service(directory, devices, 1, 0, 4);
    WseGraphDescriptor empty{};
    EXPECT_EQ(service.prepare(empty, identity(1), nullptr), nullptr);
    Image local(1);
    EXPECT_NO_THROW({
        auto run = service.prepare(local.descriptor, identity(2), nullptr);
        run->prepared();
        run->await_ready();
    });
}
TEST_F(GroupServiceTest, RejectsCrossDomainOrUnsubmittedRemoteMembers) {
    for (uint32_t remote : {0u, 4u}) {
        Image image(2, 3);
        image.definition.resource = wse::LOCAL_GROUP_COUNT;
        image.members[1].device_id = remote;
        wse::GroupService service(directory, {0, 3, 4}, 2, 3, 4);
        EXPECT_THROW(service.prepare(image.descriptor, identity(remote + 1), nullptr), std::invalid_argument);
    }
}

TEST_F(GroupServiceTest, DomainGroupWaitsForLatePhysicalPeAndReusesItsId) {
    const std::vector<int32_t> devices{0, 3, 4};
    wse::GroupService left(directory, devices, 3, 0, 4), right(directory, devices, 3, 3, 4);
    wse::GroupService ordinary(directory, devices, 3, 4, 4);
    for (uint64_t iteration = 1; iteration <= 2; ++iteration) {
        Image first(4), second(4);
        for (auto *image : {&first, &second}) {
            image->node.block_plan_count = 1;
            image->block[0].core_id = 2;
            image->block[0].thread_num = 2;
            image->block[0].thread_pes[0] = 2;
            image->definition.resource = wse::LOCAL_GROUP_COUNT;
            image->block[0].thread_pes[1] = 3;
            for (uint32_t rank = 0; rank < 4; ++rank)
                image->members[rank] = {rank < 2 ? 0u : 3u, 2, 2 + rank % 2};
        }
        struct Events {
            std::mutex mutex;
            std::condition_variable changed;
            uint32_t arrivals = 0, releases = 0;
        } events;
        wse::BarrierTracePort trace{
            &events, [](void *context, const wse::BarrierRecord *record, const char *) noexcept {
                if (record->kind != wse::BarrierKind::GROUP || record->epoch != 1) return;
                auto &state = *static_cast<Events *>(context);
                std::lock_guard lock(state.mutex);
                state.arrivals += record->phase == wse::BarrierEventPhase::ARRIVE;
                state.releases += record->phase == wse::BarrierEventPhase::RELEASE;
                state.changed.notify_all();
            }
        };
        std::unique_ptr<wse::GroupRun> a, b, c;
        ASSERT_NO_THROW(a = left.prepare(first.descriptor, identity(iteration, 0, 3), nullptr, &trace));
        ASSERT_NO_THROW(b = right.prepare(second.descriptor, identity(iteration, 1, 3), nullptr, &trace));
        WseGraphDescriptor empty{};
        ASSERT_NO_THROW(c = ordinary.prepare(empty, identity(iteration, 2, 3), nullptr));
        a->prepared();
        b->prepared();
        c->prepared();
        a->await_ready();
        b->await_ready();
        c->await_ready();
        const auto ports = std::array{a->port(), b->port()};
        std::promise<void> release_late;
        auto late = release_late.get_future().share();
        std::vector<std::future<void>> peers;
        for (uint32_t rank = 0; rank < 4; ++rank)
            peers.push_back(std::async(std::launch::async, [&, rank] {
                if (rank == 3) late.wait();
                const auto &port = ports[rank / 2];
                for (uint32_t round = 0; round < 2; ++round)
                    port.sync(port.context, 0, 0, 2, 2 + rank % 2);
            }));
        bool first_three = false;
        {
            std::unique_lock lock(events.mutex);
            first_three = events.changed.wait_for(lock, std::chrono::seconds(3), [&] {
                return events.arrivals == 3;
            });
            EXPECT_EQ(events.releases, 0u);
        }
        release_late.set_value();
        for (auto &peer : peers)
            EXPECT_NO_THROW(peer.get());
        EXPECT_TRUE(first_three);
        EXPECT_EQ(events.arrivals, 4u);
        EXPECT_EQ(events.releases, 4u);
    }
}
TEST_F(GroupServiceTest, MissingRemoteBindingRejectsOrdinaryPeerBeforeLaunchAndAllowsRetry) {
    const std::vector<int32_t> devices{0, 3, 4};
    wse::GroupService left(directory, devices, 2, 0, 4), right(directory, devices, 2, 3, 4);
    wse::GroupService ordinary(directory, devices, 2, 4, 4);
    Image image(2);
    image.node.block_plan_count = 1;
    image.definition.resource = wse::LOCAL_GROUP_COUNT;
    image.members[1] = {3, 0, 0};
    WseGraphDescriptor empty{};
    {
        auto a = left.prepare(image.descriptor, identity(1, 0, 3), nullptr);
        auto b = right.prepare(empty, identity(1, 1, 3), nullptr);
        auto c = ordinary.prepare(empty, identity(1, 2, 3), nullptr);
        a->prepared();
        b->prepared();
        c->prepared();
        EXPECT_THROW(a->await_ready(), std::runtime_error);
        EXPECT_THROW(b->await_ready(), std::runtime_error);
        EXPECT_THROW(c->await_ready(), std::runtime_error);
    }
    auto a = left.prepare(image.descriptor, identity(2, 0, 3), nullptr);
    auto b = right.prepare(image.descriptor, identity(2, 1, 3), nullptr);
    auto c = ordinary.prepare(empty, identity(2, 2, 3), nullptr);
    a->prepared();
    b->prepared();
    c->prepared();
    EXPECT_NO_THROW(a->await_ready());
    EXPECT_NO_THROW(b->await_ready());
    EXPECT_NO_THROW(c->await_ready());
}
TEST_F(GroupServiceTest, OrderedRemoteMembershipMustAgreeBeforeOrdinaryLaunch) {
    const std::vector<int32_t> devices{0, 3, 4};
    wse::GroupService left(directory, devices, 2, 0, 4), right(directory, devices, 2, 3, 4);
    wse::GroupService ordinary(directory, devices, 2, 4, 4);
    Image first(2), second(2);
    for (auto *image : {&first, &second}) {
        image->node.block_plan_count = 1;
        image->definition.resource = wse::LOCAL_GROUP_COUNT;
        image->members[1] = {3, 0, 0};
    }
    std::swap(second.members[0], second.members[1]);
    WseGraphDescriptor empty{};
    auto a = left.prepare(first.descriptor, identity(1, 0, 3), nullptr);
    auto c = ordinary.prepare(empty, identity(1, 2, 3), nullptr);
    a->prepared();
    c->prepared();
    EXPECT_THROW(right.prepare(second.descriptor, identity(1, 1, 3), nullptr), std::invalid_argument);
    EXPECT_THROW(a->await_ready(), std::runtime_error);
    EXPECT_THROW(c->await_ready(), std::runtime_error);
}
TEST_F(GroupServiceTest, NonFourDeviceDomainsAndDisjointIdZeroBindingsAreIndependent) {
    const std::vector<int32_t> devices{0, 2, 3, 5};
    std::vector<std::unique_ptr<wse::GroupService>> services;
    std::vector<std::unique_ptr<wse::GroupRun>> runs;
    for (uint32_t rank = 0; rank < devices.size(); ++rank) {
        const uint32_t device = devices[rank];
        services.push_back(std::make_unique<wse::GroupService>(directory, devices, 2, device, 3));
        Image image(2);
        image.node.block_plan_count = 1;
        const uint32_t first = device / 3 * 3;
        image.members[0] = {first, 0, 0};
        image.definition.resource = wse::LOCAL_GROUP_COUNT;
        image.members[1] = {first + 2, 0, 0};
        runs.push_back(services.back()->prepare(image.descriptor, identity(1, rank, devices.size()), nullptr));
        runs.back()->prepared();
    }
    for (const auto &run : runs)
        EXPECT_NO_THROW(run->await_ready());
    std::vector<std::future<void>> peers;
    for (const auto &run : runs) {
        const auto port = run->port();
        peers.push_back(std::async(std::launch::async, [port] {
            port.sync(port.context, 0, 0, 0, 0);
        }));
    }
    for (auto &peer : peers)
        EXPECT_NO_THROW(peer.get());
}
TEST_F(GroupServiceTest, DisjointDomainGroupsShareIdWithoutSharingFailure) {
    const std::vector<int32_t> devices{0, 1, 2, 3};
    std::vector<std::unique_ptr<wse::GroupService>> services;
    std::vector<std::unique_ptr<wse::GroupRun>> runs;
    for (uint32_t device = 0; device < 4; ++device) {
        services.push_back(std::make_unique<wse::GroupService>(directory, devices, 2, device, 4));
        Image image(2);
        image.node.block_plan_count = 1;
        image.members[0] = {device / 2 * 2, 0, 0};
        image.definition.resource = wse::LOCAL_GROUP_COUNT;
        image.members[1] = {device / 2 * 2 + 1, 0, 0};
        runs.push_back(services.back()->prepare(image.descriptor, identity(device / 2 + 1, device % 2, 2), nullptr));
        runs.back()->prepared();
    }
    for (const auto &run : runs)
        EXPECT_NO_THROW(run->await_ready());
    runs[0]->abort("first independent Group failed");
    const auto left = runs[2]->port(), right = runs[3]->port();
    auto peer = std::async(std::launch::async, [right] {
        right.sync(right.context, 0, 0, 0, 0);
    });
    EXPECT_NO_THROW(left.sync(left.context, 0, 0, 0, 0));
    EXPECT_NO_THROW(peer.get());
    const auto failed = runs[1]->port();
    EXPECT_THROW(failed.sync(failed.context, 0, 0, 0, 0), std::runtime_error);
}
TEST_F(GroupServiceTest, DeadPreparedMemberAbortsOnlyItsGroupAndDoesNotPoisonIdReuse) {
    const std::vector<int32_t> devices{0, 2, 3};
    int ready[2], go[2], arrived[2];
    ASSERT_EQ(pipe(ready), 0);
    ASSERT_EQ(pipe(go), 0);
    ASSERT_EQ(pipe(arrived), 0);
    Image image(2);
    image.node.block_plan_count = 1;
    image.members[0] = {0, 0, 0};
    image.definition.resource = wse::LOCAL_GROUP_COUNT;
    image.members[1] = {3, 0, 0};
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (!child) {
        try {
            wse::GroupService first(directory, devices, 1, 0, 4);
            std::array<int, 2> observation{arrived[1], go[0]};
            wse::BarrierTracePort trace{
                &observation, [](void *context, const wse::BarrierRecord *row, const char *) noexcept {
                    if (row->kind == wse::BarrierKind::GROUP && row->phase == wse::BarrierEventPhase::ARRIVE) {
                        const auto &pipes = *static_cast<std::array<int, 2> *>(context);
                        char token;
                        (void)write(pipes[0], "a", 1);
                        // Keep the arrived PE outside the service mutex until termination.
                        (void)read(pipes[1], &token, 1);
                    }
                }
            };
            auto run = first.prepare(image.descriptor, identity(1, 0, 2), nullptr, &trace);
            run->prepared();
            if (write(ready[1], "r", 1) != 1) _exit(31);
            char token;
            if (read(go[0], &token, 1) != 1) _exit(32);
            run->await_ready();
            const auto port = run->port();
            port.sync(port.context, 0, 0, 0, 0);
            _exit(33);
        } catch (...) {
            _exit(34);
        }
    }
    char token;
    ASSERT_EQ(read(ready[0], &token, 1), 1);
    wse::GroupService peer(directory, devices, 1, 3, 4), independent(directory, devices, 1, 2, 4);
    auto run = peer.prepare(image.descriptor, identity(1, 1, 2), nullptr);
    run->prepared();
    run->await_ready();
    Image separate(1, 2);
    auto other = independent.prepare(separate.descriptor, identity(99), nullptr);
    other->prepared();
    other->await_ready();
    ASSERT_EQ(write(go[1], "g", 1), 1);
    ASSERT_EQ(read(arrived[0], &token, 1), 1);
    ASSERT_EQ(kill(child, SIGKILL), 0);
    siginfo_t info{};
    ASSERT_EQ(waitid(P_PID, child, &info, WEXITED | WNOWAIT), 0);
    ASSERT_EQ(info.si_status, SIGKILL);
    const auto port = run->port(), unrelated = other->port();
    EXPECT_THROW(port.sync(port.context, 0, 0, 0, 0), std::runtime_error);
    EXPECT_NO_THROW(unrelated.sync(unrelated.context, 0, 0, 0, 0));
    run.reset();
    Image retry(1, 3);
    EXPECT_NO_THROW({
        auto fresh = peer.prepare(retry.descriptor, identity(2), nullptr);
        fresh->prepared();
        fresh->await_ready();
        const auto next = fresh->port();
        next.sync(next.context, 0, 0, 0, 0);
    });
    EXPECT_EQ(waitpid(child, nullptr, 0), child);
    for (const auto &pipe : {ready, go, arrived}) {
        close(pipe[0]);
        close(pipe[1]);
    }
}
TEST_F(GroupServiceTest, LocalCoreMembersCompleteRepeatedBarriers) {
    Image image(2, 3);
    wse::GroupService service(directory, {3, 0}, 2, 3, 4);
    auto run = service.prepare(image.descriptor, identity(1), nullptr);
    run->prepared();
    run->await_ready();
    const auto port = run->port();
    std::thread peer([&] {
        for (int i = 0; i < 3; ++i)
            port.sync(port.context, 0, 0, 1, 0);
    });
    for (int i = 0; i < 3; ++i)
        port.sync(port.context, 0, 0, 0, 0);
    peer.join();
}
TEST_F(GroupServiceTest, EachDeviceLeasesIdZeroConcurrentlyAcrossProcesses) {
    int ready[2], go[2];
    ASSERT_EQ(pipe(ready), 0);
    ASSERT_EQ(pipe(go), 0);
    const std::vector<int32_t> devices{0, 1, 2, 3};
    std::vector<pid_t> children;
    for (uint32_t rank = 0; rank < devices.size(); ++rank) {
        const pid_t child = fork();
        ASSERT_GE(child, 0);
        if (!child) {
            bool announced = false;
            try {
                Image image(1, devices[rank]);
                wse::GroupService service(directory, devices, 1, devices[rank], 4);
                auto run = service.prepare(image.descriptor, identity(1, rank, 4), nullptr);
                char state = 'R';
                if (write(ready[1], &state, 1) != 1) _exit(2);
                announced = true;
                if (read(go[0], &state, 1) != 1) _exit(3);
                run->prepared();
                run->await_ready();
                auto port = run->port();
                for (int i = 0; i < 3; ++i)
                    port.sync(port.context, 0, 0, 0, 0);
                run.reset();
                _exit(0);
            } catch (const std::exception &error) {
                if (!announced) {
                    const char state = 'F';
                    (void)write(ready[1], &state, 1);
                }
                std::fprintf(stderr, "%s\n", error.what());
                _exit(1);
            }
        }
        children.push_back(child);
    }
    for (int i = 0; i < 4; ++i) {
        char state;
        ASSERT_EQ(read(ready[0], &state, 1), 1);
        EXPECT_EQ(state, 'R');
    }
    ASSERT_EQ(write(go[1], "GGGG", 4), 4);
    for (auto child : children) {
        int status = 0;
        ASSERT_EQ(waitpid(child, &status, 0), child);
        EXPECT_EQ(status, 0);
    }
    for (auto fd : {ready[0], ready[1], go[0], go[1]})
        close(fd);
}
TEST_F(GroupServiceTest, TraceOpenFailureDoesNotPreventCollective) {
    const auto output = directory + "/not-a-directory";
    std::ofstream(output) << "occupied";
    wse::GroupService service(directory, {0}, 1, 0, 4);
    Image image(1);
    EXPECT_NO_THROW({
        auto run = service.prepare(image.descriptor, identity(1), output.c_str());
        run->prepared();
        run->await_ready();
        const auto port = run->port();
        port.sync(port.context, 0, 0, 0, 0);
    });
}
TEST_F(GroupServiceTest, SharedTracePrefixRetainsBothPhysicalDevices) {
    const auto output = directory + "/records";
    for (uint32_t device : {0u, 1u}) {
        wse::GroupService service(directory, {0, 1}, 1, device, 4);
        Image image(1, device);
        auto run = service.prepare(image.descriptor, identity(1), output.c_str());
        run->prepared();
        run->await_ready();
        auto port = run->port();
        for (int i = 0; i < 3; ++i)
            port.sync(port.context, 0, 0, 0, 0);
    }
    uint32_t files = 0;
    for (const auto &entry : std::filesystem::directory_iterator(output)) {
        std::ifstream input(entry.path());
        const std::string contents{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
        EXPECT_NE(contents.find("\"events\":6"), std::string::npos);
        ++files;
    }
    EXPECT_EQ(files, 2);
}
TEST_F(GroupServiceTest, SameDeviceRejectsConflictingStartupMappings) {
    wse::GroupService left(directory, {0, 1}, 2, 0, 4), different(directory, {0, 2}, 2, 0, 4);
    Image image;
    auto run = left.prepare(image.descriptor, identity(1), nullptr);
    EXPECT_THROW(different.prepare(image.descriptor, identity(1), nullptr), std::invalid_argument);
    run->abort("topology rejected");
}
#if defined(__linux__)
TEST_F(GroupServiceTest, InvalidLatePeerPreventsEveryKernelStart) {
    const std::vector<int32_t> devices{0, 1, 2, 3};
    wse::GroupService first(directory, devices, 1, 0, 4), bad(directory, devices, 1, 2, 4);
    Image valid(1, 0), invalid(1, 2);
    invalid.block[0].thread_pes[0] = 3;
    auto run = first.prepare(valid.descriptor, identity(1, 0, 4), nullptr);
    run->prepared();
    std::atomic<uint32_t> starts{0}, sentinel{0xDEADC0DE};
    std::promise<void> reached;
    auto future = reached.get_future();
    std::thread launcher([&] {
        admission_wait_signal = &reached;
        try {
            run->await_ready();
            ++starts;
            sentinel = 42;
        } catch (const std::exception &) {}
        if (admission_wait_signal) {
            admission_wait_signal = nullptr;
            reached.set_value();
        }
    });
    future.wait();
    EXPECT_THROW(bad.prepare(invalid.descriptor, identity(1, 2, 4), nullptr), std::exception);
    launcher.join();
    EXPECT_EQ(starts.load(), 0);
    EXPECT_EQ(sentinel.load(), 0xDEADC0DE);
}
TEST_F(GroupServiceTest, CancelledAdmissionWakesWaiterAndRetiresLateParticipant) {
    wse::GroupService first(directory, {0, 1}, 1, 0, 4), second(directory, {0, 1}, 1, 1, 4);
    WseGraphDescriptor ordinary{};
    auto run = first.prepare(ordinary, identity(1, 0, 2), nullptr);
    run->prepared();
    int32_t cancel_request = 0;
    std::promise<void> waiting;
    auto reached = waiting.get_future();
    auto launcher = std::async(std::launch::async, [&] {
        admission_wait_signal = &waiting;
        run->await_ready(&cancel_request);
    });
    reached.wait();
    __atomic_store_n(&cancel_request, 1, __ATOMIC_RELEASE);
    EXPECT_THROW(launcher.get(), std::runtime_error);
    EXPECT_THROW(second.prepare(ordinary, identity(1, 1, 2), nullptr), std::runtime_error);
    EXPECT_TRUE(std::filesystem::is_empty(directory));
}
TEST_F(GroupServiceTest, ExitedDeviceReleasesSubmissionWithoutWaitingForWorkerTeardown) {
    wse::GroupService local(directory, {0, 1}, 1, 0, 4);
    auto first = local.begin_submission(identity(1, 0, 2));
    first->prepared();
    const pid_t child = fork();
    ASSERT_GE(child, 0);
    if (child == 0) {
        try {
            wse::GroupService peer(directory, {0, 1}, 1, 1, 4);
            auto admission = peer.begin_submission(identity(1, 1, 2));
            _exit(EXIT_SUCCESS);
        } catch (...) {
            _exit(EXIT_FAILURE);
        }
    }
    // Hold the exited child in the process table until the admission waiter sees
    // it.
    siginfo_t info{};
    ASSERT_EQ(waitid(P_PID, child, &info, WEXITED | WNOWAIT), 0);
    EXPECT_EQ(info.si_status, EXIT_SUCCESS);
    int32_t cancel = 0;
    auto waiter = std::async(std::launch::async, [&] {
        first->await_ready(&cancel);
    });
    EXPECT_EQ(waiter.wait_for(std::chrono::seconds(2)), std::future_status::ready);
    __atomic_store_n(&cancel, 1, __ATOMIC_RELEASE);
    EXPECT_THROW(waiter.get(), std::runtime_error);
    EXPECT_TRUE(std::filesystem::is_empty(directory));
    EXPECT_EQ(waitpid(child, nullptr, 0), child);
}
TEST_F(GroupServiceTest, MixedOrdinaryParticipantsAcknowledgePreparation) {
    wse::GroupService left(directory, {0, 1}, 1, 0, 4), right(directory, {0, 1}, 1, 1, 4);
    Image image(1);
    WseGraphDescriptor ordinary{};
    for (uint64_t id = 1; id <= 4; ++id) {
        auto a = left.prepare(image.descriptor, identity(id, 0, 2), nullptr);
        auto b = right.prepare(ordinary, identity(id, 1, 2), nullptr);
        ASSERT_NE(b, nullptr);
        a->prepared();
        b->prepared();
        a->await_ready();
        b->await_ready();
    }
    uint32_t retained = 0;
    for (const auto &entry : std::filesystem::recursive_directory_iterator(directory))
        retained += entry.path().filename().string().find("invocation-") == 0;
    EXPECT_EQ(retained, 0);
    EXPECT_FALSE(std::filesystem::exists(directory + "/device-1/groups"));
}
TEST_F(GroupServiceTest, FailedParentRejectsLateOrdinaryPeerAfterLeaseReuse) {
    wse::GroupService left(directory, {0, 1}, 1, 0, 4), right(directory, {0, 1}, 1, 1, 4);
    Image image(1);
    WseGraphDescriptor ordinary{};
    auto first = left.prepare(image.descriptor, identity(1, 0, 2), nullptr);
    first->abort("original failure");
    first.reset();
    auto a = left.prepare(image.descriptor, identity(2, 0, 2), nullptr);
    auto b = right.prepare(ordinary, identity(2, 1, 2), nullptr);
    ASSERT_NE(b, nullptr);
    a->prepared();
    b->prepared();
    a->await_ready();
    b->await_ready();
    a.reset();
    b.reset();
    EXPECT_THROW(right.prepare(ordinary, identity(1, 1, 2), nullptr), std::runtime_error);
}
TEST_F(GroupServiceTest, RejectsDuplicateMembersAndUndeclaredGroupBindings) {
    wse::GroupService service(directory, {0}, 2, 0, 4);
    Image duplicate;
    duplicate.members[1] = duplicate.members[0];
    EXPECT_THROW(service.prepare(duplicate.descriptor, identity(1), nullptr), std::invalid_argument);
    Image wrong_region;
    wrong_region.definition.resource = wse::LOCAL_GROUPS_PER_REGION;
    EXPECT_THROW(service.prepare(wrong_region.descriptor, identity(3), nullptr), std::invalid_argument);
    Image undeclared;
    undeclared.block[0].group_count = 3;
    EXPECT_THROW(service.prepare(undeclared.descriptor, identity(2), nullptr), std::invalid_argument);
}
TEST_F(GroupServiceTest, TimeoutRechecksSatisfiedConditionUnderMutex) {
    wse::GroupService service(directory, {0}, 2, 0, 4);
    Image image;
    auto run = service.prepare(image.descriptor, identity(1), nullptr);
    run->prepared();
    run->await_ready();
    DeadlineRace race;
    const auto port = run->port();
    std::thread peer([&] {
        {
            std::unique_lock lock(race.mutex);
            race.changed.wait(lock, [&] {
                return race.allow_peer;
            });
        }
        port.sync(port.context, 0, 0, 1, 0);
        std::lock_guard lock(race.mutex);
        race.peer_finished = true;
        race.changed.notify_all();
    });
    deadline_race = &race;
    EXPECT_NO_THROW(port.sync(port.context, 0, 0, 0, 0));
    peer.join();
    EXPECT_LE(race.deadline_seconds, 15);
    EXPECT_GE(race.deadline_seconds, -60);
}
TEST_F(GroupServiceTest, DepartedMemberCannotSatisfyALaterBarrier) {
    wse::GroupService service(directory, {0}, 2, 0, 4);
    Image image;
    for (bool depart_first : {false, true}) {
        auto run = service.prepare(image.descriptor, identity(depart_first ? 2 : 1), nullptr);
        run->prepared();
        run->await_ready();
        const auto port = run->port();
        std::thread peer([&] {
            port.sync(port.context, 0, 0, 1, 0);
        });
        port.sync(port.context, 0, 0, 0, 0);
        peer.join();
        if (depart_first) port.depart(port.context, 0, 1, 0);
        std::promise<void> waiting;
        auto reached = waiting.get_future();
        auto next = std::async(std::launch::async, [&] {
            if (!depart_first) admission_wait_signal = &waiting;
            port.sync(port.context, 0, 0, 0, 0);
        });
        if (!depart_first) {
            reached.wait();
            port.depart(port.context, 0, 1, 0);
        }
        try {
            next.get();
            FAIL() << "returned from a barrier with a missing member";
        } catch (const std::runtime_error &error) {
            EXPECT_STREQ(
                error.what(), "WSE group member exited before barrier: group=0 epoch=2 task=0 device=0 core=1 pe=0"
            );
        }
    }
}
TEST_F(GroupServiceTest, AbortPublishesFailureWithoutAllocationAndReleasesMutex) {
    wse::GroupService service(directory, {0}, 1, 0, 4);
    Image image(1);
    auto run = service.prepare(image.descriptor, identity(1, 0, 1), nullptr);
    auto port = run->port();
    observe_lock = true;
    observed_lock = nullptr;
    fail_every_allocation = true;
    port.abort(
        port.context, "abort publication must not allocate even for a "
                      "reason longer than the short string buffer"
    );
    fail_every_allocation = false;
    observe_lock = false;
    ASSERT_NE(observed_lock, nullptr);
    const int state = pthread_mutex_trylock(observed_lock);
    // Both outcomes refer to this thread's lock; release it before reporting the
    // regression.
    pthread_mutex_unlock(observed_lock);
    EXPECT_EQ(state, 0);
    EXPECT_THROW(run->prepared(), std::runtime_error);
}
TEST_F(GroupServiceTest, AdmissionAllocationFailureLeavesNoUnownedLease) {
    wse::GroupService service(directory, {0}, 1, 0, 4);
    Image image(1);
    int failures = 0;
    for (int point = 0;; ++point) {
        bool injected = false;
        allocation_budget = point;
        try {
            auto run = service.prepare(image.descriptor, identity(100 + point), nullptr);
            allocation_budget = -1;
            run->prepared();
            run->await_ready();
        } catch (const std::bad_alloc &) {
            allocation_budget = -1;
            injected = true;
            ++failures;
        }
        allocation_budget = -1;
        EXPECT_NO_THROW({
            auto recovery = service.prepare(image.descriptor, identity(10000 + point), nullptr);
            recovery->prepared();
            recovery->await_ready();
        });
        if (!injected) break;
    }
    EXPECT_GT(failures, 0);
}
TEST_F(GroupServiceTest, OrdinarySubmissionSupportsMoreThanThirtyTwoDevices) {
    std::vector<int32_t> devices(33);
    std::iota(devices.begin(), devices.end(), 0);
    std::vector<std::unique_ptr<wse::GroupService>> services;
    std::vector<std::unique_ptr<wse::GroupRun>> runs;
    WseGraphDescriptor ordinary{};
    for (uint32_t i = 0; i < devices.size(); ++i) {
        services.push_back(std::make_unique<wse::GroupService>(directory, devices, 1, i, 4));
        runs.push_back(services.back()->prepare(ordinary, identity(1, i, devices.size()), nullptr));
        ASSERT_NE(runs.back(), nullptr);
    }
    for (auto &run : runs)
        run->prepared();
    for (auto &run : runs)
        EXPECT_NO_THROW(run->await_ready());
}

TEST_F(GroupServiceTest, RepeatedDirectCallsWithZeroDescriptorFieldsKeepSeparateRecordings) {
    wse::GroupService service(directory, {0}, 1, 0, 4);
    Image image(1);
    NativeRunDescriptor direct{};
    for (int i = 0; i < 2; ++i) {
        auto run = service.prepare(image.descriptor, direct, directory.c_str());
        run->prepared();
        run->await_ready();
    }
    size_t recordings = 0;
    for (const auto &entry : std::filesystem::directory_iterator(directory))
        if (entry.path().extension() == ".jsonl") ++recordings;
    EXPECT_EQ(recordings, 2U);
}

TEST_F(GroupServiceTest, UnadmittedDirectCallCannotAbortTheActiveGroup) {
    wse::GroupService service(directory, {0}, 2, 0, 4);
    Image first(1), conflict(2);
    NativeRunDescriptor direct{};
    auto run = service.prepare(first.descriptor, direct, nullptr);
    run->prepared();
    EXPECT_THROW(service.prepare(conflict.descriptor, direct, nullptr), std::runtime_error);
    EXPECT_NO_THROW(run->await_ready());
}

TEST_F(GroupServiceTest, LocalGroupDoesNotRequireAGroupedWorkerSubmission) {
    wse::GroupService service(directory, {0, 1}, 1, 0, 4);
    Image image(1);
    NativeRunDescriptor native{};
    native.run_id = 1;
    EXPECT_NO_THROW({
        auto run = service.prepare(image.descriptor, native, nullptr);
        run->prepared();
        run->await_ready();
    });
}

#endif
}  // namespace
