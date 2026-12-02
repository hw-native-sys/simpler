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
#include <exception>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include "mpi_direct_transport.h"
#include "remote_wire.h"
#include "ring.h"
#include "worker_manager.h"

namespace {

constexpr int32_t WORKER_ID = 7;
constexpr int32_t MPI_RANK = 3;
constexpr uint64_t SESSION_ID = 0x1234;
constexpr size_t MAX_FRAME_BYTES = remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES;

std::vector<uint8_t> make_frame(remote_l3::FrameType type, uint64_t sequence, std::vector<uint8_t> payload = {}) {
    remote_l3::FrameHeader header;
    header.frame_type = type;
    header.session_id = SESSION_ID;
    header.worker_id = WORKER_ID;
    header.sequence = sequence;
    return remote_l3::encode_frame(header, payload);
}

std::vector<uint8_t> make_hello() {
    remote_l3::HelloPayload hello;
    hello.process_id = 1234;
    hello.session_id = SESSION_ID;
    hello.worker_id = WORKER_ID;
    hello.protocol_version = remote_l3::PROTOCOL_VERSION;
    hello.comm_profile = "sim";
    hello.ready_state = remote_l3::ReadyState::READY;
    return make_frame(remote_l3::FrameType::HELLO, 0, remote_l3::encode_hello(hello));
}

std::shared_ptr<MpiDirectTransportHub> ready_hub() {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello());
    return hub;
}

TEST(MpiDirectTransportHub, RoutesRawSlr3FramesWithoutEnvelope) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();

    auto task = make_frame(remote_l3::FrameType::TASK, 11, {1, 2, 3});
    transport.submit_frame(task);
    auto outbound = hub->poll_outbound(0.0);
    ASSERT_TRUE(outbound.has_value());
    EXPECT_EQ(outbound->target_rank, MPI_RANK);
    EXPECT_EQ(outbound->tag, MpiDirectTag::COMMAND_REQUEST);
    EXPECT_EQ(outbound->frame, task);
    hub->complete_outbound(outbound->ticket);

    auto completion = make_frame(remote_l3::FrameType::COMPLETION, 11, {4, 5});
    hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, completion);
    EXPECT_EQ(transport.wait_for_reply(remote_l3::FrameType::COMPLETION, 11), completion);
    EXPECT_EQ(hub->pending_frame_bytes(), 0U);
}

TEST(MpiDirectTransportHub, NextLevelAndSubWithLogicalIdZeroHaveDistinctRoutes) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    for (int rank : {1, 2}) {
        const bool sub = rank == 2;
        const int route = sub ? remote_l3::SUB_ROUTE_BIT : 0;
        hub->register_route(route, rank, SESSION_ID, "sim");
        remote_l3::HelloPayload hello;
        hello.process_id = 1234;
        hello.session_id = SESSION_ID;
        hello.worker_id = route;
        hello.protocol_version = remote_l3::PROTOCOL_VERSION;
        hello.comm_profile = "sim";
        hello.ready_state = remote_l3::ReadyState::READY;
        hello.feature_flags = sub ? remote_l3::HELLO_FEATURE_REMOTE_SUB : 0;
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::HELLO;
        header.session_id = SESSION_ID;
        header.worker_id = route;
        hub->deliver(rank, MpiDirectTag::LIFECYCLE, remote_l3::encode_frame(header, remote_l3::encode_hello(hello)));
        MpiDirectTransport transport(hub, route, 1.0, 1.0);
        ASSERT_EQ(transport.expect_hello_ready(false, sub).worker_id, route);
        header.frame_type = remote_l3::FrameType::TASK;
        header.sequence = 1;
        transport.submit_frame(remote_l3::encode_frame(header, {}));
        auto outbound = hub->poll_outbound(0.0);
        ASSERT_TRUE(outbound);
        EXPECT_EQ(outbound->target_rank, rank);
        hub->complete_outbound(outbound->ticket);
    }
}

TEST(MpiDirectTransportHub, RejectsUndersizedBudgetAndDuplicateRoutes) {
    EXPECT_THROW(MpiDirectTransportHub(MAX_FRAME_BYTES - 1), std::invalid_argument);
    auto hub = ready_hub();
    EXPECT_THROW(hub->register_route(WORKER_ID, MPI_RANK + 1, SESSION_ID, "sim"), std::invalid_argument);
    EXPECT_THROW(hub->register_route(WORKER_ID + 1, MPI_RANK, SESSION_ID, "sim"), std::invalid_argument);
}

TEST(MpiDirectTransportHub, CloseWakesOutboundPoll) {
    auto hub = ready_hub();
    auto poller = std::async(std::launch::async, [&] {
        return hub->poll_outbound(5.0);
    });
    EXPECT_EQ(poller.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    hub->close();
    ASSERT_EQ(poller.wait_for(std::chrono::seconds(1)), std::future_status::ready);
    EXPECT_THROW((void)poller.get(), std::runtime_error);
    EXPECT_THROW(hub->poll_outbound(0.0), std::runtime_error);
}

TEST(MpiDirectTransportHub, DetectsMissingHeartbeatDuringIdleSession) {
    auto hub = ready_hub();
    EXPECT_NO_THROW(hub->check_health(30.0));
    EXPECT_THROW(hub->check_health(1e-9), std::runtime_error);
    EXPECT_TRUE(hub->terminal());
    EXPECT_NE(hub->terminal_error().find("HEALTH"), std::string::npos);
}

TEST(MpiDirectTransportHub, SessionSnapshotDistinguishesRouteFailureAndClosure) {
    auto hub = ready_hub();
    auto initial = hub->session_snapshot();
    EXPECT_FALSE(initial.closed);
    EXPECT_TRUE(initial.terminal_error.empty());
    EXPECT_TRUE(initial.unavailable_workers.empty());

    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.shutdown();
    auto cancelled = hub->session_snapshot();
    EXPECT_FALSE(cancelled.closed);
    EXPECT_TRUE(cancelled.terminal_error.empty());
    EXPECT_EQ(cancelled.unavailable_workers, std::vector<int32_t>{WORKER_ID});

    hub->fail("progress failed");
    hub->fail("duplicate failure");
    hub->close();
    auto terminal = hub->session_snapshot();
    EXPECT_TRUE(terminal.closed);
    EXPECT_EQ(terminal.terminal_error, "progress failed");
    EXPECT_EQ(terminal.unavailable_workers, cancelled.unavailable_workers);
}

TEST(MpiDirectTransportHub, HeartbeatStartsAtHelloAndIgnoresCancelledRoutes) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    EXPECT_NO_THROW(hub->check_health(1e-9));
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello());
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();
    hub->deliver(MPI_RANK, MpiDirectTag::HEALTH, make_frame(remote_l3::FrameType::HEALTH, 1));
    EXPECT_NO_THROW(hub->check_health(30.0));
    transport.shutdown();
    EXPECT_NO_THROW(hub->check_health(1e-9));
    EXPECT_FALSE(hub->terminal());
}

TEST(MpiDirectTransport, RejectsHelloProfileAndSessionMismatch) {
    for (bool mismatch_profile : {false, true}) {
        auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
        hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
        remote_l3::HelloPayload hello;
        hello.process_id = 1234;
        hello.session_id = mismatch_profile ? SESSION_ID : SESSION_ID + 1;
        hello.worker_id = WORKER_ID;
        hello.protocol_version = remote_l3::PROTOCOL_VERSION;
        hello.comm_profile = mismatch_profile ? "other" : "sim";
        hello.ready_state = remote_l3::ReadyState::READY;
        hub->deliver(
            MPI_RANK, MpiDirectTag::LIFECYCLE,
            make_frame(remote_l3::FrameType::HELLO, 0, remote_l3::encode_hello(hello))
        );
        MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
        EXPECT_THROW(transport.expect_hello_ready(), std::runtime_error);
    }
}

TEST(MpiDirectTransport, ProgressReplyExpiresAtItsDeadline) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1e-9);
    transport.submit_progress_frame(make_frame(remote_l3::FrameType::TASK, 1));
    hub->deliver(MPI_RANK, MpiDirectTag::HEALTH, make_frame(remote_l3::FrameType::HEALTH, 2));
    EXPECT_NO_THROW(hub->check_health(30.0));
    std::vector<uint8_t> reply;
    EXPECT_THROW(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 1, reply), std::runtime_error);
    EXPECT_TRUE(hub->terminal());
}

TEST(MpiDirectTransport, ProgressApiIsNonBlocking) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();

    auto task = make_frame(remote_l3::FrameType::TASK, 21, {7});
    transport.submit_progress_frame(task);
    EXPECT_THROW(transport.submit_frame(make_frame(remote_l3::FrameType::CONTROL, 22)), std::logic_error);
    EXPECT_THROW(transport.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 22), std::logic_error);
    std::vector<uint8_t> reply;
    EXPECT_FALSE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 21, reply));

    auto completion = make_frame(remote_l3::FrameType::COMPLETION, 21, {8});
    hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, completion);
    ASSERT_TRUE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 21, reply));
    EXPECT_EQ(reply, completion);
}

TEST(MpiDirectTransport, ExpiredCallerReplyBudgetRetiresOnlyTheAddressedRoute) {
    auto hub = ready_hub();
    hub->register_route(WORKER_ID + 1, MPI_RANK + 1, SESSION_ID + 1, "sim");
    MpiDirectTransport first(hub, WORKER_ID, 1.0, 5.0);
    MpiDirectTransport other(hub, WORKER_ID + 1, 1.0, 5.0);
    EXPECT_THROW(first.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 17, 0.0), std::runtime_error);
    auto late = make_frame(remote_l3::FrameType::CONTROL_REPLY, 17);
    EXPECT_NO_THROW(hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, late));
    EXPECT_THROW(first.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 17, 0.0), std::runtime_error);
    remote_l3::FrameHeader header;
    header.session_id = SESSION_ID + 1;
    header.worker_id = WORKER_ID + 1;
    header.frame_type = remote_l3::FrameType::CONTROL_REPLY;
    header.sequence = 18;
    auto reply = remote_l3::encode_frame(header, {});
    hub->deliver(MPI_RANK + 1, MpiDirectTag::COMMAND_REPLY, reply);
    EXPECT_EQ(other.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 18, 0.0), reply);
}

TEST(MpiDirectTransport, ShutdownWakesOnlyItsRouteWaiter) {
    constexpr int32_t OTHER_WORKER_ID = WORKER_ID + 1;
    constexpr int32_t OTHER_MPI_RANK = MPI_RANK + 1;
    constexpr uint64_t OTHER_SESSION_ID = SESSION_ID + 1;
    auto hub = ready_hub();
    hub->register_route(OTHER_WORKER_ID, OTHER_MPI_RANK, OTHER_SESSION_ID, "sim");
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 5.0);
    MpiDirectTransport other(hub, OTHER_WORKER_ID, 1.0, 5.0);

    auto waiter = std::async(std::launch::async, [&] {
        return transport.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 41);
    });
    auto other_waiter = std::async(std::launch::async, [&] {
        return other.wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, 42);
    });
    EXPECT_EQ(waiter.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    EXPECT_EQ(other_waiter.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    transport.shutdown();
    ASSERT_EQ(waiter.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
    EXPECT_THROW((void)waiter.get(), std::runtime_error);
    EXPECT_EQ(other_waiter.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);
    EXPECT_FALSE(hub->terminal());

    EXPECT_NO_THROW(
        hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, make_frame(remote_l3::FrameType::CONTROL_REPLY, 41))
    );

    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::CONTROL_REPLY;
    header.session_id = OTHER_SESSION_ID;
    header.worker_id = OTHER_WORKER_ID;
    header.sequence = 42;
    auto other_reply = remote_l3::encode_frame(header, {});
    hub->deliver(OTHER_MPI_RANK, MpiDirectTag::COMMAND_REPLY, other_reply);
    ASSERT_EQ(other_waiter.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
    EXPECT_EQ(other_waiter.get(), other_reply);

    header.frame_type = remote_l3::FrameType::CONTROL;
    header.sequence = 43;
    other.submit_frame(remote_l3::encode_frame(header, {}));
    auto outbound = hub->poll_outbound(0.0);
    ASSERT_TRUE(outbound.has_value());
    EXPECT_EQ(outbound->target_rank, OTHER_MPI_RANK);
    hub->complete_outbound(outbound->ticket);
}

TEST(MpiDirectTransportHub, RejectsSourceRankMismatchAsTerminal) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    EXPECT_THROW(hub->deliver(MPI_RANK + 1, MpiDirectTag::LIFECYCLE, make_hello()), std::runtime_error);
    EXPECT_TRUE(hub->terminal());
    EXPECT_NE(hub->terminal_error().find("unknown MPI rank"), std::string::npos);
}

TEST(MpiDirectTransportHub, RejectsTagFrameTypeMismatchAsTerminal) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    EXPECT_THROW(hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, make_hello()), std::runtime_error);
    EXPECT_TRUE(hub->terminal());
}

TEST(MpiDirectTransportHub, PendingByteCreditIncludesMpiInFlightSend) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello());
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 2.0);
    transport.expect_hello_ready();
    std::vector<uint8_t> payload(remote_l3::MAX_FRAME_PAYLOAD_BYTES, 0x5a);
    auto first = make_frame(remote_l3::FrameType::TASK, 1, payload);
    auto second = make_frame(remote_l3::FrameType::TASK, 2, payload);

    transport.submit_frame(first);
    auto outbound = hub->poll_outbound(0.0);
    ASSERT_TRUE(outbound.has_value());

    std::atomic<bool> submit_started{false};
    std::atomic<bool> submit_finished{false};
    std::exception_ptr submit_error;
    std::thread submitter([&] {
        submit_started.store(true, std::memory_order_release);
        try {
            transport.submit_frame(second);
            submit_finished.store(true, std::memory_order_release);
        } catch (...) {
            submit_error = std::current_exception();
        }
    });
    while (!submit_started.load(std::memory_order_acquire))
        std::this_thread::yield();
    EXPECT_FALSE(submit_finished.load(std::memory_order_acquire));
    hub->complete_outbound(outbound->ticket);
    submitter.join();
    ASSERT_EQ(submit_error, nullptr);
    EXPECT_TRUE(submit_finished.load(std::memory_order_acquire));
}

TEST(MpiDirectTransportHub, HealthFrameIsOutOfBand) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();
    hub->deliver(MPI_RANK, MpiDirectTag::HEALTH, make_frame(remote_l3::FrameType::HEALTH, 9));

    auto completion = make_frame(remote_l3::FrameType::COMPLETION, 10);
    hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, completion);
    EXPECT_EQ(transport.wait_for_reply(remote_l3::FrameType::COMPLETION, 10), completion);
}

TEST(MpiDirectTransport, WorkerManagerStopSendsLifecycleShutdownAfterProgressStop) {
    auto hub = ready_hub();
    EXPECT_FALSE(hub->all_routes_shutdown());
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 1.0);
    transport->expect_hello_ready();

    Ring ring;
    ring.init(/*heap_bytes=*/0);
    WorkerManager manager;
    manager.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(WORKER_ID, SESSION_ID, "mpi-direct", std::move(transport))
    );
    manager.start(&ring, [](WorkerCompletion) {}, [](WorkerDispatch) {});

    // Worker::close() stops the Scheduler first. Its final progress pass sees
    // the stopped lane before WorkerManager::stop() owns child shutdown.
    manager.stop_workers();
    manager.progress();
    manager.stop();
    EXPECT_TRUE(hub->all_routes_shutdown());

    auto outbound = hub->poll_outbound(0.0);
    ASSERT_TRUE(outbound.has_value());
    EXPECT_EQ(outbound->target_rank, MPI_RANK);
    EXPECT_EQ(outbound->tag, MpiDirectTag::LIFECYCLE);
    auto frame = remote_l3::decode_frame(outbound->frame);
    EXPECT_EQ(frame.header.frame_type, remote_l3::FrameType::SHUTDOWN);
    EXPECT_EQ(frame.header.session_id, SESSION_ID);
    EXPECT_EQ(frame.header.worker_id, WORKER_ID);
    hub->complete_outbound(outbound->ticket);
    ring.shutdown();
}

}  // namespace
