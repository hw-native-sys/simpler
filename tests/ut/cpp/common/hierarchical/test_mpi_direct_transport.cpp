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
#include <exception>
#include <future>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

#include "mpi_direct_transport.h"
#include "remote_wire.h"
#include "ring.h"
#include "worker.h"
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

std::vector<uint8_t> make_hello(uint64_t features = remote_l3::FEATURE_TASK_CANCEL) {
    remote_l3::HelloPayload hello;
    hello.session_id = SESSION_ID;
    hello.worker_id = WORKER_ID;
    hello.protocol_version = remote_l3::PROTOCOL_VERSION;
    hello.feature_flags = features;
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

TEST(MpiDirectTransport, CpuSubWorkerTimeoutDoesNotRetireRun) {
    auto hub = ready_hub();
    hub->enable_scheduler_progress();
    Worker worker(3, 1ULL << 20);
    worker.add_remote_l3_mpi(WORKER_ID, SESSION_ID, "sim", hub, 1.0, 1.0, 0);
    worker.init();

    auto &orch = worker.get_orchestrator();
    const CallableIdentity callable{{1}, CallableKind::PYTHON_SERIALIZED, TargetNamespace::LOCAL_PYTHON};

    // An actual failure reply proves the CPU rank finished the request.
    const RunId failed = orch.begin_run();
    orch.submit_sub(callable, TaskArgs{});
    orch.close_run_submission(failed);
    const auto failed_request = hub->poll_outbound(2.0);
    ASSERT_TRUE(failed_request);
    const uint64_t sequence = remote_l3::decode_frame(failed_request->frame).header.sequence;
    hub->complete_outbound(failed_request->ticket);
    hub->deliver(
        MPI_RANK, MpiDirectTag::COMMAND_REPLY,
        make_frame(
            remote_l3::FrameType::COMPLETION, sequence, remote_l3::encode_completion({sequence, 1, "task failed"})
        )
    );
    EXPECT_THROW(orch.wait_run_for(failed, 2.0), std::runtime_error);
    EXPECT_FALSE(orch.run_cancel_cleanup_failed(failed));
    EXPECT_NO_THROW(orch.release_run(failed));

    // A published task with no completion can still hold outstanding Host uses.
    const RunId timed_out = orch.begin_run();
    orch.submit_sub(callable, TaskArgs{});
    orch.close_run_submission(timed_out);
    const auto pending = hub->poll_outbound(2.0);
    ASSERT_TRUE(pending);
    EXPECT_EQ(remote_l3::decode_frame(pending->frame).header.frame_type, remote_l3::FrameType::TASK);
    hub->complete_outbound(pending->ticket);
    EXPECT_THROW(orch.wait_run_for(timed_out, 2.0), ParentCancelCleanupFailed);
    EXPECT_TRUE(orch.run_cancel_cleanup_failed(timed_out));
    EXPECT_FALSE(orch.run_done(timed_out));
    EXPECT_THROW(orch.release_run(timed_out), std::logic_error);
    EXPECT_THROW(orch.begin_run(), ParentCancelCleanupFailed);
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

TEST(MpiDirectTransportHub, RemoteChipHelloDoesNotEnableTaskCancel) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(remote_l3::HELLO_FEATURE_REMOTE_CHIP));
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready(true);
    transport.request_task_cancel({remote_l3::FrameType::CANCEL_TASK, SESSION_ID, WORKER_ID, 11});
    EXPECT_FALSE(hub->poll_outbound(0.0).has_value());
}

TEST(MpiDirectTransportHub, StagedL3HostArgsRequirePeerSupport) {
    MpiDirectTransport old_peer(ready_hub(), WORKER_ID, 1.0, 1.0);
    EXPECT_THROW(old_peer.expect_hello_ready(false, true), std::runtime_error);

    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(remote_l3::HELLO_FEATURE_L3_HOST_ARGS));
    MpiDirectTransport peer(hub, WORKER_ID, 1.0, 1.0);
    EXPECT_NO_THROW(peer.expect_hello_ready(false, true));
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

TEST(MpiDirectTransport, DelegatedRegionReleaseRetryIgnoresOnlyTheTimedOutReply) {
    auto hub = ready_hub();
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 0.01, true);
    transport->expect_hello_ready();
    RemoteL3Endpoint endpoint(WORKER_ID, SESSION_ID, "mpi", std::move(transport));
    constexpr auto control_name = remote_l3::ControlName::DELEGATED_REGION;
    // The first two words after the version identify the request size and operation.
    std::vector<uint8_t> release{0, 0, 2, 0, 0x54, 0x43, 0x52, 0x44, 48, 0, 0, 0, 2, 0, 0, 0};
    release.resize(72);  // The staging buffer also holds the release reply.
    release[16] = 1;     // Session identity.
    release[24] = 2;     // Transaction identity.
    constexpr std::string_view provider = "L3/L2[7]";
    release[32] = static_cast<uint8_t>(provider.size());
    std::copy(provider.begin(), provider.end(), release.begin() + 40);

    EXPECT_THROW(endpoint.control_remote_domain(control_name, release), std::runtime_error);
    ASSERT_FALSE(hub->terminal());
    auto first = hub->poll_outbound(0.0);
    ASSERT_TRUE(first.has_value());
    hub->complete_outbound(first->ticket);

    remote_l3::ControlReplyPayload reply;
    reply.sequence = 1;
    reply.control_name = control_name;
    reply.result_bytes = {42};
    hub->deliver(
        MPI_RANK, MpiDirectTag::COMMAND_REPLY,
        make_frame(remote_l3::FrameType::CONTROL_REPLY, reply.sequence, remote_l3::encode_control_reply(reply))
    );
    reply.sequence = 2;
    reply.result_bytes = {43};
    hub->deliver(
        MPI_RANK, MpiDirectTag::COMMAND_REPLY,
        make_frame(remote_l3::FrameType::CONTROL_REPLY, reply.sequence, remote_l3::encode_control_reply(reply))
    );
    EXPECT_EQ(endpoint.control_remote_domain(control_name, release), reply.result_bytes);
    EXPECT_FALSE(hub->terminal());

    release[12] = 1;  // An ALLOCATE control has no replay contract.
    EXPECT_THROW(endpoint.control_remote_domain(control_name, release), std::runtime_error);
    EXPECT_TRUE(hub->terminal());
}

TEST(MpiDirectTransport, ExportLeaseCanRetireAfterRetainAndReleaseReplyTimeouts) {
    auto hub = ready_hub();
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 0.01, true);
    transport->expect_hello_ready();
    RemoteL3Endpoint endpoint(WORKER_ID, SESSION_ID, "sim", std::move(transport));
    constexpr auto control_name = remote_l3::ControlName::LEASE_L2_DEVICE_BUFFER;
    // Buffer ID, generation, exact lease token, and retain flag.
    std::vector<uint8_t> request(3 * sizeof(uint64_t) + 1);
    request[0] = request[sizeof(uint64_t)] = 1;
    request[3 * sizeof(uint64_t) - 1] = 0x80;
    request.back() = 1;

    auto complete_outbound = [&](uint64_t sequence) {
        auto outgoing = hub->poll_outbound(0.0);
        ASSERT_TRUE(outgoing.has_value());
        auto frame = remote_l3::decode_frame(outgoing->frame);
        auto control = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
        EXPECT_EQ(frame.header.sequence, sequence);
        EXPECT_EQ(control.control_name, control_name);
        EXPECT_EQ(control.command_bytes, request);
        hub->complete_outbound(outgoing->ticket);
    };
    auto deliver_reply = [&](uint64_t sequence, int32_t error_code) {
        remote_l3::ControlReplyPayload reply;
        reply.sequence = sequence;
        reply.control_name = control_name;
        reply.error_code = error_code;
        if (error_code != 0) reply.error_message = "late release failure";
        hub->deliver(
            MPI_RANK, MpiDirectTag::COMMAND_REPLY,
            make_frame(remote_l3::FrameType::CONTROL_REPLY, sequence, remote_l3::encode_control_reply(reply))
        );
    };

    EXPECT_THROW(endpoint.control_remote_domain(control_name, request), std::runtime_error);
    ASSERT_FALSE(hub->terminal());
    complete_outbound(1);
    deliver_reply(1, 0);

    request.back() = 0;
    EXPECT_THROW(endpoint.control_remote_domain(control_name, request), std::runtime_error);
    ASSERT_FALSE(hub->terminal());
    complete_outbound(2);
    deliver_reply(2, 1);
    deliver_reply(3, 0);

    EXPECT_TRUE(endpoint.control_remote_domain(control_name, request).empty());
    complete_outbound(3);
    EXPECT_FALSE(hub->terminal());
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

TEST(MpiDirectTransport, CancelRetriesAfterOutboundCreditReturns) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 2.0);
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello());
    transport.expect_hello_ready();
    transport.submit_progress_frame(
        make_frame(remote_l3::FrameType::TASK, 21, std::vector<uint8_t>(remote_l3::MAX_FRAME_PAYLOAD_BYTES))
    );
    auto task = hub->poll_outbound(0.0);
    ASSERT_TRUE(task.has_value());
    auto header = remote_l3::decode_frame(make_frame(remote_l3::FrameType::CANCEL_TASK, 21)).header;
    EXPECT_NO_THROW(transport.request_task_cancel(header));
    EXPECT_FALSE(hub->poll_outbound(0.0).has_value());
    hub->complete_outbound(task->ticket);
    std::vector<uint8_t> reply;
    EXPECT_FALSE(transport.poll_progress_reply(remote_l3::FrameType::COMPLETION, 21, reply));
    auto cancel = hub->poll_outbound(0.0);
    ASSERT_TRUE(cancel.has_value());
    EXPECT_EQ(cancel->tag, MpiDirectTag::HEALTH);
    EXPECT_EQ(cancel->frame, remote_l3::encode_frame(header, {}));
    hub->complete_outbound(cancel->ticket);
    EXPECT_EQ(hub->pending_frame_bytes(), 0u);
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
