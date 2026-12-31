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
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <future>
#include <memory>
#include <string_view>
#include <thread>
#include <vector>

#include "mpi_direct_transport.h"
#include "orchestrator.h"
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

std::vector<uint8_t> make_hello(uint64_t features = remote_l3::FEATURE_TASK_CANCEL, int32_t worker_id = WORKER_ID) {
    remote_l3::HelloPayload hello;
    hello.session_id = SESSION_ID;
    hello.worker_id = worker_id;
    hello.feature_flags = features;
    hello.comm_profile = "sim";
    hello.ready_state = remote_l3::ReadyState::READY;
    return remote_l3::encode_frame(
        {remote_l3::FrameType::HELLO, SESSION_ID, worker_id, 0}, remote_l3::encode_hello(hello)
    );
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

TEST(MpiDirectTransportHub, NativeSendReusePreservesPendingBytesAndInFlightFrames) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();
    const auto first = remote_l3::encode_control_frame(
        {remote_l3::FrameType::CONTROL, SESSION_ID, WORKER_ID, 1},
        {remote_l3::ControlName::WRITE_HOST_STAGE, 1, std::vector<uint8_t>(24)}, remote_l3::STAGE_CHUNK_BYTES
    );
    const auto next = make_frame(remote_l3::FrameType::CONTROL, 2, std::vector<uint8_t>((2 << 20) - 1, 34));
    transport.submit_frame(first);
    auto a = hub->poll_outbound(0.0);
    ASSERT_TRUE(a);
    transport.submit_frame(first);
    auto b = hub->poll_outbound(0.0);
    ASSERT_TRUE(b);
    const auto *storage = b->frame.data();
    hub->complete_native_outbound(b->ticket, std::move(b->frame));
    EXPECT_EQ(hub->pending_frame_bytes(), first.size());
    transport.submit_frame(next);
    auto c = hub->poll_outbound(0.0);
    ASSERT_TRUE(c);
    EXPECT_EQ(c->frame.data(), storage);
    EXPECT_EQ(c->frame, next);
    EXPECT_EQ(a->frame, first);
    EXPECT_EQ(hub->pending_frame_bytes(), first.size() + next.size());
    hub->complete_native_outbound(c->ticket, std::move(c->frame));
    hub->complete_native_outbound(a->ticket, std::move(a->frame));
    EXPECT_EQ(hub->pending_frame_bytes(), 0u);
}

TEST(MpiDirectTransportHub, ProgressUploadTransfersStorageOnlyAfterCredit) {
    using namespace remote_l3;
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 10.0);
    transport.submit_frame(make_frame(FrameType::TASK, 1, std::vector<uint8_t>(MAX_FRAME_PAYLOAD_BYTES)));
    auto blocker = hub->poll_outbound(0.0);
    ASSERT_TRUE(blocker);
    auto upload = encode_control_frame(
        {FrameType::CONTROL, SESSION_ID, WORKER_ID, 2}, {ControlName::OPEN_HOST_INOUT, 1, std::vector<uint8_t>(8)},
        2 << 20
    );
    upload.back() = 73;
    const auto snapshot = upload;
    const auto *storage = upload.data();
    EXPECT_FALSE(transport.try_submit_progress_frame(std::move(upload)));
    EXPECT_EQ(upload.data(), storage);
    EXPECT_EQ(upload, snapshot);
    EXPECT_EQ(hub->pending_frame_bytes(), MAX_FRAME_BYTES);
    hub->complete_outbound(blocker->ticket);

    ASSERT_TRUE(transport.try_submit_progress_frame(std::move(upload)));
    auto sent = hub->poll_outbound(0.0);
    ASSERT_TRUE(sent);
    EXPECT_EQ(sent->frame.data(), storage);
    EXPECT_EQ(sent->frame, snapshot);
    EXPECT_EQ(hub->pending_frame_bytes(), snapshot.size());
    EXPECT_EQ(transport.take_stage_buffer().capacity(), 0u);
    hub->complete_native_outbound(sent->ticket, std::move(sent->frame));
    // Re-encoding a shorter masked chunk must clear stale bytes, including the holes.
    auto next = encode_control_frame(
        {FrameType::CONTROL, SESSION_ID, WORKER_ID, 3}, {ControlName::WRITE_HOST_STAGE, 1, std::vector<uint8_t>(24)},
        (2 << 20) - 16, nullptr, transport.take_stage_buffer()
    );
    EXPECT_EQ(next.data(), storage);
    EXPECT_EQ(next.back(), 0);
    EXPECT_EQ(decode_frame_header(next.data(), next.size()).sequence, 3u);
    EXPECT_EQ(transport.take_stage_buffer().capacity(), 0u);
    EXPECT_EQ(hub->pending_frame_bytes(), 0u);
}

TEST(MpiDirectTransportHub, NativeReadbackTransfersOnlyCompletedLargeReplies) {
    auto hub = ready_hub();
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0);
    transport.expect_hello_ready();
    auto deliver = [&](uint64_t seq, std::vector<uint8_t> &frame) {
        transport.submit_progress_frame(make_frame(remote_l3::FrameType::CONTROL, seq));
        auto send = hub->poll_outbound(0.0);
        ASSERT_TRUE(send);
        hub->complete_outbound(send->ticket);
        hub->deliver_native(MPI_RANK, MpiDirectTag::COMMAND_REPLY, frame);
    };
    using Type = remote_l3::FrameType;
    auto first = make_frame(Type::CONTROL_REPLY, 1, std::vector<uint8_t>(2 << 20, 21));
    const auto *storage = first.data();
    deliver(1, first);
    EXPECT_TRUE(first.empty());
    std::vector<uint8_t> result;
    ASSERT_TRUE(transport.poll_progress_reply(Type::CONTROL_REPLY, 1, result));
    EXPECT_EQ(result.data(), storage);
    EXPECT_EQ(result.back(), 21);
    transport.recycle_stage_reply(std::move(result));

    auto ack = make_frame(Type::CONTROL_REPLY, 2, {1});
    const auto *small = ack.data();
    deliver(2, ack);
    EXPECT_EQ(ack.data(), small);
    ASSERT_TRUE(transport.poll_progress_reply(Type::CONTROL_REPLY, 2, result));
    EXPECT_EQ(result, ack);

    auto next = make_frame(Type::CONTROL_REPLY, 3, std::vector<uint8_t>(3 << 20, 42));
    const auto *second = next.data();
    deliver(3, next);
    ASSERT_EQ(next.data(), storage);
    ASSERT_FALSE(next.empty());
    next.back() = 99;
    ASSERT_TRUE(transport.poll_progress_reply(Type::CONTROL_REPLY, 3, result));
    EXPECT_EQ(result.data(), second);
    EXPECT_EQ(result.back(), 42);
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

TEST(MpiDirectTransportHub, DeepPipelineGrantAndReceiptsArePerToken) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", 8);
    constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING;
    hub->deliver(
        MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features | (8ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT))
    );
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0, true);
    transport.expect_hello_ready(true);
    EXPECT_EQ(transport.task_pipeline_depth(), 8U);
    for (uint64_t token = 11; token <= 17; ++token) {
        ASSERT_TRUE(transport.try_submit_staging_frame(make_frame(remote_l3::FrameType::TASK_STAGE, token)));
        hub->deliver(
            MPI_RANK, MpiDirectTag::COMMAND_REPLY, make_frame(remote_l3::FrameType::TASK_STAGE_ACK, token, {1})
        );
    }
    EXPECT_EQ(transport.poll_staging_reply(12), 1);
    EXPECT_EQ(transport.poll_staging_reply(11), 1);
    for (uint64_t token = 13; token <= 17; ++token)
        EXPECT_EQ(transport.poll_staging_reply(token), 1);
    EXPECT_EQ(transport.poll_staging_reply(12), 0);
}

TEST(MpiDirectTransportHub, CopyImportPublishesOnlyWithPacketAndCommandCredit) {
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 0.05, true);
    const auto request = make_frame(remote_l3::FrameType::CONTROL, 1);
    EXPECT_THROW(
        transport.submit_control_import(
            request,
            [] {
                throw std::runtime_error("send failed");
            }
        ),
        std::runtime_error
    );
    EXPECT_FALSE(hub->poll_outbound(0.0));
    transport.submit_frame(
        make_frame(remote_l3::FrameType::TASK, 2, std::vector<uint8_t>(remote_l3::MAX_FRAME_PAYLOAD_BYTES))
    );
    int packets = 0;
    EXPECT_THROW(
        transport.submit_control_import(
            request,
            [&] {
                ++packets;
            }
        ),
        std::runtime_error
    );
    EXPECT_EQ(packets, 0);
}

TEST(MpiDirectTransportHub, FdPacketRequiresCreditAndImportReceipt) {
    using Type = remote_l3::FrameType;
    auto hub = std::make_shared<MpiDirectTransportHub>(MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", 2);
    constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING |
                              remote_l3::HELLO_FEATURE_STAGE_FD | (2ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT);
    hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features));
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0, true);
    transport.expect_hello_ready(true);
    transport.submit_frame(make_frame(Type::TASK, 1, std::vector<uint8_t>(remote_l3::MAX_FRAME_PAYLOAD_BYTES)));
    const auto first = hub->poll_outbound(0.0);
    ASSERT_TRUE(first);
    const auto request = make_frame(Type::TASK_IMPORT_FD, 2);
    int packets = 0;
    EXPECT_FALSE(transport.try_submit_staging_import(request, [&] {
        ++packets;
    }));
    EXPECT_EQ(packets, 0);
    hub->complete_outbound(first->ticket);
    EXPECT_THROW(
        transport.try_submit_staging_import(
            request,
            [] {
                throw std::runtime_error("send failed");
            }
        ),
        std::runtime_error
    );
    EXPECT_FALSE(hub->poll_outbound(0.0));
    ASSERT_TRUE(transport.try_submit_staging_import(request, [&] {
        ++packets;
    }));
    EXPECT_EQ(packets, 1);
    EXPECT_THROW(
        hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, make_frame(Type::TASK_STAGE_ACK, 2, {2})),
        std::runtime_error
    );
}

TEST(MpiDirectTransportHub, StagingReceiptMustMatchOutstandingRequestAndIsBounded) {
    using Type = remote_l3::FrameType;
    for (const auto scenario : {"wrong-token", "wrong-phase", "timeout"}) {
        auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
        hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", 2);
        constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING |
                                  (2ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT);
        hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features));
        MpiDirectTransport transport(hub, WORKER_ID, 1.0, 0.005, true);
        transport.expect_hello_ready(true);
        ASSERT_TRUE(transport.try_submit_staging_frame(make_frame(Type::TASK_CANCEL, 11)));
        if (std::string(scenario) == "timeout") {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            EXPECT_THROW(transport.poll_staging_reply(11), std::runtime_error);
        } else {
            const auto ack = std::string(scenario) == "wrong-token" ? make_frame(Type::TASK_STAGE_ACK, 12, {3}) :
                                                                      make_frame(Type::TASK_STAGE_ACK, 11, {1});
            EXPECT_THROW(hub->deliver(MPI_RANK, MpiDirectTag::COMMAND_REPLY, ack), std::runtime_error);
        }
    }
}

TEST(MpiDirectTransportHub, RejectsUnrequestedOrUnrepresentablePipelineGrant) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    EXPECT_THROW(hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", UINT32_MAX), std::invalid_argument);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim");
    constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING;
    hub->deliver(
        MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features | (5ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT))
    );
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0, true);
    EXPECT_THROW(transport.expect_hello_ready(true), std::runtime_error);
}

TEST(MpiDirectTransportHub, StagingFeatureAndPositiveGrantMustMatchRequest) {
    for (uint32_t limit : {0U, 2U}) {
        for (bool staging : {false, true}) {
            for (uint64_t grant : {0U, 1U, 2U}) {
                if ((limit != 0) == staging && staging == (grant != 0)) continue;
                auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
                hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", limit);
                auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | (grant << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT);
                if (staging) features |= remote_l3::HELLO_FEATURE_TASK_STAGING;
                hub->deliver(MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features));
                MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0, true);
                EXPECT_THROW(transport.expect_hello_ready(true), std::runtime_error);
            }
        }
    }
}

TEST(MpiDirectTransportHub, SingleSlotStillReportsCapacity) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", 1);
    constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING;
    hub->deliver(
        MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features | (4ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT))
    );
    MpiDirectTransport transport(hub, WORKER_ID, 1.0, 1.0, true);
    transport.expect_hello_ready(true);
    EXPECT_EQ(transport.task_pipeline_depth(), 1U);
    EXPECT_TRUE(transport.reports_task_capacity());
    EXPECT_EQ(hub->staging_grant(), 1U);
}

TEST(MpiDirectTransportHub, FoldsControllerAndHeterogeneousExecutorGrants) {
    auto hub = std::make_shared<MpiDirectTransportHub>(2 * MAX_FRAME_BYTES);
    hub->register_route(WORKER_ID, MPI_RANK, SESSION_ID, "sim", 4);
    constexpr auto features = remote_l3::HELLO_FEATURE_REMOTE_CHIP | remote_l3::HELLO_FEATURE_TASK_STAGING;
    hub->deliver(
        MPI_RANK, MpiDirectTag::LIFECYCLE, make_hello(features | (3ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT))
    );
    hub->register_route(WORKER_ID + 1, MPI_RANK + 1, SESSION_ID, "sim", 4);
    hub->deliver(
        MPI_RANK + 1, MpiDirectTag::LIFECYCLE,
        make_hello(features | (8ULL << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT), WORKER_ID + 1)
    );
    MpiDirectTransport first(hub, WORKER_ID, 1.0, 1.0, true);
    MpiDirectTransport second(hub, WORKER_ID + 1, 1.0, 1.0, true);
    first.expect_hello_ready(true);
    second.expect_hello_ready(true);
    EXPECT_EQ(first.task_pipeline_depth(), 3U);
    EXPECT_EQ(second.task_pipeline_depth(), 4U);
    EXPECT_EQ(hub->staging_grant(), 3U);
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

class ShortLeaseWaitTransport : public MpiDirectTransport {
public:
    using MpiDirectTransport::MpiDirectTransport;
    std::optional<std::vector<uint8_t>> wait_for_lease_reply(uint64_t sequence, double) override {
        return MpiDirectTransport::wait_for_lease_reply(sequence, 0.001);
    }
};

auto take_lease_request(const std::shared_ptr<MpiDirectTransportHub> &hub) {
    auto outgoing = hub->poll_outbound(1.0);
    if (!outgoing) throw std::runtime_error("missing lease command");
    auto frame = remote_l3::decode_frame(outgoing->frame);
    hub->complete_outbound(outgoing->ticket);
    EXPECT_EQ(frame.header.frame_type, remote_l3::FrameType::CONTROL);
    return frame;
}

void reply_to_lease(
    const std::shared_ptr<MpiDirectTransportHub> &hub, const remote_l3::FrameHeader &request,
    remote_l3::ControlName command, int32_t code, int rank = MPI_RANK
) {
    remote_l3::ControlReplyPayload reply;
    reply.sequence = request.sequence;
    reply.control_name = command;
    reply.error_code = code;
    hub->deliver(
        rank, MpiDirectTag::COMMAND_REPLY,
        remote_l3::encode_frame(
            {remote_l3::FrameType::CONTROL_REPLY, SESSION_ID, request.worker_id, request.sequence},
            remote_l3::encode_control_reply(reply)
        )
    );
}

TEST(MpiDirectTransport, PublishedCopyTimeoutDoesNotReturnOwnership) {
    auto hub = ready_hub();
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 0.2);
    transport->expect_hello_ready();
    RemoteL3Endpoint endpoint(
        WORKER_ID, SESSION_ID, "direct", std::move(transport), WorkerEndpointKind::REMOTE_L2, false, false, true
    );
    auto lost = std::async(std::launch::async, [&] {
        return endpoint.control_remote_domain(remote_l3::ControlName::COPY_HOST_FD, {});
    });
    auto request = take_lease_request(hub);
    EXPECT_EQ(request.header.worker_id, WORKER_ID);
    // The receiver holds the command but has not finished accessing shared storage.
    EXPECT_THROW((void)lost.get(), HostCopyUnconfirmed);
    // A terminal route rejects a new request before publication.
    try {
        endpoint.control_remote_domain(remote_l3::ControlName::COPY_HOST_FD, {});
        FAIL() << "a terminal route accepted a second copy";
    } catch (const HostCopyUnconfirmed &) {
        FAIL() << "a rejected request acquired shared storage";
    } catch (const std::runtime_error &) {}
}

TEST(MpiDirectTransport, ForwardedRetirementProgressesOnAnotherRouteAndRetriesTheOriginalIdentity) {
    auto hub = ready_hub();
    const int32_t other_id = WORKER_ID + 1;
    hub->register_route(other_id, MPI_RANK + 1, SESSION_ID, "sim");
    hub->deliver(MPI_RANK + 1, MpiDirectTag::LIFECYCLE, make_hello(remote_l3::FEATURE_TASK_CANCEL, other_id));
    WorkerManager manager;
    for (int32_t id : {WORKER_ID, other_id}) {
        auto transport = std::make_unique<ShortLeaseWaitTransport>(hub, id, 1.0, 5.0);
        transport->expect_hello_ready();
        manager.add_next_level_endpoint(
            std::make_unique<RemoteL3Endpoint>(id, SESSION_ID, "direct", std::move(transport))
        );
    }
    Ring ring;
    ring.init(0);
    manager.start(&ring, [](WorkerCompletion) {}, [](WorkerDispatch) {});
    const auto command = remote_l3::ControlName::RETIRE_L3_DEVICE_EXPORT;
    const std::vector<uint8_t> lease{1, 2, 3};
    EXPECT_THROW(manager.control_remote_domain(WORKER_ID, command, lease), DeviceLeaseReplyPending);
    auto pending = take_lease_request(hub);
    TensorMap tensors;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({WORKER_ID, other_id});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tensors, &ring, &scope, &sub, &next, &manager);
    const auto run = orch.begin_run();
    CallableIdentity callable;
    callable.digest.fill(0x5a);
    for (const auto &ids : {std::vector<int32_t>{WORKER_ID, other_id}, std::vector<int32_t>{other_id, WORKER_ID}}) {
        EXPECT_THROW(orch.submit_next_level_group(callable, {{}, {}}, {}, ids), TaskPublicationRefused);
    }
    TaskSlot queued = INVALID_SLOT;
    EXPECT_FALSE(next.try_pop_group(run, queued));
    orch.close_run_submission(run);
    orch.release_run(run);
    EXPECT_THROW(manager.control_remote_domain(other_id, command, lease), DeviceLeaseReplyPending);
    auto other = take_lease_request(hub);
    reply_to_lease(hub, other.header, command, 0, MPI_RANK + 1);
    EXPECT_TRUE(manager.control_remote_domain(other_id, command, lease).empty());
    reply_to_lease(hub, pending.header, command, remote_l3::DEVICE_LEASE_RETRY);
    EXPECT_THROW(manager.control_remote_domain(WORKER_ID, command, lease), DeviceLeaseReplyPending);
    EXPECT_FALSE(hub->poll_outbound(0.0).has_value());
    EXPECT_THROW(manager.control_remote_domain(WORKER_ID, command, lease), DeviceLeaseReplyPending);
    auto retry = take_lease_request(hub);
    EXPECT_GT(retry.header.sequence, pending.header.sequence);
    EXPECT_EQ(retry.payload, pending.payload);
    reply_to_lease(hub, retry.header, command, 0);
    EXPECT_TRUE(manager.control_remote_domain(WORKER_ID, command, lease).empty());
    manager.stop();
    ring.shutdown();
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

TEST(MpiDirectTransport, FreeRemoteBufferReplyTimeoutFailsTheTransport) {
    auto hub = ready_hub();
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 0.01, true);
    transport->expect_hello_ready();
    RemoteL3Endpoint endpoint(WORKER_ID, SESSION_ID, "sim", std::move(transport));
    constexpr auto control_name = remote_l3::ControlName::FREE_REMOTE_BUFFER;
    // Worker ID, buffer ID, and generation in the control payload.
    std::vector<uint8_t> request(sizeof(int32_t) + 2 * sizeof(uint64_t));
    request[0] = WORKER_ID;
    request[sizeof(int32_t)] = request[sizeof(int32_t) + sizeof(uint64_t)] = 1;

    EXPECT_THROW(endpoint.control_remote_domain(control_name, request), std::runtime_error);
    ASSERT_TRUE(hub->terminal());
    EXPECT_NE(hub->terminal_error().find("timed out waiting for inbound frame"), std::string::npos);

    auto outgoing = hub->poll_outbound(0.0);
    ASSERT_TRUE(outgoing.has_value());
    auto frame = remote_l3::decode_frame(outgoing->frame);
    auto control = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
    EXPECT_EQ(control.control_name, control_name);
    EXPECT_EQ(control.command_bytes, request);
    hub->complete_outbound(outgoing->ticket);

    EXPECT_THROW(endpoint.control_remote_domain(control_name, request), std::runtime_error);
    EXPECT_THROW(hub->poll_outbound(0.0), std::runtime_error);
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

TEST(MpiDirectTransport, SubWorkerControlTimesOutWhileTaskOccupiesCommandLane) {
    auto hub = ready_hub();
    auto transport = std::make_unique<MpiDirectTransport>(hub, WORKER_ID, 1.0, 1.0, true);
    transport->expect_hello_ready();
    RemoteL3Endpoint endpoint(WORKER_ID, SESSION_ID, "mpi-direct", std::move(transport), WorkerEndpointKind::MPI_SUB);

    Ring ring;
    ring.init(0);
    const auto slot = ring.alloc();
    endpoint.submit_progress(&ring, {slot.slot, 0, 1});
    const auto outbound = hub->poll_outbound(0.0);
    ASSERT_TRUE(outbound.has_value());
    const auto sequence = remote_l3::decode_frame(outbound->frame).header.sequence;
    hub->complete_outbound(outbound->ticket);

    auto control = std::async(std::launch::async, [&] {
        std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
        endpoint.control_generic(0, nullptr, 0, 0.01, digest.data());
    });
    if (control.wait_for(std::chrono::seconds(1)) != std::future_status::ready) {
        endpoint.request_progress_stop();
        FAIL() << "control must time out before the running task completes";
    }
    try {
        control.get();
        ADD_FAILURE() << "control unexpectedly succeeded";
    } catch (const std::runtime_error &error) {
        EXPECT_NE(std::string(error.what()).find("timed out waiting for the command lane"), std::string::npos);
    }
    EXPECT_FALSE(hub->poll_outbound(0.0).has_value());

    hub->deliver(
        MPI_RANK, MpiDirectTag::COMMAND_REPLY,
        make_frame(remote_l3::FrameType::COMPLETION, sequence, remote_l3::encode_completion({sequence, 0, ""}))
    );
    WorkerEndpointProgress progress;
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    ring.shutdown();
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
