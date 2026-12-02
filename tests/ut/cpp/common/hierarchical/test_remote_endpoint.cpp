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
#include <cstring>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ring.h"
#include "worker_manager.h"

#define private public
#include "remote_endpoint.h"
#undef private

namespace {

void append_i32(std::vector<uint8_t> &out, int32_t v) {
    uint32_t raw = static_cast<uint32_t>(v);
    for (int i = 0; i < 4; ++i)
        out.push_back(static_cast<uint8_t>((raw >> (8 * i)) & 0xffU));
}

void append_u64(std::vector<uint8_t> &out, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffU));
}

std::vector<uint8_t>
malloc_result(int32_t worker_id, uint64_t buffer_id, uint64_t generation, int32_t address_space, uint64_t nbytes) {
    std::vector<uint8_t> out;
    append_i32(out, worker_id);
    append_u64(out, buffer_id);
    append_u64(out, generation);
    append_i32(out, address_space);
    append_u64(out, nbytes);
    append_u64(out, 0x1000);
    append_u64(out, 0x2000);
    append_u64(out, 0x3000);
    return out;
}

// Accept one connection, giving up once `stop` is set.
//
// A bare blocking accept() cannot be reaped: when a client never connects — the
// case when a transport constructor throws before or during connect — the
// thread parks in accept() forever and stop_and_join() would hang. Polling in
// short slices bounds that. A connection already pending always wins over
// `stop`, because poll() runs before the flag is read, so teardown still reaps
// a connection queued before the stop request.
//
// Returns the accepted fd, or -1 on stop / error / the hard cap.
constexpr int SERVER_POLL_SLICE_MS = 20;
constexpr int SERVER_MAX_SLICES = 500;
constexpr auto SERVER_ACCEPT_TIMEOUT = std::chrono::milliseconds(SERVER_POLL_SLICE_MS * SERVER_MAX_SLICES);

class FakeRemoteTransport : public RemoteL3Transport {
public:
    int32_t next_error_code{0};
    std::string next_error_message;
    std::vector<uint8_t> next_control_result_bytes;
    std::vector<uint8_t> last_frame;
    int progress_polls_before_ready{0};
    remote_l3::ControlName last_control_name{remote_l3::ControlName::PREPARE_CALLABLE};
    remote_l3::RemoteRegistryTarget last_target_registry{remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER};
    CallableKind last_callable_kind{CallableKind::PYTHON_IMPORT};
    int shutdown_calls{0};

    void submit_frame(const std::vector<uint8_t> &frame, std::optional<double> = std::nullopt) override {
        if (shutdown_calls != 0) throw std::runtime_error("FakeRemoteTransport: submit after shutdown");
        last_frame = frame;
    }
    void submit_progress_frame(const std::vector<uint8_t> &frame) override { submit_frame(frame); }
    void shutdown() override { ++shutdown_calls; }

    bool poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) override {
        if (progress_polls_before_ready > 0) {
            --progress_polls_before_ready;
            return false;
        }
        reply = wait_for_reply(frame_type, sequence);
        return true;
    }

    std::vector<uint8_t>
    wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::optional<double> = std::nullopt) override {
        auto submitted = remote_l3::decode_frame(last_frame);
        EXPECT_EQ(submitted.header.sequence, sequence);
        if (submitted.header.frame_type == remote_l3::FrameType::CONTROL) {
            EXPECT_EQ(frame_type, remote_l3::FrameType::CONTROL_REPLY);
            auto control = remote_l3::decode_control(submitted.payload.data(), submitted.payload.size());
            last_control_name = control.control_name;
            if (control.control_name == remote_l3::ControlName::PREPARE_REGISTER_CALLABLE ||
                control.control_name == remote_l3::ControlName::PREPARE_CALLABLE) {
                if (control.command_bytes.size() < 8u) {
                    ADD_FAILURE() << "PREPARE_REGISTER_CALLABLE command is truncated";
                    return {};
                }
                uint32_t raw_target = static_cast<uint32_t>(control.command_bytes[0]) |
                                      (static_cast<uint32_t>(control.command_bytes[1]) << 8) |
                                      (static_cast<uint32_t>(control.command_bytes[2]) << 16) |
                                      (static_cast<uint32_t>(control.command_bytes[3]) << 24);
                uint32_t raw_kind = static_cast<uint32_t>(control.command_bytes[4]) |
                                    (static_cast<uint32_t>(control.command_bytes[5]) << 8) |
                                    (static_cast<uint32_t>(control.command_bytes[6]) << 16) |
                                    (static_cast<uint32_t>(control.command_bytes[7]) << 24);
                last_target_registry = static_cast<remote_l3::RemoteRegistryTarget>(raw_target);
                last_callable_kind = static_cast<CallableKind>(static_cast<int32_t>(raw_kind));
            }
            remote_l3::ControlReplyPayload payload;
            payload.sequence = sequence;
            payload.control_name = control.control_name;
            payload.control_version = control.control_version;
            payload.result_bytes = next_control_result_bytes;
            remote_l3::FrameHeader header;
            header.frame_type = remote_l3::FrameType::CONTROL_REPLY;
            header.session_id = submitted.header.session_id;
            header.worker_id = submitted.header.worker_id;
            header.sequence = sequence;
            return remote_l3::encode_frame(header, remote_l3::encode_control_reply(payload));
        }

        EXPECT_EQ(frame_type, remote_l3::FrameType::COMPLETION);
        auto task = remote_l3::decode_task_payload(submitted.payload.data(), submitted.payload.size());
        EXPECT_EQ(task.callable_digest[0], 0x5A);

        remote_l3::CompletionPayload payload;
        payload.sequence = sequence;
        payload.error_code = next_error_code;
        payload.error_message = next_error_message;
        remote_l3::FrameHeader header;
        header.frame_type = remote_l3::FrameType::COMPLETION;
        header.session_id = submitted.header.session_id;
        header.worker_id = submitted.header.worker_id;
        header.sequence = sequence;
        return remote_l3::encode_frame(header, remote_l3::encode_completion(payload));
    }
};

TaskSlot make_slot(Ring &ring, const TaskArgs &args) {
    AllocResult ar = ring.alloc(0, 0);
    if (ar.slot == INVALID_SLOT) throw std::runtime_error("alloc failed");
    TaskSlotState &s = *ring.slot_state(ar.slot);
    s.reset();
    s.callable.digest.fill(0x5A);
    s.worker_type = WorkerType::NEXT_LEVEL;
    s.task_args = args;
    s.is_group_ = false;
    s.state.store(TaskState::RUNNING);
    return ar.slot;
}

TaskArgs scalar_args() {
    TaskArgs args;
    args.add_scalar(7);
    return args;
}

TaskArgs bare_pointer_args() {
    TaskArgs args;
    Tensor ref{};
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::POSIX_SHM);
    ref.buffer.nbytes = 1;  // a local backing without a remote sidecar -> rejected by the remote endpoint
    ref.buffer.identity.buffer_id = 0x1234;
    ref.ndims = 1;
    ref.shapes[0] = 1;
    ref.strides[0] = 1;
    ref.dtype = DataType::UINT8;
    args.add_tensor(ref, TensorArgType::INPUT);
    return args;
}

TaskArgs sidecar_free_placeholder_args() {
    TaskArgs args;
    Tensor ref{};
    ref.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    ref.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    ref.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
    ref.buffer.identity.buffer_id = 0x1234;
    ref.buffer.identity.generation = 1;
    ref.buffer.nbytes = 1;
    ref.ndims = 1;
    ref.shapes[0] = 1;
    ref.strides[0] = 1;
    ref.dtype = DataType::UINT8;
    args.add_tensor(ref, TensorArgType::INPUT);
    return args;
}

}  // namespace

namespace {

class ScriptedChipTransport final : public RemoteL3Transport {
public:
    std::deque<remote_l3::FrameHeader> sent;
    std::deque<std::vector<uint8_t>> replies;
    void submit_frame(const std::vector<uint8_t> &frame, std::optional<double> = {}) override {
        sent.push_back(remote_l3::decode_frame(frame).header);
    }
    void submit_progress_frame(const std::vector<uint8_t> &frame) override { submit_frame(frame); }
    bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &reply) override {
        if (replies.empty()) return false;
        reply = std::move(replies.front());
        replies.pop_front();
        return true;
    }
    std::vector<uint8_t> wait_for_reply(remote_l3::FrameType, uint64_t, std::optional<double> = {}) override {
        throw std::logic_error("Unexpected synchronous command");
    }
    void shutdown() override {}
};

struct MpiChipFixture {
    Ring ring;
    ScriptedChipTransport *wire = new ScriptedChipTransport();
    RemoteL3Endpoint endpoint;
    explicit MpiChipFixture(unsigned grant) :
        endpoint(0, 8, "test", std::unique_ptr<RemoteL3Transport>(wire), WorkerEndpointKind::REMOTE_L2, grant) {
        ring.init(65536);
    }
    ~MpiChipFixture() { ring.shutdown(); }
    uint64_t submit(RunId run, bool staged = false) {
        auto slot = make_slot(ring, scalar_args());
        ring.slot_state(slot)->run_id = run;
        WorkerDispatch dispatch{};
        dispatch.task_slot = slot;
        dispatch.dispatch_id = static_cast<uint64_t>(run);
        dispatch.prepare_only = staged;
        endpoint.submit_progress(&ring, dispatch);
        return wire->sent.back().sequence;
    }
    WorkerEndpointProgress reply(remote_l3::FrameType type, uint64_t seq, std::vector<uint8_t> payload) {
        wire->replies.push_back(remote_l3::encode_frame({type, 8, 0, seq}, payload));
        WorkerEndpointProgress result{};
        EXPECT_TRUE(endpoint.poll_progress(result));
        return result;
    }
    WorkerEndpointProgress
    progress(uint64_t seq, WorkerProgressKind kind, uint8_t disposition = 0, uint8_t capacity = 0) {
        std::vector<uint8_t> receipt(26);
        receipt[0] = static_cast<uint8_t>(kind);
        receipt[1] = disposition;
        receipt[2] = capacity;
        receipt[10] = receipt[18] = static_cast<uint8_t>(seq);
        return reply(remote_l3::FrameType::TASK_PROGRESS, seq, receipt);
    }
    WorkerEndpointProgress complete(uint64_t seq, const std::string &error = {}) {
        return reply(
            remote_l3::FrameType::COMPLETION, seq,
            remote_l3::encode_completion({seq, static_cast<int>(!error.empty()), error})
        );
    }
};

}  // namespace

TEST(MpiChipProgress, AStagedSuccessorUpgradesItsPreparationAndActivatesOnce) {
    MpiChipFixture chip(2);
    const auto seq = chip.submit(91, true);
    EXPECT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_STAGE);
    EXPECT_EQ(
        chip.progress(seq, WorkerProgressKind::FRAME_STAGED, 1).preparation_disposition,
        WorkerPreparationDisposition::VALIDATED_ONLY
    );
    EXPECT_EQ(
        chip.progress(seq, WorkerProgressKind::FRAME_STAGED, 2).preparation_disposition,
        WorkerPreparationDisposition::NATIVE_PREPARED
    );
    ASSERT_TRUE(chip.endpoint.activate_progress(91));
    ASSERT_TRUE(chip.endpoint.activate_progress(91));
    EXPECT_EQ(chip.wire->sent.size(), 2u);
    EXPECT_EQ(chip.wire->sent.back().sequence, seq);
    EXPECT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_ACTIVATE);
    EXPECT_EQ(chip.progress(seq, WorkerProgressKind::ACCEPTED).kind, WorkerProgressKind::ACCEPTED);
    const auto ended = chip.progress(seq, WorkerProgressKind::ENDED, 0, 2);
    EXPECT_EQ(ended.kind, WorkerProgressKind::ENDED);
    EXPECT_EQ(ended.completion.admissible_run_resource_sets, 2u);
    EXPECT_EQ(chip.complete(seq).completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_FALSE(chip.endpoint.activate_progress(91));
}

TEST(MpiChipProgress, PhysicalEndReusesExecutionCreditAndStrongDeliveryKeepsRunIdentity) {
    MpiChipFixture chip(2);
    const auto first = chip.submit(40);
    const auto second = chip.submit(41);
    EXPECT_THROW(chip.submit(42), std::runtime_error);
    EXPECT_EQ(chip.progress(second, WorkerProgressKind::ACCEPTED).kind, WorkerProgressKind::ACCEPTED);
    EXPECT_EQ(chip.progress(second, WorkerProgressKind::ENDED, 0, 1).kind, WorkerProgressKind::ENDED);
    const auto third = chip.submit(42);
    auto finished = chip.complete(second);
    EXPECT_EQ(finished.dispatch.dispatch_id, 41u);
    std::string first_error(4096, 'a'), third_error(4096, 'c');
    EXPECT_EQ(chip.complete(third, third_error).completion.error_message, third_error);
    EXPECT_EQ(chip.complete(first, first_error).completion.error_message, first_error);
}

TEST(MpiChipProgress, CancellationAddressesOnlyTheLiveSequenceAtEveryGrant) {
    for (unsigned grant : {1u, 3u}) {
        MpiChipFixture chip(grant);
        const auto seq = chip.submit(73);
        chip.endpoint.request_peer_cancel(74);
        EXPECT_EQ(chip.wire->sent.size(), 1u);
        chip.endpoint.request_peer_cancel(73);
        EXPECT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_CANCEL);
        EXPECT_EQ(chip.wire->sent.back().sequence, seq);
        auto result = chip.complete(seq, "cancelled on device");
        EXPECT_EQ(result.completion.outcome, EndpointOutcome::TASK_FAILURE);
        EXPECT_EQ(result.dispatch.dispatch_id, 73u);
        chip.endpoint.request_peer_cancel(73);
        EXPECT_EQ(chip.wire->sent.size(), 2u);
    }
}

TEST(MpiChipProgress, SingleGrantObservesTheLiveRunOnlyOnce) {
    MpiChipFixture chip(1);
    auto seq = chip.submit(51);
    chip.endpoint.request_observation(50);
    EXPECT_EQ(chip.wire->sent.size(), 1u);
    chip.endpoint.request_observation(51);
    ASSERT_EQ(chip.wire->sent.size(), 2u);
    EXPECT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_OBSERVE);
    EXPECT_EQ(chip.wire->sent.back().sequence, seq);
    chip.endpoint.request_observation(51);
    chip.complete(seq);
    chip.endpoint.request_observation(51);
    EXPECT_EQ(chip.wire->sent.size(), 2u);
}

TEST(MpiChipProgress, ObservationDemandSurvivesPublicationAndDefersForAuthorizedSuccessors) {
    MpiChipFixture chip(2);
    chip.endpoint.set_observation_demand([](RunId run) {
        return run == 91;
    });
    chip.endpoint.set_activation_permission([](RunId run) {
        return run == 92;
    });
    chip.endpoint.request_observation(91);
    const auto first = chip.submit(91);
    const auto second = chip.submit(92, true);
    chip.endpoint.progress_observations();
    ASSERT_EQ(chip.wire->sent.size(), 2u);
    chip.progress(second, WorkerProgressKind::FRAME_STAGED, 2);
    ASSERT_TRUE(chip.endpoint.activate_progress(92));
    chip.endpoint.progress_observations();
    ASSERT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_OBSERVE);
    ASSERT_EQ(chip.wire->sent.back().sequence, first);
    auto sent = chip.wire->sent.size();
    chip.endpoint.progress_observations();
    chip.endpoint.request_observation(91);
    EXPECT_EQ(chip.wire->sent.size(), sent);
    chip.complete(first);
    chip.endpoint.request_observation(91);
    EXPECT_EQ(chip.wire->sent.size(), sent);
}

TEST(MpiChipProgress, PolicyInspectionRechecksInstallationsAndRetiredSuccessors) {
    MpiChipFixture chip(3);
    const auto target = chip.submit(110);
    const auto old_successor = chip.submit(111, true);
    bool install = true;
    chip.endpoint.set_activation_permission([&](RunId run) {
        if (install) {
            install = false;
            chip.submit(112, true);
        }
        return run == 111;
    });
    chip.endpoint.request_observation(110);
    EXPECT_EQ(chip.wire->sent.size(), 3u);
    chip.complete(old_successor);
    chip.endpoint.request_observation(110);
    EXPECT_EQ(chip.wire->sent.back().frame_type, remote_l3::FrameType::TASK_OBSERVE);
    EXPECT_EQ(chip.wire->sent.back().sequence, target);
}

TEST(MpiChipProgress, AnUnexpectedReceiptFailsEveryUnresolvedDispatch) {
    MpiChipFixture chip(3);
    const auto first = chip.submit(82);
    const auto second = chip.submit(83);
    chip.submit(84);
    EXPECT_EQ(chip.complete(first).completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_EQ(chip.progress(second, WorkerProgressKind::ENDED).completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    WorkerEndpointProgress remaining{};
    EXPECT_TRUE(chip.endpoint.poll_progress(remaining));
    EXPECT_EQ(remaining.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_FALSE(chip.endpoint.poll_progress(remaining));
}

TEST(RemoteEndpoint, TaskDispatchUsesProgressSubmissionAndPolling) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    dispatch.dispatch_id = 7;
    endpoint.submit_progress(&ring, dispatch);

    WorkerEndpointProgress progress;
    EXPECT_FALSE(endpoint.poll_progress(progress));
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.kind, WorkerProgressKind::COMPLETED);
    EXPECT_EQ(progress.dispatch.dispatch_id, 7u);
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_FALSE(transport->last_frame.empty());
    ring.shutdown();
}

TEST(RemoteEndpoint, ProgressStopReleasesWaitingControl) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    endpoint.submit_progress(&ring, dispatch);

    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    auto control = std::async(std::launch::async, [&] {
        endpoint.control_prepare(digest.data());
    });
    EXPECT_EQ(control.wait_for(std::chrono::milliseconds(50)), std::future_status::timeout);

    endpoint.request_progress_stop();
    ASSERT_EQ(control.wait_for(std::chrono::milliseconds(500)), std::future_status::ready);
    EXPECT_THROW(control.get(), std::runtime_error);
    ring.shutdown();
}

TEST(RemoteEndpoint, IdleProgressStopDefersTransportShutdownUntilLifecycleFrame) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    endpoint.request_progress_stop();
    EXPECT_EQ(transport->shutdown_calls, 0);

    endpoint.shutdown_child();
    ASSERT_FALSE(transport->last_frame.empty());
    EXPECT_EQ(remote_l3::decode_frame(transport->last_frame).header.frame_type, remote_l3::FrameType::SHUTDOWN);
    EXPECT_EQ(transport->shutdown_calls, 1);
}

TEST(RemoteEndpoint, RemoteTaskErrorMapsToTaskFailure) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, scalar_args());

    auto *transport = new FakeRemoteTransport();
    transport->next_error_code = 1;
    transport->next_error_message = "remote orch failed";
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    endpoint.submit_progress(&ring, dispatch);

    WorkerEndpointProgress progress;
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_EQ(progress.completion.error_message, "remote orch failed");
    ring.shutdown();
}

TEST(RemoteEndpoint, ControlPrepareUsesTypedPrepareCallableFrame) {
    for (const auto kind : {WorkerEndpointKind::REMOTE_L3, WorkerEndpointKind::REMOTE_L2}) {
        auto *transport = new FakeRemoteTransport();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), kind);
        std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
        digest.fill(0x7B);

        endpoint.control_prepare(digest.data());

        EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::PREPARE_CALLABLE);
        EXPECT_EQ(
            transport->last_target_registry, kind == WorkerEndpointKind::REMOTE_L2 ?
                                                 remote_l3::RemoteRegistryTarget::REMOTE_CHIP_WORKER :
                                                 remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER
        );
        EXPECT_EQ(
            transport->last_callable_kind,
            kind == WorkerEndpointKind::REMOTE_L2 ? CallableKind::CHIP_CALLABLE : CallableKind::PYTHON_IMPORT
        );
    }
}

TEST(RemoteEndpoint, RemoteRegisterPrepareCarriesRequestedRegistryTarget) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> digest{};
    digest.fill(0x7B);
    std::vector<uint8_t> payload{'x'};

    endpoint.control_remote_prepare_register(
        remote_l3::RemoteRegistryTarget::INNER_L3_WORKER, CallableKind::CHIP_CALLABLE, digest.data(), payload.data(),
        payload.size()
    );

    EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::PREPARE_REGISTER_CALLABLE);
    EXPECT_EQ(transport->last_target_registry, remote_l3::RemoteRegistryTarget::INNER_L3_WORKER);
    EXPECT_EQ(transport->last_callable_kind, CallableKind::CHIP_CALLABLE);
}

TEST(RemoteEndpoint, ChipMemoryQueriesPreserveCountsAndRejectTruncatedReplies) {
    auto transport = std::make_unique<FakeRemoteTransport>();
    auto *peer = transport.get();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
    append_u64(peer->next_control_result_bytes, 1ULL << 35);
    EXPECT_EQ(endpoint.control_committed_device_memory(), 1ULL << 35);
    EXPECT_EQ(peer->last_control_name, remote_l3::ControlName::COMMITTED_DEVICE_MEMORY);
    append_u64(peer->next_control_result_bytes, 1ULL << 36);
    auto info = endpoint.control_device_memory_info();
    EXPECT_EQ(info.free_bytes, 1ULL << 35);
    EXPECT_EQ(info.total_bytes, 1ULL << 36);
    EXPECT_EQ(peer->last_control_name, remote_l3::ControlName::DEVICE_MEMORY_INFO);
    peer->next_control_result_bytes.pop_back();
    EXPECT_THROW(endpoint.control_device_memory_info(), std::runtime_error);
}

TEST(RemoteEndpoint, DfxFlushHonorsLeafScopeBudgetAndReport) {
    auto *peer = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(peer), WorkerEndpointKind::REMOTE_L2);
    auto empty_frame = peer->last_frame;
    EXPECT_THROW(endpoint.control_dfx_flush(0), std::runtime_error);
    EXPECT_EQ(peer->last_frame, empty_frame);
    for (uint64_t field : {1, 2, 3, 4})
        append_u64(peer->next_control_result_bytes, field);
    auto report = endpoint.control_dfx_flush(1);
    EXPECT_EQ(peer->last_control_name, remote_l3::ControlName::DFX_FLUSH);
    EXPECT_EQ(report.session_id, 1u);
    EXPECT_EQ(report.watermark_epoch, 2u);
    EXPECT_EQ(report.published, 3u);
    EXPECT_EQ(report.failed, 4u);
    peer->next_control_result_bytes.pop_back();
    EXPECT_THROW(endpoint.control_dfx_flush(1), std::runtime_error);
    RemoteL3Endpoint l3(0, 77, "fake", std::make_unique<FakeRemoteTransport>());
    EXPECT_THROW(l3.control_dfx_flush(1), std::runtime_error);
}

TEST(RemoteEndpoint, RemoteMallocAcceptsValidOwnerHandle) {
    auto *transport = new FakeRemoteTransport();
    transport->next_control_result_bytes =
        malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_HOST), 64);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    RemoteBufferHandle handle = endpoint.control_remote_malloc(64);

    EXPECT_EQ(handle.worker_id, 3);
    EXPECT_EQ(handle.owner_worker_id, 3);
    EXPECT_EQ(handle.buffer_id, 9u);
    EXPECT_EQ(handle.generation, 2u);
    EXPECT_EQ(handle.import_id, 0u);
    EXPECT_EQ(handle.address_space, RemoteAddressSpace::REMOTE_HOST);
    EXPECT_EQ(handle.nbytes, 64u);
}

TEST(RemoteEndpoint, RemoteMallocRejectsInvalidOwnerHandle) {
    auto expect_reject = [](std::vector<uint8_t> result_bytes, size_t requested_size) {
        auto *transport = new FakeRemoteTransport();
        transport->next_control_result_bytes = std::move(result_bytes);
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
        EXPECT_THROW((void)endpoint.control_remote_malloc(requested_size), std::runtime_error);
    };

    EXPECT_THROW(
        {
            auto *transport = new FakeRemoteTransport();
            RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
            (void)endpoint.control_remote_malloc(0);
        },
        std::invalid_argument
    );
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64), 64);
    expect_reject(malloc_result(3, 0, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_HOST), 64), 64);
    expect_reject(malloc_result(3, 9, 0, static_cast<int32_t>(RemoteAddressSpace::REMOTE_HOST), 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::HOST_INLINE), 64), 64);
    expect_reject(malloc_result(3, 9, 2, 99, 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_HOST), 32), 64);
}

TEST(RemoteEndpoint, UploadAndDownloadUseTheOwnerRangeWithoutOverflow) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 19, "test", std::unique_ptr<RemoteL3Transport>(transport));
    RemoteBufferHandle handle;
    handle.worker_id = 3;
    handle.buffer_id = 4;
    handle.generation = 1;
    handle.nbytes = 64;
    std::array<uint8_t, 65> bytes{};
    for (const auto [offset, size] : {std::pair<size_t, size_t>{0, 64}, {48, 16}, {64, 0}}) {
        EXPECT_NO_THROW(endpoint.control_remote_copy_to(handle, offset, bytes.data(), size));
        transport->next_control_result_bytes.assign(size, 97);
        EXPECT_NO_THROW(endpoint.control_remote_copy_from(bytes.data(), handle, offset, size));
        if (size) EXPECT_EQ(bytes[size - 1], 97);
    }
    for (const auto [offset, size] : {std::pair<size_t, size_t>{0, 65}, {48, 17}, {65, 0}, {UINT64_MAX, 2}}) {
        EXPECT_THROW(endpoint.control_remote_copy_to(handle, offset, bytes.data(), size), std::out_of_range);
        EXPECT_THROW(endpoint.control_remote_copy_from(bytes.data(), handle, offset, size), std::out_of_range);
    }
    transport->next_control_result_bytes.assign(12, 42);
    EXPECT_THROW(endpoint.control_remote_copy_from(bytes.data(), handle, 0, 11), std::runtime_error);
}

TEST(RemoteEndpoint, RemoteBufferControlsRejectOutOfRangeSlices) {
    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    RemoteBufferHandle handle;
    handle.worker_id = 3;
    handle.owner_worker_id = 3;
    handle.buffer_id = 9;
    handle.generation = 2;
    handle.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    handle.nbytes = 64;
    handle.offset = 0;
    std::array<uint8_t, 8> bytes{};

    EXPECT_THROW(endpoint.control_remote_copy_to(handle, 64, bytes.data(), 1), std::out_of_range);
    EXPECT_THROW(endpoint.control_remote_copy_from(bytes.data(), handle, 63, 2), std::out_of_range);
    EXPECT_THROW(
        endpoint.control_remote_export(handle, 64, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "tcp"), std::out_of_range
    );

    handle.offset = 16;
    EXPECT_THROW(
        endpoint.control_remote_export(handle, 48, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "tcp"), std::out_of_range
    );

    handle.offset = 0;
    handle.nbytes = 0;
    EXPECT_THROW(endpoint.control_remote_copy_to(handle, 0, bytes.data(), 1), std::invalid_argument);
}

TEST(RemoteEndpoint, BareHostPointerWithoutSidecarIsRejectedAtSubmission) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, bare_pointer_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    // Encoding happens while publishing, so an unsidecar'd local backing is
    // rejected at submission rather than reported as a completion. Match the
    // message: submit_progress has several other runtime_error paths, and a
    // bare EXPECT_THROW would pass on any of them.
    try {
        endpoint.submit_progress(&ring, dispatch);
        ADD_FAILURE() << "expected the local backing to be rejected";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("local backing"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(transport->last_frame.empty());
    ring.shutdown();
}

TEST(RemoteEndpoint, SidecarFreePlaceholderIsRejectedAtSubmission) {
    Ring ring;
    ring.init(1ULL << 20);
    TaskSlot slot = make_slot(ring, sidecar_free_placeholder_args());

    auto *transport = new FakeRemoteTransport();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    WorkerDispatch dispatch;
    dispatch.task_slot = slot;
    // A REMOTE_SIDECAR placeholder names its backing only through its sidecar, so one submitted
    // without a sidecar names nothing the runner could resolve. Match the message: submit_progress
    // has several other runtime_error paths.
    try {
        endpoint.submit_progress(&ring, dispatch);
        ADD_FAILURE() << "expected the sidecar-free placeholder to be rejected";
    } catch (const std::runtime_error &e) {
        EXPECT_NE(std::string(e.what()).find("without remote sidecar"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(transport->last_frame.empty());
    ring.shutdown();
}

TEST(RemoteEndpoint, TransferRequestReachesTheEncoderBeforeAnyFrameIsSent) {
    for (TensorTransfer transfer : {TensorTransfer::NONE, TensorTransfer::H2D}) {
        SCOPED_TRACE(static_cast<int>(transfer));
        Ring ring;
        ring.init(1ULL << 20);
        TaskArgs args;
        args.add_tensor(sidecar_free_placeholder_args().tensor(0), TensorArgType::INPUT, transfer);
        TaskSlot slot = make_slot(ring, args);
        auto &sidecar = ring.slot_state(slot)->remote_sidecar;
        RemoteTensorSidecar tensor_sidecar;
        tensor_sidecar.present = true;
        tensor_sidecar.desc.address_space = RemoteAddressSpace::HOST_INLINE;
        tensor_sidecar.desc.owner_worker_id = 0;
        tensor_sidecar.desc.nbytes = 1;
        tensor_sidecar.desc.inline_payload_len = 1;
        sidecar.tensors.push_back(tensor_sidecar);
        sidecar.inline_payload.push_back(7);

        auto *transport = new FakeRemoteTransport();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
        WorkerDispatch dispatch;
        dispatch.task_slot = slot;
        ASSERT_NO_THROW(endpoint.submit_progress(&ring, dispatch));
        const auto frame = remote_l3::decode_frame(transport->last_frame);
        const auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        ASSERT_EQ(task.args.transfers.size(), 1u);
        EXPECT_EQ(task.args.transfers[0], transfer);
        WorkerEndpointProgress progress;
        EXPECT_TRUE(endpoint.poll_progress(progress));
        ring.shutdown();
    }
}
