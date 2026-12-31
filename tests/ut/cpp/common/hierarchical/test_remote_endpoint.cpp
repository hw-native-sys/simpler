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

#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <functional>
#include <future>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "orchestrator.h"
#include "ring.h"
#include "scope.h"
#include "tensormap.h"
#include "worker_manager.h"
#include "mpi_direct_transport.h"
#include "remote_endpoint.h"
#include "worker.h"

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

class FakeRemoteTransport : public RemoteL3Transport {
public:
    std::vector<remote_l3::FrameHeader> cancellations;
    void request_task_cancel(const remote_l3::FrameHeader &header) override { cancellations.push_back(header); }
    int32_t next_error_code{0};
    std::string next_error_message;
    std::vector<uint8_t> next_control_result_bytes;
    std::vector<uint8_t> next_host_writeback;
    std::vector<uint8_t> last_frame;
    int readbacks{0};
    int progress_polls_before_ready{0};
    bool zeroed{false};
    bool deferred{false};
    bool supports_deferred_progress() const override { return deferred; }
    remote_l3::ControlName last_control_name{remote_l3::ControlName::PREPARE_CALLABLE};
    remote_l3::RemoteRegistryTarget last_target_registry{remote_l3::RemoteRegistryTarget::REMOTE_TASK_DISPATCHER};
    CallableKind last_callable_kind{CallableKind::PYTHON_IMPORT};
    int shutdown_calls{0};

    void submit_frame(const std::vector<uint8_t> &frame) override {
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

    std::vector<uint8_t> wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double = -1.0) override {
        auto submitted = remote_l3::decode_frame(last_frame);
        EXPECT_EQ(submitted.header.sequence, sequence);
        if (submitted.header.frame_type == remote_l3::FrameType::CONTROL) {
            EXPECT_EQ(frame_type, remote_l3::FrameType::CONTROL_REPLY);
            auto control = remote_l3::decode_control(submitted.payload.data(), submitted.payload.size());
            last_control_name = control.control_name;
            if (last_control_name == remote_l3::ControlName::TAKE_HOST_CHUNK ||
                last_control_name == remote_l3::ControlName::READ_HOST_STAGE)
                ++readbacks;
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
            payload.error_code = next_error_code;
            payload.error_message = next_error_message;
            payload.result_bytes = next_control_result_bytes;
            if (zeroed && last_control_name == remote_l3::ControlName::OPEN_HOST_STAGE)
                payload.result_bytes = {remote_l3::STAGE_ZEROED};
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
        payload.host_writeback = next_host_writeback;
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

TEST(MpiDirectTransport, DefersWithoutCreditAndReservesShutdown) {
    using remote_l3::FrameType;
    const size_t budget = remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES;
    auto hub = std::make_shared<MpiDirectTransportHub>(budget);
    hub->enable_scheduler_progress();
    hub->register_route(0, 1, 17, "sim");
    hub->register_route(1, 2, 17, "sim");
    hub->register_route(2, 3, 17, "sim");
    MpiDirectTransport first(hub, 0, 1.0, 1.0);
    RemoteL3Endpoint endpoint(1, 17, "sim", std::make_unique<MpiDirectTransport>(hub, 1, 1.0, 1.0, true));
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch;
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 7;
    WorkerEndpointProgress progress;
    MpiDirectTransport closing(hub, 2, 1.0, 1.0);
    auto large =
        remote_l3::encode_frame({FrameType::TASK, 17, 0, 1}, std::vector<uint8_t>(remote_l3::MAX_FRAME_PAYLOAD_BYTES));
    const auto shutdown = remote_l3::encode_frame({FrameType::SHUTDOWN, 17, 2, 1}, {});

    ASSERT_TRUE(first.try_submit_progress_frame(std::move(large)));
    const auto first_send = hub->poll_outbound(0.0);
    ASSERT_TRUE(first_send);
    endpoint.submit_progress(&ring, dispatch);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    EXPECT_FALSE(hub->poll_outbound(0.0));

    closing.submit_frame(shutdown);
    const auto lifecycle = hub->poll_outbound(0.0);
    ASSERT_TRUE(lifecycle);
    EXPECT_EQ(lifecycle->tag, MpiDirectTag::LIFECYCLE);
    EXPECT_EQ(lifecycle->frame, shutdown);

    hub->complete_outbound(first_send->ticket);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    const auto second_send = hub->poll_outbound(0.0);
    ASSERT_TRUE(second_send);
    const auto task = remote_l3::decode_frame(second_send->frame);
    EXPECT_EQ(task.header.frame_type, FrameType::TASK);
    EXPECT_EQ(task.header.sequence, 1u);
    const auto payload = remote_l3::decode_task_payload(task.payload.data(), task.payload.size());
    EXPECT_EQ(payload.args.scalars, std::vector<uint64_t>{7});
    EXPECT_FALSE(hub->poll_outbound(0.0));
    hub->complete_outbound(lifecycle->ticket);
    hub->complete_outbound(second_send->ticket);
    EXPECT_EQ(hub->pending_frame_bytes(), 0);
    const auto completion = remote_l3::encode_completion({task.header.sequence, 0, {}});
    hub->deliver(
        2, MpiDirectTag::COMMAND_REPLY,
        remote_l3::encode_frame({FrameType::COMPLETION, 17, 1, task.header.sequence}, completion)
    );
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.dispatch.dispatch_id, 7u);
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    EXPECT_FALSE(endpoint.poll_progress(progress));
    ring.shutdown();
}

}  // namespace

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

Tensor staged_tensor(std::vector<uint8_t> &storage) {
    Tensor ref{};
    ref.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    ref.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    ref.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    ref.buffer.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM);
    ref.buffer.identity.owner_instance_id[0] = 1;
    ref.buffer.identity.buffer_id = 23;
    ref.buffer.identity.generation = 1;
    ref.buffer.nbytes = storage.size();
    ref.buffer.body_len = BACKEND_ADDRESS_BODY_BYTES;
    const uint64_t base = reinterpret_cast<uintptr_t>(storage.data());
    std::memcpy(ref.buffer.body, &base, sizeof(base));
    ref.ndims = 1;
    ref.shapes[0] = static_cast<uint32_t>(storage.size() - 2);
    ref.strides[0] = 1;
    ref.byte_offset = 1;
    ref.dtype = DataType::UINT8;
    return ref;
}

TEST(RemoteEndpoint, SubWorkerCountsOverlappingStorageOnceButEachWritebackSeparately) {
    // Planning only reads metadata. Model large buffers without allocating their payloads.
    std::vector<uint8_t> storage(3);
    for (const uint64_t limit : {uint64_t{remote_l3::MAX_INLINE_PAYLOAD_BYTES}, uint64_t{remote_l3::MAX_STAGE_BYTES}}) {
        auto view = staged_tensor(storage);
        view.buffer.nbytes = 3 * limit / 4;
        view.shapes[0] = static_cast<uint32_t>(view.buffer.nbytes);
        view.byte_offset = 0;
        const auto owner = view.buffer.identity;
        TaskArgs args;
        for (int i = 0; i < 2; ++i) {
            ++view.buffer.identity.buffer_id;
            args.add_tensor(view, TensorArgType::INPUT);
        }
        const bool inline_limit = limit == remote_l3::MAX_INLINE_PAYLOAD_BYTES;
        // Reverse input order. The union fits exactly, although neither mapping contains the other.
        args.set_storage_reference(0, owner, 0, limit / 4, 2 * limit);
        args.set_storage_reference(1, owner, 0, 0, 2 * limit);
        EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), inline_limit ? 0 : limit);
        args.set_storage_reference(0, owner, 0, limit / 4 + 1, 2 * limit);
        if (inline_limit) {
            EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), limit + 1);
        } else {
            EXPECT_THROW(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), std::invalid_argument);
        }
        auto other = owner;
        ++other.owner_instance_id[0];
        args.set_storage_reference(0, other, 0, 0, 2 * limit);
        if (inline_limit) {
            EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), 3 * limit / 2);
        } else {
            EXPECT_THROW(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), std::invalid_argument);
        }
        args.set_storage_reference(0, owner, 0, 0, 2 * limit);
        args.set_tag(0, TensorArgType::INOUT);
        args.set_tag(1, TensorArgType::INOUT);
        if (inline_limit) {
            EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), 3 * limit / 4);
        } else {
            EXPECT_THROW(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), std::invalid_argument);
        }
    }
}

TEST(RemoteEndpoint, MixedGroupUsesOneInlineLimitForExternalHostViews) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerManager manager;
    for (int id : {0, 1}) {
        auto transport = std::make_unique<FakeRemoteTransport>();
        transport->deferred = true;
        manager.add_next_level_endpoint(
            std::make_unique<RemoteL3Endpoint>(
                id, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2, false, false,
                /*local_host=*/id == 1
            )
        );
    }
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    std::vector<uint8_t> storage(1024 * 1024 + 3);
    auto reserved = [&](uint32_t bytes) {
        auto ref = staged_tensor(storage);
        ref.shapes[0] = bytes;
        TaskArgs input;
        input.add_tensor(ref, TensorArgType::INPUT, TensorTransfer::H2D);
        input.add_tensor(ref, TensorArgType::INPUT, TensorTransfer::H2D);
        RemoteTaskArgsSidecar sidecar;
        sidecar.tensors.resize(2);
        // Both members have the same eligible list, but only the second target is local.
        auto result =
            orch.submit_next_level_group({}, {input, input}, {}, {0, 1}, {{0, 1}, {0, 1}}, {sidecar, sidecar});
        return ring.slot_state(result.task_slot)->remote_sidecar_for(0).stage_bytes;
    };
    EXPECT_EQ(reserved(1024 * 1024), 0u);
    EXPECT_EQ(reserved(1024 * 1024 + 1), 2 * (1024 * 1024 + 1u));
    manager.stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, ProgramSnapshotsReserveTheirDispatchLayoutBeforePublication) {
    Ring ring;
    ring.init(8ULL << 20);
    WorkerManager manager;
    for (int id : {0, 1}) {
        auto transport = std::make_unique<FakeRemoteTransport>();
        transport->deferred = true;
        manager.add_next_level_endpoint(
            std::make_unique<RemoteL3Endpoint>(id, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2)
        );
    }
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    constexpr uint32_t extent = 768 << 10;
    std::vector<uint8_t> storage(1 << 20, 17);
    auto tensor = staged_tensor(storage);
    tensor.shapes[0] = extent;
    const ProgramHostInputs host{
        [identity = tensor.buffer.identity](int32_t ring_id) {
            auto heap = identity;
            heap.buffer_id = 1000 + ring_id;
            return heap;
        },
        {}
    };
    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(2);
    for (const auto shift : {0u, 128u << 10}) {
        TaskArgs args;
        tensor.byte_offset = 0;
        args.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::H2D);
        tensor.byte_offset = shift;
        args.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::H2D);
        for (const bool group : {false, true}) {
            const auto result = group ? orch.submit_next_level_group(
                                            {}, {args, args}, {}, {0, 1}, {{0}, {1}}, {sidecar, sidecar}, {}, host
                                        ) :
                                        orch.submit_next_level({}, args, {}, 0, {0}, sidecar, {}, host);
            auto &slot = *ring.slot_state(result.task_slot);
            const auto &plan = slot.remote_sidecar_for(0);
            size_t bytes = 0;
            for (int member = 0; member < (group ? 2 : 1); ++member) {
                const auto actual = remote_l3::plan_host_staging(
                    slot.args(member), slot.remote_sidecar_for(member), false, false, false
                );
                EXPECT_EQ(actual.stage_bytes, shift ? 2 * extent : 0u);
                bytes += actual.stage_bytes;
            }
            EXPECT_EQ(plan.stage_bytes, bytes);
            EXPECT_EQ(plan.prepare_host, bytes != 0);
        }
    }
    manager.stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, PeerPreparationFailureLeavesUnpublishedLaneUsable) {
    Ring ring;
    ring.init(1ULL << 20);
    auto slot = make_slot(ring, scalar_args());
    auto &s = *ring.slot_state(slot);
    s.is_group_ = true;
    s.task_args_list = {scalar_args(), scalar_args()};
    s.remote_sidecars.resize(2);
    s.remote_sidecars[0].prepare_host = true;
    s.pending_host_prepares = 2;
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2
    );
    WorkerEndpointProgress progress;
    endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
    ASSERT_FALSE(endpoint.poll_progress(progress));
    s.group_failed = true;
    ASSERT_FALSE(endpoint.poll_progress(progress));
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_TRUE(transport->last_frame.empty());

    endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    ring.shutdown();
}

TEST(RemoteEndpoint, RejectsNonDeferredGroupPeerBeforePostingStagedTask) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerManager manager;
    auto *l2 = new FakeRemoteTransport();
    auto *l3 = new FakeRemoteTransport();
    l2->deferred = true;
    manager.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            0, 99, "fake", std::unique_ptr<RemoteL3Transport>(l2), WorkerEndpointKind::REMOTE_L2
        )
    );
    manager.add_next_level_endpoint(
        std::make_unique<RemoteL3Endpoint>(
            1, 99, "fake", std::unique_ptr<RemoteL3Transport>(l3), WorkerEndpointKind::REMOTE_L3, true
        )
    );
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
    TaskArgs input;
    input.add_tensor(staged_tensor(storage), TensorArgType::INPUT, TensorTransfer::H2D);
    RemoteTaskArgsSidecar sidecar;
    sidecar.tensors.resize(1);
    try {
        (void)orch.submit_next_level_group({}, {input, scalar_args()}, {}, {0, 1}, {{0}, {1}}, {sidecar, {}});
        ADD_FAILURE() << "expected group admission to reject the non-deferred L3";
    } catch (const std::invalid_argument &e) {
        EXPECT_NE(std::string(e.what()).find("deferred Direct MPI"), std::string::npos) << e.what();
    }
    EXPECT_TRUE(l2->last_frame.empty() && l3->last_frame.empty());
    manager.stop();
    ring.shutdown();
}

#if defined(__linux__)
TEST(RemoteEndpoint, FirstFdReceiptGatesStagingPromotionAndCancellation) {
    using Type = remote_l3::FrameType;
    using Ack = remote_l3::StageAck;
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        int32_t ack{0};
        std::vector<Type> sent;
        bool
        try_submit_staging_import(const std::vector<uint8_t> &frame, const std::function<void()> &send_fd) override {
            send_fd();
            return try_submit_staging_frame(frame);
        }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            auto decoded = remote_l3::decode_frame(frame);
            EXPECT_EQ(decoded.header.sequence, 7U);
            sent.push_back(decoded.header.frame_type);
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            EXPECT_EQ(token, 7U);
            return std::exchange(ack, 0);
        }
    };
    enum class Scenario { PREPARE, CANCEL, REJECT };
    for (const auto scenario : {Scenario::PREPARE, Scenario::CANCEL, Scenario::REJECT}) {
        const bool cancel = scenario == Scenario::CANCEL;
        const bool reject = scenario == Scenario::REJECT;
        int sockets[2];
        ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
        Ring ring;
        ring.init(1ULL << 20);
        auto transport = std::make_unique<Transport>();
        auto *raw = transport.get();
        raw->deferred = true;
        raw->progress_polls_before_ready = cancel ? 0 : 2;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2, false, false, true
        );
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0, 6});
        std::vector<uint8_t> storage(8);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 40;
        auto &sidecar = ring.slot_state(slot)->remote_sidecar;
        sidecar.host_socket = sockets[0];
        sidecar.host_fds = {sockets[0]};
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0, 7, true});
        WorkerEndpointProgress event;
        EXPECT_EQ(endpoint.poll_progress(event), cancel);  // The predecessor may finish first.
        ASSERT_EQ(raw->sent, (std::vector<Type>{Type::TASK_IMPORT_FD}));
        EXPECT_FALSE(endpoint.activate_progress(40));
        if (cancel) endpoint.cancel_staged_progress(40);
        EXPECT_FALSE(endpoint.poll_progress(event));
        raw->ack = static_cast<int32_t>(reject ? Ack::IMPORT_REJECTED : Ack::IMPORTED);
        if (cancel || reject) {
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(event.dispatch.dispatch_id, 7U);
            EXPECT_EQ(raw->sent.size(), 1U);
        } else {
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(raw->sent, (std::vector<Type>{Type::TASK_IMPORT_FD, Type::TASK_STAGE}));
            raw->ack = static_cast<int32_t>(Ack::PREPARED);
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
        }
        std::array<char, 20> key{};
        EXPECT_EQ(recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT), 20);
        EXPECT_EQ(recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT), -1);
        if (cancel) {
            endpoint.control_remote_domain(
                remote_l3::ControlName::RELEASE_HOST_FD, std::vector<uint8_t>(key.begin(), key.end())
            );
            EXPECT_EQ(raw->last_control_name, remote_l3::ControlName::RELEASE_HOST_FD);
        }
        close(sockets[0]);
        close(sockets[1]);
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, HostFdImportRequiresAckAndReusesTheAcceptedIdentity) {
    int sockets[2];
    ASSERT_EQ(socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sockets), 0);
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(8);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
    const auto slot = make_slot(ring, args);
    auto &sidecar = ring.slot_state(slot)->remote_sidecar;
    sidecar.host_socket = sockets[0];
    sidecar.host_fds = {sockets[0]};  // Stand-in descriptor. The fake peer discards ancillary data.
    class PipelineTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            EXPECT_EQ(remote_l3::decode_frame(frame).header.frame_type, remote_l3::FrameType::TASK_STAGE);
            ++attempts;
            return false;  // Keep the frame local until activation.
        }
        int attempts{0};
    };
    auto *transport = new PipelineTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2, false, false, true
    );
    for (int attempt = 0; attempt < 3; ++attempt) {
        EXPECT_EQ(endpoint.group_host_ready(args, sidecar), attempt == 2);
        transport->next_error_code = attempt == 0 ? 1 : 0;
        WorkerDispatch dispatch{slot, 0};
        dispatch.prepare_only = attempt != 0;
        dispatch.dispatch_id = attempt + 1;
        ring.slot_state(slot)->run_id = 40 + attempt;
        endpoint.submit_progress(&ring, dispatch);
        WorkerEndpointProgress progress;
        if (dispatch.prepare_only) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            // Only the third submission can reuse an acknowledged FD before activation.
            EXPECT_EQ(transport->attempts, attempt == 2 ? 1 : 0);
            ASSERT_TRUE(endpoint.activate_progress(40 + attempt));
        }
        ASSERT_FALSE(endpoint.poll_progress(progress));
        std::array<char, 20> key{};
        auto received = recv(sockets[1], key.data(), key.size(), MSG_DONTWAIT);
        if (attempt < 2) {
            EXPECT_EQ(received, 20);
            EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::IMPORT_HOST_FD);
        } else {
            EXPECT_EQ(received, -1);
            EXPECT_EQ(errno, EAGAIN);
        }
        if (!attempt) {
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(remote_l3::decode_frame(transport->last_frame).header.frame_type, remote_l3::FrameType::CONTROL);
            continue;
        }
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        auto frame = remote_l3::decode_frame(transport->last_frame);
        auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        EXPECT_TRUE(task.args.inline_payload.empty());
        EXPECT_TRUE(task.args.remote_desc[0].desc.flags & remote_l3::HOST_FD);
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
    }
    close(sockets[0]);
    close(sockets[1]);
    ring.shutdown();
}
#endif

TEST(RemoteEndpoint, ChipStagingChecksImportedWindowsInOwnerCoordinates) {
    std::vector<uint8_t> first(6), second(6);
    const auto owner = staged_tensor(first).buffer.identity;
    auto window = [](std::vector<uint8_t> &storage, uint64_t id, uint64_t origin) {
        auto view = staged_tensor(storage);
        view.buffer.identity.buffer_id = id;
        view.buffer.backend_kind = static_cast<uint8_t>(BackendKind::FORK_SHM_WINDOW);
        const uint64_t body[] = {reinterpret_cast<uintptr_t>(storage.data()), origin};
        view.buffer.body_len = sizeof(body);
        std::memcpy(view.buffer.body, body, sizeof(body));
        return view;
    };
    TaskArgs args;
    args.add_tensor(window(first, 1, 2), TensorArgType::INPUT, TensorTransfer::H2D);
    args.add_tensor(window(second, 2, 6), TensorArgType::OUTPUT_EXISTING, TensorTransfer::H2D);
    args.set_storage_reference(0, owner, 0, 0, 12);
    args.set_storage_reference(1, owner, 0, 0, 12);
    RemoteTaskArgsSidecar sidecar;
    // Owner ranges [3, 7) and [7, 11) touch. Moving the output left by one byte creates an overlap.
    EXPECT_NO_THROW(remote_l3::plan_host_staging(args, sidecar, false, false, true));
    args.tensor(1).byte_offset = 0;
    EXPECT_THROW(remote_l3::plan_host_staging(args, sidecar, false, false, true), std::invalid_argument);
    args.set_tag(1, TensorArgType::INPUT);
    EXPECT_NO_THROW(remote_l3::plan_host_staging(args, sidecar, false, false, true));
}

TEST(RemoteEndpoint, HbgAllowsAnInputSnapshotBeforeAnOverlappingHostWrite) {
    std::vector<uint8_t> storage(18);
    const auto view = staged_tensor(storage);
    for (bool reverse : {false, true}) {
        TaskArgs args;
        const auto input = reverse ? 1 : 0;
        args.add_tensor(
            view, reverse ? TensorArgType::OUTPUT_EXISTING : TensorArgType::INPUT,
            reverse ? TensorTransfer::NONE : TensorTransfer::H2D
        );
        args.add_tensor(
            view, reverse ? TensorArgType::INPUT : TensorArgType::OUTPUT_EXISTING,
            reverse ? TensorTransfer::H2D : TensorTransfer::NONE
        );
        ASSERT_NO_THROW(validate_write_overlaps({args}));
        RemoteTaskArgsSidecar sidecar;
        EXPECT_EQ(remote_l3::plan_host_staging(args, sidecar, false, true, true).ranges.size(), 2u);
        EXPECT_THROW(remote_l3::plan_host_staging(args, sidecar, false, false, true), std::invalid_argument);
        args.set_tag(input, TensorArgType::OUTPUT_EXISTING);
        EXPECT_THROW(validate_write_overlaps({args}), std::invalid_argument);
        EXPECT_THROW(remote_l3::plan_host_staging(args, sidecar, false, true, true), std::invalid_argument);
    }
}

TEST(RemoteEndpoint, RefusedOpenRetiresOnlyAdoptedTokens) {
    using Name = remote_l3::ControlName;
    for (int status : {remote_l3::OPEN_NOT_ADOPTED, remote_l3::OPEN_ADOPTED, 1}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::INPUT, TensorTransfer::H2D);
        auto slot = make_slot(ring, args);
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        transport->next_error_code = status;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        if (status == 1) {
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, storage.size() - 2);
            EXPECT_EQ(transport->shutdown_calls, 1);
        } else {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            transport->next_error_code = 0;
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(
                transport->last_control_name,
                status == remote_l3::OPEN_ADOPTED ? Name::CLOSE_HOST_STAGE : Name::OPEN_HOST_STAGE
            );
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, 0u);
            EXPECT_EQ(transport->shutdown_calls, 0);
            endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        }
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, StridedHostControlCopiesOnlyElementsAcrossChunkBoundary) {
    using Name = remote_l3::ControlName;
    for (const size_t bytes : {size_t{7}, remote_l3::STAGE_CHUNK_BYTES + 3}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(bytes + 2, 21);
        auto tensor = staged_tensor(storage);
        tensor.shapes[0] = (bytes + 1) / 2;
        tensor.strides[0] = 2;
        TaskArgs args;
        args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE, /*no_dep=*/true);
        auto slot = make_slot(ring, args);
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::REMOTE_L2, false, true
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        if (bytes > remote_l3::STAGE_CHUNK_BYTES) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            for (auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{3}}) {
                // Highly fragmented views prepare their mask off the progress thread.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                do {
                    ASSERT_LT(std::chrono::steady_clock::now(), deadline);
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                } while (transport->last_control_name == Name::OPEN_HOST_STAGE);
                ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                const auto frame = remote_l3::decode_frame(transport->last_frame);
                auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
                ASSERT_EQ(upload.command_bytes.size(), 24 + n);
                EXPECT_EQ(upload.command_bytes[24], 21);
                EXPECT_EQ(upload.command_bytes[25], 0);
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_FALSE(endpoint.poll_progress(progress));
            for (auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{3}}) {
                transport->next_control_result_bytes.assign(n, 42);
                ASSERT_FALSE(endpoint.poll_progress(progress));
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));
            transport->next_control_result_bytes.clear();
        } else {
            auto frame = remote_l3::decode_frame(transport->last_frame);
            auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
            EXPECT_EQ(task.args.inline_payload, (std::vector<uint8_t>{21, 0, 21, 0, 21, 0, 21}));
            transport->next_host_writeback.assign(bytes, 42);
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        auto expected = std::vector<uint8_t>(bytes + 2, 21);
        for (size_t i = 1; i <= bytes; i += 2)
            expected.at(i) = 42;
        EXPECT_EQ(storage, expected);
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, SubWorkerRegistrationRejectsMixedTransportsInEitherOrder) {
    auto mpi = [](int32_t id) {
        return std::make_unique<RemoteL3Endpoint>(
            id, 99, "fake", std::make_unique<FakeRemoteTransport>(), WorkerEndpointKind::MPI_SUB
        );
    };
    std::vector<char> mailbox(mailbox_size(1));
    WorkerManager local;
    local.add_sub(mailbox.data(), mailbox.size());
    EXPECT_THROW(local.add_sub_endpoint(mpi(1)), std::invalid_argument);

    WorkerManager remote;
    remote.add_sub_endpoint(mpi(0));
    EXPECT_THROW(remote.add_sub(mailbox.data(), mailbox.size()), std::invalid_argument);
    EXPECT_THROW(
        remote.add_sub_endpoint(std::make_unique<LocalMailboxEndpoint>(1, mailbox.data(), mailbox.size())),
        std::invalid_argument
    );
    remote.add_sub_endpoint(mpi(1));
}

TEST(RemoteEndpoint, SubWorkerStagesOnEitherInlineLimitAndBoundsTheArena) {
    std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 1);
    auto tensor = staged_tensor(storage);
    TaskArgs args;
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), 0u);
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, {}, false), remote_l3::MAX_INLINE_PAYLOAD_BYTES);

    tensor.buffer.nbytes = remote_l3::MAX_STAGE_BYTES + 1;
    tensor.byte_offset = remote_l3::MAX_STAGE_BYTES;
    tensor.shapes[0] = 1;
    TaskArgs oversized;
    oversized.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::NONE);
    EXPECT_THROW(RemoteL3Endpoint::sub_host_staging_bytes(oversized, {}, false), std::invalid_argument);
}

struct RemoteEndpointTestPeer {
    static void wait_for_masks(RemoteL3Endpoint &endpoint) {
        auto &future = endpoint.pending_task_.stage.preparation;
        if (future.valid()) future.wait();
    }

    // Hold private mapping I/O until the test releases its completion.
    static bool hold_io(RemoteL3Endpoint &endpoint, std::future<void> done) {
        auto &mapping = endpoint.pending_task_.stage.views.at(0).mapping;
        if (!mapping || mapping->io.valid()) return false;
        mapping->closing = true;
        mapping->io = std::move(done);
        return true;
    }
};

void check_reused_subworker_image(size_t size) {
    Ring ring;
    ring.init(1ULL << 20);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    std::vector<uint8_t> storage(size + 2, 17);
    for (bool sparse : {false, true}) {
        auto tensor = staged_tensor(storage);
        if (sparse) {
            tensor.shapes[0] = (size + 1) / 2;
            tensor.strides[0] = 2;
            std::fill(storage.begin(), storage.end(), 34);
        }
        TaskArgs args;
        args.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::NONE);
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
        RemoteEndpointTestPeer::wait_for_masks(endpoint);
        for (size_t offset = 0; offset < size; offset += remote_l3::STAGE_CHUNK_BYTES) {
            const auto n = std::min(size - offset, remote_l3::STAGE_CHUNK_BYTES);
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, remote_l3::ControlName::WRITE_HOST_STAGE);
            auto frame = remote_l3::decode_frame(transport->last_frame);
            auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
            ASSERT_EQ(upload.command_bytes.size(), 24 + n);
            // A sparse gather must clear the gaps even after a failed dense upload.
            for (size_t i = 0; i + 1 < n; i += 2u << 20) {
                EXPECT_EQ(upload.command_bytes[24 + i], sparse ? 34 : 17);
                EXPECT_EQ(upload.command_bytes[25 + i], sparse ? 0 : 17);
            }
            EXPECT_EQ(upload.command_bytes.back(), sparse ? (n % 2 ? 34 : 0) : 17);
        }
        ASSERT_FALSE(endpoint.poll_progress(progress));  // end upload
        transport->next_error_code = sparse ? 0 : 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
        transport->next_error_code = 0;
        if (sparse) ASSERT_FALSE(endpoint.poll_progress(progress));  // no download
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, sparse ? EndpointOutcome::SUCCESS : EndpointOutcome::TASK_FAILURE);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, ReusedSubWorkerImageDoesNotExposeGapsAfterFailure) {
    check_reused_subworker_image((2u << 20) + 1);
    check_reused_subworker_image(2 * remote_l3::STAGE_CHUNK_BYTES + 3);
}

TEST(RemoteEndpoint, AdjacentSubViewsTransferOnlyInTheirDeclaredDirection) {
    using Name = remote_l3::ControlName;
    Ring ring;
    ring.init(1ULL << 20);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    transport->zeroed = true;
    constexpr size_t large = 2 * remote_l3::MAX_INLINE_PAYLOAD_BYTES;
    for (bool input_first : {false, true}) {
        std::vector<uint8_t> storage(large + 10, 13);
        auto tensor = staged_tensor(storage);
        TaskArgs args;
        tensor.shapes[0] = large;
        args.add_tensor(
            tensor, input_first ? TensorArgType::INPUT : TensorArgType::OUTPUT_EXISTING, TensorTransfer::NONE
        );
        tensor.byte_offset += large;
        tensor.shapes[0] = 8;
        args.add_tensor(
            tensor, input_first ? TensorArgType::OUTPUT_EXISTING : TensorArgType::INPUT, TensorTransfer::NONE
        );
        const size_t up = input_first ? large : 8;
        const size_t down = input_first ? 8 : large;
        WorkerEndpointProgress event;
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
        auto check = [&](Name name, size_t offset, size_t size) {
            ASSERT_FALSE(endpoint.poll_progress(event));
            const auto frame = remote_l3::decode_frame(transport->last_frame);
            const auto cmd = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
            ASSERT_EQ(cmd.control_name, name);
            std::vector<uint8_t> expected;
            append_u64(expected, offset);
            append_i32(expected, static_cast<int32_t>(size));
            ASSERT_EQ(cmd.command_bytes.size(), 24 + (name == Name::WRITE_HOST_STAGE ? size : 0));
            EXPECT_TRUE(std::equal(expected.begin(), expected.end(), cmd.command_bytes.begin() + 12));
        };
        ASSERT_FALSE(endpoint.poll_progress(event));  // OPEN
        if (!input_first) check(Name::ZERO_HOST_RANGE, 0, down);
        check(Name::WRITE_HOST_STAGE, input_first ? 0 : down, up);
        if (input_first) check(Name::ZERO_HOST_RANGE, up, down);
        ASSERT_FALSE(endpoint.poll_progress(event));  // end upload
        ASSERT_FALSE(endpoint.poll_progress(event));  // TASK
        transport->next_control_result_bytes.assign(down, 23);
        check(Name::READ_HOST_STAGE, input_first ? up : 0, down);
        transport->next_control_result_bytes.clear();
        ASSERT_FALSE(endpoint.poll_progress(event));  // end download
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
        EXPECT_EQ(storage[1], input_first ? 13 : 23);
        EXPECT_EQ(storage[large + 1], input_first ? 23 : 13);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, SparseSubTurnsYieldToAnotherRouteAndCommitOnlyAfterClose) {
    using Name = remote_l3::ControlName;
    Ring ring;
    ring.init(1ULL << 20);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    RemoteL3Endpoint other(4, 99, "other", std::make_unique<FakeRemoteTransport>());
    transport->zeroed = true;
    constexpr size_t stride = 3 * remote_l3::STAGE_CHUNK_BYTES;
    std::vector<uint8_t> storage(stride + 10, 13);
    TaskArgs args;
    auto tensor = staged_tensor(storage);
    tensor.shapes[0] = 2;
    tensor.strides[0] = stride;
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    tensor.strides[0] = 1;
    tensor.shapes[0] = 8;
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    WorkerEndpointProgress progress;
    auto advance_other = [&] {
        WorkerEndpointProgress event;
        other.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
        ASSERT_TRUE(other.poll_progress(event));
        ASSERT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
    };
    auto check_frame = [&](Name name, size_t offset, size_t count) {
        auto frame = remote_l3::decode_frame(transport->last_frame);
        auto control = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
        ASSERT_EQ(control.control_name, name);
        const auto &bytes = control.command_bytes;
        ASSERT_EQ(bytes.size(), 24 + (name == Name::WRITE_HOST_STAGE ? count : 0));
        for (size_t i = 0; i < 8; ++i)
            EXPECT_EQ(bytes[12 + i], (offset >> (8 * i)) & 255);
        for (size_t i = 0; i < 4; ++i)
            EXPECT_EQ(bytes[20 + i], (count >> (8 * i)) & 255);
        if (name == Name::WRITE_HOST_STAGE)
            EXPECT_TRUE(std::all_of(bytes.begin() + 24, bytes.end(), [](auto b) {
                return b == 13;
            }));
    };
    for (bool cancel : {true, false}) {
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        advance_other();
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
        ASSERT_FALSE(endpoint.poll_progress(progress));
        check_frame(Name::WRITE_HOST_STAGE, 0, 8);
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        check_frame(Name::ZERO_HOST_RANGE, 8, stride - 8);
        advance_other();
        if (cancel) endpoint.request_peer_cancel(42);
        ASSERT_FALSE(endpoint.poll_progress(progress));  // consume the pending gap acknowledgment
        if (!cancel) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            check_frame(Name::WRITE_HOST_STAGE, stride, 1);
            ASSERT_FALSE(endpoint.poll_progress(progress));  // end upload
            ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
            transport->next_control_result_bytes.assign(8, 17);
            ASSERT_FALSE(endpoint.poll_progress(progress));
            check_frame(Name::READ_HOST_STAGE, 0, 8);
            advance_other();
            transport->next_control_result_bytes.assign(1, 23);
            ASSERT_FALSE(endpoint.poll_progress(progress));
            check_frame(Name::READ_HOST_STAGE, stride, 1);
            transport->next_control_result_bytes.clear();
            ASSERT_FALSE(endpoint.poll_progress(progress));  // end download
        }
        EXPECT_EQ(storage[1], 13);
        EXPECT_EQ(storage[1 + stride], 13);
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
        EXPECT_EQ(progress.completion.outcome, cancel ? EndpointOutcome::TASK_FAILURE : EndpointOutcome::SUCCESS);
        EXPECT_EQ(storage[1], cancel ? 13 : 17);
        EXPECT_EQ(storage[8], cancel ? 13 : 17);
        EXPECT_EQ(storage[9], 13);
        EXPECT_EQ(storage[1 + stride], cancel ? 13 : 23);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, PendingSubMappingAllowsOtherRoutesToProgress) {
    using Name = remote_l3::ControlName;
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(remote_l3::STAGE_CHUNK_BYTES + 3, 13);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::NONE);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    RemoteL3Endpoint other(4, 99, "other", std::make_unique<FakeRemoteTransport>());
    enum class Exit { CANCEL, DOWNLOAD, STOP };
    for (auto exit : {Exit::CANCEL, Exit::DOWNLOAD, Exit::STOP}) {
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
        for (int i = 0; i < 4; ++i)
            ASSERT_FALSE(endpoint.poll_progress(progress));  // upload through TASK
        ASSERT_EQ(remote_l3::decode_frame(transport->last_frame).header.frame_type, remote_l3::FrameType::TASK);
        for (const size_t n : {remote_l3::STAGE_CHUNK_BYTES, size_t{1}}) {
            transport->next_control_result_bytes.assign(n, 23);
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, Name::READ_HOST_STAGE);
        }
        transport->next_control_result_bytes.clear();
        std::promise<void> done;
        if (!RemoteEndpointTestPeer::hold_io(endpoint, done.get_future()))
            GTEST_SKIP() << "Requires private memfd storage";
        if (exit == Exit::CANCEL) endpoint.request_peer_cancel(42);
        if (exit == Exit::STOP) endpoint.request_progress_stop();
        auto poll = std::async(std::launch::async, [&] {
            EXPECT_FALSE(endpoint.poll_progress(progress));
            const auto last = transport->last_frame;
            EXPECT_FALSE(endpoint.poll_progress(progress));
            EXPECT_EQ(transport->last_frame, last);
            other.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
            WorkerEndpointProgress event;
            EXPECT_TRUE(other.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
        });
        const auto status = poll.wait_for(std::chrono::seconds(5));
        done.set_value();
        poll.get();
        ASSERT_EQ(status, std::future_status::ready);
        const auto last = transport->last_frame;
        if (exit == Exit::DOWNLOAD) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            EXPECT_EQ(transport->last_frame, last);
            EXPECT_EQ(storage[1], 13);
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(
            progress.completion.outcome, exit == Exit::STOP     ? EndpointOutcome::ENDPOINT_FAILURE :
                                         exit == Exit::DOWNLOAD ? EndpointOutcome::SUCCESS :
                                                                  EndpointOutcome::TASK_FAILURE
        );
        if (exit != Exit::DOWNLOAD) EXPECT_EQ(transport->last_frame, last);
        if (exit != Exit::STOP) {
            EXPECT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, 0u);
        } else {
            EXPECT_GT(progress.completion.retained_stage_bytes, 0u);
        }
        EXPECT_FALSE(endpoint.poll_progress(progress));
        EXPECT_EQ(storage.front(), 13);
        EXPECT_EQ(storage.back(), 13);
        EXPECT_TRUE(std::all_of(storage.begin() + 1, storage.end() - 1, [exit](uint8_t value) {
            return value == (exit == Exit::DOWNLOAD ? 23 : 13);
        }));
        std::fill(storage.begin(), storage.end(), 13);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, StreamedSubWorkerKeepsReadbackPrivateAcrossSizeChanges) {
    using Name = remote_l3::ControlName;
    constexpr size_t chunk = remote_l3::STAGE_CHUNK_BYTES;
    Ring ring;
    ring.init(1ULL << 20);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    for (size_t size : {2 * chunk + 3, 32 * chunk + 1, chunk + 1, 3 * chunk + 7}) {
        std::vector<uint8_t> storage(size + 2, 13);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::NONE);
        WorkerEndpointProgress progress;
        if (size > 32 * chunk) {
            auto slot = make_slot(ring, args);
            ring.slot_state(slot)->run_id = 42;
            endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
            transport->progress_polls_before_ready = 2;
            ASSERT_FALSE(endpoint.poll_progress(progress));
            const auto frame = remote_l3::decode_frame(transport->last_frame);
            ASSERT_EQ(
                remote_l3::decode_control(frame.payload.data(), frame.payload.size()).control_name,
                Name::WRITE_HOST_STAGE
            );
            // Hold the first upload acknowledgement while the same thread drives an independent route.
            RemoteL3Endpoint other(4, 99, "other", std::make_unique<FakeRemoteTransport>());
            other.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
            WorkerEndpointProgress event;
            ASSERT_TRUE(other.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
            ASSERT_EQ(transport->progress_polls_before_ready, 1);
            endpoint.request_peer_cancel(42);
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (!endpoint.poll_progress(progress))
                ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
            ASSERT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(progress.completion.retained_stage_bytes, 0u);
            EXPECT_TRUE(std::all_of(storage.begin(), storage.end(), [](uint8_t value) {
                return value == 13;
            }));
        }
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
        for (size_t offset = 0; offset < size; offset += chunk) {
            transport->progress_polls_before_ready = 1;
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
            EXPECT_EQ(storage[offset + 1], 13);
            const auto frame = remote_l3::decode_frame(transport->last_frame);
            const auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
            ASSERT_EQ(upload.command_bytes.size(), 24 + std::min(chunk, size - offset));
            EXPECT_EQ(upload.command_bytes[24], 13);
            EXPECT_EQ(upload.command_bytes.back(), 13);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        do {
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
            ASSERT_FALSE(endpoint.poll_progress(progress));
        } while (remote_l3::decode_frame(transport->last_frame).header.frame_type != remote_l3::FrameType::TASK);
        for (size_t offset = 0; offset < size; offset += chunk) {
            transport->next_control_result_bytes.assign(std::min(chunk, size - offset), 7 + offset / chunk);
            const auto before = transport->readbacks;
            while (before == transport->readbacks) {
                ASSERT_LT(std::chrono::steady_clock::now(), deadline);
                ASSERT_FALSE(endpoint.poll_progress(progress));
            }
            EXPECT_EQ(storage[offset + 1], 13);
        }
        transport->next_control_result_bytes.clear();
        ASSERT_FALSE(endpoint.poll_progress(progress));  // drain final chunk
        EXPECT_TRUE(std::all_of(storage.begin(), storage.end(), [](uint8_t value) {
            return value == 13;
        }));
        while (!endpoint.poll_progress(progress))
            ASSERT_LT(std::chrono::steady_clock::now(), deadline);
        ASSERT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        EXPECT_EQ(storage.front(), 13);
        EXPECT_EQ(storage.back(), 13);
        for (size_t offset = 0; offset < size; offset += chunk) {
            EXPECT_EQ(storage[offset + 1], 7 + offset / chunk);
            EXPECT_EQ(storage[std::min(size, offset + chunk)], 7 + offset / chunk);
        }
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, LocalSubWorkerImportsOnceAndPreservesViewsWithoutStaging) {
    using Name = remote_l3::ControlName;
    struct Pair {
        int fd[2]{-1, -1};
        ~Pair() {
            for (int f : fd)
                if (f >= 0) close(f);
        }
    } link;
    const int rc = socketpair(AF_UNIX, SOCK_SEQPACKET, 0, link.fd);
    const int error = errno;
    if (rc < 0 &&
        (error == EPROTONOSUPPORT || error == ESOCKTNOSUPPORT || error == EAFNOSUPPORT || error == EPROTOTYPE))
        GTEST_SKIP() << "Unix sequenced-packet sockets unavailable";
    ASSERT_EQ(rc, 0) << std::strerror(error);
    Ring ring;
    ring.init(1ULL << 20);
    struct GatedTransport : FakeRemoteTransport {
        bool blocked = false;
        int resets = 0;
        int tasks = 0;
        bool try_submit_progress_frame(std::vector<uint8_t> &&frame) override {
            if (remote_l3::decode_frame(frame).header.frame_type == remote_l3::FrameType::TASK) {
                if (blocked) return false;
                ++tasks;
            }
            return FakeRemoteTransport::try_submit_progress_frame(std::move(frame));
        }
        void cancel_credit_wait() override { ++resets; }
    };
    auto *transport = new GatedTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB, false, false, true
    );
    RemoteL3Endpoint remote(4, 99, "fake", std::make_unique<FakeRemoteTransport>(), WorkerEndpointKind::MPI_SUB);
    EXPECT_THROW(remote.set_sub_host_socket(link.fd[0]), std::invalid_argument);
    endpoint.set_sub_host_socket(link.fd[0]);
    EXPECT_THROW(endpoint.set_sub_host_socket(link.fd[0]), std::invalid_argument);
    std::vector<uint8_t> storage(64, 17);
    auto tensor = staged_tensor(storage);
    tensor.shapes[0] = 2;
    tensor.strides[0] = 4;
    tensor.byte_offset = 7;
    TaskArgs args;
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    tensor.byte_offset = 19;
    args.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::NONE);
    const auto slot = make_slot(ring, args);
    ring.slot_state(slot)->run_id = 42;
    auto &sidecar = ring.slot_state(slot)->remote_sidecar;
    sidecar.host_fds = {link.fd[0], link.fd[0]};
    for (int attempt = 0; attempt < 4; ++attempt) {
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress event;
        ASSERT_FALSE(endpoint.poll_progress(event));
        std::array<uint8_t, 20> key{};
        const auto bytes = recv(link.fd[1], key.data(), key.size(), MSG_DONTWAIT);
        if (!attempt) {
            ASSERT_EQ(bytes, 20);
            ASSERT_EQ(transport->last_control_name, Name::IMPORT_HOST_FD);
        } else {
            ASSERT_EQ(bytes, -1);
            EXPECT_EQ(errno, EAGAIN);
        }
        if (attempt < 2) {
            // Cancel after IMPORT, then with an encoded TASK waiting for credit.
            if (attempt == 1) {
                transport->blocked = true;
                ASSERT_FALSE(endpoint.poll_progress(event));
                transport->blocked = false;
            }
            endpoint.request_peer_cancel(42);
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(transport->tasks, 0);
            EXPECT_EQ(transport->resets, attempt);
            continue;
        }
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(event));
        const auto frame = remote_l3::decode_frame(transport->last_frame);
        ASSERT_EQ(frame.header.frame_type, remote_l3::FrameType::TASK);
        const auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        EXPECT_TRUE(task.args.inline_payload.empty());
        for (size_t i = 0; i < 2; ++i) {
            EXPECT_TRUE(task.args.remote_desc[i].desc.flags & remote_l3::HOST_FD);
            EXPECT_EQ(task.args.tensors[i].byte_offset, i ? 19u : 7u);
            EXPECT_EQ(task.args.tensors[i].strides[0], 4u);
        }
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
    }
    EXPECT_EQ(transport->tasks, 2);
    ring.shutdown();
}

TEST(RemoteEndpoint, SubWorkerChargesOnlyCopiesAtTheSelectedEndpoint) {
    std::vector<uint8_t> storage(10);
    auto tensor = staged_tensor(storage);
    tensor.buffer.nbytes = remote_l3::MAX_STAGE_BYTES + 8;
    tensor.byte_offset = remote_l3::MAX_STAGE_BYTES;
    TaskArgs args;
    args.add_tensor(tensor, TensorArgType::INOUT, TensorTransfer::NONE);
    tensor = staged_tensor(storage);
    tensor.buffer.identity.buffer_id++;
    args.add_tensor(tensor, TensorArgType::INPUT, TensorTransfer::NONE);
    RemoteTaskArgsSidecar sidecar;
    sidecar.host_fds = {42, -1};
    EXPECT_EQ(RemoteL3Endpoint::sub_host_staging_bytes(args, sidecar, true), 0u);
    EXPECT_THROW(RemoteL3Endpoint::sub_host_staging_bytes(args, sidecar, false), std::invalid_argument);
}

class HostCopyTest : public testing::TestWithParam<WorkerEndpointKind> {};

TEST_P(HostCopyTest, RepeatedReadOnlyInputIsChargedOnce) {
    using namespace remote_l3;
    constexpr size_t mib = 1u << 20;
    std::vector<uint8_t> storage(3);
    auto view = staged_tensor(storage);
    view.byte_offset = 0;
    const bool callback = GetParam() == WorkerEndpointKind::MPI_SUB;
    const auto policy = callback ? HostViewLayout::PRESERVE_OFFSETS : HostViewLayout::COMPACT;
    for (size_t n : {3 * mib / 4, mib, mib + 1, 300 * mib, MAX_STAGE_BYTES, MAX_STAGE_BYTES + 1}) {
        view.shapes[0] = n;
        view.buffer.nbytes = n;
        TaskArgs args;
        for (int i = 0; i < 2; ++i)
            args.add_tensor(view, TensorArgType::INPUT, TensorTransfer::H2D);
        if (n > MAX_STAGE_BYTES) {
            EXPECT_THROW(plan_host_staging(args, {}, false, false, false, policy), HostStageLimit);
            continue;
        }
        const auto plan = plan_host_staging(args, {}, false, false, false, policy);
        ASSERT_EQ(plan.regions.size(), 1u);
        EXPECT_EQ(plan.arena_size, n);
        EXPECT_EQ(plan.stage_bytes, n > mib ? n : 0);
    }
}

TEST_P(HostCopyTest, GroupReservesMergedInputsAtWorkerLimit) {
    // Metadata-only admission. No scheduler reads these modelled 512 MiB views.
    Ring ring;
    ring.init(1ULL << 20);
    WorkerManager manager;
    const bool callback = GetParam() == WorkerEndpointKind::MPI_SUB;
    for (int id = 0; id < 5; ++id) {
        auto transport = std::make_unique<FakeRemoteTransport>();
        transport->deferred = true;
        auto endpoint = std::make_unique<RemoteL3Endpoint>(
            id, 99, "fake", std::move(transport), GetParam(), GetParam() == WorkerEndpointKind::REMOTE_L3
        );
        if (callback) manager.add_sub_endpoint(std::move(endpoint));
        else manager.add_next_level_endpoint(std::move(endpoint));
    }
    manager.start(&ring, {}, {});
    TensorMap tm;
    Scope scope;
    NextLevelReadyQueues next;
    next.reset({0, 1, 2, 3, 4});
    ReadyQueue sub;
    Orchestrator orch;
    orch.init(&tm, &ring, &scope, &sub, &next, &manager);
    orch.begin_run();
    std::vector<uint8_t> storage(3);
    auto view = staged_tensor(storage);
    view.byte_offset = 0;
    view.buffer.nbytes = view.shapes[0] = remote_l3::MAX_STAGE_BYTES;
    TaskArgs args;
    for (int i = 0; i < 2; ++i)
        args.add_tensor(view, TensorArgType::INPUT, TensorTransfer::H2D);
    auto reserve = [&](int count) {
        std::vector<TaskArgs> members(count, args);
        if (callback) {
            std::vector<RemoteTaskArgsSidecar> sidecars;
            orch.plan_sub_hosts(members, std::nullopt, sidecars);
            return sidecars.at(0).stage_bytes;
        }
        std::vector<int32_t> targets;
        std::vector<std::vector<int32_t>> eligible;
        std::vector<RemoteTaskArgsSidecar> sidecars(count);
        for (int i = 0; i < count; ++i) {
            targets.push_back(i);
            eligible.push_back({i});
            sidecars[i].tensors.resize(2);
        }
        const auto result = orch.submit_next_level_group({}, members, {}, targets, eligible, sidecars);
        return ring.slot_state(result.task_slot)->remote_sidecar_for(0).stage_bytes;
    };
    EXPECT_EQ(reserve(4), RemoteTaskArgsSidecar::STAGE_BUDGET);
    EXPECT_THROW(reserve(5), std::invalid_argument);
    manager.stop();
    ring.shutdown();
}

TEST_P(HostCopyTest, SparseViewsFollowDirectionAndAllocationCapabilities) {
    using Name = remote_l3::ControlName;
    constexpr size_t stride = remote_l3::MAX_INLINE_PAYLOAD_BYTES;
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(stride + 1);
    auto tensor = staged_tensor(storage);
    tensor.byte_offset = 0;
    tensor.shapes[0] = 2;
    tensor.strides[0] = stride;
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
        GetParam() == WorkerEndpointKind::REMOTE_L3, true
    );
    for (bool zeroed : {false, true}) {
        transport->zeroed = zeroed;
        for (auto tag : {TensorArgType::INPUT, TensorArgType::OUTPUT_EXISTING, TensorArgType::INOUT}) {
            std::fill(storage.begin(), storage.end(), 7);
            TaskArgs args;
            args.add_tensor(tensor, tag, TensorTransfer::NONE);
            endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
            WorkerEndpointProgress progress;
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
            if (tag != TensorArgType::OUTPUT_EXISTING) {
                ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                auto frame = remote_l3::decode_frame(transport->last_frame);
                auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
                const auto &bytes = upload.command_bytes;
                ASSERT_EQ(bytes.size(), 24 + (zeroed ? 1 : storage.size()));
                EXPECT_EQ(bytes[24], 7);
                if (zeroed) {
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::ZERO_HOST_RANGE);
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                } else {
                    EXPECT_EQ(bytes.back(), 7);
                    EXPECT_TRUE(std::all_of(bytes.begin() + 25, bytes.end() - 1, [](auto v) {
                        return v == 0;
                    }));
                }
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));  // end upload
            ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
            const bool write = tag != TensorArgType::INPUT;
            if (write) {
                for (int i = 0; i < 2; ++i) {
                    transport->next_control_result_bytes = {9};
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::READ_HOST_STAGE);
                }
                transport->next_control_result_bytes.clear();
            }
            ASSERT_FALSE(endpoint.poll_progress(progress));  // end download
            EXPECT_EQ(storage.front(), 7);
            ASSERT_TRUE(endpoint.poll_progress(progress));
            ASSERT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
            EXPECT_EQ(storage.front(), write ? 9 : 7);
            EXPECT_EQ(storage.back(), storage.front());
            EXPECT_EQ(storage[1], 7);
        }
    }
    ring.shutdown();
}

INSTANTIATE_TEST_SUITE_P(
    DirectMpi, HostCopyTest,
    testing::Values(WorkerEndpointKind::MPI_SUB, WorkerEndpointKind::REMOTE_L2, WorkerEndpointKind::REMOTE_L3)
);

TEST_P(HostCopyTest, SingleChunkRequiresAnExactResultAndReleaseBeforeCommit) {
    using Name = remote_l3::ControlName;
    Ring ring;
    ring.init(1ULL << 20);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
        GetParam() == WorkerEndpointKind::REMOTE_L3, true
    );
    const auto size = remote_l3::STAGE_CHUNK_BYTES;
    std::vector<uint8_t> storage(size + 2, 17);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::NONE);
    enum class Result { SHORT, CANCEL_TASK, CANCEL, SUCCESS };
    for (auto result : {Result::SHORT, Result::CANCEL, Result::CANCEL_TASK, Result::SUCCESS}) {
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_INOUT);
        auto frame = remote_l3::decode_frame(transport->last_frame);
        auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
        ASSERT_EQ(upload.command_bytes.size(), 8 + size);
        EXPECT_EQ(upload.command_bytes[8], 17);
        EXPECT_EQ(upload.command_bytes.back(), 17);
        if (result == Result::CANCEL_TASK) {
            transport->progress_polls_before_ready = 1;
            ASSERT_FALSE(endpoint.poll_progress(progress));
            endpoint.request_peer_cancel(42);
        }
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
        if (result == Result::CANCEL_TASK) {
            ASSERT_TRUE(endpoint.poll_progress(progress));
            EXPECT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
            EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
            EXPECT_EQ(storage[1], 17);
            continue;
        }
        transport->next_control_result_bytes.assign(result == Result::SHORT ? size - 1 : size, 9);
        if (result == Result::CANCEL) {
            transport->progress_polls_before_ready = 1;
            ASSERT_FALSE(endpoint.poll_progress(progress));
            endpoint.request_peer_cancel(42);
        }
        if (result == Result::SHORT) {
            ASSERT_FALSE(endpoint.poll_progress(progress));
            ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_INOUT);
            transport->next_control_result_bytes.clear();
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(
            transport->last_control_name, result == Result::SHORT ? Name::CLOSE_HOST_STAGE : Name::CLOSE_HOST_INOUT
        );
        EXPECT_EQ(
            progress.completion.outcome,
            result == Result::SUCCESS ? EndpointOutcome::SUCCESS : EndpointOutcome::TASK_FAILURE
        );
        EXPECT_EQ(progress.completion.retained_stage_bytes, 0u);
        EXPECT_EQ(storage.front(), 17);
        EXPECT_EQ(storage.back(), 17);
        EXPECT_EQ(storage[1], result == Result::SUCCESS ? 9 : 17);
        EXPECT_EQ(storage[size], storage[1]);
        transport->next_control_result_bytes.clear();
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, SubWorkerUnconfirmedCloseRetainsTheFullBackingReservation) {
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 1);
    auto tensor = staged_tensor(storage);
    tensor.byte_offset = storage.size() - 1;
    tensor.shapes[0] = 1;
    TaskArgs args;
    args.add_tensor(tensor, TensorArgType::OUTPUT_EXISTING, TensorTransfer::NONE);
    auto *transport = new FakeRemoteTransport();
    transport->deferred = true;
    RemoteL3Endpoint endpoint(
        3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
    );
    endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
    WorkerEndpointProgress progress;
    ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
    ASSERT_FALSE(endpoint.poll_progress(progress));  // no upload
    ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
    transport->next_control_result_bytes = {9};
    ASSERT_FALSE(endpoint.poll_progress(progress));  // one-byte READ
    ASSERT_FALSE(endpoint.poll_progress(progress));  // end download
    transport->next_control_result_bytes = {1};
    ASSERT_TRUE(endpoint.poll_progress(progress));
    EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::CLOSE_HOST_STAGE);
    EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_EQ(progress.completion.retained_stage_bytes, storage.size());
    EXPECT_EQ(storage.back(), 0);
    ring.shutdown();
}

TEST(RemoteEndpoint, SubWorkerDrainsCancelledCallbackWithoutPublishingWrites) {
    for (size_t size : {size_t{8}, remote_l3::MAX_INLINE_PAYLOAD_BYTES + size_t{8}}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(size + 2);
        TaskArgs args;
        args.add_tensor(staged_tensor(storage), TensorArgType::OUTPUT_EXISTING, TensorTransfer::NONE);
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), WorkerEndpointKind::MPI_SUB
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        const bool staged = size > remote_l3::MAX_INLINE_PAYLOAD_BYTES;
        if (staged) {
            ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
            ASSERT_FALSE(endpoint.poll_progress(progress));  // no upload
        } else {
            transport->next_host_writeback.assign(size, 9);
        }
        transport->progress_polls_before_ready = 1;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK awaiting completion
        endpoint.request_peer_cancel(42);
        if (staged) ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_TRUE(endpoint.poll_progress(progress));
        if (staged) EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::CLOSE_HOST_STAGE);
        EXPECT_TRUE(transport->cancellations.empty());
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
        EXPECT_EQ(storage[1], 0);
        transport->next_host_writeback.clear();
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
        ring.shutdown();
    }
}

TEST_P(HostCopyTest, RetainedOrCancelledHostStageDiscardsOutput) {
    for (bool cancel : {false, true}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
        TaskArgs args;
        auto tensor = staged_tensor(storage);
        tensor.byte_offset = 0;
        args.add_tensor(tensor, TensorArgType::OUTPUT_EXISTING, TensorTransfer::H2D);
        auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
            GetParam() == WorkerEndpointKind::REMOTE_L3
        );
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
        ASSERT_FALSE(endpoint.poll_progress(progress));  // output only
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
        transport->next_control_result_bytes.assign(storage.size() - 2, 9);
        ASSERT_FALSE(endpoint.poll_progress(progress));  // READ
        ASSERT_FALSE(endpoint.poll_progress(progress));  // end download
        if (cancel) {
            transport->progress_polls_before_ready = 1;
            ASSERT_FALSE(endpoint.poll_progress(progress));  // CLOSE in flight
            endpoint.request_peer_cancel(42);
            transport->next_control_result_bytes.clear();
        } else {
            transport->next_control_result_bytes = {1};
        }
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::CLOSE_HOST_STAGE);
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::TASK_FAILURE);
        EXPECT_EQ(progress.completion.retained_stage_bytes, cancel ? 0U : storage.size() - 2);
        EXPECT_EQ(storage[1], 0);
        ring.shutdown();
    }
}

std::unique_ptr<RemoteL3Transport>
chip_transport(const std::shared_ptr<MpiDirectTransportHub> &hub, uint32_t limit, double timeout = 3.0) {
    using namespace remote_l3;
    hub->register_route(0, 1, 17, "sim", limit);
    HelloPayload hello;
    hello.session_id = 17;
    hello.worker_id = 0;
    hello.feature_flags = HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (4ULL << HELLO_PIPELINE_DEPTH_SHIFT);
    hello.comm_profile = "sim";
    hello.ready_state = ReadyState::READY;
    hub->deliver(1, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 0, 0}, encode_hello(hello)));
    auto transport = std::make_unique<MpiDirectTransport>(hub, 0, 1.0, timeout, true);
    transport->expect_hello_ready(true);
    return transport;
}

TEST(RemoteEndpoint, OnlyCcuStopBarriersCanRetryAfterTimeout) {
    using namespace remote_l3;
    for (uint8_t operation : {5, 9, 11, 12, 13}) {
        SCOPED_TRACE(static_cast<int>(operation));
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        RemoteL3Endpoint endpoint(0, 17, "mpi-direct", chip_transport(hub, 1, 0.01), WorkerEndpointKind::REMOTE_L2);
        std::vector<uint8_t> bytes(56);
        bytes[16] = operation;
        const auto command = ControlName::CHIP_CCU;
        EXPECT_THROW(endpoint.control_remote_domain(command, bytes), std::runtime_error);
        if (operation < 11) {
            EXPECT_FALSE(hub->terminal_error().empty());
            continue;
        }
        ASSERT_TRUE(hub->terminal_error().empty());
        auto request = hub->poll_outbound(0.0);
        ASSERT_TRUE(request);
        ASSERT_EQ(decode_frame(request->frame).header.sequence, 1U);
        hub->complete_outbound(request->ticket);
        // Preload both responses. Only the reply for the retry can be consumed.
        for (uint64_t seq : {1, 2}) {
            auto reply = encode_control_reply({seq, command, 1, 0, "", bytes});
            hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({FrameType::CONTROL_REPLY, 17, 0, seq}, reply));
        }
        EXPECT_EQ(endpoint.control_remote_domain(command, bytes), bytes);
        auto retry = hub->poll_outbound(0.0);
        ASSERT_TRUE(retry);
        EXPECT_EQ(decode_frame(retry->frame).header.sequence, 2U);
        hub->complete_outbound(retry->ticket);
    }
}

TEST(RemoteEndpoint, SingleSlotAcceptsLaunchProgressAndSerialWriteback) {
    using namespace remote_l3;
    auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
    RemoteL3Endpoint endpoint(0, 17, "mpi-direct", chip_transport(hub, 1), WorkerEndpointKind::REMOTE_L2);
    Ring ring;
    ring.init(1ULL << 20);
    std::vector<uint8_t> storage(4);
    TaskArgs args;
    args.add_tensor(staged_tensor(storage), TensorArgType::INOUT, TensorTransfer::H2D);
    for (uint64_t seq : {1, 2}) {
        const auto slot = make_slot(ring, args);
        endpoint.submit_progress(&ring, {slot, 0, seq});
        EXPECT_THROW(endpoint.submit_progress(&ring, {slot, 0, seq + 1, true}), std::runtime_error);
        const auto task = hub->poll_outbound(0.0);
        ASSERT_TRUE(task);
        hub->complete_outbound(task->ticket);
        EXPECT_EQ(decode_frame(task->frame).header.sequence, seq);
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({FrameType::TASK_PROGRESS, 17, 0, seq}, {}));
        WorkerEndpointProgress event;
        ASSERT_TRUE(endpoint.poll_progress(event));
        ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);
        EXPECT_EQ(storage[1], seq - 1);
        auto result = encode_completion({seq, 0, "", {4, 0, 0, 0, static_cast<uint8_t>(seq), 7}});
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({FrameType::COMPLETION, 17, 0, seq}, result));
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
        EXPECT_EQ(event.completion.admissible_run_resource_sets, 1U);
        EXPECT_EQ(storage[1], seq);
    }
    ring.shutdown();
}

TEST(RemoteEndpoint, OnlyCancelledHeadCanReportLatePreparationOnce) {
    using namespace remote_l3;
    for (uint64_t token : {0, 2, 3, 99}) {
        SCOPED_TRACE(token);
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        RemoteL3Endpoint endpoint(0, 17, "mpi-direct", chip_transport(hub, 3), WorkerEndpointKind::REMOTE_L2);
        Ring ring;
        ring.init(1ULL << 20);
        WorkerEndpointProgress event;
        auto reply = [&](FrameType type, uint64_t seq, const std::vector<uint8_t> &payload) {
            hub->deliver(1, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, 0, seq}, payload));
        };
        for (uint64_t id : {1, 2, 3}) {
            auto slot = make_slot(ring, scalar_args());
            ring.slot_state(slot)->run_id = id;
            endpoint.submit_progress(&ring, {slot, 0, id, id != 1});
        }
        EXPECT_FALSE(endpoint.poll_progress(event));
        reply(FrameType::TASK_STAGE_ACK, 2, {1});
        reply(FrameType::TASK_STAGE_ACK, 3, {4});
        ASSERT_TRUE(endpoint.poll_progress(event));
        std::vector<uint8_t> payload;
        append_u64(payload, token);
        if (token == 2) {
            endpoint.request_peer_cancel(2);
            EXPECT_FALSE(endpoint.poll_progress(event));
            reply(FrameType::TASK_PROGRESS, 1, payload);
            reply(FrameType::TASK_STAGE_ACK, 2, {3});
            EXPECT_FALSE(endpoint.poll_progress(event));
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
        }
        reply(FrameType::TASK_PROGRESS, 1, payload);
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_TRUE(event.completion.execution_unconfirmed);
        ring.shutdown();
    }
}

class StagedMpiRoute : public testing::Test {
protected:
    std::shared_ptr<MpiDirectTransportHub> hub =
        std::make_shared<MpiDirectTransportHub>(remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES);
    RemoteL3Endpoint endpoint{0, 17, "mpi-direct", chip_transport(hub, 3), WorkerEndpointKind::REMOTE_L2};
    Ring ring;
    WorkerEndpointProgress event;
    void SetUp() override { ring.init(1ULL << 20); }
    void TearDown() override { ring.shutdown(); }
    void submit(uint64_t id) {
        auto slot = make_slot(ring, scalar_args());
        ring.slot_state(slot)->run_id = id;
        endpoint.submit_progress(&ring, {slot, 0, id, id != 1});
    }
    void sent(remote_l3::FrameType type, uint64_t seq) {
        auto frame = hub->poll_outbound(0.0);
        ASSERT_TRUE(frame);
        auto header = remote_l3::decode_frame(frame->frame).header;
        EXPECT_EQ(header.frame_type, type);
        EXPECT_EQ(header.sequence, seq);
        hub->complete_outbound(frame->ticket);
    }
    void reply(remote_l3::FrameType type, uint64_t seq, const std::vector<uint8_t> &payload) {
        hub->deliver(1, MpiDirectTag::COMMAND_REPLY, remote_l3::encode_frame({type, 17, 0, seq}, payload));
    }
};

TEST_F(StagedMpiRoute, OversizedGroupMemberDoesNotInterruptInFlightTask) {
    using namespace remote_l3;
    submit(1);
    sent(FrameType::TASK, 1);
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);

    const auto slot = make_slot(ring, scalar_args());
    auto &group = *ring.slot_state(slot);
    group.run_id = 2;
    group.is_group_ = true;
    group.task_args_list = {scalar_args(), TaskArgs{}};
    group.remote_sidecars.resize(2);
    for (uint32_t i = 0; i <= MAX_SCALARS; ++i)
        group.task_args_list[1].add_scalar(i);
    const auto credits = endpoint.available_staging_transport();
    ASSERT_GT(credits, 0U);
    EXPECT_THROW(endpoint.submit_progress(&ring, {slot, 1, 2, true}), TaskPublicationRefused);
    EXPECT_EQ(endpoint.available_staging_transport(), credits);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(hub->poll_outbound(0.0));

    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 1U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);

    // The refused member never consumed a command sequence or closed the route.
    const auto next = make_slot(ring, scalar_args());
    ring.slot_state(next)->run_id = 3;
    endpoint.submit_progress(&ring, {next, 0, 3});
    sent(FrameType::TASK, 2);
    reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
}

TEST_F(StagedMpiRoute, RejectsPromotionArrivingAfterCancellationReceipt) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {3});
    std::vector<uint8_t> payload;
    append_u64(payload, 2);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

TEST_F(StagedMpiRoute, RejectsPromotionArrivingBeforeValidation) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    std::vector<uint8_t> payload;
    append_u64(payload, 2);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

TEST_F(StagedMpiRoute, ActiveCancellationGetsFirstReturnedSendCredit) {
    using namespace remote_l3;
    submit(1);
    const auto slot = make_slot(ring, scalar_args());
    ring.slot_state(slot)->run_id = 1;
    endpoint.submit_progress(&ring, {slot, 0, 2, true});
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::PREPARED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_FALSE(endpoint.activate_dispatch(1, 2));
    sent(FrameType::TASK_LAUNCH, 2);

    hub->register_route(1, 2, 17, "sim");
    MpiDirectTransport other(hub, 1, 1.0, 3.0);
    other.submit_frame(encode_frame({FrameType::TASK, 17, 1, 1}, std::vector<uint8_t>(MAX_FRAME_PAYLOAD_BYTES)));
    const auto blocked = hub->poll_outbound(0.0);
    ASSERT_TRUE(blocked);
    endpoint.request_peer_cancel(1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(hub->poll_outbound(0.0));
    hub->complete_outbound(blocked->ticket);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::PEER_CANCEL, 1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 2);
    reply(FrameType::COMPLETION, 1, encode_completion({1, 108, "cancelled", {}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 1U);
    EXPECT_FALSE(endpoint.poll_progress(event));
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::CANCELLED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 2U);
    EXPECT_FALSE(hub->poll_outbound(0.0));
}

TEST_F(StagedMpiRoute, RetainedCancellationLeavesTerminalControlAvailable) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::PREPARED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::RETAINED)});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 2U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_FALSE(event.completion.execution_unconfirmed);
    EXPECT_NE(event.completion.error_message.find("retained"), std::string::npos);
    reply(FrameType::COMPLETION, 1, encode_completion({1, 1, "front failed", {}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
}

TEST_F(StagedMpiRoute, RetiresCancelledHeadBeforeStagingNextSuccessor) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    ASSERT_TRUE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(2);
    submit(3);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 2);
    ASSERT_FALSE(hub->poll_outbound(0.0));
    reply(FrameType::TASK_PROGRESS, 1, {});
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::ACCEPTED);
    ASSERT_FALSE(hub->poll_outbound(0.0));
    reply(FrameType::TASK_STAGE_ACK, 2, {3});
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 2U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_STAGE, 3);
    reply(FrameType::TASK_STAGE_ACK, 3, {1});
    std::vector<uint8_t> payload;
    append_u64(payload, 3);
    reply(FrameType::TASK_PROGRESS, 1, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.preparation_disposition, MailboxPreparationDisposition::VALIDATED_ONLY);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.preparation_disposition, MailboxPreparationDisposition::NATIVE_PREPARED);
    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
    ASSERT_TRUE(endpoint.activate_progress(3));
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_ACTIVATE, 2);
    reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.dispatch.dispatch_id, 3U);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);
}

TEST_F(StagedMpiRoute, UnpostedActivationCannotOwnALatePromotion) {
    using namespace remote_l3;
    submit(1);
    submit(2);
    submit(3);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK, 1);
    sent(FrameType::TASK_STAGE, 2);
    sent(FrameType::TASK_STAGE, 3);
    reply(FrameType::TASK_STAGE_ACK, 2, {1});
    reply(FrameType::TASK_STAGE_ACK, 3, {1});
    reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0}}));
    for (int i = 0; i < 3; ++i)
        ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.completion.outcome, EndpointOutcome::SUCCESS);

    // Another route owns the entire send budget when ACTIVATE gets its sequence.
    hub->register_route(1, 2, 17, "sim");
    MpiDirectTransport other(hub, 1, 1.0, 3.0);
    ASSERT_TRUE(other.try_submit_progress_frame(
        encode_frame({FrameType::TASK, 17, 1, 1}, std::vector<uint8_t>(MAX_FRAME_PAYLOAD_BYTES))
    ));
    ASSERT_TRUE(endpoint.activate_progress(2));
    EXPECT_FALSE(endpoint.poll_progress(event));
    endpoint.request_peer_cancel(3);
    sent(FrameType::TASK, 1);
    EXPECT_FALSE(endpoint.poll_progress(event));
    sent(FrameType::TASK_CANCEL, 3);
    sent(FrameType::TASK_ACTIVATE, 2);
    std::vector<uint8_t> payload;
    append_u64(payload, 3);
    reply(FrameType::TASK_PROGRESS, 2, payload);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
    EXPECT_TRUE(event.completion.execution_unconfirmed);
}

class MpiHostStaging : public testing::TestWithParam<WorkerEndpointKind> {};

TEST_P(MpiHostStaging, DrainStatusMustMatchSenderAcrossHostStageClose) {
    for (const auto &[code, lost_close] : {
             std::pair{remote_l3::L2_DRAINING, false},
             std::pair{remote_l3::L2_DRAINING, true},
             std::pair{remote_l3::L3_CHILD_DRAINING, false},
             std::pair{remote_l3::L3_CHILD_DRAINING, true},
             std::pair{remote_l3::L3_RECLAMATION_UNCONFIRMED, false},
             std::pair{remote_l3::L3_RECLAMATION_UNCONFIRMED, true},
             std::pair{remote_l3::L3_DRAINING_UNCONFIRMED, false},
             std::pair{remote_l3::L3_DRAINING_UNCONFIRMED, true},
         }) {
        Ring ring;
        ring.init(1ULL << 20);
        const bool is_l2 = GetParam() == WorkerEndpointKind::REMOTE_L2;
        std::vector<uint8_t> storage(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 3);
        TaskArgs args;
        args.add_tensor(
            staged_tensor(storage), TensorArgType::OUTPUT_EXISTING, is_l2 ? TensorTransfer::H2D : TensorTransfer::NONE
        );
        const auto slot = make_slot(ring, args);
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(), !is_l2);
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN
        ASSERT_FALSE(endpoint.poll_progress(progress));  // output only
        transport->next_error_code = code;
        transport->next_error_message = "execution failed";
        ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
        transport->next_error_code = 0;
        transport->next_error_message.clear();
        if (lost_close) endpoint.request_progress_stop();
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_NE(progress.completion.error_message.find("execution failed"), std::string::npos);
        if (lost_close) EXPECT_NE(progress.completion.error_message.find("progress stopped"), std::string::npos);
        else EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::CLOSE_HOST_STAGE);
        EXPECT_EQ(
            progress.completion.outcome, lost_close ? EndpointOutcome::ENDPOINT_FAILURE : EndpointOutcome::TASK_FAILURE
        );
        EXPECT_EQ(
            progress.completion.execution_unconfirmed,
            is_l2 ? lost_close :
                    code == remote_l3::L3_RECLAMATION_UNCONFIRMED || code == remote_l3::L3_DRAINING_UNCONFIRMED
        );
        EXPECT_EQ(
            progress.completion.l2_draining,
            is_l2 ? code == remote_l3::L2_DRAINING :
                    code == remote_l3::L3_CHILD_DRAINING || code == remote_l3::L3_DRAINING_UNCONFIRMED
        );
        ring.shutdown();
    }
}

TEST_P(MpiHostStaging, InterruptedUploadRetainsCreditThroughCleanup) {
    using Name = remote_l3::ControlName;
    for (bool recovered : {false, true}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> storage(remote_l3::STAGE_CHUNK_BYTES + 6, 7);
        TaskArgs args;
        args.add_tensor(
            staged_tensor(storage), TensorArgType::INPUT,
            GetParam() == WorkerEndpointKind::REMOTE_L3 ? TensorTransfer::NONE : TensorTransfer::H2D
        );
        auto *transport = new FakeRemoteTransport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
            GetParam() == WorkerEndpointKind::REMOTE_L3
        );
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, args), 0});
        WorkerEndpointProgress progress;
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
        transport->next_error_code = 1;
        transport->next_error_message = "upload failed";
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
        transport->next_error_message = "close failed";
        ASSERT_FALSE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
        if (recovered) transport->next_error_code = 0;
        ASSERT_TRUE(endpoint.poll_progress(progress));
        ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
        EXPECT_EQ(progress.completion.retained_stage_bytes, recovered ? 0 : storage.size() - 2);
        EXPECT_NE(progress.completion.error_message.find("upload failed"), std::string::npos);
        if (!recovered) EXPECT_NE(progress.completion.error_message.find("close failed"), std::string::npos);
        EXPECT_FALSE(progress.completion.execution_unconfirmed);
        EXPECT_FALSE(endpoint.poll_progress(progress));
        ring.shutdown();
    }
}

TEST_P(MpiHostStaging, StagesHostInputAndValidatesWritebackBeforeCompletion) {
    const auto kind = GetParam();
    for (const bool staged : {false, true}) {
        for (const bool valid_reply : {true, false}) {
            Ring ring;
            ring.init(1ULL << 20);
            const uint32_t bytes = staged ? remote_l3::STAGE_CHUNK_BYTES + 4 : remote_l3::MAX_INLINE_PAYLOAD_BYTES;
            std::vector<uint8_t> storage(bytes + 2, 0);
            auto ref = staged_tensor(storage);
            TaskArgs args;
            const bool is_l3 = kind == WorkerEndpointKind::REMOTE_L3;
            args.add_tensor(ref, TensorArgType::INOUT, is_l3 ? TensorTransfer::NONE : TensorTransfer::H2D);
            TaskSlot slot = make_slot(ring, args);

            auto *transport = new FakeRemoteTransport();
            transport->progress_polls_before_ready = 1;
            transport->deferred = staged;
            if (!staged) transport->next_host_writeback.assign(valid_reply ? bytes : bytes - 1, 9);
            RemoteL3Endpoint endpoint(
                3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), kind,
                kind == WorkerEndpointKind::REMOTE_L3
            );
            storage[1] = 4;
            storage[bytes] = 7;
            const auto original = storage;
            WorkerDispatch dispatch;
            dispatch.task_slot = slot;
            endpoint.submit_progress(&ring, dispatch);

            WorkerEndpointProgress progress;
            if (staged) {
                using Name = remote_l3::ControlName;
                ASSERT_FALSE(endpoint.poll_progress(progress));  // OPEN in flight
                ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::OPEN_HOST_STAGE);
                for (const auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{4}}) {
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::WRITE_HOST_STAGE);
                    const auto frame = remote_l3::decode_frame(transport->last_frame);
                    const auto upload = remote_l3::decode_control(frame.payload.data(), frame.payload.size());
                    ASSERT_EQ(upload.command_bytes.size(), 24 + n);
                    EXPECT_EQ(upload.command_bytes[n == 4 ? 27 : 24], n == 4 ? 7 : 4);
                }
                ASSERT_FALSE(endpoint.poll_progress(progress));  // all inputs staged
                ASSERT_FALSE(endpoint.poll_progress(progress));  // TASK
                const auto frame = remote_l3::decode_frame(transport->last_frame);
                const auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
                EXPECT_TRUE(task.args.inline_payload.empty());
                EXPECT_TRUE(task.args.remote_desc[0].desc.flags & remote_l3::HOST_STAGED);
                for (const auto n : {remote_l3::STAGE_CHUNK_BYTES, size_t{4}}) {
                    transport->next_control_result_bytes.assign(n == 4 && !valid_reply ? 3 : n, 9);
                    ASSERT_FALSE(endpoint.poll_progress(progress));
                    ASSERT_EQ(transport->last_control_name, Name::READ_HOST_STAGE);
                    EXPECT_EQ(storage, original);
                }
                transport->next_control_result_bytes.clear();
                if (valid_reply) ASSERT_FALSE(endpoint.poll_progress(progress));
                ASSERT_TRUE(endpoint.poll_progress(progress));
                ASSERT_EQ(transport->last_control_name, Name::CLOSE_HOST_STAGE);
                EXPECT_EQ(
                    progress.completion.outcome, valid_reply ? EndpointOutcome::SUCCESS : EndpointOutcome::TASK_FAILURE
                );
                auto expected = original;
                if (valid_reply) std::fill(expected.begin() + 1, expected.end() - 1, 9);
                EXPECT_EQ(storage, expected);
                ring.shutdown();
                continue;
            }
            auto frame = remote_l3::decode_frame(transport->last_frame);
            auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
            EXPECT_EQ(task.args.inline_payload, (std::vector<uint8_t>(original.begin() + 1, original.end() - 1)));
            EXPECT_EQ(task.args.tensors[0].buffer.backend_kind, static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR));
            const uint64_t expected_flags =
                remote_l3::HOST_INLINE_WRITEBACK | remote_l3::tensor_arg_flags(TensorArgType::INOUT, args.transfer(0));
            EXPECT_EQ(task.args.remote_desc[0].desc.flags, expected_flags);
            EXPECT_EQ(task.args.tensors[0].byte_offset, 0u);

            EXPECT_FALSE(endpoint.poll_progress(progress));
            EXPECT_EQ(storage, original);
            ASSERT_TRUE(endpoint.poll_progress(progress));
            if (valid_reply) {
                EXPECT_EQ(progress.completion.outcome, EndpointOutcome::SUCCESS);
                auto expected = original;
                std::fill(expected.begin() + 1, expected.end() - 1, 9);
                EXPECT_EQ(storage, expected);
            } else {
                EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
                EXPECT_EQ(storage, original);
            }
            ring.shutdown();
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    DirectMpi, MpiHostStaging, testing::Values(WorkerEndpointKind::REMOTE_L2, WorkerEndpointKind::REMOTE_L3)
);

TEST(RemoteEndpoint, CancelAddressesOnlyItsOutstandingTaskAndDoesNotCompleteIt) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    endpoint.submit_progress(&ring, dispatch);
    auto task = remote_l3::decode_frame(transport->last_frame);
    endpoint.request_peer_cancel(39);
    EXPECT_TRUE(transport->cancellations.empty());
    endpoint.request_peer_cancel(40);
    endpoint.request_peer_cancel(40);
    ASSERT_EQ(transport->cancellations.size(), 1u);
    auto cancel = transport->cancellations.front();
    EXPECT_EQ(cancel.frame_type, remote_l3::FrameType::CANCEL_TASK);
    EXPECT_EQ(cancel.sequence, task.header.sequence);
    EXPECT_EQ(cancel.session_id, 99u);
    EXPECT_EQ(cancel.worker_id, 3);
    WorkerEndpointProgress progress;
    EXPECT_FALSE(endpoint.poll_progress(progress));
    EXPECT_TRUE(endpoint.poll_progress(progress));
    endpoint.request_peer_cancel(40);
    EXPECT_EQ(transport->cancellations.size(), 1u);
    ring.shutdown();
}

TEST(RemoteEndpoint, StagingCapacityPrecedesWritebackAndRequiresAValidCompletion) {
    uint32_t sets = 0;
    auto payload = remote_l3::encode_completion({7, 0, "", {3, 0, 0, 0, 42}});
    const auto reply = remote_l3::decode_completion(payload.data(), payload.size(), 7, 1, &sets);
    EXPECT_EQ(sets, 3U);
    EXPECT_EQ(reply.host_writeback, std::vector<uint8_t>({42}));
    EXPECT_THROW(remote_l3::decode_completion(payload.data(), payload.size(), 8, 1, &sets), std::runtime_error);
    payload.pop_back();
    EXPECT_THROW(remote_l3::decode_completion(payload.data(), payload.size(), 7, 1, &sets), std::runtime_error);
    EXPECT_EQ(sets, 3U);
}

TEST(RemoteEndpoint, PerCardCapacityAndLaunchFlowThroughWorker) {
    using namespace remote_l3;
    // The third run loses the route after early launch, before either completion.
    for (const int first : {0, 1, -1}) {
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        Worker worker(3, 1ULL << 20);
        worker.configure_pipeline_depth(8);
        for (int id : {0, 1}) {
            hub->register_route(id, id + 1, 17, "sim", 8);
            HelloPayload hello;
            hello.session_id = 17;
            hello.worker_id = id;
            hello.feature_flags =
                HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (8ULL << HELLO_PIPELINE_DEPTH_SHIFT);
            hello.comm_profile = "sim";
            hello.ready_state = ReadyState::READY;
            hub->deliver(
                id + 1, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, id, 0}, encode_hello(hello))
            );
            worker.add_remote_l3_mpi(id, 17, "sim", hub, 1.0, 3.0, 2);
        }
        worker.init();
        auto &orch = worker.get_orchestrator();
        CallableIdentity callable;
        callable.digest.fill(53);
        auto receive = [&] {
            auto request = hub->poll_outbound(2.0);
            if (!request) throw std::runtime_error("missing MPI dispatch");
            hub->complete_outbound(request->ticket);
            return decode_frame(request->frame).header;
        };
        auto reply = [&](int id, FrameType type, uint64_t sequence, std::vector<uint8_t> payload) {
            hub->deliver(id + 1, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, id, sequence}, payload));
        };
        const auto a = orch.begin_run();
        for (int id : {0, 1})
            orch.submit_next_level(callable, scalar_args(), {}, id);
        orch.close_run_submission(a);
        for (int i = 0; i < 2; ++i) {
            auto header = receive();
            ASSERT_EQ(header.frame_type, FrameType::TASK);
            reply(header.worker_id, FrameType::TASK_PROGRESS, header.sequence, {});
        }
        const auto b = orch.begin_run();
        orch.submit_next_level(callable, scalar_args(), {}, 0);
        orch.close_run_submission(b);
        const auto staged = receive();
        ASSERT_EQ(staged.frame_type, FrameType::TASK_STAGE);
        reply(0, FrameType::TASK_STAGE_ACK, staged.sequence, {1});
        std::vector<uint8_t> token(8);
        for (size_t i = 0; i < 8; ++i)
            token[i] = static_cast<uint8_t>(staged.sequence >> (8 * i));
        reply(0, FrameType::TASK_PROGRESS, 1, token);
        auto launch = receive();
        ASSERT_EQ(launch.frame_type, FrameType::TASK_LAUNCH);
        EXPECT_EQ(launch.sequence, staged.sequence);
        if (first < 0) {
            hub->fail("route lost after launch");
            for (auto run : {a, b}) {
                EXPECT_THROW(orch.wait_run_for(run, 2.0), ParentCancelCleanupFailed);
                EXPECT_FALSE(orch.run_done(run));
                EXPECT_THROW(orch.release_run(run), std::logic_error);
            }
            worker.close();
            continue;
        }
        for (int id : {first, 1 - first}) {
            reply(
                id, FrameType::COMPLETION, 1, encode_completion({1, 0, "", {static_cast<uint8_t>(id ? 3 : 1), 0, 0, 0}})
            );
        }
        ASSERT_TRUE(orch.wait_run_for(a, 2.0));
        EXPECT_EQ(orch.admissible_depth(), 1U);
        EXPECT_FALSE(orch.run_done(b));
        auto activate = receive();
        ASSERT_EQ(activate.frame_type, FrameType::TASK_ACTIVATE);
        reply(0, FrameType::COMPLETION, activate.sequence, encode_completion({activate.sequence, 0, "", {6, 0, 0, 0}}));
        ASSERT_TRUE(orch.wait_run_for(b, 2.0));
        EXPECT_EQ(orch.admissible_depth(), 3U);
        orch.release_run(a);
        orch.release_run(b);
        worker.close();
    }
}

TEST(RemoteEndpoint, CancelHeldRunRetainsStagingCreditUntilRemoteAcknowledgement) {
    using Type = remote_l3::FrameType;
    using Ack = remote_l3::StageAck;
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        std::vector<Type> sent;
        int32_t ack{0};
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            sent.push_back(remote_l3::decode_frame(frame).header.frame_type);
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            EXPECT_EQ(token, 1U);
            return std::exchange(ack, 0);
        }
    };
    Ring ring;
    ring.init(1ULL << 20);
    auto transport = std::make_unique<Transport>();
    auto *raw = transport.get();
    RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 1;
    dispatch.prepare_only = true;
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    endpoint.submit_progress(&ring, dispatch);
    WorkerEndpointProgress event;
    EXPECT_FALSE(endpoint.poll_progress(event));
    raw->ack = static_cast<int32_t>(Ack::PREPARED);
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
    endpoint.cancel_staged_progress(40);
    EXPECT_FALSE(endpoint.poll_progress(event));
    EXPECT_FALSE(endpoint.activate_progress(40));
    EXPECT_EQ(endpoint.available_staging_transport(), 0U);
    EXPECT_EQ(raw->sent, (std::vector<Type>{Type::TASK_STAGE, Type::TASK_CANCEL}));
    raw->ack = static_cast<int32_t>(Ack::CANCELLED);
    ASSERT_TRUE(endpoint.poll_progress(event));
    EXPECT_EQ(event.kind, WorkerProgressKind::COMPLETED);
    EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
    EXPECT_FALSE(event.completion.execution_unconfirmed);
    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    ring.shutdown();
}

TEST(RemoteEndpoint, NestedRunStagesByDispatchAndDrainsInOrder) {
    using namespace remote_l3;
    struct Parent final : SchedulerTransportProgress {
        bool has_parent_route() const noexcept override { return true; }
        void scheduler_started() noexcept override {}
        void scheduler_stopped() noexcept override {}
        void poll() noexcept override {}
        void post() noexcept override {}
    };
    enum class Outcome { SUCCESS, CANCEL_BEFORE_LAUNCH, DISCONNECT, PARENT_CANCEL, PEER_FAILURE };
    for (auto outcome :
         {Outcome::SUCCESS, Outcome::CANCEL_BEFORE_LAUNCH, Outcome::DISCONNECT, Outcome::PARENT_CANCEL,
          Outcome::PEER_FAILURE}) {
        SCOPED_TRACE(static_cast<int>(outcome));
        auto hub = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        Worker worker(3, 1ULL << 20);
        worker.set_transport_progress(std::make_shared<Parent>());
        worker.configure_pipeline_depth(3);
        hub->register_route(0, 2, 17, "sim", 3);
        HelloPayload hello;
        hello.session_id = 17;
        hello.worker_id = 0;
        hello.feature_flags =
            HELLO_FEATURE_REMOTE_CHIP | HELLO_FEATURE_TASK_STAGING | (3ULL << HELLO_PIPELINE_DEPTH_SHIFT);
        hello.comm_profile = "sim";
        hello.ready_state = ReadyState::READY;
        hub->deliver(2, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 0, 0}, encode_hello(hello)));
        worker.add_remote_l3_mpi(0, 17, "sim", hub, 1.0, 3.0, 2);
        auto peer = std::make_shared<MpiDirectTransportHub>(FRAME_HEADER_BYTES + MAX_FRAME_PAYLOAD_BYTES);
        if (outcome == Outcome::PEER_FAILURE) {
            peer->register_route(1, 3, 17, "sim", 3);
            hello.worker_id = 1;
            peer->deliver(3, MpiDirectTag::LIFECYCLE, encode_frame({FrameType::HELLO, 17, 1, 0}, encode_hello(hello)));
            worker.add_remote_l3_mpi(1, 17, "sim", peer, 1.0, 3.0, 2);
        }
        worker.init();
        auto &orch = worker.get_orchestrator();
        CallableIdentity callable;
        callable.digest.fill(53);
        auto receive = [&](FrameType type, uint64_t sequence) {
            auto request = hub->poll_outbound(2.0);
            if (!request)
                throw std::runtime_error(
                    "missing MPI frame " + std::to_string(static_cast<int>(type)) + " token " + std::to_string(sequence)
                );
            hub->complete_outbound(request->ticket);
            const auto frame = decode_frame(request->frame);
            EXPECT_EQ(frame.header.frame_type, type);
            EXPECT_EQ(frame.header.sequence, sequence);
            if (type == FrameType::TASK_ACTIVATE) {
                ASSERT_EQ(frame.payload.size(), 8U);
                EXPECT_EQ(frame.payload.front(), sequence);
            }
        };
        auto reply = [&](FrameType type, uint64_t sequence, std::vector<uint8_t> payload) {
            hub->deliver(2, MpiDirectTag::COMMAND_REPLY, encode_frame({type, 17, 0, sequence}, payload));
        };
        const auto run = orch.begin_run();
        const bool cancelling = outcome != Outcome::SUCCESS && outcome != Outcome::DISCONNECT;
        std::shared_ptr<TaskCompletion> tasks[4];
        std::vector<uint8_t> output(4, 7);
        for (int i = 0; i < 4; ++i) {
            tasks[i] = std::make_shared<TaskCompletion>();
            if (i == 0 && cancelling) {
                TaskArgs args;
                args.add_tensor(staged_tensor(output), TensorArgType::OUTPUT_EXISTING, TensorTransfer::H2D);
                RemoteTaskArgsSidecar sidecar;
                sidecar.tensors.resize(1);
                orch.submit_next_level(callable, args, {}, 0, {0}, sidecar, tasks[i]);
            } else {
                const int worker_id = i == 3 && outcome == Outcome::PEER_FAILURE ? 1 : 0;
                orch.submit_next_level(callable, scalar_args(), {}, worker_id, {}, {}, tasks[i]);
            }
        }
        orch.close_run_submission(run);
        receive(FrameType::TASK, 1);
        receive(FrameType::TASK_STAGE, 2);
        receive(FrameType::TASK_STAGE, 3);
        reply(FrameType::TASK_STAGE_ACK, 3, {4});
        reply(FrameType::TASK_STAGE_ACK, 2, {2});
        if (outcome != Outcome::CANCEL_BEFORE_LAUNCH) {
            reply(FrameType::TASK_PROGRESS, 1, {});
            receive(FrameType::TASK_LAUNCH, 2);
        }
        if (cancelling) {
            if (outcome != Outcome::PEER_FAILURE) {
                orch.request_parent_cancel(run);
            } else {
                const auto other = peer->poll_outbound(2.0);
                ASSERT_TRUE(other);
                ASSERT_EQ(decode_frame(other->frame).header.frame_type, FrameType::TASK);
                peer->complete_outbound(other->ticket);
                peer->deliver(
                    3, MpiDirectTag::COMMAND_REPLY,
                    encode_frame({FrameType::COMPLETION, 17, 1, 1}, encode_completion({1, 1, "failed", {}}))
                );
            }
            // The launched successor waits on the active task's device event.
            receive(FrameType::PEER_CANCEL, 1);
            receive(FrameType::TASK_CANCEL, 2);
            receive(FrameType::TASK_CANCEL, 3);
            reply(FrameType::TASK_STAGE_ACK, 3, {static_cast<uint8_t>(StageAck::CANCELLED)});
            reply(FrameType::COMPLETION, 1, encode_completion({1, 0, "", {3, 0, 0, 0, 42, 42}}));
            EXPECT_THROW(tasks[0]->wait(2.0), std::runtime_error);
            EXPECT_THROW(tasks[2]->wait(2.0), std::runtime_error);
            EXPECT_EQ(output, std::vector<uint8_t>(4, 7));
            EXPECT_FALSE(tasks[1]->done());
            EXPECT_FALSE(orch.run_done(run));
            reply(FrameType::TASK_STAGE_ACK, 2, {static_cast<uint8_t>(StageAck::CANCELLED)});
            EXPECT_THROW(tasks[1]->wait(2.0), std::runtime_error);
            EXPECT_THROW(orch.wait_run_for(run, 2.0), std::runtime_error);
            orch.release_run(run);
            const auto next = orch.begin_run();
            orch.submit_next_level(callable, scalar_args(), {}, 0);
            orch.close_run_submission(next);
            receive(FrameType::TASK, 2);
            reply(FrameType::COMPLETION, 2, encode_completion({2, 0, "", {3, 0, 0, 0}}));
            ASSERT_TRUE(orch.wait_run_for(next, 2.0));
            orch.release_run(next);
        } else if (outcome == Outcome::DISCONNECT) {
            hub->fail("lost after early launch");
            EXPECT_THROW(orch.wait_run_for(run, 2.0), ParentCancelCleanupFailed);
            EXPECT_THROW(orch.release_run(run), std::logic_error);
        } else {
            // Token 4 reuses the low lane before token 3 is activated.
            for (uint64_t seq = 1; seq <= 3; ++seq) {
                reply(FrameType::COMPLETION, seq, encode_completion({seq, 0, "", {3, 0, 0, 0}}));
                receive(FrameType::TASK_ACTIVATE, seq + 1);
                if (seq == 3) break;
                receive(FrameType::TASK_PREPARE, seq + 2);
                if (seq == 1) {
                    receive(FrameType::TASK_STAGE, 4);
                    reply(FrameType::TASK_STAGE_ACK, 4, {4});
                }
                reply(FrameType::TASK_PROGRESS, seq + 1, {});
                reply(FrameType::TASK_STAGE_ACK, seq + 2, {2});
                receive(FrameType::TASK_LAUNCH, seq + 2);
            }
            reply(FrameType::COMPLETION, 4, encode_completion({4, 0, "", {3, 0, 0, 0}}));
            ASSERT_TRUE(orch.wait_run_for(run, 2.0));
            orch.release_run(run);
        }
        worker.close();
    }
}

TEST(RemoteEndpoint, StagingCreditIsReturnedAfterActivationHandoff) {
    class StagingTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
    };

    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    dispatch.dispatch_id = 1;
    dispatch.prepare_only = true;
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<StagingTransport>(), WorkerEndpointKind::REMOTE_L2);

    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    endpoint.submit_progress(&ring, dispatch);
    EXPECT_EQ(endpoint.available_staging_transport(), 0U);
    EXPECT_GT(endpoint.available_request_transport(), 0U);
    EXPECT_TRUE(endpoint.activate_progress(40));
    EXPECT_EQ(endpoint.available_staging_transport(), 1U);
    ring.shutdown();
}

TEST(RemoteEndpoint, FailedProgressTerminatesStagedDispatchWithOriginalError) {
    class FailedTransport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override {
            throw std::runtime_error("front route failed");
        }
    };
    Ring ring;
    ring.init(1ULL << 20);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<FailedTransport>(), WorkerEndpointKind::REMOTE_L2);
    WorkerDispatch dispatch{};
    for (uint64_t id : {1, 2}) {
        dispatch.task_slot = make_slot(ring, scalar_args());
        dispatch.dispatch_id = id;
        dispatch.prepare_only = id == 2;
        ring.slot_state(dispatch.task_slot)->run_id = id;
        endpoint.submit_progress(&ring, dispatch);
    }
    for (uint64_t id : {1, 2}) {
        WorkerEndpointProgress progress;
        ASSERT_TRUE(endpoint.poll_progress(progress));
        EXPECT_EQ(progress.dispatch.dispatch_id, id);
        EXPECT_EQ(progress.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_NE(progress.completion.error_message.find("front route failed"), std::string::npos);
        EXPECT_EQ(progress.completion.execution_unconfirmed, id == 1);  // The second task never left the host.
        EXPECT_FALSE(endpoint.activate_progress(2));
    }
    ring.shutdown();
}

TEST_P(MpiHostStaging, RefusedOpenKeepsNoReservationOnStopOrCancel) {
    struct Transport final : FakeRemoteTransport {
        int attempts = 0;
        bool try_submit_progress_frame(std::vector<uint8_t> &&frame) override {
            if (++attempts == 1) return false;
            return FakeRemoteTransport::try_submit_progress_frame(std::move(frame));
        }
    };
    for (bool cancel : {false, true}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> bytes(remote_l3::MAX_INLINE_PAYLOAD_BYTES + 6, 9);
        TaskArgs args;
        args.add_tensor(
            staged_tensor(bytes), TensorArgType::INPUT,
            GetParam() == WorkerEndpointKind::REMOTE_L3 ? TensorTransfer::NONE : TensorTransfer::H2D
        );
        auto *transport = new Transport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
            GetParam() == WorkerEndpointKind::REMOTE_L3
        );
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress event;
        ASSERT_FALSE(endpoint.poll_progress(event));
        ASSERT_EQ(transport->attempts, 1);
        if (cancel) endpoint.request_peer_cancel(42);
        else endpoint.request_progress_stop();
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, cancel ? EndpointOutcome::TASK_FAILURE : EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_FALSE(event.completion.execution_unconfirmed);
        EXPECT_EQ(event.completion.retained_stage_bytes, 0u);
        EXPECT_EQ(transport->attempts, 1);
        ring.shutdown();
    }
}

TEST_P(MpiHostStaging, CancelBeforeCreditNeverPublishesTaskOrPeerCancel) {
    struct Transport final : FakeRemoteTransport {
        int attempts = 0;
        int resets = 0;
        int closes = 0;
        bool try_submit_progress_frame(std::vector<uint8_t> &&frame) override {
            const auto sent = remote_l3::decode_frame(frame);
            if (sent.header.frame_type == remote_l3::FrameType::TASK && ++attempts == 1) return false;
            if (sent.header.frame_type == remote_l3::FrameType::CONTROL &&
                remote_l3::decode_control(sent.payload.data(), sent.payload.size()).control_name ==
                    remote_l3::ControlName::CLOSE_HOST_STAGE)
                ++closes;
            return FakeRemoteTransport::try_submit_progress_frame(std::move(frame));
        }
        void cancel_credit_wait() override { ++resets; }
    };
    for (bool copied : {false, true}) {
        Ring ring;
        ring.init(1ULL << 20);
        std::vector<uint8_t> bytes(remote_l3::STAGE_CHUNK_BYTES + 6, 9);
        TaskArgs args;
        if (!copied) args.add_scalar(42);
        if (copied)
            args.add_tensor(
                staged_tensor(bytes), TensorArgType::INPUT,
                GetParam() == WorkerEndpointKind::REMOTE_L3 ? TensorTransfer::NONE : TensorTransfer::H2D
            );
        auto *transport = new Transport();
        transport->deferred = true;
        RemoteL3Endpoint endpoint(
            3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), GetParam(),
            GetParam() == WorkerEndpointKind::REMOTE_L3
        );
        const auto slot = make_slot(ring, args);
        ring.slot_state(slot)->run_id = 42;
        endpoint.submit_progress(&ring, WorkerDispatch{slot, 0});
        WorkerEndpointProgress event;
        for (int i = 0; !transport->attempts && i < 10; ++i)
            ASSERT_FALSE(endpoint.poll_progress(event));
        ASSERT_EQ(transport->attempts, 1);
        endpoint.request_peer_cancel(42);
        EXPECT_TRUE(transport->cancellations.empty());
        if (copied) {
            transport->progress_polls_before_ready = 1;
            ASSERT_FALSE(endpoint.poll_progress(event));
            ASSERT_EQ(transport->closes, 1);
        }
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::TASK_FAILURE);
        EXPECT_FALSE(event.completion.execution_unconfirmed);
        EXPECT_EQ(event.completion.retained_stage_bytes, 0u);
        EXPECT_EQ(transport->attempts, 1);
        EXPECT_EQ(transport->resets, 1);
        EXPECT_EQ(transport->closes, copied ? 1 : 0);
        EXPECT_TRUE(transport->cancellations.empty());
        EXPECT_FALSE(endpoint.poll_progress(event));
        ring.shutdown();
    }
}

TEST_P(MpiHostStaging, ThrowAfterPostingCannotRetireTheDispatch) {
    class Transport final : public FakeRemoteTransport {
    public:
        void submit_progress_frame(const std::vector<uint8_t> &frame) override {
            FakeRemoteTransport::submit_progress_frame(frame);
            throw std::runtime_error("send outcome unknown");
        }
    };
    for (bool deferred : {true, false}) {
        Ring ring;
        ring.init(1ULL << 20);
        auto transport = std::make_unique<Transport>();
        transport->deferred = deferred;
        RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), GetParam());
        endpoint.submit_progress(&ring, WorkerDispatch{make_slot(ring, scalar_args()), 0});
        WorkerEndpointProgress event;
        ASSERT_TRUE(endpoint.poll_progress(event));
        EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        EXPECT_TRUE(event.completion.execution_unconfirmed);
        EXPECT_EQ(event.completion.error_message, "send outcome unknown");
        EXPECT_FALSE(endpoint.poll_progress(event));
        ring.shutdown();
    }
}

TEST_P(MpiHostStaging, SingleSlotRouteLossProtectsOnlyDispatchedTasks) {
    class Transport final : public FakeRemoteTransport {
    public:
        bool sent{false};
        bool supports_deferred_progress() const override { return true; }
        bool try_submit_progress_frame(std::vector<uint8_t> &&) override { return sent; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override {
            throw std::runtime_error("completion lost");
        }
    };
    for (bool stop : {false, true}) {
        for (bool sent : {false, true}) {
            Ring ring;
            ring.init(1ULL << 20);
            auto transport = std::make_unique<Transport>();
            transport->sent = sent;
            RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), GetParam());
            WorkerDispatch dispatch{};
            dispatch.task_slot = make_slot(ring, scalar_args());
            endpoint.submit_progress(&ring, dispatch);
            WorkerEndpointProgress event;
            if (!stop && !sent) EXPECT_FALSE(endpoint.poll_progress(event));
            if (stop || !sent) endpoint.request_progress_stop();
            ASSERT_TRUE(endpoint.poll_progress(event));
            EXPECT_EQ(event.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
            EXPECT_EQ(event.completion.execution_unconfirmed, sent);
            EXPECT_FALSE(endpoint.poll_progress(event));
            ring.shutdown();
        }
    }
}

TEST(RemoteEndpoint, NestedWritableHostViewsMustBeDisjoint) {
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
    };
    Ring ring;
    ring.init(1ULL << 20);
    WorkerThread lane;
    lane.start(
        &ring, [](WorkerCompletion) {}, [](WorkerDispatch) {},
        std::make_unique<RemoteL3Endpoint>(3, 99, "fake", std::make_unique<Transport>(), WorkerEndpointKind::REMOTE_L2)
    );
    std::vector<uint8_t> storage(32);
    auto slot = [&](uint64_t offset, TensorArgType type) {
        auto ref = staged_tensor(storage);
        ref.byte_offset = offset;
        ref.shapes[0] = 8;
        TaskArgs args;
        args.add_tensor(ref, type, TensorTransfer::H2D);
        const auto id = make_slot(ring, args);
        ring.slot_state(id)->run_id = 40;
        return id;
    };
    lane.dispatch({slot(0, TensorArgType::OUTPUT_EXISTING)});
    EXPECT_FALSE(lane.can_stage_in_run(*ring.slot_state(slot(7, TensorArgType::INPUT)), 2));
    EXPECT_TRUE(lane.can_stage_in_run(*ring.slot_state(slot(8, TensorArgType::INPUT)), 2));
    lane.stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, NestedPreparationRequiresPredecessorLaunch) {
    class Transport final : public FakeRemoteTransport {
    public:
        uint32_t task_pipeline_depth() const override { return 2; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            EXPECT_EQ(remote_l3::decode_frame(frame).header.frame_type, remote_l3::FrameType::TASK_STAGE);
            return true;
        }
        int32_t poll_staging_reply(uint64_t) override { return 2; }
        bool poll_progress_reply(remote_l3::FrameType, uint64_t, std::vector<uint8_t> &) override { return false; }
    };
    Ring ring;
    ring.init(1ULL << 20);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::make_unique<Transport>(), WorkerEndpointKind::REMOTE_L2);
    for (uint64_t id : {1, 2}) {
        WorkerDispatch dispatch{};
        dispatch.task_slot = make_slot(ring, scalar_args());
        dispatch.dispatch_id = id;
        dispatch.prepare_only = id == 2;
        ring.slot_state(dispatch.task_slot)->run_id = 40;
        endpoint.submit_progress(&ring, dispatch);
    }
    WorkerEndpointProgress event;
    EXPECT_FALSE(endpoint.poll_progress(event));
    ASSERT_TRUE(endpoint.poll_progress(event));
    ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
    EXPECT_FALSE(endpoint.activate_dispatch(40, 2));
    endpoint.request_progress_stop();
    ring.shutdown();
}

TEST(RemoteEndpoint, RouteLossNeverConfirmsEarlyLaunchedSuccessor) {
    using Type = remote_l3::FrameType;
    class Transport final : public FakeRemoteTransport {
    public:
        bool launched{false};
        uint32_t task_pipeline_depth() const override { return 3; }
        bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override {
            if (remote_l3::decode_frame(frame).header.frame_type == Type::TASK_LAUNCH) launched = true;
            return true;
        }
        int32_t poll_staging_reply(uint64_t token) override {
            if (token == 2) return 2;
            if (launched) throw std::runtime_error("staging receipt timed out");
            return 0;
        }
        bool poll_progress_reply(Type, uint64_t, std::vector<uint8_t> &) override { return false; }
    };
    for (const auto failure : {"receipt", "stop", "submission"}) {
        Ring ring;
        ring.init(1ULL << 20);
        auto transport = std::make_unique<Transport>();
        auto *raw = transport.get();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::move(transport), WorkerEndpointKind::REMOTE_L2);
        WorkerDispatch dispatch{};
        for (uint64_t id : {1, 2, 3}) {
            dispatch.task_slot = make_slot(ring, scalar_args());
            dispatch.dispatch_id = id;
            dispatch.prepare_only = id > 1;
            ring.slot_state(dispatch.task_slot)->run_id = id;
            endpoint.submit_progress(&ring, dispatch);
        }
        WorkerEndpointProgress event;
        EXPECT_FALSE(endpoint.poll_progress(event));
        ASSERT_TRUE(endpoint.poll_progress(event));
        ASSERT_EQ(event.kind, WorkerProgressKind::FRAME_STAGED);
        EXPECT_FALSE(endpoint.activate_progress(2));
        ASSERT_TRUE(raw->launched);
        if (std::string(failure) == "stop") endpoint.request_progress_stop();
        if (std::string(failure) == "submission") EXPECT_TRUE(endpoint.report_submission_error(dispatch, "failed"));
        for (int i = 0; i < 3; ++i) {
            WorkerEndpointProgress lost;
            ASSERT_TRUE(endpoint.poll_progress(lost));
            EXPECT_TRUE(lost.completion.execution_unconfirmed);
            EXPECT_EQ(lost.completion.outcome, EndpointOutcome::ENDPOINT_FAILURE);
        }
        EXPECT_FALSE(endpoint.poll_progress(event));
        ring.shutdown();
    }
}

TEST(RemoteEndpoint, CancelAfterProgressStopIsIgnored) {
    Ring ring;
    ring.init(1ULL << 20);
    WorkerDispatch dispatch{};
    dispatch.task_slot = make_slot(ring, scalar_args());
    ring.slot_state(dispatch.task_slot)->run_id = 40;
    auto *transport = new FakeRemoteTransport();
    transport->progress_polls_before_ready = 1;
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));
    endpoint.submit_progress(&ring, dispatch);
    endpoint.request_progress_stop();
    endpoint.request_peer_cancel(40);
    EXPECT_TRUE(transport->cancellations.empty());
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
        remote_l3::RemoteRegistryTarget::WORKER_SUBTREE, CallableKind::PYTHON_SERIALIZED, digest.data(), payload.data(),
        payload.size()
    );

    EXPECT_EQ(transport->last_control_name, remote_l3::ControlName::PREPARE_REGISTER_CALLABLE);
    EXPECT_EQ(transport->last_target_registry, remote_l3::RemoteRegistryTarget::WORKER_SUBTREE);
    EXPECT_EQ(transport->last_callable_kind, CallableKind::PYTHON_SERIALIZED);
}

TEST(RemoteEndpoint, RemoteMallocAcceptsValidOwnerHandle) {
    auto *transport = new FakeRemoteTransport();
    transport->next_control_result_bytes =
        malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64);
    RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport));

    RemoteBufferHandle handle = endpoint.control_remote_malloc(64);

    EXPECT_EQ(handle.worker_id, 3);
    EXPECT_EQ(handle.owner_worker_id, 3);
    EXPECT_EQ(handle.buffer_id, 9u);
    EXPECT_EQ(handle.generation, 2u);
    EXPECT_EQ(handle.import_id, 0u);
    EXPECT_EQ(handle.address_space, RemoteAddressSpace::REMOTE_DEVICE);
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
    expect_reject(malloc_result(3, 0, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64), 64);
    expect_reject(malloc_result(3, 9, 0, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::HOST_INLINE), 64), 64);
    expect_reject(malloc_result(3, 9, 2, 99, 64), 64);
    expect_reject(malloc_result(3, 9, 2, static_cast<int32_t>(RemoteAddressSpace::REMOTE_DEVICE), 32), 64);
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
        endpoint.control_remote_export(handle, 64, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "sim"), std::out_of_range
    );

    handle.offset = 16;
    EXPECT_THROW(
        endpoint.control_remote_export(handle, 48, 1, remote_l3::REMOTE_BUFFER_ACCESS_READ, "sim"), std::out_of_range
    );

    handle.offset = 0;
    handle.nbytes = 0;
    EXPECT_THROW(endpoint.control_remote_copy_to(handle, 0, bytes.data(), 1), std::invalid_argument);
}

TEST(RemoteEndpoint, CallableReferencesReachOnlyNestedSchedulers) {
    Ring ring;
    ring.init(1ULL << 20);
    auto args = scalar_args();
    args.set_callable_refs({{7}, {25}});
    WorkerDispatch dispatch;
    dispatch.task_slot = make_slot(ring, args);
    for (const auto kind :
         {WorkerEndpointKind::REMOTE_L2, WorkerEndpointKind::MPI_SUB, WorkerEndpointKind::REMOTE_L3}) {
        SCOPED_TRACE(static_cast<int>(kind));
        auto *transport = new FakeRemoteTransport();
        RemoteL3Endpoint endpoint(3, 99, "fake", std::unique_ptr<RemoteL3Transport>(transport), kind);
        if (kind != WorkerEndpointKind::REMOTE_L3) {
            EXPECT_THROW(endpoint.submit_progress(&ring, dispatch), std::invalid_argument);
            EXPECT_TRUE(transport->last_frame.empty());
            continue;
        }
        endpoint.submit_progress(&ring, dispatch);
        const auto frame = remote_l3::decode_frame(transport->last_frame);
        const auto payload = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        EXPECT_EQ(payload.args.callable_refs, args.callable_refs());
        EXPECT_EQ(payload.args.scalars, std::vector<uint64_t>{7});
        WorkerEndpointProgress progress;
        EXPECT_TRUE(endpoint.poll_progress(progress));
    }
    ring.shutdown();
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

TEST(RemoteEndpoint, HostInlineSidecarPreservesCallDirectionAndTransfer) {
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
        ASSERT_FALSE(transport->last_frame.empty());
        const auto frame = remote_l3::decode_frame(transport->last_frame);
        const auto task = remote_l3::decode_task_payload(frame.payload.data(), frame.payload.size());
        ASSERT_EQ(task.args.remote_desc.size(), 1u);
        EXPECT_EQ(task.args.remote_desc[0].desc.flags, remote_l3::tensor_arg_flags(TensorArgType::INPUT, transfer));
        WorkerEndpointProgress progress;
        EXPECT_TRUE(endpoint.poll_progress(progress));
        ring.shutdown();
    }
}
