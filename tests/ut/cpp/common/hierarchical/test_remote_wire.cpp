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
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "remote_wire.h"

namespace {

// A task arg bound for a remote worker: a REMOTE_SIDECAR placeholder naming remote buffer 9 on
// worker 3, with no local backing of its own. That is the only backend this wire accepts.
Tensor remote_arg_tensor() {
    Tensor tensor{};
    tensor.buffer.magic = BUFFER_DESCRIPTOR_MAGIC;
    tensor.buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    tensor.buffer.access = static_cast<uint8_t>(AccessMode::READWRITE);
    tensor.buffer.backend_kind = static_cast<uint8_t>(BackendKind::REMOTE_SIDECAR);
    tensor.buffer.identity.owner_instance_id[0] = 3;
    tensor.buffer.identity.buffer_id = 9;
    tensor.buffer.identity.generation = 1;
    tensor.buffer.nbytes = 4;
    tensor.ndims = 1;
    tensor.shapes[0] = 4;
    tensor.strides[0] = 1;
    tensor.dtype = DataType::UINT8;
    validate_tensor(tensor);
    return tensor;
}

remote_l3::RemoteTaskArgsWire device_args() {
    remote_l3::RemoteTaskArgsWire args;
    auto tensor = remote_arg_tensor();
    tensor.buffer.address_space = static_cast<uint8_t>(AddressSpace::DEVICE);
    args.tensors.push_back(tensor);
    RemoteTensorDesc desc{};
    desc.address_space = RemoteAddressSpace::REMOTE_DEVICE;
    desc.owner_worker_id = 3;
    desc.buffer_id = 9;
    desc.generation = 1;
    desc.nbytes = 4;
    desc.flags = remote_l3::tensor_arg_flags(TensorArgType::INOUT, TensorTransfer::NONE);
    args.remote_desc = {{true, desc}};
    return args;
}

}  // namespace

TEST(RemoteWire, BoundScalarsPreserveExplicitTaskDependencies) {
    TaskArgs args;
    args.add_dep(TaskHandle{7, 0});
    args.add_dep_wait(TaskHandle{7, 1});
    args.add_scalar(0);
    args.set_callable_refs({{7}, {25}});

    const auto bound = args.with_scalar_values({42});

    ASSERT_EQ(bound.explicit_dep_count(), 2);
    EXPECT_EQ(bound.explicit_dep(0).task_slot, 0);
    EXPECT_EQ(bound.explicit_dep(1).task_slot, 1);
    EXPECT_TRUE(bound.explicit_dep_retain(0));
    EXPECT_FALSE(bound.explicit_dep_retain(1));
    EXPECT_EQ(bound.scalar(0), 42);
    EXPECT_EQ(bound.callable_refs(), args.callable_refs());
    EXPECT_EQ(args.scalar(0), 0);
}

TEST(RemoteWire, UploadFrameReservesOnlyTheDeclaredZeroFilledSuffix) {
    using namespace remote_l3;
    const FrameHeader header{FrameType::CONTROL, 9, 7, 1};
    ControlPayload command{ControlName::WRITE_HOST_STAGE, 1, {8, 7, 6}};
    const uint8_t dense[]{9, 0, 5};
    auto direct = encode_control_frame(header, command, sizeof(dense), dense);
    auto expected = command;
    expected.command_bytes.insert(expected.command_bytes.end(), {9, 0, 5});
    EXPECT_EQ(direct, encode_frame(header, encode_control(expected)));
    auto raw = encode_control_frame(header, command, 3);
    command.command_bytes.insert(command.command_bytes.end(), {0, 0, 0});
    EXPECT_EQ(raw, encode_frame(header, encode_control(command)));
    raw.back() = 3;
    command.command_bytes.back() = 3;
    EXPECT_EQ(raw, encode_frame(header, encode_control(command)));
    EXPECT_THROW((void)encode_control_frame(header, command, MAX_FRAME_PAYLOAD_BYTES), std::runtime_error);
    EXPECT_THROW((void)encode_control_frame(header, command, SIZE_MAX), std::runtime_error);
    EXPECT_THROW((void)encode_control_frame({FrameType::TASK, 9, 7, 1}, command, 0), std::runtime_error);
}

TEST(RemoteWire, FrameRoundTripValidatesHeader) {
    std::vector<uint8_t> payload{1, 2, 3};
    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::TASK;
    header.session_id = 7;
    header.worker_id = 2;
    header.sequence = 9;

    auto encoded = remote_l3::encode_frame(header, payload);
    auto decoded = remote_l3::decode_frame(encoded);

    EXPECT_EQ(decoded.header.frame_type, remote_l3::FrameType::TASK);
    EXPECT_EQ(decoded.header.session_id, 7u);
    EXPECT_EQ(decoded.header.worker_id, 2);
    EXPECT_EQ(decoded.header.sequence, 9u);
    EXPECT_EQ(decoded.header.payload_bytes, payload.size());
    EXPECT_EQ(decoded.payload, payload);

    encoded[0] = 'X';
    EXPECT_THROW((void)remote_l3::decode_frame(encoded), std::runtime_error);
}

TEST(RemoteWire, FrameRejectsBadFlagsAndUnknownType) {
    remote_l3::FrameHeader header;
    header.frame_type = remote_l3::FrameType::HEALTH;
    header.session_id = 7;
    header.worker_id = 2;
    header.sequence = 9;
    auto encoded = remote_l3::encode_frame(header, {});

    auto bad_type = encoded;
    bad_type[4] = 0xFF;
    EXPECT_THROW((void)remote_l3::decode_frame(bad_type), std::runtime_error);

    auto bad_flags = encoded;
    bad_flags[32] = 1;
    EXPECT_THROW((void)remote_l3::decode_frame(bad_flags), std::runtime_error);

    header.flags = 1;
    EXPECT_THROW((void)remote_l3::encode_frame(header, {}), std::runtime_error);
}

TEST(RemoteWire, CcuReferencesAreExclusiveToChipTasks) {
    remote_l3::TaskPayloadWire task;
    task.args.ccu_bindings = {{42, 99, 3}};
    auto bytes = remote_l3::encode_task_payload(task);
    auto decoded = remote_l3::decode_task_payload(bytes.data(), bytes.size());
    ASSERT_EQ(decoded.args.ccu_bindings.size(), 1u);
    EXPECT_EQ(decoded.args.ccu_bindings[0].allocation_id, 42u);
    EXPECT_EQ(decoded.args.ccu_bindings[0].registration_id, 99u);
    EXPECT_EQ(decoded.args.ccu_bindings[0].ccu_id, 3u);
    task.args.callable_refs = {{7}};
    EXPECT_ANY_THROW(remote_l3::encode_task_payload(task));
    task.args.callable_refs.clear();
    task.args.ccu_bindings[0].registration_id = 0;
    EXPECT_ANY_THROW(remote_l3::encode_task_payload(task));
}

TEST(RemoteWire, TaskPayloadRoundTripsTheArgTensorVerbatim) {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest.fill(0xAB);
    Tensor arg = remote_arg_tensor();
    // A strided view: strides are carried explicitly, so the wire does not flatten one.
    arg.buffer.nbytes = 16;
    arg.ndims = 2;
    arg.shapes[0] = 2;
    arg.shapes[1] = 2;
    arg.strides[0] = 8;
    arg.strides[1] = 1;
    validate_tensor(arg);
    payload.args.tensors.push_back(arg);
    payload.args.scalars.push_back(0xCAFE);
    payload.args.callable_refs = {{7}, {25}, {7}};

    auto encoded = remote_l3::encode_task_payload(payload);
    auto decoded = remote_l3::decode_task_payload(encoded.data(), encoded.size());
    ASSERT_EQ(decoded.args.tensors.size(), 1u);
    EXPECT_EQ(decoded.callable_digest[0], 0xAB);
    EXPECT_EQ(decoded.args.scalars[0], 0xCAFEu);
    EXPECT_EQ(decoded.args.callable_refs, payload.args.callable_refs);

    const Tensor &back = decoded.args.tensors[0];
    EXPECT_TRUE(back.buffer == arg.buffer);
    EXPECT_EQ(back.byte_offset, arg.byte_offset);
    EXPECT_EQ(back.ndims, 2u);
    EXPECT_EQ(back.shapes[0], 2u);
    EXPECT_EQ(back.shapes[1], 2u);
    EXPECT_EQ(back.strides[0], 8u);
    EXPECT_EQ(back.strides[1], 1u);
    EXPECT_EQ(back.dtype, DataType::UINT8);
    // Slots past ndims never cross, so a decoded record compares clean against a fresh one.
    EXPECT_EQ(back.shapes[2], 0u);
    EXPECT_EQ(back.strides[2], 0u);
}

TEST(RemoteWire, CallableReferenceCountAndBytesAreBounded) {
    remote_l3::RemoteTaskArgsWire args;
    args.callable_refs.resize(MAX_CALLABLE_REFERENCES);
    args.callable_refs.back().back() = 0xA7;
    auto wire = remote_l3::encode_remote_task_args(args);
    const auto decoded = remote_l3::decode_remote_task_args(wire.data(), wire.size());
    EXPECT_EQ(decoded.callable_refs, args.callable_refs);
    // Truncate the last reference and the following inline length.
    EXPECT_THROW((void)remote_l3::decode_remote_task_args(wire.data(), wire.size() - 5), std::runtime_error);

    args.callable_refs.emplace_back();
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    // With no tensors, scalars or domains, the fourth word is the reference count.
    wire[12] = 1;
    wire.insert(wire.end(), sizeof(CallableReference), 0);
    EXPECT_THROW((void)remote_l3::decode_remote_task_args(wire.data(), wire.size()), std::runtime_error);
}

TEST(RemoteWire, TensorRecordPreservesAllHostAxes) {
    Tensor arg = remote_arg_tensor();
    arg.ndims = MAX_WIRE_TENSOR_DIMS;
    arg.buffer.nbytes = 256;
    for (uint32_t i = 0; i < arg.ndims; ++i) {
        arg.shapes[i] = 2;
        arg.strides[i] = 128u >> i;
    }
    const auto encoded = remote_l3::encode_tensor(arg);
    size_t offset = 0;
    const auto view = remote_l3::decode_tensor(encoded.data(), encoded.size(), offset);
    EXPECT_EQ(offset, encoded.size());
    ASSERT_EQ(view.ndims, 8u);
    EXPECT_EQ(view.shapes[7], 2u);
    EXPECT_EQ(view.strides[7], 1u);
    EXPECT_EQ(tensor_extent_bytes(view), 256u);
}

TEST(RemoteWire, TaskPayloadRejectsAnArgWithALocalBacking) {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest.fill(0xAB);
    Tensor arg = remote_arg_tensor();
    // A backing this endpoint could materialize locally is a second source of truth for a backing
    // the sidecar already names, so it never crosses this wire.
    arg.buffer.backend_kind = static_cast<uint8_t>(BackendKind::DEVICE_MALLOC);
    payload.args.tensors.push_back(arg);

    EXPECT_THROW((void)remote_l3::encode_task_payload(payload), std::runtime_error);
}

TEST(RemoteWire, TensorRecordCarriesWholeBackingAndByteOffset) {
    Tensor arg = remote_arg_tensor();
    arg.buffer.nbytes = 8;
    arg.byte_offset = 4;
    arg.shapes[0] = 4;
    validate_tensor(arg);
    auto encoded = remote_l3::encode_tensor(arg);
    // byte_offset follows the 39-byte descriptor head of a record whose backend body is empty:
    // identity nonce(8) + buffer_id(8) + generation(4) + address_space/access/backend(3) +
    // nbytes(8) + owner_worker_path_id(4) + body_len(4).
    constexpr size_t kByteOffsetPos = 39;
    ASSERT_GT(encoded.size(), kByteOffsetPos + sizeof(uint64_t));

    size_t offset = 0;
    const Tensor decoded = remote_l3::decode_tensor(encoded.data(), encoded.size(), offset);
    EXPECT_EQ(decoded.buffer.nbytes, 8u);
    EXPECT_EQ(decoded.byte_offset, 4u);

    // A malformed record whose offset is moved past the backing is still rejected by the common
    // Tensor validator, rather than by a remote-wire-only rule.
    encoded[kByteOffsetPos] = 8;
    offset = 0;
    EXPECT_THROW((void)remote_l3::decode_tensor(encoded.data(), encoded.size(), offset), std::runtime_error);
}

TEST(RemoteWire, TaskPayloadPreservesScopeStatsCallConfig) {
    remote_l3::TaskPayloadWire payload;
    payload.callable_digest.fill(0xAB);
    payload.config.enable_chip_swimlane = 2;
    payload.config.enable_scope_stats = 1;
    payload.config.enable_core_swimlane = 1;
    payload.config.core_swimlane_ring_size_mib = 128;
    payload.config.calendar_pgo_mode = CallConfig::kCalendarPgoGraphOnly;
    const char *prefix = "/tmp/remote-scope";
    std::memcpy(payload.config.output_prefix, prefix, std::strlen(prefix));
    payload.args.tensors.push_back(remote_arg_tensor());

    const auto config = remote_l3::encode_call_config(payload.config);
    ASSERT_EQ(config.size(), 8 * sizeof(int32_t) + sizeof(uint32_t) + std::strlen(prefix));
    EXPECT_EQ(config[0], 2);
    EXPECT_EQ(config[sizeof(int32_t)], 1);

    auto encoded = remote_l3::encode_task_payload(payload);
    auto decoded = remote_l3::decode_task_payload(encoded.data(), encoded.size());

    EXPECT_EQ(decoded.config.enable_chip_swimlane, 2);
    EXPECT_EQ(decoded.config.enable_scope_stats, 1);
    EXPECT_EQ(decoded.config.enable_core_swimlane, 1);
    EXPECT_EQ(decoded.config.core_swimlane_ring_size_mib, 128);
    EXPECT_EQ(decoded.config.calendar_pgo_mode, CallConfig::kCalendarPgoGraphOnly);
    EXPECT_STREQ(decoded.config.output_prefix, prefix);
}

TEST(RemoteWire, TruncatedControlPayloadIsRejected) {
    std::vector<uint8_t> truncated{1, 0, 0};
    EXPECT_THROW((void)remote_l3::decode_control(truncated.data(), truncated.size()), std::runtime_error);
}

TEST(RemoteWire, ReservedLocalControlIsRejected) {
    remote_l3::ControlPayload payload;
    payload.control_name = static_cast<remote_l3::ControlName>(18);
    EXPECT_THROW((void)remote_l3::encode_control(payload), std::runtime_error);

    const std::array<uint8_t, 12> encoded{18, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0};
    EXPECT_THROW((void)remote_l3::decode_control(encoded.data(), encoded.size()), std::runtime_error);
}

TEST(RemoteWire, HostInlineDescriptorBoundsAreChecked) {
    remote_l3::RemoteTaskArgsWire args;
    args.tensors.push_back(remote_arg_tensor());
    args.inline_payload = {1, 2, 3, 4};

    RemoteTensorSidecar sidecar;
    sidecar.present = true;
    sidecar.desc.address_space = RemoteAddressSpace::HOST_INLINE;
    sidecar.desc.flags = remote_l3::tensor_arg_flags(TensorArgType::INPUT, TensorTransfer::H2D);
    sidecar.desc.owner_worker_id = 0;
    sidecar.desc.buffer_id = 0;
    sidecar.desc.offset = 0;
    sidecar.desc.nbytes = 2;
    sidecar.desc.generation = 0;
    sidecar.desc.inline_payload_offset = 1;
    sidecar.desc.inline_payload_len = 2;
    args.remote_desc.push_back(sidecar);

    auto encoded = remote_l3::encode_remote_task_args(args);
    auto decoded = remote_l3::decode_remote_task_args(encoded.data(), encoded.size());
    ASSERT_EQ(decoded.remote_desc.size(), 1u);
    EXPECT_TRUE(decoded.remote_desc[0].present);
    EXPECT_EQ(decoded.remote_desc[0].desc.inline_payload_offset, 1u);

    args.remote_desc[0].desc.inline_payload_offset = 3;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
}

TEST(RemoteWire, DeviceDescriptorRequiresCallDirectionWithoutHostWriteback) {
    auto args = device_args();
    auto &flags = args.remote_desc[0].desc.flags;
    const auto wire = remote_l3::encode_remote_task_args(args);
    const auto decoded = remote_l3::decode_remote_task_args(wire.data(), wire.size());
    ASSERT_EQ(decoded.remote_desc.size(), 1u);
    EXPECT_EQ(decoded.remote_desc[0].desc.flags, flags);

    flags |= remote_l3::HOST_INLINE_WRITEBACK;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    flags = 0;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    flags = remote_l3::tensor_arg_flags(TensorArgType::NO_DEP, TensorTransfer::NONE);
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
}

TEST(RemoteWire, NonHostInlineDescriptorRejectsInlinePayloadFields) {
    auto args = device_args();
    args.remote_desc[0].desc.inline_payload_len = 1;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
}

TEST(RemoteWire, NonHostInlineDescriptorRejectsMissingBufferIdentity) {
    auto args = device_args();
    args.remote_desc[0].desc.buffer_id = 0;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);

    args.remote_desc[0].desc.buffer_id = 9;
    args.remote_desc[0].desc.generation = 0;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
}

TEST(RemoteWire, CompletionAndControlReplyMatchSequences) {
    remote_l3::CompletionPayload completion;
    completion.sequence = 42;
    completion.error_code = 1;
    completion.error_message = "remote failure";
    auto completion_bytes = remote_l3::encode_completion(completion);
    auto decoded_completion = remote_l3::decode_completion(completion_bytes.data(), completion_bytes.size(), 42);
    EXPECT_EQ(decoded_completion.error_code, 1);
    EXPECT_EQ(decoded_completion.error_message, "remote failure");
    EXPECT_THROW(
        (void)remote_l3::decode_completion(completion_bytes.data(), completion_bytes.size(), 43), std::runtime_error
    );

    remote_l3::ControlReplyPayload reply;
    reply.sequence = 8;
    reply.control_name = remote_l3::ControlName::PREPARE_REGISTER_CALLABLE;
    reply.control_version = 1;
    reply.result_bytes = {9, 9};
    auto reply_bytes = remote_l3::encode_control_reply(reply);
    auto decoded_reply = remote_l3::decode_control_reply(
        reply_bytes.data(), reply_bytes.size(), 8, remote_l3::ControlName::PREPARE_REGISTER_CALLABLE, 1
    );
    EXPECT_EQ(decoded_reply.result_bytes, reply.result_bytes);
    EXPECT_THROW(
        (void)remote_l3::decode_control_reply(
            reply_bytes.data(), reply_bytes.size(), 8, remote_l3::ControlName::COMMIT_REGISTER_CALLABLE, 1
        ),
        std::runtime_error
    );
}

TEST(RemoteWire, StageDownloadValidatesBeforeWritingPrivateImage) {
    using namespace remote_l3;
    ControlReplyPayload reply;
    reply.sequence = 8;
    reply.control_name = ControlName::READ_HOST_STAGE;
    reply.control_version = 1;
    reply.result_bytes = {9, 5};
    auto bytes = encode_control_reply(reply);
    std::vector<uint8_t> image(4, 7);
    auto read = [&](size_t n) {
        return decode_control_reply(bytes.data(), bytes.size(), 8, reply.control_name, 1, image.data() + 1, n);
    };
    const auto validate = [&](size_t n) {
        return decode_control_reply(bytes.data(), bytes.size(), 8, reply.control_name, 1, nullptr, n);
    };
    EXPECT_THROW(validate(1), std::runtime_error);
    EXPECT_THROW(validate(3), std::runtime_error);
    EXPECT_TRUE(validate(2).result_bytes.empty());
    EXPECT_EQ(bytes.back(), 5);
    EXPECT_THROW(read(1), std::runtime_error);
    EXPECT_THROW(read(3), std::runtime_error);
    bytes.push_back(0);
    EXPECT_THROW(read(2), std::runtime_error);
    bytes.resize(bytes.size() - 2);
    EXPECT_THROW(read(2), std::runtime_error);
    reply.error_code = 1;
    bytes = encode_control_reply(reply);
    EXPECT_EQ(read(2).error_code, 1);
    EXPECT_EQ(image, std::vector<uint8_t>(4, 7));
    reply.error_code = 0;
    bytes = encode_control_reply(reply);
    EXPECT_TRUE(read(2).result_bytes.empty());
    EXPECT_EQ(image, (std::vector<uint8_t>{7, 9, 5, 7}));
}

TEST(RemoteWire, RemoteBufferExportImportControlsRoundTrip) {
    remote_l3::ExportBufferRequest export_request;
    export_request.owner_worker_id = 3;
    export_request.buffer_id = 11;
    export_request.generation = 2;
    export_request.offset = 16;
    export_request.nbytes = 64;
    export_request.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ_WRITE;
    export_request.transport_profile = "sim";

    auto export_request_bytes = remote_l3::encode_export_buffer_request(export_request);
    auto decoded_export_request =
        remote_l3::decode_export_buffer_request(export_request_bytes.data(), export_request_bytes.size());
    EXPECT_EQ(decoded_export_request.owner_worker_id, 3);
    EXPECT_EQ(decoded_export_request.offset, 16u);
    EXPECT_EQ(decoded_export_request.transport_profile, "sim");

    RemoteBufferExport export_result;
    export_result.owner_worker_id = 3;
    export_result.buffer_id = 11;
    export_result.generation = 2;
    export_result.address_space = RemoteAddressSpace::REMOTE_WINDOW;
    export_result.offset = 16;
    export_result.nbytes = 64;
    export_result.export_id = 5;
    export_result.remote_addr = 0x1000;
    export_result.rkey_or_token = 5;
    export_result.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ_WRITE;
    export_result.transport_profile = "sim";
    export_result.transport_descriptor = {'s', 'h', 'm'};

    auto export_result_bytes = remote_l3::encode_export_buffer_result(export_result);
    auto decoded_export_result =
        remote_l3::decode_export_buffer_result(export_result_bytes.data(), export_result_bytes.size());
    EXPECT_EQ(decoded_export_result.export_id, 5u);
    EXPECT_EQ(decoded_export_result.transport_descriptor, export_result.transport_descriptor);

    remote_l3::ImportBufferRequest import_request;
    import_request.importer_worker_id = 4;
    import_request.requested_access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ;
    import_request.export_desc = export_result;
    auto import_request_bytes = remote_l3::encode_import_buffer_request(import_request);
    auto decoded_import_request =
        remote_l3::decode_import_buffer_request(import_request_bytes.data(), import_request_bytes.size());
    EXPECT_EQ(decoded_import_request.importer_worker_id, 4);
    EXPECT_EQ(decoded_import_request.requested_access_flags, remote_l3::REMOTE_BUFFER_ACCESS_READ);
    EXPECT_EQ(decoded_import_request.export_desc.owner_worker_id, 3);

    RemoteBufferHandle import_result;
    import_result.worker_id = 4;
    import_result.owner_worker_id = 3;
    import_result.buffer_id = 11;
    import_result.generation = 2;
    import_result.import_id = 7;
    import_result.address_space = RemoteAddressSpace::REMOTE_WINDOW;
    import_result.offset = 16;
    import_result.nbytes = 64;
    import_result.rkey_or_token = 7;
    import_result.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ;
    auto import_result_bytes = remote_l3::encode_import_buffer_result(import_result);
    auto decoded_import_result =
        remote_l3::decode_import_buffer_result(import_result_bytes.data(), import_result_bytes.size());
    EXPECT_EQ(decoded_import_result.worker_id, 4);
    EXPECT_EQ(decoded_import_result.owner_worker_id, 3);
    EXPECT_EQ(decoded_import_result.import_id, 7u);

    remote_l3::ReleaseImportRequest release_request;
    release_request.importer_worker_id = 4;
    release_request.owner_worker_id = 3;
    release_request.buffer_id = 11;
    release_request.generation = 2;
    release_request.import_id = 7;
    auto release_bytes = remote_l3::encode_release_import_request(release_request);
    auto decoded_release = remote_l3::decode_release_import_request(release_bytes.data(), release_bytes.size());
    EXPECT_EQ(decoded_release.importer_worker_id, 4);
    EXPECT_EQ(decoded_release.import_id, 7u);
}

TEST(RemoteWire, RemoteBufferControlsRejectInvalidAccessAndReservedBytes) {
    remote_l3::ExportBufferRequest request;
    request.owner_worker_id = 3;
    request.buffer_id = 11;
    request.generation = 2;
    request.nbytes = 64;
    request.transport_profile = "sim";
    request.access_flags = 0;
    EXPECT_THROW((void)remote_l3::encode_export_buffer_request(request), std::runtime_error);

    request.access_flags = 8;
    EXPECT_THROW((void)remote_l3::encode_export_buffer_request(request), std::runtime_error);

    request.access_flags = remote_l3::REMOTE_BUFFER_ACCESS_READ;
    auto bytes = remote_l3::encode_export_buffer_request(request);
    bytes.back() = 1;
    EXPECT_THROW((void)remote_l3::decode_export_buffer_request(bytes.data(), bytes.size()), std::runtime_error);
}

TEST(RemoteWire, OrderedCommandLaneIsSingleFlight) {
    remote_l3::OrderedCommandLane lane;
    uint64_t first = lane.begin_command();
    EXPECT_TRUE(lane.in_flight());
    EXPECT_THROW((void)lane.begin_command(), std::runtime_error);
    EXPECT_THROW(lane.finish_reply(first + 1), std::runtime_error);
    lane.finish_reply(first);
    EXPECT_FALSE(lane.in_flight());
    EXPECT_EQ(lane.begin_command(), first + 1);
}

TEST(RemoteWire, RejectsTransferThatTheProtocolWouldLose) {
    for (AddressSpace space : {AddressSpace::HOST, AddressSpace::DEVICE}) {
        remote_l3::RemoteTaskArgsWire args;
        Tensor arg = remote_arg_tensor();
        arg.buffer.address_space = static_cast<uint8_t>(space);
        args.tensors.push_back(arg);
        args.transfers.push_back(legacy_tensor_transfer(space));
        const auto encoded = remote_l3::encode_remote_task_args(args);
        const auto decoded = remote_l3::decode_remote_task_args(encoded.data(), encoded.size());
        ASSERT_EQ(decoded.tensors.size(), 1u);
        EXPECT_EQ(decoded.tensors[0].buffer.address_space, static_cast<uint8_t>(space));
        args.transfers[0] = space == AddressSpace::HOST ? TensorTransfer::NONE : TensorTransfer::H2D;
        EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    }
}

TEST(RemoteWire, StagedL3HostMetadataRequiresHostTensorInBothDirections) {
    for (const auto transfer : {TensorTransfer::NONE, TensorTransfer::H2D}) {
        remote_l3::RemoteTaskArgsWire args;
        args.tensors = {remote_arg_tensor()};
        args.transfers = {transfer};
        args.inline_payload = {1, 2, 3, 4};
        RemoteTensorDesc desc{};
        desc.address_space = RemoteAddressSpace::HOST_INLINE;
        desc.owner_worker_id = 0;
        desc.nbytes = args.inline_payload.size();
        desc.inline_payload_len = desc.nbytes;
        desc.flags = remote_l3::tensor_arg_flags(TensorArgType::INPUT, transfer);
        args.remote_desc = {{true, desc}};
        auto wire = remote_l3::encode_remote_task_args(args);
        const auto decoded = remote_l3::decode_remote_task_args(wire.data(), wire.size());
        ASSERT_EQ(decoded.remote_desc.size(), 1u);
        EXPECT_EQ(decoded.remote_desc[0].desc.flags, desc.flags);
        EXPECT_EQ(decoded.inline_payload, args.inline_payload);

        args.remote_desc[0].desc.flags |= remote_l3::HOST_INLINE_WRITEBACK;
        EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
        args.remote_desc[0].desc.flags = remote_l3::tensor_arg_flags(TensorArgType::INOUT, transfer);
        EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
        args.remote_desc[0].desc.flags = desc.flags;

        args.transfers.clear();
        args.tensors[0].buffer.address_space = static_cast<uint8_t>(AddressSpace::DEVICE);
        EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
        // Two counts, followed by the Tensor identity and then its address space.
        constexpr size_t address_space_offset =
            2 * sizeof(uint32_t) + OWNER_INSTANCE_ID_BYTES + sizeof(uint64_t) + sizeof(uint32_t);
        ASSERT_LT(address_space_offset, wire.size());
        ASSERT_EQ(wire[address_space_offset], static_cast<uint8_t>(AddressSpace::HOST));
        wire[address_space_offset] = static_cast<uint8_t>(AddressSpace::DEVICE);
        EXPECT_THROW((void)remote_l3::decode_remote_task_args(wire.data(), wire.size()), std::runtime_error);
    }
}

TEST(RemoteWire, MapRequestCannotBeSilentlyDroppedByRemoteEncoding) {
    remote_l3::RemoteTaskArgsWire args;
    args.tensors.push_back(remote_arg_tensor());
    args.tensors[0].buffer.address_space = static_cast<uint8_t>(AddressSpace::HOST);
    args.transfers.push_back(TensorTransfer::MAP);
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
}

TEST(RemoteWire, DomainContextsCarryIdentityInsteadOfAnAddress) {
    remote_l3::RemoteTaskArgsWire args;
    args.scalars = {0};
    DomainContextBinding binding{};
    std::memcpy(binding.owner_instance_id.data(), "owner123", 8);
    binding.domain_id = 7;
    binding.generation = 2;
    binding.domain_rank = 1;
    args.domain_contexts = {binding};
    const auto wire = remote_l3::encode_remote_task_args(args);
    ASSERT_EQ(wire.size(), 60u);
    const auto decoded = remote_l3::decode_remote_task_args(wire.data(), wire.size());
    ASSERT_EQ(decoded.domain_contexts.size(), 1u);
    EXPECT_EQ(decoded.domain_contexts[0].owner_instance_id, binding.owner_instance_id);
    EXPECT_EQ(decoded.domain_contexts[0].domain_id, 7u);
    EXPECT_EQ(decoded.domain_contexts[0].generation, 2u);
    EXPECT_EQ(decoded.domain_contexts[0].domain_rank, 1u);
    EXPECT_EQ(decoded.scalars[0], 0u);
    args.scalars[0] = 0x12340000;
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    args.scalars[0] = 0;
    args.domain_contexts.push_back(binding);
    EXPECT_THROW((void)remote_l3::encode_remote_task_args(args), std::runtime_error);
    EXPECT_THROW((void)remote_l3::decode_remote_task_args(wire.data(), wire.size() - 1), std::runtime_error);
}
