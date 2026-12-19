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

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "../task_interface/buffer.h"
#include "../task_interface/call_config.h"
#include "types.h"

namespace remote_l3 {

// Tasks carry explicit domain identities for target-side context scalar binding.
// SLR3 v10 carries the outer calendar bucket alongside FD and staged Host views.
static constexpr uint32_t PROTOCOL_VERSION = 10;
inline constexpr size_t FRAME_HEADER_BYTES = 40;
static constexpr uint32_t MAX_FRAME_PAYLOAD_BYTES = 16U * 1024U * 1024U;
static constexpr uint32_t MAX_STRING_BYTES = 1024U;
static constexpr uint32_t MAX_ERROR_BYTES = 4096U;
static constexpr uint32_t MAX_TENSORS = 4096U;
static constexpr uint32_t MAX_SCALARS = 4096U;
static constexpr uint32_t MAX_INLINE_PAYLOAD_BYTES = 1024U * 1024U;
inline constexpr size_t MAX_STAGE_BYTES = 512ULL * 1024 * 1024;
inline constexpr size_t STAGE_CHUNK_BYTES = 4ULL * 1024 * 1024;
// OPEN control errors distinguish a refusal before adoption from rollback by token.
inline constexpr int32_t OPEN_NOT_ADOPTED = 2;
inline constexpr int32_t OPEN_ADOPTED = 3;
inline constexpr uint64_t HOST_STAGED = 1ULL << 8;
inline constexpr uint64_t HOST_FD = 1ULL << 7;
inline constexpr uint64_t HOST_INLINE_WRITEBACK = 1;
// Optional staged HOST argument metadata for Direct MPI callbacks and HBG chip tasks.
inline constexpr uint64_t HOST_INLINE_L3_ARGS = 1ULL << 1;
inline constexpr unsigned HOST_INLINE_TRANSFER_SHIFT = 2;
inline constexpr unsigned HOST_INLINE_TAG_SHIFT = 4;

inline constexpr uint64_t host_inline_l3_args_flags(TensorArgType tag, TensorTransfer transfer) {
    return HOST_INLINE_L3_ARGS | (static_cast<uint64_t>(transfer) << HOST_INLINE_TRANSFER_SHIFT) |
           (static_cast<uint64_t>(tag) << HOST_INLINE_TAG_SHIFT);
}

struct HostStagingRange {
    uintptr_t address{0};
    size_t size{0};
    bool reads{false};
    bool writes{false};
    bool staged{false};
    int fd{-1};
};

// Validate the local views without reading them. The scheduler copies inputs once ready.
std::vector<HostStagingRange> plan_host_staging(
    const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar, bool use_task_tags, bool allow_host_none,
    bool local_host
);

static constexpr uint32_t MAX_TRANSPORT_PROFILE_BYTES = 128U;
static constexpr uint32_t MAX_TRANSPORT_DESCRIPTOR_BYTES = 4096U;
static constexpr uint32_t REMOTE_BUFFER_ACCESS_READ = 1U << 0;
static constexpr uint32_t REMOTE_BUFFER_ACCESS_WRITE = 1U << 1;
static constexpr uint32_t REMOTE_BUFFER_ACCESS_READ_WRITE = REMOTE_BUFFER_ACCESS_READ | REMOTE_BUFFER_ACCESS_WRITE;

enum class FrameType : uint32_t {
    HELLO = 1,
    TASK = 2,
    CONTROL = 3,
    CONTROL_REPLY = 4,
    COMPLETION = 5,
    HEALTH = 6,
    SHUTDOWN = 7,
    CANCEL_TASK = 8,
    PEER_CANCEL = 11,
    TASK_STAGE = 12,
    TASK_STAGE_ACK = 13,
    TASK_LAUNCH = 14,
    TASK_PREPARE = 15,
    TASK_PROGRESS = 16,
    TASK_ACTIVATE = 9,
    TASK_CANCEL = 10,
};

enum class StageAck : uint8_t { VALIDATED = 1, PREPARED = 2, CANCELLED = 3, QUEUED = 4 };

enum class ControlName : uint32_t {
    UNREGISTER_CALLABLE = 1,
    PREPARE_REGISTER_CALLABLE = 2,
    COMMIT_REGISTER_CALLABLE = 3,
    ABORT_REGISTER_CALLABLE = 4,
    PREPARE_CALLABLE = 5,
    ALLOC_REMOTE_BUFFER = 6,
    FREE_REMOTE_BUFFER = 7,
    COPY_TO_REMOTE = 8,
    COPY_FROM_REMOTE = 9,
    EXPORT_BUFFER = 10,
    IMPORT_BUFFER = 11,
    RELEASE_IMPORT = 12,
    COMM_INIT = 13,
    ALLOC_DOMAIN = 14,
    RELEASE_DOMAIN = 15,
    COPY_TO_DOMAIN = 16,
    COPY_FROM_DOMAIN = 17,
    UNMAP_DOMAIN = 31,
    DEVICE_MEMORY_INFO = 32,
    FLUSH_DIAGNOSTICS = 33,
    ALLOC_L2_DEVICE_BUFFER = 34,
    COMMITTED_DEVICE_MEMORY = 35,
    LEASE_L2_DEVICE_BUFFER = 37,
    MPI_SUB_CONTROL = 38,
    RETIRE_L3_DEVICE_EXPORT = 39,
    INIT_CHIP_COMM = 40,
    ALLOC_CHIP_DOMAIN = 41,
    RELEASE_CHIP_DOMAIN = 42,
    OPEN_HOST_STAGE = 43,
    WRITE_HOST_STAGE = 44,
    READ_HOST_STAGE = 45,
    CLOSE_HOST_STAGE = 46,
    CONNECT_HOST_FD = 47,
    IMPORT_HOST_FD = 48,
    RELEASE_HOST_FD = 49,
    ALLOC_SHARED_L2_DEVICE_BUFFER = 50,
    OPEN_L2_REGION = 51,
    CLOSE_L2_REGION = 52,
};

constexpr bool is_l2_memory_control(ControlName name) {
    return name == ControlName::ALLOC_L2_DEVICE_BUFFER || name == ControlName::ALLOC_SHARED_L2_DEVICE_BUFFER ||
           name == ControlName::LEASE_L2_DEVICE_BUFFER || name == ControlName::OPEN_L2_REGION ||
           name == ControlName::CLOSE_L2_REGION || name == ControlName::FREE_REMOTE_BUFFER ||
           name == ControlName::COPY_TO_REMOTE || name == ControlName::COPY_FROM_REMOTE;
}

constexpr int32_t DEVICE_LEASE_RETRY = 3;

enum class ReadyState : uint32_t {
    NOT_READY = 0,
    READY = 1,
};

enum class RemoteRegistryTarget : uint32_t {
    REMOTE_TASK_DISPATCHER = 1,
    INNER_L3_WORKER = 2,
    REMOTE_CHIP_WORKER = 3,
};

// FrameHeader::flags bit: the caller addresses every member of the target's
// worker group, not just the worker named in the header. Only group-capable
// transports (the MPI mailbox) act on it; point-to-point transports ignore it.
inline constexpr uint32_t FRAME_FLAG_GROUP_TARGET = 0x1;
// Every defined flag bit; a frame carrying any other bit is rejected.
inline constexpr uint32_t FRAME_FLAGS_KNOWN = FRAME_FLAG_GROUP_TARGET;
inline constexpr uint64_t HELLO_FEATURE_REMOTE_CHIP = 1ULL << 0;
inline constexpr uint64_t FEATURE_TASK_CANCEL = 1ULL << 1;
inline constexpr uint64_t HELLO_FEATURE_L3_HOST_ARGS = 1ULL << 2;
inline constexpr uint64_t HELLO_FEATURE_TASK_STAGING = 1ULL << 3;
inline constexpr unsigned HELLO_PIPELINE_DEPTH_SHIFT = 32;

struct FrameHeader {
    FrameType frame_type{FrameType::HELLO};
    uint64_t session_id{0};
    int32_t worker_id{-1};
    uint64_t sequence{0};
    uint32_t payload_bytes{0};
    uint32_t flags{0};
};

struct DecodedFrame {
    FrameHeader header{};
    std::vector<uint8_t> payload;
};

struct HelloPayload {
    uint64_t session_id{0};
    int32_t worker_id{-1};
    uint32_t protocol_version{PROTOCOL_VERSION};
    std::string comm_profile;
    uint64_t feature_flags{0};
    ReadyState ready_state{ReadyState::NOT_READY};
};

struct RemoteTaskArgsWire {
    std::vector<Tensor> tensors;
    // Sender-side requests checked against each tensor's wire representation.
    std::vector<TensorTransfer> transfers;
    std::vector<RemoteTensorSidecar> remote_desc;
    std::vector<uint64_t> scalars;
    std::vector<uint8_t> inline_payload;
    std::vector<DomainContextBinding> domain_contexts;
};

struct TaskPayloadWire {
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> callable_digest{};
    CallConfig config{};
    RemoteTaskArgsWire args;
};

struct CompletionPayload {
    uint64_t sequence{0};
    int32_t error_code{0};
    std::string error_message;
    std::vector<uint8_t> host_writeback{};
};

struct ControlPayload {
    ControlName control_name{ControlName::PREPARE_CALLABLE};
    uint32_t control_version{1};
    std::vector<uint8_t> command_bytes;
};

struct ControlReplyPayload {
    uint64_t sequence{0};
    ControlName control_name{ControlName::PREPARE_CALLABLE};
    uint32_t control_version{1};
    int32_t error_code{0};
    std::string error_message;
    std::vector<uint8_t> result_bytes;
};

struct ExportBufferRequest {
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t generation{0};
    uint64_t offset{0};
    uint64_t nbytes{0};
    uint32_t access_flags{0};
    std::string transport_profile;
};

struct ImportBufferRequest {
    int32_t importer_worker_id{-1};
    uint32_t requested_access_flags{0};
    RemoteBufferExport export_desc{};
};

struct ReleaseImportRequest {
    int32_t importer_worker_id{-1};
    int32_t owner_worker_id{-1};
    uint64_t buffer_id{0};
    uint64_t generation{0};
    uint64_t import_id{0};
};

std::vector<uint8_t> encode_frame(const FrameHeader &header, const std::vector<uint8_t> &payload);
FrameHeader decode_frame_header(const uint8_t *data, size_t size);
DecodedFrame decode_frame(const uint8_t *data, size_t size);
DecodedFrame decode_frame(const std::vector<uint8_t> &data);

std::vector<uint8_t> encode_hello(const HelloPayload &payload);
HelloPayload decode_hello(const uint8_t *data, size_t size);

std::vector<uint8_t> encode_call_config(const CallConfig &config);
CallConfig decode_call_config(const uint8_t *data, size_t size, size_t &offset);

std::vector<uint8_t> encode_tensor(const Tensor &tensor);
Tensor decode_tensor(const uint8_t *data, size_t size, size_t &offset);

std::vector<uint8_t> encode_remote_tensor_desc(const RemoteTensorDesc &desc);
RemoteTensorDesc decode_remote_tensor_desc(const uint8_t *data, size_t size, size_t &offset);

std::vector<uint8_t> encode_remote_task_args(const RemoteTaskArgsWire &args);
RemoteTaskArgsWire decode_remote_task_args(const uint8_t *data, size_t size);

std::vector<uint8_t> encode_task_payload(const TaskPayloadWire &payload);
TaskPayloadWire decode_task_payload(const uint8_t *data, size_t size);

std::vector<uint8_t> encode_completion(const CompletionPayload &payload);
CompletionPayload decode_completion(
    const uint8_t *data, size_t size, uint64_t expected_sequence, size_t expected_host_writeback = 0,
    uint32_t *admissible_sets = nullptr
);

std::vector<uint8_t> encode_control(const ControlPayload &payload);
ControlPayload decode_control(const uint8_t *data, size_t size);

std::vector<uint8_t> encode_register_callable_command(
    RemoteRegistryTarget target_registry, CallableKind callable_kind,
    const std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> &digest, uint32_t payload_version,
    const std::vector<uint8_t> &payload
);
std::vector<uint8_t> encode_digest_callable_command(
    RemoteRegistryTarget target_registry, CallableKind callable_kind,
    const std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> &digest
);

std::vector<uint8_t> encode_export_buffer_request(const ExportBufferRequest &request);
ExportBufferRequest decode_export_buffer_request(const uint8_t *data, size_t size);
std::vector<uint8_t> encode_export_buffer_result(const RemoteBufferExport &result);
RemoteBufferExport decode_export_buffer_result(const uint8_t *data, size_t size);
std::vector<uint8_t> encode_import_buffer_request(const ImportBufferRequest &request);
ImportBufferRequest decode_import_buffer_request(const uint8_t *data, size_t size);
std::vector<uint8_t> encode_import_buffer_result(const RemoteBufferHandle &result);
RemoteBufferHandle decode_import_buffer_result(const uint8_t *data, size_t size);
std::vector<uint8_t> encode_release_import_request(const ReleaseImportRequest &request);
ReleaseImportRequest decode_release_import_request(const uint8_t *data, size_t size);

std::vector<uint8_t> encode_control_reply(const ControlReplyPayload &payload);
ControlReplyPayload decode_control_reply(
    const uint8_t *data, size_t size, uint64_t expected_sequence, ControlName expected_control_name,
    uint32_t expected_control_version
);

class OrderedCommandLane {
public:
    uint64_t begin_command();
    void finish_reply(uint64_t sequence);
    bool in_flight() const { return in_flight_; }

private:
    uint64_t next_sequence_{1};
    uint64_t in_flight_sequence_{0};
    bool in_flight_{false};
};

}  // namespace remote_l3
