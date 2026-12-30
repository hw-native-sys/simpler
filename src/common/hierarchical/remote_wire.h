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
#include <stdexcept>
#include <string>
#include <vector>

#include "../task_interface/buffer.h"
#include "../task_interface/call_config.h"
#include "types.h"

namespace remote_l3 {

// Tasks carry explicit domain identities for target-side context scalar binding.
// Completions carry explicit L2 drain status. SLR3 uses owner-relative
// byte offsets for imported windows in both the TASK tensor and its sidecar.
// Ordered callable references follow domain context bindings.
inline constexpr size_t FRAME_HEADER_BYTES = 36;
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
// Every remote tensor carries the invocation direction and transfer in its descriptor flags.
inline constexpr uint64_t TENSOR_ARG_PRESENT = 1ULL << 1;
inline constexpr unsigned TENSOR_TRANSFER_SHIFT = 2;
inline constexpr unsigned TENSOR_TAG_SHIFT = 4;

inline constexpr uint64_t tensor_arg_flags(TensorArgType tag, TensorTransfer transfer) {
    return TENSOR_ARG_PRESENT | (static_cast<uint64_t>(transfer) << TENSOR_TRANSFER_SHIFT) |
           (static_cast<uint64_t>(tag) << TENSOR_TAG_SHIFT);
}

// Optional OPEN_HOST_STAGE reply bits, valid only for this allocation.
inline constexpr uint8_t STAGE_ZEROED = 1;
inline constexpr uint8_t STAGE_RECLAIM = 2;
inline constexpr uint8_t STAGE_CAPS = STAGE_ZEROED | STAGE_RECLAIM;

struct HostStageLimit : std::invalid_argument {
    using std::invalid_argument::invalid_argument;
};

struct HostStagingRange {
    uintptr_t address{0};
    size_t size{0};
    bool reads{false};
    bool writes{false};
    int fd{-1};
    bool snapshot{false};
    size_t offset{0};
};

// Callbacks expose original byte offsets. Worker buffers start at the copied
// view. Both layouts merge overlapping storage and exclude shared FDs.
enum class HostViewLayout { COMPACT, PRESERVE_OFFSETS };
struct HostCopyLayout {
    struct Backing {
        const BufferDescriptor &descriptor;
        const CanonicalIdentity &storage;
        uint64_t origin;
        size_t size;
        size_t inline_offset{0};
        uint8_t *base{nullptr};
        size_t region{0};
        int32_t tensor_index{0};
    };
    struct Region {
        uint32_t first{UINT32_MAX};
        size_t begin{SIZE_MAX};
        size_t end{0};
    };
    std::vector<HostStagingRange> ranges;
    HostViewLayout view_layout{HostViewLayout::COMPACT};
    std::vector<Region> regions;
    size_t stage_bytes{0};
    std::vector<Backing> backings;
    std::vector<size_t> mapping;
    size_t arena_size{0};
};

// Validate without reading inputs. Program preflight can supply final heap
// offsets, with UINT64_MAX for views that keep their original storage.
HostCopyLayout plan_host_staging(
    const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar, bool nested_orchestration, bool allow_host_none,
    bool local_host, HostViewLayout view_layout = HostViewLayout::COMPACT,
    const std::vector<uint64_t> &snapshot_offsets = {}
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
    TASK_IMPORT_FD = 17,
    TASK_ACTIVATE = 9,
    TASK_CANCEL = 10,
};

enum class StageAck : uint8_t {
    VALIDATED = 1,
    PREPARED = 2,
    CANCELLED = 3,
    QUEUED = 4,
    IMPORTED = 5,
    IMPORT_REJECTED = 6,
    RETAINED = 7,  // Launch denied. CCU terminal cleanup still owns the preparation.
};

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
    DELEGATED_REGION = 29,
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
    OPEN_HOST_INOUT = 51,
    CLOSE_HOST_INOUT = 52,
    TAKE_HOST_CHUNK = 53,
    ZERO_HOST_RANGE = 55,
    CHIP_CCU = 56,
};

constexpr int32_t DEVICE_LEASE_RETRY = 3;

enum class ReadyState : uint32_t {
    NOT_READY = 0,
    READY = 1,
};

enum class RemoteRegistryTarget : uint32_t {
    REMOTE_TASK_DISPATCHER = 1,
    REMOTE_CHIP_WORKER = 3,
    WORKER_SUBTREE = 4,
};

// No frame flags are currently defined. Both encoder and decoder reject reserved bits.
inline constexpr uint32_t FRAME_FLAGS_KNOWN = 0;
inline constexpr uint64_t HELLO_FEATURE_REMOTE_CHIP = 1ULL << 0;
inline constexpr uint64_t FEATURE_TASK_CANCEL = 1ULL << 1;
inline constexpr uint64_t HELLO_FEATURE_L3_HOST_ARGS = 1ULL << 2;
inline constexpr uint64_t HELLO_FEATURE_TASK_STAGING = 1ULL << 3;
inline constexpr uint64_t HELLO_FEATURE_STAGE_FD = 1ULL << 4;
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
    std::vector<CallableReference> callable_refs;
    std::vector<CcuTaskBinding> ccu_bindings;
};

struct TaskPayloadWire {
    std::array<uint8_t, CALLABLE_HASH_DIGEST_SIZE> callable_digest{};
    CallConfig config{};
    RemoteTaskArgsWire args;
};

inline constexpr int32_t L2_DRAINING = 2;
inline constexpr int32_t L3_CHILD_DRAINING = 3;
inline constexpr int32_t L3_RECLAMATION_UNCONFIRMED = 4;
inline constexpr int32_t L3_DRAINING_UNCONFIRMED = 5;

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
std::vector<uint8_t> encode_control_frame(
    const FrameHeader &header, const ControlPayload &payload, size_t trailing_bytes,
    const uint8_t *trailing_data = nullptr, std::vector<uint8_t> storage = {}
);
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
// With a private destination, validate the entire reply and copy exactly once on success.
// With a positive expected size, validate the exact result at the end of the
// supplied frame. A null destination leaves that result in the caller's frame.
ControlReplyPayload decode_control_reply(
    const uint8_t *data, size_t size, uint64_t expected_sequence, ControlName expected_control_name,
    uint32_t expected_control_version, uint8_t *destination = nullptr, size_t expected_bytes = 0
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
