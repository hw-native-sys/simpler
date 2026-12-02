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

#include <memory>
#include <mutex>
#include <optional>
#include <condition_variable>
#include <map>
#include <deque>
#include <exception>
#include <string>
#include <vector>

#include "remote_wire.h"
#include "worker_manager.h"

class RemoteL3Transport {
public:
    virtual ~RemoteL3Transport() = default;
    virtual void submit_frame(const std::vector<uint8_t> &frame, std::optional<double> timeout_s = std::nullopt) = 0;
    virtual std::vector<uint8_t> wait_for_reply(
        remote_l3::FrameType frame_type, uint64_t sequence, std::optional<double> timeout_s = std::nullopt
    ) = 0;
    virtual void submit_progress_frame(const std::vector<uint8_t> &frame) = 0;
    virtual bool
    poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) = 0;
    virtual void shutdown() {}
};

class RemoteL3Endpoint : public WorkerEndpoint {
public:
    RemoteL3Endpoint(
        int32_t worker_id, uint64_t session_id, std::string transport_name,
        std::unique_ptr<RemoteL3Transport> transport, WorkerEndpointKind endpoint_kind = WorkerEndpointKind::REMOTE_L3,
        uint32_t resource_sets = 1, uint32_t process_id = 0
    );

    const WorkerEndpointCaps &caps() const override { return caps_; }
    MpiChipSnapshot chip_snapshot() override;
    void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override;
    bool poll_progress(WorkerEndpointProgress &progress) override;
    size_t available_request_transport() override;
    void progress_observations() override;
    bool activate_progress(RunId run_id) override;
    void request_observation(RunId run_id) override;
    void request_peer_cancel(RunId run_id) override;
    void request_progress_stop() noexcept override;
    void report_progress_error(const std::string &reason) noexcept override;
    bool report_submission_error(const WorkerDispatch &dispatch, const std::string &reason) noexcept override;
    void shutdown_child() override;
    void control_prepare(const uint8_t *digest) override;
    void control_remote_prepare_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest,
        const void *payload, size_t payload_size
    ) override;
    void control_remote_commit_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    ) override;
    void control_remote_abort_register(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    ) override;
    void control_remote_unregister(
        remote_l3::RemoteRegistryTarget target_registry, CallableKind callable_kind, const uint8_t *digest
    ) override;
    DfxFlushReport control_dfx_flush(double timeout_s) override;
    uint64_t control_committed_device_memory() override;
    DeviceMemoryInfo control_device_memory_info() override;
    RemoteBufferHandle control_remote_malloc(size_t size) override;
    void control_remote_free(const RemoteBufferHandle &handle) override;
    void
    control_remote_copy_to(const RemoteBufferHandle &handle, uint64_t offset, const void *src, size_t size) override;
    void control_remote_copy_from(void *dst, const RemoteBufferHandle &handle, uint64_t offset, size_t size) override;
    RemoteBufferExport control_remote_export(
        const RemoteBufferHandle &handle, uint64_t offset, uint64_t size, uint32_t access_flags,
        const std::string &transport_profile
    ) override;
    RemoteBufferHandle control_remote_import(
        int32_t importer_worker_id, const RemoteBufferExport &export_desc, uint32_t requested_access_flags
    ) override;
    void control_remote_release_import(const RemoteBufferHandle &handle) override;
    std::vector<uint8_t>
    control_remote_resource(remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes) override;

private:
    WorkerEndpointCaps caps_;
    uint64_t session_id_{0};
    int32_t route_id_;
    std::unique_ptr<RemoteL3Transport> transport_;
    remote_l3::OrderedCommandLane command_lane_;
    std::mutex command_mu_;
    std::condition_variable command_cv_;

    struct PendingTask {
        WorkerDispatch dispatch{};
        RunId run_id{INVALID_RUN_ID};
        uint32_t group_size{0};
        bool activation_sent{false};
        bool observation_sent{false};
        WorkerPreparationDisposition preparation{WorkerPreparationDisposition::NONE};
        bool accepted{false};
        bool ended{false};
        uint32_t slot{0};
        uint64_t generation{0};
        uint64_t leaf_dispatch{0};
        uint32_t capacity{0};
        MpiTaskReceipt receipt(uint64_t sequence) const;
    };
    std::map<uint64_t, PendingTask> tasks_;
    uint32_t process_id_{0};
    std::deque<MpiTaskReceipt> terminal_receipts_;
    bool signal_run(RunId run, remote_l3::FrameType type);
    size_t available_task_credit_locked() const;
    uint64_t last_installed_sequence_{0};
    bool progress_stop_requested_{false};
    std::string progress_stop_reason_;

    remote_l3::TaskPayloadWire build_task_payload(const TaskSlotState &slot, const WorkerDispatch &dispatch) const;
    // The caller holds command_mu_; this mutates pending_task_ and wakes waiters.
    void finish_progress_command(uint64_t sequence);
    remote_l3::ControlReplyPayload run_control(
        remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes,
        std::optional<double> timeout_s = std::nullopt
    );
};
