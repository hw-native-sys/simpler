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

#include <functional>
#include <memory>
#include <mutex>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <optional>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "mpi_group_mailbox.h"
#include "remote_wire.h"
#include "worker_manager.h"

class RemoteL3Transport {
public:
    virtual ~RemoteL3Transport() = default;
    virtual void submit_frame(const std::vector<uint8_t> &frame) = 0;
    virtual bool try_submit_lease_frame(const std::vector<uint8_t> &frame) {
        submit_frame(frame);
        return true;
    }
    virtual std::vector<uint8_t>
    wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s = -1.0) = 0;
    virtual std::vector<uint8_t> wait_for_recoverable_control_reply(uint64_t sequence, double timeout_s) {
        return wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, sequence, timeout_s);
    }
    virtual std::optional<std::vector<uint8_t>> wait_for_lease_reply(uint64_t sequence, double timeout_s) {
        return wait_for_reply(remote_l3::FrameType::CONTROL_REPLY, sequence, timeout_s);
    }
    virtual double command_timeout_s() const { return 30.0; }
    virtual void submit_progress_frame(const std::vector<uint8_t> &frame) = 0;
    virtual bool supports_deferred_progress() const { return false; }
    virtual uint32_t task_pipeline_depth() const { return 1; }
    virtual bool reports_task_capacity() const { return false; }
    virtual bool try_submit_staging_frame(const std::vector<uint8_t> &) { return false; }
    virtual bool try_submit_staging_import(const std::vector<uint8_t> &, const std::function<void()> &) {
        return false;
    }
    virtual int32_t poll_staging_reply(uint64_t) { return 0; }
    virtual bool try_submit_progress_frame(const std::vector<uint8_t> &frame) {
        submit_progress_frame(frame);
        return true;
    }
    virtual bool
    poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) = 0;
    virtual bool try_submit_peer_cancel(const std::vector<uint8_t> &) { return true; }
    virtual bool supports_group_batch() const { return false; }
    virtual void request_task_cancel(const remote_l3::FrameHeader &) {}
    virtual void submit_group_progress_frame(
        const std::vector<uint8_t> &frame, uint64_t task_slot, int32_t group_index, int32_t group_size
    );
    virtual void shutdown() {}
};

class DeviceLeaseControlNotSent : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeviceLeaseReplyPending : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeviceLeaseRejected : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class RemoteL3SocketTransport : public RemoteL3Transport {
public:
    RemoteL3SocketTransport(
        std::string host, uint16_t port, std::string health_host, uint16_t health_port, double attach_timeout_s,
        double runtime_timeout_s
    );
    ~RemoteL3SocketTransport() override;

    void expect_hello_ready(uint64_t session_id, int32_t worker_id, const std::string &comm_profile);
    void request_task_cancel(const remote_l3::FrameHeader &header) override;
    void submit_frame(const std::vector<uint8_t> &frame) override;
    std::vector<uint8_t>
    wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s = -1.0) override;
    double command_timeout_s() const override { return runtime_timeout_s_; }
    void submit_progress_frame(const std::vector<uint8_t> &frame) override;
    bool poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) override;
    void shutdown() override;

    // Read-only test seam: records the actual deadline passed into the most
    // recent frame read, so deadline selection can be asserted without timing
    // the host running the test.
    bool last_read_used_attach_deadline_for_test() const { return last_read_deadline_ == attach_deadline_; }

private:
    std::string host_;
    uint16_t port_{0};
    std::string health_host_;
    uint16_t health_port_{0};
    // Startup-budget clock for the attach phase (command-connect, HELLO read,
    // health-connect all share attach_deadline_) vs the per-command runtime
    // timeout for post-attach frame I/O and the health-monitor loop.
    double attach_timeout_s_{30.0};
    double runtime_timeout_s_{30.0};
    std::chrono::steady_clock::time_point attach_deadline_{};
    int fd_{-1};
    int health_fd_{-1};
    int cancel_wake_[2]{-1, -1};
    std::thread health_thread_;
    std::atomic<bool> health_stop_{false};
    std::atomic<bool> health_failed_{false};
    std::atomic<uint64_t> cancel_sequence_{0};
    bool accepts_cancel_{false};
    std::mutex health_mu_;
    std::string health_error_;
    std::vector<uint8_t> progress_write_;
    size_t progress_write_offset_{0};
    std::vector<uint8_t> progress_read_;
    size_t progress_read_offset_{0};
    size_t progress_read_size_{remote_l3::FRAME_HEADER_BYTES};
    std::chrono::steady_clock::time_point progress_deadline_{};
    std::chrono::steady_clock::time_point last_read_deadline_{};
    bool progress_command_active_{false};

    void connect_socket();
    void close_socket();
    void start_health_monitor(uint64_t session_id, int32_t worker_id);
    void stop_health_monitor();
    void mark_health_failed(const std::string &message);
    void check_health();
    void wait_readable(std::chrono::steady_clock::time_point deadline);
    void wait_writable(std::chrono::steady_clock::time_point deadline);
    void write_all(const uint8_t *data, size_t size, std::chrono::steady_clock::time_point deadline);
    std::vector<uint8_t> read_frame(std::chrono::steady_clock::time_point deadline);
    void reset_progress_command() noexcept;
};

class MpiGroupMailboxChannel {
public:
    MpiGroupMailboxChannel(
        void *mailbox, size_t mailbox_bytes, int32_t world_size, int mpirun_pid, double runtime_timeout_s
    );

    std::vector<uint8_t> exchange(const std::vector<uint8_t> &frame, int32_t target_rank);
    std::vector<uint8_t>
    exchange_group_task(const std::vector<uint8_t> &frame, int32_t target_rank, uint64_t task_slot, int32_t group_size);
    void shutdown(const std::vector<uint8_t> &frame);
    void request_task_cancel(int32_t rank, uint64_t command_sequence);
    bool terminal() const;

private:
    uint8_t *mailbox_{nullptr};
    size_t mailbox_bytes_{0};
    int32_t world_size_{0};
    int mpirun_pid_{-1};
    double runtime_timeout_s_{30.0};
    uint64_t next_sequence_{1};
    std::mutex cancel_mu_;
    uint64_t active_task_sequence_{0};
    struct RankCommand {
        uint64_t active{0};
        uint64_t cancelled{0};
    };
    std::vector<RankCommand> rank_commands_;
    bool shutdown_sent_{false};
    mutable std::mutex lane_mu_;
    std::mutex group_mu_;
    std::condition_variable group_cv_;
    bool group_active_{false};
    bool group_done_{false};
    bool group_leader_running_{false};
    uint64_t group_task_slot_{0};
    int32_t group_arrived_{0};
    int32_t group_departed_{0};
    std::vector<std::vector<uint8_t>> group_frames_;
    std::vector<std::vector<uint8_t>> group_replies_;
    std::exception_ptr group_error_;

    int32_t load_i32(size_t offset) const;
    void store_i32(size_t offset, int32_t value);
    // Wakes the rank-0 futex wait parked on the request-state word.
    void wake_request_waiter();
    uint32_t read_u32(size_t offset) const;
    uint64_t read_u64(size_t offset) const;
    void write_u32(size_t offset, uint32_t value);
    void write_u64(size_t offset, uint64_t value);
    std::string terminal_reason() const;
    void mark_terminal(const std::string &reason);
    void kill_mpirun_group() const;
    std::vector<std::vector<uint8_t>> run_exchange(
        const std::vector<std::vector<uint8_t>> &frames, mpi_group_mailbox::Opcode opcode,
        mpi_group_mailbox::Target target, int32_t target_rank
    );
};

class MpiGroupMailboxTransport : public RemoteL3Transport {
public:
    MpiGroupMailboxTransport(std::shared_ptr<MpiGroupMailboxChannel> channel, int32_t target_rank);
    ~MpiGroupMailboxTransport() override;

    void submit_frame(const std::vector<uint8_t> &frame) override;
    std::vector<uint8_t>
    wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s = -1.0) override;
    void submit_progress_frame(const std::vector<uint8_t> &frame) override;
    bool poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) override;
    bool supports_group_batch() const override { return true; }
    void request_task_cancel(const remote_l3::FrameHeader &header) override {
        channel_->request_task_cancel(target_rank_, header.sequence);
    }
    void submit_group_progress_frame(
        const std::vector<uint8_t> &frame, uint64_t task_slot, int32_t group_index, int32_t group_size
    ) override;
    void shutdown() override;

private:
    // One in-flight progress command runs on progress_thread_ so the
    // scheduler's submit/poll never blocks: the channel's group rendezvous
    // waits for every rank's frame, and those frames arrive one per
    // endpoint from the same scheduler thread.
    struct ProgressRequest {
        std::vector<uint8_t> frame;
        bool group{false};
        uint64_t task_slot{0};
        int32_t group_size{0};
    };

    void start_progress(ProgressRequest request);
    void progress_worker();

    std::shared_ptr<MpiGroupMailboxChannel> channel_;
    int32_t target_rank_{-1};
    std::vector<uint8_t> pending_frame_;
    bool pending_{false};

    std::thread progress_thread_;
    std::mutex progress_mu_;
    std::condition_variable progress_cv_;
    bool progress_active_{false};
    bool progress_done_{false};
    bool progress_stop_{false};
    ProgressRequest progress_request_;
    std::vector<uint8_t> progress_reply_;
    std::exception_ptr progress_error_;
};

class RemoteL3Endpoint : public WorkerEndpoint {
public:
    RemoteL3Endpoint(
        int32_t worker_id, uint64_t session_id, std::string transport_name,
        std::unique_ptr<RemoteL3Transport> transport, WorkerEndpointKind endpoint_kind = WorkerEndpointKind::REMOTE_L3,
        bool stage_l3_host_buffers = false, bool stage_l2_host_none = false, bool local_host = false
    );

    const WorkerEndpointCaps &caps() const override { return caps_; }
    bool group_host_ready(const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar) const override;
    const char *task_publication_blocker() override;
    void submit_progress(Ring *ring, const WorkerDispatch &dispatch) override;
    bool poll_progress(WorkerEndpointProgress &progress) override;
    bool activate_progress(RunId run_id) override { return activate_dispatch(run_id, 0); }
    bool activate_dispatch(RunId run_id, uint64_t token) override;
    size_t available_staging_transport() override;
    void request_progress_stop() noexcept override;
    void report_progress_error(const std::string &reason) noexcept override;
    bool report_submission_error(const WorkerDispatch &dispatch, const std::string &reason) noexcept override;
    void request_peer_cancel(RunId run_id) override;
    void cancel_staged_progress(RunId run_id) override { request_peer_cancel(run_id); }
    void shutdown_child() override;
    void control_prepare(const uint8_t *digest) override;
    void control_generic(
        uint64_t sub_cmd, const char *shm_name, size_t payload_size, double timeout_s, const uint8_t *digest
    ) override;
    uint64_t control_committed_device_memory() override;
    DeviceMemoryInfo control_device_memory_info() override;
    DfxFlushReport control_dfx_flush(double timeout_s) override;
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
    std::vector<uint8_t> control_remote_domain(
        remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, bool group_target = false
    ) override;

private:
    WorkerEndpointCaps caps_;
    uint64_t session_id_{0};
    std::unique_ptr<RemoteL3Transport> transport_;
    remote_l3::OrderedCommandLane command_lane_;
    mutable std::mutex command_mu_;
    std::condition_variable command_cv_;

    struct HostWriteback {
        uint8_t *destination;
        size_t size;
        size_t element_size{1};
        std::vector<bool> mask{};
    };

    struct StageView {
        uint32_t index;
        remote_l3::HostStagingRange range;
        size_t element_size{1};
        std::vector<bool> mask{};
        std::vector<uint8_t> result{};
    };

    struct HostImport {
        int socket;
        int fd;
        std::string key;
        uint64_t size;
        uint8_t access;

        std::vector<uint8_t> metadata() const;
    };
    std::unordered_set<std::string> host_imports_;  // guarded by command_mu_, scoped to this child
    enum class StagePhase { IMPORT, OPEN, UPLOAD, TASK, DOWNLOAD, RELEASE, FINISHED };
    enum class StageOwnership { NONE, UNCONFIRMED, ADOPTED };
    struct HostStage {
        StagePhase phase{StagePhase::TASK};
        uint64_t token{0};
        std::vector<HostImport> imports;
        std::vector<StageView> views;
        size_t index{0};
        size_t cursor{0};
        std::string error;
        StageOwnership ownership{StageOwnership::NONE};
        bool succeeded{false};
        uint32_t capacity{0};
        unsigned release_attempts{0};
    };
    uint64_t next_stage_{1};

    struct PendingTask {
        bool occupied{false};
        bool remote_owns_task{false};
        bool launch_reported{false};
        HostStage stage;
        TaskSlotState *group{nullptr};
        bool arrived{false};
        bool peer_cancel_requested{false};
        bool peer_cancel_sent{false};
        WorkerDispatch dispatch{};
        RunId run_id{INVALID_RUN_ID};
        uint64_t sequence{0};
        remote_l3::FrameType frame_type{remote_l3::FrameType::TASK};
        std::vector<uint8_t> payload;
        std::vector<uint8_t> frame;
        std::vector<HostWriteback> host_writebacks;
        // Only the validated head can still report preparation while its cancellation is in flight.
        uint64_t cancelling_promotion{0};

        // The command owns a sequence while its encoded frame waits for send credit.
        bool posted() const { return sequence != 0 && frame.empty(); }
    } pending_task_;
    struct PendingLeaseReply {
        uint64_t sequence;
        remote_l3::ControlName command_name;
        std::vector<uint8_t> command_bytes;
    };
    std::optional<PendingLeaseReply> pending_lease_reply_;
    static constexpr char kPendingLeaseTaskError[] =
        "RemoteL3Endpoint: reconcile the device lease before submitting a task";
    struct StagedTask {
        WorkerDispatch dispatch;
        RunId run_id;
        std::vector<uint8_t> payload;
        std::vector<HostWriteback> host_writebacks;
        std::vector<HostImport> imports;
        enum class Phase { LOCAL, IMPORTING, AWAITING_ACK, QUEUED, VALIDATED, PREPARED, LAUNCH_SENT, CANCEL_SENT };
        Phase phase{Phase::LOCAL};
        bool cancelled{false};
        size_t importing{0};
    };
    std::deque<StagedTask> staged_tasks_;
    bool control_active_{false};
    bool progress_stop_requested_{false};
    std::string progress_stop_reason_;

    remote_l3::TaskPayloadWire build_task_payload(
        const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks, HostStage &stage
    );
    bool advance_stage();
    bool group_prepared();
    bool stage_command(remote_l3::ControlName name, std::vector<uint8_t> bytes, std::vector<uint8_t> &result);
    static remote_l3::TaskPayloadWire build_sub_task_payload(
        const Ring &ring, const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks
    );
    // The caller holds command_mu_; this mutates pending_task_ and wakes waiters.
    void finish_progress_command(uint64_t sequence);
    bool try_post_pending_task();
    void try_stage_imports(StagedTask &staged);
    bool progress_staged_task(WorkerEndpointProgress &progress);
    remote_l3::ControlReplyPayload run_control(
        remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, bool group_target = false,
        double timeout_s = -1.0
    );
};

class MpiGroupMailboxEndpoint final : public RemoteL3Endpoint {
public:
    MpiGroupMailboxEndpoint(
        int32_t worker_id, uint64_t session_id, int32_t rank, std::shared_ptr<MpiGroupMailboxChannel> channel
    );
};
