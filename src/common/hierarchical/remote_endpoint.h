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
#include <condition_variable>
#include <deque>
#include <optional>
#include <string>
#include <future>
#include <unordered_set>
#include <vector>

#include "remote_wire.h"
#include "worker_manager.h"

class RemoteL3Transport {
public:
    virtual ~RemoteL3Transport() = default;
    virtual void submit_frame(const std::vector<uint8_t> &frame) = 0;
    virtual void submit_control_import(const std::vector<uint8_t> &, const std::function<void()> &) {
        throw std::logic_error("Host FD control requires Direct MPI");
    }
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
    virtual std::vector<uint8_t> take_stage_buffer() { return {}; }
    // A credit miss leaves the encoded frame intact for the next poll.
    virtual bool try_submit_progress_frame(std::vector<uint8_t> &&frame) {
        submit_progress_frame(frame);
        return true;
    }
    virtual bool
    poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) = 0;
    // Abandon an unsent TASK after a credit miss. No command reached the peer.
    virtual void cancel_credit_wait() {}
    virtual void recycle_stage_reply(std::vector<uint8_t>) {}
    virtual bool try_submit_peer_cancel(const std::vector<uint8_t> &) { return true; }
    virtual void request_task_cancel(const remote_l3::FrameHeader &) {}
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

// The receiver may still be accessing the caller's shared mapping.
class HostCopyUnconfirmed : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class DeviceLeaseRejected : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

class RemoteL3Endpoint : public WorkerEndpoint {
public:
    static size_t sub_host_staging_bytes(const TaskArgs &args, const RemoteTaskArgsSidecar &sidecar, bool local_host);
    bool supports_sub_host_fd() const override { return sub_host_socket_.load() >= 0; }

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
    bool control_import_host_fd(const HostCopySource &host) override;
    void control_remote_release_import(const RemoteBufferHandle &handle) override;
    std::vector<uint8_t>
    control_remote_domain(remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes) override;
    void set_sub_host_socket(int fd) override;

private:
    friend struct RemoteEndpointTestPeer;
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

    struct StageCopy {
        HostWriteback view;
        size_t offset;
        bool reads;
        bool writes;
        std::unique_ptr<Tensor> fragmented{};
    };

    struct StageInterval {
        size_t begin;
        size_t end;
    };

    // Truncate only after the last user has released the private mapping.
    struct StageMapping {
        StageMapping() = default;
        StageMapping(const StageMapping &) = delete;
        StageMapping &operator=(const StageMapping &) = delete;
        ~StageMapping();

        bool acquire(size_t size);
        void copy_chunk(std::vector<uint8_t> frame, size_t offset, size_t bytes);
        bool poll_io(RemoteL3Transport &transport);
        bool poll_discard(RemoteL3Transport &transport);
        void copy_loop();
        void finish_io(bool discard);
        void write_chunk();
        void populate(size_t begin, size_t size);

        // One helper consumes one slot at a time. It lives only through this task.
        std::future<void> io;
        std::mutex io_mu;
        std::condition_variable wake;
        size_t offset{0};
        size_t bytes{0};
        bool closing{false};
        bool discard_on_close{false};
        const uint8_t *source{nullptr};
        std::vector<uint8_t> chunk;
        std::optional<bool> discarded;
        bool huge_pages{false};

        int fd{-1};
        uint8_t *address{nullptr};
        size_t capacity{0};
    };

    struct StageView {
        uint32_t index;
        remote_l3::HostStagingRange range;
        std::vector<uint8_t> result{};
        std::vector<StageCopy> copies{};
        std::vector<StageInterval> uploads{};
        std::vector<StageInterval> downloads{};
        std::unique_ptr<uint8_t[]> sparse_result{};
        std::unique_ptr<StageMapping> mapping{};
        bool stream_input{false};
        bool needs_mask{false};

        void plan_intervals();
        void prepare_fragmented();
        void gather(uint8_t *destination, size_t offset, size_t bytes) const;

        uint8_t *data() { return mapping ? mapping->address : (sparse_result ? sparse_result.get() : result.data()); }
        const uint8_t *data() const {
            return mapping ? mapping->address : (sparse_result ? sparse_result.get() : result.data());
        }
    };

    struct HostImport {
        int socket;
        int fd;
        std::string key;
        uint64_t size;
        uint8_t access;

        std::vector<uint8_t> metadata() const;
    };
    std::unordered_set<std::string> host_imports_;         // guarded by command_mu_, scoped to this child
    std::unordered_set<std::string> unconfirmed_imports_;  // same lock, retired by RELEASE_HOST_FD
    enum class StagePhase { IMPORT, OPEN, UPLOAD, TASK, DOWNLOAD, RELEASE, FINISHED };
    enum class StageOwnership { NONE, UNCONFIRMED, ADOPTED };
    struct HostStage {
        StagePhase phase{StagePhase::TASK};
        uint64_t token{0};
        std::vector<HostImport> imports;
        std::vector<StageView> views;
        std::future<void> preparation;
        size_t reserved_bytes{0};  // Includes omitted SUB prefixes until release is confirmed.
        size_t index{0};
        size_t cursor{0};
        std::string error;
        StageOwnership ownership{StageOwnership::NONE};
        bool succeeded{false};
        uint32_t capacity{0};
        uint8_t capabilities{0};
        bool single_inout{false};
        bool shares_host{false};
        unsigned release_attempts{0};
        std::optional<WorkerCompletion> deferred_completion;
        StageMapping *mapping() { return views.size() == 1 ? views.front().mapping.get() : nullptr; }
    };
    uint64_t next_stage_{1};
    // Empty SUB storage, guarded by command_mu_. Only a single backing can borrow it.
    std::vector<uint8_t> stage_image_;
    std::unique_ptr<StageMapping> stage_mapping_;
    // Authenticated during initialization. The Python Worker owns the link through native teardown.
    std::atomic<int> sub_host_socket_{-1};

    struct PendingTask {
        bool occupied{false};
        bool remote_owns_task{false};
        bool launch_reported{false};
        HostStage stage;
        bool l2_draining{false};
        GroupPreparation preparation;
        const std::atomic<bool> *group_failed{nullptr};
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
        const Ring &ring, const TaskSlotState &slot, int32_t group_index, std::vector<HostWriteback> &host_writebacks,
        HostStage &stage
    );
    bool advance_stage();
    bool group_prepared();
    bool stage_command(
        remote_l3::ControlName name, std::vector<uint8_t> bytes, std::vector<uint8_t> &result, size_t chunk_bytes = 0
    );
    void begin_host_stage(HostStage &stage);
    void prepare_copy_regions(const Ring &ring, remote_l3::HostCopyLayout &layout, bool dense, HostStage &stage);
    void append_host_view(
        const TaskArgs &args, int32_t i, const remote_l3::HostCopyLayout &layout,
        const remote_l3::HostStagingRange &staging, bool dense, size_t &remaining_runs,
        remote_l3::RemoteTaskArgsWire &wire, std::vector<HostWriteback> &host_writebacks, HostStage &stage
    );
    // The caller holds command_mu_; this mutates pending_task_ and wakes waiters.
    void finish_progress_command(uint64_t sequence);
    bool try_post_pending_task();
    void try_stage_imports(StagedTask &staged);
    bool progress_staged_task(WorkerEndpointProgress &progress);
    bool has_host_import_locked(const std::string &key) const;
    remote_l3::ControlReplyPayload run_control(
        remote_l3::ControlName control_name, const std::vector<uint8_t> &command_bytes, double timeout_s = -1.0,
        const HostImport *host_import = nullptr
    );
};
