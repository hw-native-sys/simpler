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

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <unordered_map>
#include <vector>

#include "remote_endpoint.h"

enum class MpiDirectTag : int32_t {
    COMMAND_REQUEST = 1,
    COMMAND_REPLY = 2,
    HEALTH = 3,
    LIFECYCLE = 4,
};

struct MpiDirectOutboundFrame {
    uint64_t ticket{0};
    int32_t target_rank{-1};
    MpiDirectTag tag{MpiDirectTag::COMMAND_REQUEST};
    std::vector<uint8_t> frame;
};

struct MpiDirectSessionSnapshot {
    bool closed{false};
    std::string terminal_error;
    std::vector<int32_t> unavailable_workers;
};

class MpiDirectTransportHub {
public:
    explicit MpiDirectTransportHub(size_t max_pending_frame_bytes);
    void enable_scheduler_progress() { scheduler_progress_ = true; }

    void register_route(
        int32_t worker_id, int32_t mpi_rank, uint64_t session_id, const std::string &comm_profile,
        uint32_t staging_limit = 0
    );
    std::optional<MpiDirectOutboundFrame> poll_outbound(double timeout_s);
    void complete_outbound(uint64_t ticket);
    void complete_native_outbound(uint64_t ticket, std::vector<uint8_t> frame);
    void deliver(int32_t source_rank, MpiDirectTag tag, const std::vector<uint8_t> &frame);
    void deliver_native(int32_t source_rank, MpiDirectTag tag, std::vector<uint8_t> &frame);
    void check_health(double timeout_s);
    void fail(const std::string &message);
    void close();

    uint32_t staging_grant() const;
    size_t pending_frame_bytes() const;
    bool terminal() const;
    bool all_routes_shutdown() const;
    std::string terminal_error() const;
    MpiDirectSessionSnapshot session_snapshot() const;

private:
    friend class MpiDirectTransport;

    struct StagingReceipt {
        remote_l3::FrameType request;
        std::chrono::steady_clock::time_point deadline;
        uint8_t disposition{0};
        uint64_t preceding_promotions{0};
    };

    struct Route {
        int32_t worker_id{-1};
        int32_t mpi_rank{-1};
        uint64_t session_id{0};
        std::string comm_profile;
        uint32_t staging_limit{0};
        std::vector<uint8_t> send_spare;
        std::deque<std::vector<uint8_t>> replies;
        std::unordered_map<uint64_t, StagingReceipt> staging_replies;
        // Staging receipts and promotions share the MPI reply tag but have separate consumers.
        uint64_t promotions_received{0};
        uint64_t promotions_consumed{0};
        std::deque<std::vector<uint8_t>> lifecycle;
        std::set<uint64_t> expired_control_replies;
        std::chrono::steady_clock::time_point last_health{};
        std::string terminal_error;
        bool shutdown_enqueued{false};
        bool accepts_cancel{false};
    };

    void route_frame(
        int32_t source_rank, MpiDirectTag tag, const std::vector<uint8_t> &frame, std::vector<uint8_t> *receive_slot
    );
    std::vector<uint8_t> receive_spare_;
    void cancel_route(int32_t worker_id, const std::string &message);
    template <typename Frame>
    bool enqueue(
        int32_t worker_id, MpiDirectTag tag, Frame &&frame, double timeout_s, double staging_timeout_s = 0.0,
        const std::function<void()> &send_fd = {}
    );
    std::optional<std::vector<uint8_t>> receive(
        int32_t worker_id, remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s,
        bool discard_late_control_reply = false, bool keep_pending = false
    );
    int32_t poll_staging_reply(int32_t worker_id, uint64_t token);
    uint64_t
    expect_hello_ready(int32_t worker_id, double timeout_s, bool remote_chip = false, bool l3_host_args = false);
    void throw_if_terminal_locked() const;
    void throw_if_route_terminal_locked(const Route &route) const;
    void fail_locked(const std::string &message);
    [[noreturn]] void raise_locked(const std::string &message);

    bool scheduler_progress_{false};
    size_t max_pending_frame_bytes_{0};
    size_t pending_frame_bytes_{0};
    uint64_t next_ticket_{1};
    bool closed_{false};
    std::string terminal_error_;
    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<MpiDirectOutboundFrame> outbound_;
    struct InFlight {
        size_t bytes;
        int32_t target_rank;
    };
    std::unordered_map<uint64_t, InFlight> in_flight_;
    size_t spare_bytes_{0};
    std::unordered_map<int32_t, Route> routes_by_worker_;
    std::unordered_map<int32_t, int32_t> worker_by_rank_;
};

class MpiDirectTransport : public RemoteL3Transport {
public:
    MpiDirectTransport(
        std::shared_ptr<MpiDirectTransportHub> hub, int32_t worker_id, double attach_timeout_s,
        double runtime_timeout_s, bool deferred_progress = false
    );

    void expect_hello_ready(bool remote_chip = false, bool l3_host_args = false);
    void submit_frame(const std::vector<uint8_t> &frame) override;
    void submit_control_import(const std::vector<uint8_t> &frame, const std::function<void()> &send_fd) override;
    bool try_submit_lease_frame(const std::vector<uint8_t> &frame) override;
    std::vector<uint8_t>
    wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s = -1.0) override;
    std::vector<uint8_t> wait_for_recoverable_control_reply(uint64_t sequence, double timeout_s) override;
    std::optional<std::vector<uint8_t>> wait_for_lease_reply(uint64_t sequence, double timeout_s) override;
    double command_timeout_s() const override { return runtime_timeout_s_; }
    void submit_progress_frame(const std::vector<uint8_t> &frame) override;
    bool supports_deferred_progress() const override { return deferred_progress_; }
    uint32_t task_pipeline_depth() const override { return task_pipeline_depth_; }
    bool reports_task_capacity() const override { return reports_task_capacity_; }
    bool try_submit_staging_frame(const std::vector<uint8_t> &frame) override;
    bool try_submit_staging_import(const std::vector<uint8_t> &frame, const std::function<void()> &send_fd) override;
    int32_t poll_staging_reply(uint64_t token) override;
    std::vector<uint8_t> take_stage_buffer() override;
    bool try_submit_progress_frame(std::vector<uint8_t> &&frame) override;
    void cancel_credit_wait() override { credit_deadline_.reset(); }
    void recycle_stage_reply(std::vector<uint8_t> frame) override;
    bool try_submit_peer_cancel(const std::vector<uint8_t> &frame) override;
    void request_task_cancel(const remote_l3::FrameHeader &header) override;
    bool poll_progress_reply(remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply) override;
    void shutdown() override;

private:
    std::shared_ptr<MpiDirectTransportHub> hub_;
    int32_t worker_id_{-1};
    double attach_timeout_s_{0.0};
    double runtime_timeout_s_{0.0};
    bool deferred_progress_{false};
    uint32_t task_pipeline_depth_{1};
    bool reports_task_capacity_{false};
    bool stage_fd_{false};
    std::chrono::steady_clock::time_point progress_deadline_{};
    std::optional<std::chrono::steady_clock::time_point> credit_deadline_;
    std::vector<uint8_t> deferred_cancel_;
    std::atomic<bool> progress_active_{false};
    std::atomic<bool> closed_{false};
};
