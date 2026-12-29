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

#include <mpi.h>

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <list>
#include <optional>
#include <unordered_set>

#include "mpi_direct_transport.h"
#include "scheduler.h"

class MpiDirectProgress final : public SchedulerTransportProgress {
public:
    MpiDirectProgress(
        std::shared_ptr<MpiDirectTransportHub> hub, int comm, size_t child_count, double health_timeout_s
    );

    static std::string library_version();
    void bootstrap(double timeout_s);
    void drain(double timeout_s);
    void fail(const std::string &reason);
    void bind_parent(int rank);
    bool has_parent_route() const noexcept override { return parent_rank_ >= 0; }
    void send_to_parent(int tag, std::vector<uint8_t> bytes, double timeout_s);
    std::optional<std::pair<int, std::vector<uint8_t>>> receive_from_parent(double timeout_s, bool health);
    void scheduler_started() noexcept override { scheduler_owned_.store(true, std::memory_order_release); }
    void scheduler_stopped() noexcept override { scheduler_owned_.store(false, std::memory_order_release); }
    void poll() noexcept override;
    void post() noexcept override;

private:
    using Clock = std::chrono::steady_clock;
    using Bytes = std::vector<uint8_t>;

    struct Send {
        MPI_Request request{MPI_REQUEST_NULL};
        uint64_t ticket{0};
        Bytes bytes;
    };

    void check_main_owner() const;
    void rethrow_failure() const;
    void drive_until(double timeout_s, const char *operation, const std::function<bool()> &complete);
    bool record_failure(const std::string &reason);
    void transport_failure(const char *message) noexcept;
    struct Receive {
        MPI_Request request{MPI_REQUEST_NULL};
        MPI_Status source{};
        Bytes bytes;
        Bytes small;
        bool use_small{false};

        Bytes &buffer() { return use_small ? small : bytes; }
    };

    void poll_receives();
    void handle_receive(Receive &frame);
    void post_one();
    void post_parent_frame();
    void start_send(int rank, MpiDirectTag tag, const Bytes &bytes, MPI_Request &request);

    std::shared_ptr<MpiDirectTransportHub> hub_;
    MPI_Comm comm_{MPI_COMM_NULL};
    size_t child_count_;
    double health_timeout_s_;
    std::atomic<bool> scheduler_owned_{false};
    std::atomic<bool> failed_{false};
    // Only the current MPI owner mutates request state. Send buffers remain alive until MPI_Test completes.
    std::list<Send> sends_;
    // The active prefix is in probe order. Each slot owns at most one wire frame.
    std::array<Receive, 4> receives_;
    size_t receive_count_{0};
    std::unordered_set<int> children_ready_;
    std::unordered_map<int, Bytes> shutdown_pending_;
    int parent_rank_{-1};
    // The rank command loop and heartbeat producer enqueue parent frames.
    // Only the MPI owner sends them and advances child routes.
    std::mutex parent_mu_;
    std::condition_variable parent_cv_;
    std::deque<std::pair<int, Bytes>> parent_inbound_;
    std::deque<std::pair<int, Bytes>> parent_health_inbound_;
    std::optional<std::pair<int, Bytes>> parent_outbound_;
    bool parent_send_in_flight_{false};
};
