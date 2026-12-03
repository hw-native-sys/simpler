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

#include <atomic>
#include <list>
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
    bool request_scheduler_abort();
    void disable_job_abort() noexcept { job_abort_enabled_ = false; }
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
    void transport_failure(const char *message) noexcept;
    void abort_if_requested() noexcept;
    void receive_one();
    void handle_receive();
    void post_one();
    void start_send(int rank, MpiDirectTag tag, const Bytes &bytes, MPI_Request &request);

    std::shared_ptr<MpiDirectTransportHub> hub_;
    MPI_Comm comm_{MPI_COMM_NULL};
    size_t child_count_;
    double health_timeout_s_;
    bool job_abort_enabled_{true};
    std::atomic<bool> scheduler_owned_{false};
    std::atomic<bool> failed_{false};
    std::atomic<bool> abort_requested_{false};
    // Only the current MPI owner mutates request state. Send buffers remain alive until MPI_Test completes.
    std::list<Send> sends_;
    MPI_Request receive_{MPI_REQUEST_NULL};
    MPI_Status source_{};
    Bytes incoming_;
    std::unordered_set<int> children_ready_;
    std::unordered_map<int, Bytes> shutdown_pending_;
};
