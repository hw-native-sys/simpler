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
#include "mpi_direct_progress.h"

#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
void check_mpi(int result, const char *operation) {
    if (result != MPI_SUCCESS) {
        throw std::runtime_error(std::string(operation) + " failed with MPI error " + std::to_string(result));
    }
}
}  // namespace

std::string MpiDirectProgress::library_version() {
    char version[MPI_MAX_LIBRARY_VERSION_STRING];
    int length = 0;
    check_mpi(MPI_Get_library_version(version, &length), "MPI_Get_library_version");
    return std::string(version, static_cast<size_t>(length));
}

MpiDirectProgress::MpiDirectProgress(
    std::shared_ptr<MpiDirectTransportHub> hub, int comm, size_t child_count, double health_timeout_s
) :
    hub_(std::move(hub)),
    child_count_(child_count),
    health_timeout_s_(health_timeout_s) {
    hub_->enable_scheduler_progress();
    int initialized = 0;
    check_mpi(MPI_Initialized(&initialized), "MPI_Initialized");
    if (!initialized) throw std::runtime_error("Native MPI library is not initialized");
    comm_ = MPI_Comm_f2c(static_cast<MPI_Fint>(comm));
    if (comm_ == MPI_COMM_NULL) throw std::runtime_error("Native MPI communicator is null");
}

void MpiDirectProgress::check_main_owner() const {
    if (scheduler_owned_.load(std::memory_order_acquire)) {
        throw std::logic_error("Scheduler owns MPI progress");
    }
}

void MpiDirectProgress::fail(const std::string &reason) { record_failure(reason); }

bool MpiDirectProgress::record_failure(const std::string &reason) {
    {
        std::lock_guard lock(parent_mu_);
        if (failed_.load(std::memory_order_relaxed)) return false;
        hub_->fail(reason);
        failed_.store(true, std::memory_order_release);
    }
    parent_cv_.notify_all();
    return true;
}

void MpiDirectProgress::bind_parent(int rank) {
    check_main_owner();
    if (rank < 0 || parent_rank_ >= 0) throw std::invalid_argument("Invalid MPI parent route");
    parent_rank_ = rank;
}

void MpiDirectProgress::send_to_parent(int tag, Bytes bytes, double timeout_s) {
    if (parent_rank_ < 0) throw std::logic_error("MPI parent route was not configured");
    std::unique_lock lock(parent_mu_);
    const bool ready = parent_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [this] {
        return failed_.load(std::memory_order_acquire) || !parent_outbound_;
    });
    rethrow_failure();
    if (!ready) throw std::runtime_error("MPI parent send queue timed out");
    parent_outbound_.emplace(tag, std::move(bytes));
}

std::optional<std::pair<int, MpiDirectProgress::Bytes>>
MpiDirectProgress::receive_from_parent(double timeout_s, bool health) {
    if (parent_rank_ < 0) throw std::logic_error("MPI parent route was not configured");
    std::unique_lock lock(parent_mu_);
    auto &inbound = health ? parent_health_inbound_ : parent_inbound_;
    parent_cv_.wait_for(lock, std::chrono::duration<double>(timeout_s), [this, &inbound] {
        return failed_.load(std::memory_order_acquire) || !inbound.empty();
    });
    rethrow_failure();
    if (inbound.empty()) return std::nullopt;
    auto frame = std::move(inbound.front());
    inbound.pop_front();
    return frame;
}

void MpiDirectProgress::transport_failure(const char *message) noexcept {
    if (!record_failure(message)) return;
    std::fprintf(stderr, "MPI progress failure: %s\n", message);
    std::fflush(stderr);
}

void MpiDirectProgress::rethrow_failure() const {
    if (failed_.load(std::memory_order_acquire)) throw std::runtime_error(hub_->terminal_error());
}

void MpiDirectProgress::drive_until(double timeout_s, const char *operation, const std::function<bool()> &complete) {
    check_main_owner();
    const auto deadline = Clock::now() + std::chrono::duration<double>(timeout_s);
    do {
        rethrow_failure();
        if (complete()) return;
        poll();
        post();
        if (Clock::now() >= deadline) throw std::runtime_error(std::string(operation) + " timed out");
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    } while (true);
}

void MpiDirectProgress::bootstrap(double timeout_s) {
    drive_until(timeout_s, "MPI HELLO", [this] {
        return children_ready_.size() == child_count_;
    });
}

void MpiDirectProgress::drain(double timeout_s) {
    drive_until(timeout_s, "MPI shutdown drain", [this] {
        std::lock_guard lock(parent_mu_);
        return sends_.empty() && shutdown_pending_.empty() && receive_count_ == 0 && hub_->pending_frame_bytes() == 0 &&
               !parent_outbound_;
    });
}

void MpiDirectProgress::start_send(int rank, MpiDirectTag tag, const Bytes &bytes, MPI_Request &request) {
    check_mpi(
        MPI_Isend(bytes.data(), static_cast<int>(bytes.size()), MPI_BYTE, rank, static_cast<int>(tag), comm_, &request),
        "MPI_Isend"
    );
}

void MpiDirectProgress::post_one() {
    if (auto outbound = hub_->poll_outbound(0.0)) {
        auto &send = sends_.emplace_back();
        send.ticket = outbound->ticket;
        send.bytes = std::move(outbound->frame);
        if (outbound->tag == MpiDirectTag::LIFECYCLE) shutdown_pending_.emplace(outbound->target_rank, send.bytes);
        start_send(outbound->target_rank, outbound->tag, send.bytes, send.request);
    }
}

void MpiDirectProgress::post_parent_frame() {
    if (parent_rank_ < 0 || parent_send_in_flight_) return;
    std::optional<std::pair<int, Bytes>> frame;
    {
        std::lock_guard lock(parent_mu_);
        frame = std::exchange(parent_outbound_, std::nullopt);
    }
    if (!frame) return;
    parent_cv_.notify_all();
    auto &send = sends_.emplace_back();
    send.bytes = std::move(frame->second);
    parent_send_in_flight_ = true;
    start_send(parent_rank_, static_cast<MpiDirectTag>(frame->first), send.bytes, send.request);
}

void MpiDirectProgress::post() noexcept {
    if (failed_.load(std::memory_order_acquire)) return;
    try {
        post_parent_frame();
        for (int posted = 0; posted < 8 && hub_->pending_frame_bytes(); ++posted) {
            const auto before = sends_.size();
            post_one();
            if (sends_.size() == before) break;
        }
    } catch (const std::exception &error) {
        transport_failure(error.what());
    }
}

void MpiDirectProgress::handle_receive(Receive &frame) {
    auto &bytes = frame.buffer();
    const auto tag = static_cast<MpiDirectTag>(frame.source.MPI_TAG);
    const auto source = frame.source.MPI_SOURCE;
    if (source == parent_rank_) {
        {
            std::lock_guard lock(parent_mu_);
            auto &inbound = tag == MpiDirectTag::HEALTH ? parent_health_inbound_ : parent_inbound_;
            // LAUNCH of a staged callback and ACTIVATE of its result lane
            // may arrive together when the preceding request retires.
            const size_t limit = tag == MpiDirectTag::HEALTH ? 1 : 2;
            if (inbound.size() >= limit) throw std::runtime_error("MPI parent sent overlapping commands");
            // A small parent command must not take the large child receive buffer with it.
            if (bytes.size() < bytes.capacity() / 2) inbound.emplace_back(static_cast<int>(tag), bytes);
            else inbound.emplace_back(static_cast<int>(tag), std::move(bytes));
        }
        parent_cv_.notify_all();
        return;
    }
    const auto shutdown = shutdown_pending_.find(source);
    if (tag == MpiDirectTag::LIFECYCLE && shutdown != shutdown_pending_.end() && shutdown->second == bytes) {
        shutdown_pending_.erase(shutdown);
        return;
    }
    hub_->deliver_native(source, tag, bytes);
    if (tag == MpiDirectTag::LIFECYCLE) children_ready_.insert(source);
}

void MpiDirectProgress::poll_receives() {
    if (receive_count_ < receives_.size()) {
        auto &next = receives_[receive_count_];
        MPI_Message message = MPI_MESSAGE_NULL;
        int found = 0;
        check_mpi(MPI_Improbe(MPI_ANY_SOURCE, MPI_ANY_TAG, comm_, &found, &message, &next.source), "MPI_Improbe");
        if (found) {
            int length = 0;
            check_mpi(MPI_Get_count(&next.source, MPI_BYTE, &length), "MPI_Get_count");
            if (length < static_cast<int>(remote_l3::FRAME_HEADER_BYTES) ||
                length > static_cast<int>(remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES)) {
                throw std::runtime_error("MPI frame length is outside the SLR3 bounds");
            }
            // Short acknowledgements must not shrink a completed chunk buffer.
            // Otherwise resize zeroes the full chunk again before MPI overwrites it.
            next.use_small = length <= 4096;
            auto &bytes = next.buffer();
            bytes.resize(static_cast<size_t>(length));
            check_mpi(MPI_Imrecv(bytes.data(), length, MPI_BYTE, &message, &next.request), "MPI_Imrecv");
            ++receive_count_;
        }
    }
    // An earlier frame blocks only its own source. Keep each route's MPI ordering,
    // including across tags, even if a later small message completes first.
    auto end = receives_.begin() + receive_count_;
    for (auto it = receives_.begin(); it != end; ++it) {
        if (std::any_of(receives_.begin(), it, [&](const Receive &prior) {
                return prior.source.MPI_SOURCE == it->source.MPI_SOURCE;
            }))
            continue;
        int done = 0;
        check_mpi(MPI_Test(&it->request, &done, MPI_STATUS_IGNORE), "MPI_Test receive");
        if (!done) continue;
        handle_receive(*it);
        std::rotate(it, it + 1, end);
        --receive_count_;
        break;
    }
}

void MpiDirectProgress::poll() noexcept {
    if (failed_.load(std::memory_order_acquire)) return;
    try {
        for (auto send = sends_.begin(); send != sends_.end();) {
            int done = 0;
            check_mpi(MPI_Test(&send->request, &done, MPI_STATUS_IGNORE), "MPI_Test send");
            if (!done) {
                ++send;
                continue;
            }
            if (send->ticket) {
                hub_->complete_native_outbound(send->ticket, std::move(send->bytes));
            } else {
                parent_send_in_flight_ = false;
            }
            send = sends_.erase(send);
        }
        poll_receives();
        hub_->check_health(health_timeout_s_);
    } catch (const std::exception &error) {
        transport_failure(error.what());
    }
}
