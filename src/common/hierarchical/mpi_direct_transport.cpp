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

#include "mpi_direct_transport.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace {

std::chrono::steady_clock::time_point deadline_from_now(double timeout_s) {
    return std::chrono::steady_clock::now() +
           std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(timeout_s));
}

MpiDirectTag outbound_tag(remote_l3::FrameType type) {
    switch (type) {
    case remote_l3::FrameType::TASK:
    case remote_l3::FrameType::TASK_STAGE:
    case remote_l3::FrameType::TASK_LAUNCH:
    case remote_l3::FrameType::TASK_PREPARE:
    case remote_l3::FrameType::TASK_IMPORT_FD:
    case remote_l3::FrameType::TASK_ACTIVATE:
    case remote_l3::FrameType::TASK_CANCEL:
    case remote_l3::FrameType::CONTROL:
        return MpiDirectTag::COMMAND_REQUEST;
    case remote_l3::FrameType::SHUTDOWN:
        return MpiDirectTag::LIFECYCLE;
    default:
        throw std::runtime_error("MpiDirectTransport: invalid outbound SLR3 frame type");
    }
}

MpiDirectTag inbound_tag(remote_l3::FrameType type) {
    switch (type) {
    case remote_l3::FrameType::COMPLETION:
    case remote_l3::FrameType::TASK_STAGE_ACK:
    case remote_l3::FrameType::TASK_PROGRESS:
    case remote_l3::FrameType::CONTROL_REPLY:
        return MpiDirectTag::COMMAND_REPLY;
    case remote_l3::FrameType::HEALTH:
        return MpiDirectTag::HEALTH;
    case remote_l3::FrameType::HELLO:
        return MpiDirectTag::LIFECYCLE;
    default:
        throw std::runtime_error("MpiDirectTransportHub: invalid inbound SLR3 frame type");
    }
}

}  // namespace

MpiDirectTransportHub::MpiDirectTransportHub(size_t max_pending_frame_bytes) :
    max_pending_frame_bytes_(max_pending_frame_bytes) {
    const size_t max_frame_bytes = remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES;
    if (max_pending_frame_bytes_ < max_frame_bytes) {
        throw std::invalid_argument("MpiDirectTransportHub: pending byte budget must fit one maximum SLR3 frame");
    }
}

void MpiDirectTransportHub::register_route(
    int32_t worker_id, int32_t mpi_rank, uint64_t session_id, const std::string &comm_profile, uint32_t staging_limit
) {
    if (worker_id < 0) throw std::invalid_argument("MpiDirectTransportHub: worker id must be non-negative");
    if (mpi_rank <= 0) throw std::invalid_argument("MpiDirectTransportHub: executor rank must be positive");
    if (session_id == 0) throw std::invalid_argument("MpiDirectTransportHub: session id must be non-zero");
    if (comm_profile.empty()) throw std::invalid_argument("MpiDirectTransportHub: comm profile must be non-empty");
    // Each successor owns one receipt until it is consumed by the scheduler.
    constexpr size_t receipt_bytes = remote_l3::FRAME_HEADER_BYTES + 1;
    if (staging_limit != 0 && (staging_limit > UINT32_MAX - MAILBOX_REQUEST_FRAMES ||
                               staging_limit - 1 > max_pending_frame_bytes_ / receipt_bytes))
        throw std::invalid_argument("MpiDirectTransportHub: pipeline_depth exceeds staging receipt capacity");

    std::lock_guard<std::mutex> lk(mu_);
    throw_if_terminal_locked();
    if (routes_by_worker_.count(worker_id) != 0 || worker_by_rank_.count(mpi_rank) != 0) {
        throw std::invalid_argument("MpiDirectTransportHub: duplicate worker id or MPI rank");
    }
    Route route;
    route.worker_id = worker_id;
    route.mpi_rank = mpi_rank;
    route.session_id = session_id;
    route.comm_profile = comm_profile;
    route.staging_limit = staging_limit;
    routes_by_worker_.emplace(worker_id, std::move(route));
    worker_by_rank_.emplace(mpi_rank, worker_id);
}

void MpiDirectTransportHub::throw_if_terminal_locked() const {
    if (!terminal_error_.empty()) throw std::runtime_error("MpiDirectTransportHub: " + terminal_error_);
    if (closed_) throw std::runtime_error("MpiDirectTransportHub: closed");
}

void MpiDirectTransportHub::throw_if_route_terminal_locked(const Route &route) const {
    throw_if_terminal_locked();
    if (!route.terminal_error.empty()) {
        throw std::runtime_error(
            "MpiDirectTransportHub: route worker " + std::to_string(route.worker_id) + ": " + route.terminal_error
        );
    }
}

void MpiDirectTransportHub::fail_locked(const std::string &message) {
    if (terminal_error_.empty()) terminal_error_ = message.empty() ? "terminal failure" : message;
    cv_.notify_all();
}

void MpiDirectTransportHub::raise_locked(const std::string &message) {
    fail_locked(message);
    throw std::runtime_error("MpiDirectTransportHub: " + terminal_error_);
}

void MpiDirectTransportHub::fail(const std::string &message) {
    std::lock_guard<std::mutex> lk(mu_);
    fail_locked(message);
}

void MpiDirectTransportHub::close() {
    std::lock_guard<std::mutex> lk(mu_);
    closed_ = true;
    cv_.notify_all();
}

void MpiDirectTransportHub::cancel_route(int32_t worker_id, const std::string &message) {
    std::lock_guard<std::mutex> lk(mu_);
    auto route_it = routes_by_worker_.find(worker_id);
    if (route_it == routes_by_worker_.end()) throw std::invalid_argument("MpiDirectTransportHub: unknown worker id");
    if (route_it->second.terminal_error.empty()) {
        route_it->second.terminal_error = message.empty() ? "cancelled" : message;
    }
    cv_.notify_all();
}

template <typename Frame>
bool MpiDirectTransportHub::enqueue(
    int32_t worker_id, MpiDirectTag tag, Frame &&frame, double timeout_s, double staging_timeout_s,
    const std::function<void()> &send_fd
) {
    if (timeout_s < 0.0 || !std::isfinite(timeout_s)) {
        throw std::invalid_argument("MpiDirectTransportHub: timeout must be finite and non-negative");
    }
    if (frame.size() > remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES) {
        throw std::invalid_argument("MpiDirectTransportHub: frame exceeds maximum");
    }
    auto deadline = deadline_from_now(timeout_s);
    std::unique_lock<std::mutex> lk(mu_);
    auto route_it = routes_by_worker_.find(worker_id);
    if (route_it == routes_by_worker_.end()) throw std::invalid_argument("MpiDirectTransportHub: unknown worker id");
    const bool lifecycle = tag == MpiDirectTag::LIFECYCLE;
    const bool reserve_shutdown = lifecycle && scheduler_progress_;
    if (reserve_shutdown && (frame.size() != remote_l3::FRAME_HEADER_BYTES || route_it->second.shutdown_enqueued)) {
        throw std::logic_error("MpiDirectTransportHub: invalid shutdown reservation");
    }
    // Shutdown owns one header per route, even when task and control traffic exhaust their budget.
    while (!reserve_shutdown && (pending_frame_bytes_ >= max_pending_frame_bytes_ ||
                                 frame.size() > max_pending_frame_bytes_ - pending_frame_bytes_)) {
        throw_if_route_terminal_locked(route_it->second);
        if (timeout_s == 0.0) return false;
        if (cv_.wait_until(lk, deadline) == std::cv_status::timeout) {
            raise_locked("timed out waiting for outbound frame credit");
        }
    }
    throw_if_route_terminal_locked(route_it->second);
    if (tag == MpiDirectTag::HEALTH && !route_it->second.accepts_cancel) return true;
    MpiDirectOutboundFrame outbound;
    outbound.ticket = next_ticket_++;
    outbound.target_rank = route_it->second.mpi_rank;
    outbound.tag = tag;
    auto &spare = route_it->second.send_spare;
    if (frame.size() > remote_l3::MAX_INLINE_PAYLOAD_BYTES && frame.size() <= spare.capacity()) {
        spare_bytes_ -= spare.capacity();
        outbound.frame.swap(spare);
    }
    if (staging_timeout_s > 0.0) {
        const auto header = remote_l3::decode_frame_header(frame.data(), frame.size());
        // LAUNCH is ordered on the request lane. Its result travels with ACTIVATE.
        if (header.frame_type != remote_l3::FrameType::TASK_LAUNCH) {
            auto &route = route_it->second;
            const size_t limit = route.staging_limit ? route.staging_limit - 1 : 1;
            const StagingReceipt receipt{header.frame_type, deadline_from_now(staging_timeout_s)};
            if (route.staging_replies.size() >= limit ||
                !route.staging_replies.emplace(header.sequence, receipt).second)
                raise_locked("invalid MPI staging request window");
        }
    }
    // Only progress submissions transfer ownership. Borrowed frames still copy.
    outbound.frame = std::forward<Frame>(frame);
    outbound_.push_back(std::move(outbound));
    // Publish the MPI request only after its nonblocking SCM_RIGHTS send.
    // No credit means no packet, so a retry cannot shift the socket FIFO.
    if (send_fd) {
        try {
            send_fd();
        } catch (...) {
            if (staging_timeout_s > 0.0) {
                const auto &queued = outbound_.back().frame;
                route_it->second.staging_replies.erase(
                    remote_l3::decode_frame_header(queued.data(), queued.size()).sequence
                );
            }
            outbound_.pop_back();
            throw;
        }
    }
    pending_frame_bytes_ += outbound_.back().frame.size();
    if (lifecycle) route_it->second.shutdown_enqueued = true;
    cv_.notify_all();
    return true;
}

std::optional<MpiDirectOutboundFrame> MpiDirectTransportHub::poll_outbound(double timeout_s) {
    if (timeout_s < 0.0 || !std::isfinite(timeout_s)) {
        throw std::invalid_argument("MpiDirectTransportHub: poll timeout must be finite and non-negative");
    }
    std::unique_lock<std::mutex> lk(mu_);
    if (outbound_.empty() && timeout_s > 0.0 && terminal_error_.empty() && !closed_) {
        cv_.wait_for(lk, std::chrono::duration<double>(timeout_s), [this] {
            return !outbound_.empty() || !terminal_error_.empty() || closed_;
        });
    }
    if (outbound_.empty()) {
        throw_if_terminal_locked();
        return std::nullopt;
    }
    MpiDirectOutboundFrame frame = std::move(outbound_.front());
    outbound_.pop_front();
    in_flight_.emplace(frame.ticket, InFlight{frame.frame.size(), frame.target_rank});
    return frame;
}

void MpiDirectTransportHub::complete_outbound(uint64_t ticket) { complete_native_outbound(ticket, {}); }

void MpiDirectTransportHub::complete_native_outbound(uint64_t ticket, std::vector<uint8_t> frame) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = in_flight_.find(ticket);
    if (it == in_flight_.end()) {
        raise_locked("unknown or already completed outbound ticket");
    }
    // Only completed native sends return storage. Idle capacity has its own hub-wide
    // bound so it cannot consume progress credit or grow with every registered route.
    // A full WRITE_HOST_STAGE includes the control header and token, index, offset and length.
    constexpr size_t max_stage_frame = remote_l3::FRAME_HEADER_BYTES + 3 * sizeof(uint32_t) +
                                       2 * (sizeof(uint64_t) + sizeof(uint32_t)) + remote_l3::STAGE_CHUNK_BYTES;
    if (frame.capacity() > remote_l3::MAX_INLINE_PAYLOAD_BYTES && frame.capacity() <= max_stage_frame) {
        auto &spare = routes_by_worker_.at(worker_by_rank_.at(it->second.target_rank)).send_spare;
        if (spare.capacity() < frame.capacity() &&
            frame.capacity() - spare.capacity() <= max_pending_frame_bytes_ - spare_bytes_) {
            spare_bytes_ += frame.capacity() - spare.capacity();
            frame.clear();
            spare.swap(frame);
        }
    }
    pending_frame_bytes_ -= it->second.bytes;
    in_flight_.erase(it);
    cv_.notify_all();
}

void MpiDirectTransportHub::deliver(int32_t source_rank, MpiDirectTag tag, const std::vector<uint8_t> &frame) {
    route_frame(source_rank, tag, frame, nullptr);
}

void MpiDirectTransportHub::deliver_native(int32_t source_rank, MpiDirectTag tag, std::vector<uint8_t> &frame) {
    route_frame(source_rank, tag, frame, &frame);
}

void MpiDirectTransportHub::route_frame(
    int32_t source_rank, MpiDirectTag tag, const std::vector<uint8_t> &frame, std::vector<uint8_t> *receive_slot
) {
    remote_l3::FrameHeader header;
    try {
        header = remote_l3::decode_frame_header(frame.data(), frame.size());
    } catch (const std::exception &e) {
        fail(std::string("invalid inbound SLR3 frame: ") + e.what());
        throw;
    }

    std::lock_guard<std::mutex> lk(mu_);
    throw_if_terminal_locked();
    auto worker_it = worker_by_rank_.find(source_rank);
    if (worker_it == worker_by_rank_.end()) {
        raise_locked("frame arrived from an unknown MPI rank");
    }
    Route &route = routes_by_worker_.at(worker_it->second);
    if (!route.terminal_error.empty()) return;
    if (header.worker_id != route.worker_id || header.session_id != route.session_id) {
        raise_locked("inbound frame identity does not match manifest route");
    }
    MpiDirectTag expected = MpiDirectTag::COMMAND_REPLY;
    try {
        expected = inbound_tag(header.frame_type);
    } catch (const std::exception &e) {
        raise_locked(e.what());
    }
    if (tag != expected) {
        raise_locked("inbound MPI tag does not match SLR3 frame type");
    }
    if (tag == MpiDirectTag::HEALTH) {
        if (header.payload_bytes != 0) {
            raise_locked("HEALTH frame payload must be empty");
        }
        route.last_health = std::chrono::steady_clock::now();
    } else if (tag == MpiDirectTag::LIFECYCLE) {
        route.last_health = std::chrono::steady_clock::now();
        route.lifecycle.push_back(frame);
    } else {
        if (header.frame_type == remote_l3::FrameType::CONTROL_REPLY &&
            route.expired_control_replies.erase(header.sequence) != 0)
            return;
        if (header.frame_type == remote_l3::FrameType::TASK_STAGE_ACK) {
            using Ack = remote_l3::StageAck;
            if (header.flags || header.payload_bytes != 1 ||
                frame[remote_l3::FRAME_HEADER_BYTES] < static_cast<uint8_t>(Ack::VALIDATED) ||
                frame[remote_l3::FRAME_HEADER_BYTES] > static_cast<uint8_t>(Ack::RETAINED))
                raise_locked("invalid MPI staging receipt");
            auto it = route.staging_replies.find(header.sequence);
            if (it == route.staging_replies.end() || it->second.disposition != 0)
                raise_locked("unexpected MPI staging receipt");
            const auto request = it->second.request;
            const auto disposition = static_cast<Ack>(frame[remote_l3::FRAME_HEADER_BYTES]);
            const bool import_reply = disposition == Ack::IMPORTED || disposition == Ack::IMPORT_REJECTED;
            const bool cancel_reply = disposition == Ack::CANCELLED || disposition == Ack::RETAINED;
            if ((request == remote_l3::FrameType::TASK_IMPORT_FD) != import_reply ||
                (request == remote_l3::FrameType::TASK_CANCEL) != cancel_reply ||
                (request == remote_l3::FrameType::TASK_PREPARE && disposition == Ack::QUEUED))
                raise_locked("MPI staging receipt does not match the request");
            it->second.disposition = frame[remote_l3::FRAME_HEADER_BYTES];
            it->second.preceding_promotions = route.promotions_received;
        } else {
            if (receive_slot && header.frame_type == remote_l3::FrameType::CONTROL_REPLY &&
                frame.size() > remote_l3::MAX_INLINE_PAYLOAD_BYTES) {
                // MPI_Test completed. Transfer the allocation, never a pointer into a slot
                // that the next receive can overwrite while the endpoint is committing.
                route.replies.emplace_back().swap(*receive_slot);
                receive_slot->swap(receive_spare_);
            } else {
                route.replies.push_back(frame);
            }
            if (header.frame_type == remote_l3::FrameType::TASK_PROGRESS && header.payload_bytes != 0)
                ++route.promotions_received;
        }
    }
    cv_.notify_all();
}

void MpiDirectTransportHub::check_health(double timeout_s) {
    if (!(timeout_s > 0.0) || !std::isfinite(timeout_s)) {
        throw std::invalid_argument("MpiDirectTransportHub: health timeout must be positive and finite");
    }
    std::lock_guard<std::mutex> lk(mu_);
    throw_if_terminal_locked();
    const auto now = std::chrono::steady_clock::now();
    for (const auto &[worker_id, route] : routes_by_worker_) {
        if (!route.terminal_error.empty() || route.last_health == std::chrono::steady_clock::time_point{}) continue;
        if (std::chrono::duration<double>(now - route.last_health).count() >= timeout_s) {
            raise_locked("timed out waiting for HEALTH frame from worker " + std::to_string(worker_id));
        }
    }
}

std::optional<std::vector<uint8_t>> MpiDirectTransportHub::receive(
    int32_t worker_id, remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s,
    bool discard_late_control_reply, bool keep_pending
) {
    auto deadline = deadline_from_now(timeout_s);
    std::unique_lock<std::mutex> lk(mu_);
    auto route_it = routes_by_worker_.find(worker_id);
    if (route_it == routes_by_worker_.end()) throw std::invalid_argument("MpiDirectTransportHub: unknown worker id");
    Route &route = route_it->second;
    auto &queue = frame_type == remote_l3::FrameType::HELLO ? route.lifecycle : route.replies;
    throw_if_route_terminal_locked(route);
    if (timeout_s > 0.0) {
        const bool ready = cv_.wait_until(lk, deadline, [&] {
            return !queue.empty() || !route.terminal_error.empty() || !terminal_error_.empty() || closed_;
        });
        if (!ready && !discard_late_control_reply && !keep_pending) raise_locked("timed out waiting for inbound frame");
    }
    throw_if_route_terminal_locked(route);
    if (queue.empty()) {
        if (discard_late_control_reply) {
            route.expired_control_replies.insert(sequence);
            throw std::runtime_error("MpiDirectTransportHub: timed out waiting for recoverable control reply");
        }
        return std::nullopt;
    }
    const auto header = remote_l3::decode_frame_header(queue.front().data(), queue.front().size());
    const bool progress = frame_type == remote_l3::FrameType::COMPLETION &&
                          header.frame_type == remote_l3::FrameType::TASK_PROGRESS &&
                          route.staging_limit > (header.payload_bytes == 0 ? 0U : 1U);
    if ((!progress && header.frame_type != frame_type) || header.sequence != sequence) {
        raise_locked("inbound frame type or sequence mismatch");
    }
    if (progress && header.payload_bytes != 0) {
        // An earlier ACK may have arrived since the endpoint's staging poll.
        for (const auto &entry : route.staging_replies) {
            const auto &receipt = entry.second;
            if (receipt.disposition && receipt.preceding_promotions == route.promotions_consumed) return std::nullopt;
        }
        ++route.promotions_consumed;
    }
    auto frame = std::move(queue.front());
    queue.pop_front();
    if (frame_type != remote_l3::FrameType::HELLO && !route.expired_control_replies.empty()) {
        // Command replies from a rank use one ordered MPI tag. Once a subsequent reply
        // has arrived, an older reply cannot still be in flight.
        route.expired_control_replies.erase(
            route.expired_control_replies.begin(), route.expired_control_replies.lower_bound(sequence)
        );
    }
    return frame;
}

int32_t MpiDirectTransportHub::poll_staging_reply(int32_t worker_id, uint64_t token) {
    std::lock_guard<std::mutex> lk(mu_);
    auto &route = routes_by_worker_.at(worker_id);
    throw_if_route_terminal_locked(route);
    auto reply = route.staging_replies.find(token);
    if (reply == route.staging_replies.end()) return 0;
    const auto disposition = reply->second.disposition;
    if (!disposition || reply->second.preceding_promotions != route.promotions_consumed) {
        if (std::chrono::steady_clock::now() >= reply->second.deadline) raise_locked("MPI staging receipt timed out");
        return 0;
    }
    route.staging_replies.erase(reply);
    return disposition;
}

uint64_t
MpiDirectTransportHub::expect_hello_ready(int32_t worker_id, double timeout_s, bool remote_chip, bool l3_host_args) {
    auto bytes = *receive(worker_id, remote_l3::FrameType::HELLO, 0, timeout_s);
    auto frame = remote_l3::decode_frame(bytes);
    auto hello = remote_l3::decode_hello(frame.payload.data(), frame.payload.size());
    std::lock_guard<std::mutex> lk(mu_);
    Route &route = routes_by_worker_.at(worker_id);
    throw_if_route_terminal_locked(route);
    if (hello.session_id != route.session_id || hello.worker_id != worker_id ||
        hello.ready_state != remote_l3::ReadyState::READY || hello.comm_profile != route.comm_profile ||
        ((hello.feature_flags & remote_l3::HELLO_FEATURE_REMOTE_CHIP) != 0) != remote_chip) {
        raise_locked("HELLO READY does not match manifest route");
    }
    if (l3_host_args && (hello.feature_flags & remote_l3::HELLO_FEATURE_L3_HOST_ARGS) == 0) {
        raise_locked("MPI Direct L3 does not support staged Host argument metadata");
    }
    const uint64_t grant = hello.feature_flags >> remote_l3::HELLO_PIPELINE_DEPTH_SHIFT;
    if (route.staging_limit != 0) {
        if ((!remote_chip && !l3_host_args) || !(hello.feature_flags & remote_l3::HELLO_FEATURE_TASK_STAGING) ||
            grant == 0)
            raise_locked("MPI executor did not grant staging capacity");
        route.staging_limit = std::min(route.staging_limit, static_cast<uint32_t>(grant));
        hello.feature_flags = (hello.feature_flags & UINT32_MAX) |
                              (uint64_t{route.staging_limit} << remote_l3::HELLO_PIPELINE_DEPTH_SHIFT);
    } else if (grant != 0 || (hello.feature_flags & remote_l3::HELLO_FEATURE_TASK_STAGING) != 0) {
        raise_locked("MPI executor advertised unrequested staging capacity");
    }
    route.accepts_cancel = (hello.feature_flags & remote_l3::FEATURE_TASK_CANCEL) != 0;
    return hello.feature_flags;
}

uint32_t MpiDirectTransportHub::staging_grant() const {
    std::lock_guard<std::mutex> lk(mu_);
    uint32_t common = 0;
    for (const auto &entry : routes_by_worker_) {
        const uint32_t limit = entry.second.staging_limit;
        if (limit != 0 && (!common || limit < common)) common = limit;
    }
    return common;
}

size_t MpiDirectTransportHub::pending_frame_bytes() const {
    std::lock_guard<std::mutex> lk(mu_);
    return pending_frame_bytes_;
}

bool MpiDirectTransportHub::terminal() const {
    std::lock_guard<std::mutex> lk(mu_);
    return !terminal_error_.empty();
}

MpiDirectSessionSnapshot MpiDirectTransportHub::session_snapshot() const {
    std::lock_guard<std::mutex> lk(mu_);
    MpiDirectSessionSnapshot snapshot;
    snapshot.closed = closed_;
    snapshot.terminal_error = terminal_error_;
    for (const auto &[worker_id, route] : routes_by_worker_) {
        if (!route.terminal_error.empty()) snapshot.unavailable_workers.push_back(worker_id);
    }
    return snapshot;
}

bool MpiDirectTransportHub::all_routes_shutdown() const {
    std::lock_guard<std::mutex> lk(mu_);
    for (const auto &[worker_id, route] : routes_by_worker_) {
        if (!route.shutdown_enqueued) return false;
    }
    return true;
}

std::string MpiDirectTransportHub::terminal_error() const {
    std::lock_guard<std::mutex> lk(mu_);
    return terminal_error_;
}

MpiDirectTransport::MpiDirectTransport(
    std::shared_ptr<MpiDirectTransportHub> hub, int32_t worker_id, double attach_timeout_s, double runtime_timeout_s,
    bool deferred_progress
) :
    hub_(std::move(hub)),
    worker_id_(worker_id),
    attach_timeout_s_(attach_timeout_s),
    runtime_timeout_s_(runtime_timeout_s),
    deferred_progress_(deferred_progress) {
    if (!hub_) throw std::invalid_argument("MpiDirectTransport: null hub");
    if (worker_id_ < 0) throw std::invalid_argument("MpiDirectTransport: worker id must be non-negative");
    if (!(attach_timeout_s_ > 0.0) || !std::isfinite(attach_timeout_s_)) {
        throw std::invalid_argument("MpiDirectTransport: attach timeout must be positive and finite");
    }
    if (!(runtime_timeout_s_ > 0.0) || !std::isfinite(runtime_timeout_s_)) {
        throw std::invalid_argument("MpiDirectTransport: runtime timeout must be positive and finite");
    }
}

void MpiDirectTransport::expect_hello_ready(bool remote_chip, bool l3_host_args) {
    const auto features = hub_->expect_hello_ready(worker_id_, attach_timeout_s_, remote_chip, l3_host_args);
    if ((remote_chip || l3_host_args) && deferred_progress_ &&
        (features & remote_l3::HELLO_FEATURE_TASK_STAGING) != 0) {
        reports_task_capacity_ = true;
        stage_fd_ = (features & remote_l3::HELLO_FEATURE_STAGE_FD) != 0;
        task_pipeline_depth_ = static_cast<uint32_t>(features >> remote_l3::HELLO_PIPELINE_DEPTH_SHIFT);
    }
}

bool MpiDirectTransport::try_submit_staging_frame(const std::vector<uint8_t> &frame) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (task_pipeline_depth_ < 2) throw std::logic_error("MpiDirectTransport: task staging was not negotiated");
    return hub_->enqueue(worker_id_, MpiDirectTag::COMMAND_REQUEST, frame, 0.0, runtime_timeout_s_);
}

bool MpiDirectTransport::try_submit_staging_import(
    const std::vector<uint8_t> &frame, const std::function<void()> &send_fd
) {
    if (!stage_fd_ || task_pipeline_depth_ < 2) return false;
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    return hub_->enqueue(worker_id_, MpiDirectTag::COMMAND_REQUEST, frame, 0.0, runtime_timeout_s_, send_fd);
}

int32_t MpiDirectTransport::poll_staging_reply(uint64_t token) { return hub_->poll_staging_reply(worker_id_, token); }

void MpiDirectTransport::submit_frame(const std::vector<uint8_t> &frame) { submit_control_import(frame, {}); }

void MpiDirectTransport::submit_control_import(
    const std::vector<uint8_t> &frame, const std::function<void()> &send_fd
) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    auto decoded = remote_l3::decode_frame(frame);
    if (!hub_->enqueue(worker_id_, outbound_tag(decoded.header.frame_type), frame, runtime_timeout_s_, 0.0, send_fd))
        throw std::runtime_error("MpiDirectTransport: no outbound frame credit");
}

bool MpiDirectTransport::try_submit_lease_frame(const std::vector<uint8_t> &frame) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    return hub_->enqueue(worker_id_, MpiDirectTag::COMMAND_REQUEST, frame, 0.0);
}

std::vector<uint8_t>
MpiDirectTransport::wait_for_reply(remote_l3::FrameType frame_type, uint64_t sequence, double timeout_s) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    return *hub_->receive(worker_id_, frame_type, sequence, timeout_s < 0.0 ? runtime_timeout_s_ : timeout_s);
}

std::vector<uint8_t> MpiDirectTransport::wait_for_recoverable_control_reply(uint64_t sequence, double timeout_s) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    return *hub_->receive(
        worker_id_, remote_l3::FrameType::CONTROL_REPLY, sequence, timeout_s < 0.0 ? runtime_timeout_s_ : timeout_s,
        true
    );
}

std::optional<std::vector<uint8_t>> MpiDirectTransport::wait_for_lease_reply(uint64_t sequence, double timeout_s) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    // A forwarded retirement can outlast one observation without terminating its route.
    const double lease_timeout_s = runtime_timeout_s_ / 6.0;
    return hub_->receive(
        worker_id_, remote_l3::FrameType::CONTROL_REPLY, sequence,
        timeout_s < 0.0 ? lease_timeout_s : std::min(timeout_s, lease_timeout_s), false, true
    );
}

void MpiDirectTransport::request_task_cancel(const remote_l3::FrameHeader &header) {
    auto frame = remote_l3::encode_frame(header, {});
    if (!hub_->enqueue(worker_id_, MpiDirectTag::HEALTH, frame, 0.0)) deferred_cancel_ = std::move(frame);
}

void MpiDirectTransport::submit_progress_frame(const std::vector<uint8_t> &frame) {
    submit_frame(frame);
    progress_deadline_ = deadline_from_now(runtime_timeout_s_);
    progress_active_.store(true, std::memory_order_release);
}

std::vector<uint8_t> MpiDirectTransport::take_stage_buffer() {
    std::lock_guard<std::mutex> lk(hub_->mu_);
    auto &spare = hub_->routes_by_worker_.at(worker_id_).send_spare;
    hub_->spare_bytes_ -= spare.capacity();
    return std::exchange(spare, {});
}

bool MpiDirectTransport::try_submit_progress_frame(std::vector<uint8_t> &&frame) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: progress command is active");
    }
    if (credit_deadline_ && std::chrono::steady_clock::now() >= *credit_deadline_) {
        hub_->fail("MpiDirectTransport: send credit timed out");
        throw std::runtime_error("MpiDirectTransport: send credit timed out");
    }
    if (!hub_->enqueue(worker_id_, MpiDirectTag::COMMAND_REQUEST, std::move(frame), 0.0)) {
        if (!credit_deadline_) credit_deadline_ = deadline_from_now(runtime_timeout_s_);
        return false;
    }
    credit_deadline_.reset();
    progress_deadline_ = deadline_from_now(runtime_timeout_s_);
    progress_active_.store(true, std::memory_order_release);
    return true;
}

bool MpiDirectTransport::try_submit_peer_cancel(const std::vector<uint8_t> &frame) {
    // Use the task's tag so MPI preserves their ordering at the receiving rank.
    // The task keeps its own completion sequence and deadline.
    return hub_->enqueue(worker_id_, MpiDirectTag::COMMAND_REQUEST, frame, 0.0);
}

bool MpiDirectTransport::poll_progress_reply(
    remote_l3::FrameType frame_type, uint64_t sequence, std::vector<uint8_t> &reply
) {
    if (closed_.load(std::memory_order_acquire)) throw std::runtime_error("MpiDirectTransport: closed");
    if (!progress_active_.load(std::memory_order_acquire)) {
        throw std::logic_error("MpiDirectTransport: no progress command is active");
    }
    if (std::chrono::steady_clock::now() >= progress_deadline_) {
        progress_active_.store(false, std::memory_order_release);
        hub_->fail("MpiDirectTransport: progress command timed out");
        throw std::runtime_error("MpiDirectTransport: progress command timed out");
    }
    if (!deferred_cancel_.empty() && hub_->enqueue(worker_id_, MpiDirectTag::HEALTH, deferred_cancel_, 0.0))
        deferred_cancel_.clear();
    auto result = hub_->receive(worker_id_, frame_type, sequence, 0.0);
    if (!result.has_value()) return false;
    if (remote_l3::decode_frame_header(result->data(), result->size()).frame_type ==
        remote_l3::FrameType::TASK_PROGRESS) {
        // An intermediate report consumes neither the completion nor its deadline.
        reply = std::move(*result);
        return true;
    }
    deferred_cancel_.clear();
    progress_active_.store(false, std::memory_order_release);
    reply = std::move(*result);
    return true;
}

void MpiDirectTransport::recycle_stage_reply(std::vector<uint8_t> frame) {
    if (frame.size() <= remote_l3::MAX_INLINE_PAYLOAD_BYTES ||
        frame.capacity() > remote_l3::FRAME_HEADER_BYTES + remote_l3::MAX_FRAME_PAYLOAD_BYTES)
        return;
    // One spare across all routes. Keep its size so MPI can overwrite another
    // full chunk without first zeroing it on the scheduler thread.
    std::lock_guard lock(hub_->mu_);
    if (frame.capacity() > hub_->receive_spare_.capacity()) hub_->receive_spare_.swap(frame);
}

void MpiDirectTransport::shutdown() {
    closed_.store(true, std::memory_order_release);
    progress_active_.store(false, std::memory_order_release);
    hub_->cancel_route(worker_id_, "transport shut down");
}
