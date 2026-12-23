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

MpiDirectTag inbound_tag(remote_l3::FrameType type) {
    switch (type) {
    case remote_l3::FrameType::COMPLETION:
    case remote_l3::FrameType::TASK_STAGE_ACK:
    case remote_l3::FrameType::TASK_PROGRESS:
    case remote_l3::FrameType::REGION_REPLY:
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

void MpiDirectTransportHub::accept_staging_locked(Route &route, const remote_l3::DecodedFrame &decoded) {
    using Ack = remote_l3::StageAck;
    if (decoded.header.flags || decoded.payload.size() != 1 ||
        decoded.payload[0] < static_cast<uint8_t>(Ack::VALIDATED) ||
        decoded.payload[0] > static_cast<uint8_t>(Ack::IMPORT_REJECTED))
        raise_locked("invalid MPI staging receipt");
    auto it = route.staging_replies.find(decoded.header.sequence);
    if (it == route.staging_replies.end() || it->second.disposition != 0)
        raise_locked("unexpected MPI staging receipt");
    const auto request = it->second.request;
    const auto disposition = static_cast<Ack>(decoded.payload[0]);
    const bool import_reply = disposition == Ack::IMPORTED || disposition == Ack::IMPORT_REJECTED;
    if ((request == remote_l3::FrameType::TASK_IMPORT_FD) != import_reply ||
        (request == remote_l3::FrameType::TASK_CANCEL) != (disposition == Ack::CANCELLED) ||
        (request == remote_l3::FrameType::TASK_PREPARE && disposition == Ack::QUEUED))
        raise_locked("MPI staging receipt does not match the request");
    it->second.disposition = decoded.payload[0];
    it->second.preceding_promotions = route.promotions_received;
}

void MpiDirectTransportHub::route_reply_locked(
    Route &route, MpiDirectTag tag, remote_l3::DecodedFrame &decoded, const std::vector<uint8_t> &frame
) {
    if (decoded.header.frame_type == remote_l3::FrameType::REGION_REPLY) {
        if (!route.region_pending || route.region_reply || decoded.header.flags ||
            decoded.header.sequence != route.region_sequence)
            raise_locked("unexpected MPI Region reply");
        route.region_reply = std::move(decoded.payload);
    } else if (tag == MpiDirectTag::HEALTH) {
        if (!decoded.payload.empty()) {
            raise_locked("HEALTH frame payload must be empty");
        }
        route.last_health = std::chrono::steady_clock::now();
    } else if (tag == MpiDirectTag::LIFECYCLE) {
        route.last_health = std::chrono::steady_clock::now();
        route.lifecycle.push_back(frame);
    } else {
        if (decoded.header.frame_type == remote_l3::FrameType::CONTROL_REPLY &&
            route.expired_control_replies.erase(decoded.header.sequence) != 0)
            return;
        if (decoded.header.frame_type == remote_l3::FrameType::TASK_STAGE_ACK) {
            accept_staging_locked(route, decoded);
        } else {
            route.replies.push_back(frame);
            if (decoded.header.frame_type == remote_l3::FrameType::TASK_PROGRESS && !decoded.payload.empty())
                ++route.promotions_received;
        }
    }
}

void MpiDirectTransportHub::deliver(int32_t source_rank, MpiDirectTag tag, const std::vector<uint8_t> &frame) {
    remote_l3::DecodedFrame decoded;
    try {
        decoded = remote_l3::decode_frame(frame);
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
    if (decoded.header.worker_id != route.worker_id || decoded.header.session_id != route.session_id) {
        raise_locked("inbound frame identity does not match manifest route");
    }
    MpiDirectTag expected = MpiDirectTag::COMMAND_REPLY;
    try {
        expected = inbound_tag(decoded.header.frame_type);
    } catch (const std::exception &e) {
        raise_locked(e.what());
    }
    if (tag != expected) {
        raise_locked("inbound MPI tag does not match SLR3 frame type");
    }
    route_reply_locked(route, tag, decoded, frame);
    cv_.notify_all();
}

// The scheduler remains the MPI owner. A Region reply can precede the
// completion of the very task that is waiting for this request.
std::vector<uint8_t>
MpiDirectTransportHub::region_exchange(int32_t worker_id, const std::vector<uint8_t> &request, double timeout_s) {
    constexpr auto max_timeout = std::chrono::hours(24);
    if (!std::isfinite(timeout_s) || timeout_s <= 0.0 || std::chrono::duration<double>(timeout_s) > max_timeout)
        throw std::invalid_argument("invalid Region command timeout");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    std::unique_lock<std::mutex> lk(mu_);
    auto &route = routes_by_worker_.at(worker_id);
    throw_if_route_terminal_locked(route);
    if (route.region_pending || route.shutdown_enqueued) throw std::logic_error("MPI Region route busy or closing");
    const remote_l3::FrameHeader header{
        remote_l3::FrameType::REGION_REQUEST, route.session_id, worker_id, route.region_sequence + 1
    };
    auto frame = remote_l3::encode_frame(header, request);
    route.region_sequence = header.sequence;
    route.region_pending = true;
    lk.unlock();
    try {
        enqueue(worker_id, MpiDirectTag::COMMAND_REQUEST, frame, timeout_s);
    } catch (...) {
        lk.lock();
        --route.region_sequence;
        route.region_pending = false;
        throw;
    }
    lk.lock();
    const bool ready = cv_.wait_until(lk, deadline, [&] {
        return route.region_reply || !route.terminal_error.empty() || !terminal_error_.empty() || closed_;
    });
    if (!ready) raise_locked("timed out waiting for MPI Region reply");
    throw_if_route_terminal_locked(route);
    auto result = std::move(*route.region_reply);
    route.region_reply.reset();
    route.region_pending = false;
    return result;
}
