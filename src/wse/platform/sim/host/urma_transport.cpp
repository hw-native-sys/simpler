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
#include "urma_transport.h"
#include "group_service.h"
#include "wse/dma_counter.h"
#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace wse {
namespace {
static_assert(__atomic_always_lock_free(sizeof(uint32_t), nullptr));
uint32_t load(const uint32_t &value) { return __atomic_load_n(&value, __ATOMIC_ACQUIRE); }
void store(uint32_t &value, uint32_t next) { __atomic_store_n(&value, next, __ATOMIC_RELEASE); }
bool reached(const uint32_t &flags, UrmaTransport::Phase phase) { return load(flags) & static_cast<uint32_t>(phase); }
using detail::UrmaSlot;
}  // namespace

struct alignas(64) UrmaTransport::Endpoint {
    uint32_t bell, phases;
    uint32_t aborted;  // Only rank zero's word is used, shared by the entire invocation.
    UrmaSlot requests[Depth], progress[Depth];
};

size_t UrmaTransport::storage_bytes(uint32_t count) {
    static_assert(std::is_trivially_copyable_v<Endpoint> && std::is_standard_layout_v<Endpoint>);
    return sizeof(Endpoint) * count;
}

UrmaTransport::UrmaTransport(GroupRun &group) :
    group_(group),
    self_(group.participant_rank()),
    count_(group.participant_count()),
    peers_(static_cast<Endpoint *>(group.shared_storage(storage_bytes(count_)))) {}

uint32_t UrmaTransport::device(uint32_t rank) const { return group_.participant_device(rank); }

bool UrmaTransport::send(uint32_t peer, const Packet &packet) {
    if (peer == self_ || peer >= size()) throw std::invalid_argument("invalid WSE URMA peer");
    if (failed()) throw std::runtime_error("WSE URMA transport cancelled");
    auto &mine = peers_[self_];
    auto &slots = initial(packet.kind) ? mine.requests : mine.progress;
    for (auto &slot : slots) {
        if (load(slot.target)) continue;
        if (order_ == UINT64_MAX) throw std::overflow_error("WSE URMA message order exhausted");
        slot.order = ++order_;
        slot.message = packet;
        store(slot.target, peer + 1);
        wake_peer(peer);
        return true;
    }
    return false;
}

std::optional<UrmaTransport::Packet> UrmaTransport::receive(uint32_t peer, bool request) {
    if (peer == self_) return {};
    auto &endpoint = peers_[peer];
    auto &slots = request ? endpoint.requests : endpoint.progress;
    auto *next = detail::oldest_urma_slot(slots, self_ + 1, load);
    if (!next) return {};
    const auto packet = next->message;
    if (initial(packet.kind) != request) throw std::runtime_error("invalid WSE URMA message queue");
    store(next->target, 0);
    // Only the sender can use the returned slot credit.
    wake_peer(peer);
    return packet;
}

bool UrmaTransport::traffic_empty() const {
    auto &mine = peers_[self_];
    for (auto &slot : mine.requests)
        if (load(slot.target)) return false;
    for (auto &slot : mine.progress)
        if (load(slot.target)) return false;
    return true;
}
uint32_t UrmaTransport::snapshot() const { return load(peers_[self_].bell); }

void UrmaTransport::wake_peer(uint32_t peer) noexcept { detail::add_counter_bytes(&peers_[peer].bell, 1); }

void UrmaTransport::wake() noexcept { wake_peer(self_); }

void UrmaTransport::wake_all() noexcept {
    // Group lifecycle state is global; ordinary requests, credit and local
    // progress must instead ring only the endpoint whose predicate changed.
    for (uint32_t peer = 0; peer < size(); ++peer)
        wake_peer(peer);
}

void UrmaTransport::wait(uint32_t observed, Clock::time_point deadline, bool ignore_cancel) const {
    if (!ignore_cancel && failed()) throw std::runtime_error("WSE URMA transfer cancelled");
    const auto now = Clock::now();
    if (now >= deadline) return;
#ifdef __linux__
    if (!detail::wait_counter_change(
            &peers_[self_].bell, observed, std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now)
        ))
        throw std::system_error(errno, std::generic_category(), "wait WSE URMA");
#else
    while (snapshot() == observed && Clock::now() < deadline) {}
#endif
}

bool UrmaTransport::failed() const noexcept { return load(peers_[0].aborted) != 0; }
bool UrmaTransport::try_commit() noexcept {
    uint32_t expected = 0;
    return __atomic_compare_exchange_n(&peers_[0].aborted, &expected, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
bool UrmaTransport::cancel() noexcept {
    const bool first = __atomic_exchange_n(&peers_[0].aborted, 1u, __ATOMIC_ACQ_REL) == 0;
    if (first) wake_all();
    return first;
}

void UrmaTransport::advance(Phase phase) noexcept {
    // A short run can retire on a PE before the service thread first runs.
    __atomic_fetch_or(&peers_[self_].phases, static_cast<uint32_t>(phase), __ATOMIC_RELEASE);
    wake_all();
}

bool UrmaTransport::all_retired() const noexcept {
    for (uint32_t i = 0; i < count_; ++i)
        if (!reached(peers_[i].phases, Phase::Retired)) return false;
    return true;
}

bool UrmaTransport::all_quiesced() const noexcept {
    const bool cancelled = failed();
    for (uint32_t i = 0; i < count_; ++i) {
        const auto &flags = peers_[i].phases;
        if (reached(flags, Phase::Quiesced)) continue;
        // Only a failed drain may discount services that never started or have exited.
        if (!cancelled || (reached(flags, Phase::Active) && !group_.participant_exited(i))) return false;
    }
    return true;
}

void UrmaTransport::check_peers() const {
    for (uint32_t i = 0; i < count_; ++i) {
        const auto &flags = peers_[i].phases;
        if (i != self_ && !reached(flags, Phase::Quiesced) && group_.participant_exited(i) &&
            !reached(flags, Phase::Quiesced))
            throw std::runtime_error("WSE URMA peer Device " + std::to_string(device(i)) + " exited");
    }
}
}  // namespace wse
