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
#ifdef __linux__
#include <climits>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <unistd.h>
#else
#include <thread>
#endif
#include <cerrno>
#include <stdexcept>
#include <system_error>

namespace wse {
namespace {
static_assert(__atomic_always_lock_free(sizeof(uint32_t), nullptr));
uint32_t load(const uint32_t &value) { return __atomic_load_n(&value, __ATOMIC_ACQUIRE); }
bool reached(const uint32_t &flags, UrmaTransport::Phase phase) { return load(flags) & static_cast<uint32_t>(phase); }
}  // namespace

struct alignas(64) UrmaTransport::Endpoint {
    uint32_t bell, phases;
    uint32_t aborted;  // Only rank zero's word is used, shared by the entire invocation.
    uint64_t offset, bytes;
};

size_t UrmaTransport::storage_bytes(uint32_t count) {
    static_assert(std::is_trivially_copyable_v<Endpoint> && std::is_standard_layout_v<Endpoint>);
    return sizeof(Endpoint) * count;
}

UrmaTransport::UrmaTransport(GroupRun &group, uint64_t offset, uint64_t bytes) :
    group_(group),
    self_(group.participant_rank()),
    count_(group.participant_count()),
    peers_(static_cast<Endpoint *>(group.shared_storage(storage_bytes(count_)))) {
    peers_[self_].offset = offset;
    peers_[self_].bytes = bytes;
}

uint32_t UrmaTransport::device(uint32_t rank) const { return group_.participant_device(rank); }

bool UrmaTransport::has_window(uint32_t rank) const { return peers_[rank].bytes != 0; }

MemoryWindow UrmaTransport::peer_window(uint32_t rank, MemoryWindow batcher) const {
    const auto &peer = peers_[rank];
    if (peer.offset > batcher.bytes || peer.bytes > batcher.bytes - peer.offset)
        throw std::out_of_range("WSE URMA peer window exceeds Batcher GM");
    return {batcher.base + peer.offset, peer.bytes};
}

uint32_t UrmaTransport::snapshot() const { return load(peers_[self_].bell); }

void UrmaTransport::wake_peer(uint32_t peer) noexcept {
    auto *bell = &peers_[peer].bell;
    __atomic_fetch_add(bell, 1u, __ATOMIC_RELEASE);
#ifdef __linux__
    // The service and its PEs can also be signalled by a different Device process.
    syscall(SYS_futex, bell, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#endif
}

void UrmaTransport::wake() noexcept { wake_peer(self_); }

void UrmaTransport::wake_all() noexcept {
    for (uint32_t peer = 0; peer < size(); ++peer)
        wake_peer(peer);
}

void UrmaTransport::wait(uint32_t observed, Clock::time_point deadline, bool ignore_cancel) const {
    if (!ignore_cancel && failed()) throw std::runtime_error("WSE URMA transfer cancelled");
#ifdef __linux__
    const auto now = Clock::now();
    if (now >= deadline) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
    const timespec timeout{static_cast<time_t>(ns / 1000000000), static_cast<long>(ns % 1000000000)};
    if (syscall(SYS_futex, &peers_[self_].bell, FUTEX_WAIT, observed, &timeout, nullptr, 0) < 0 && errno != EAGAIN &&
        errno != EINTR && errno != ETIMEDOUT)
        throw std::system_error(errno, std::generic_category(), "wait WSE URMA");
#else
    if (snapshot() == observed && Clock::now() < deadline) std::this_thread::yield();
#endif
}

bool UrmaTransport::failed() const noexcept { return load(peers_[0].aborted) != 0; }
void UrmaTransport::cancel() noexcept {
    const bool first = __atomic_exchange_n(&peers_[0].aborted, 1u, __ATOMIC_ACQ_REL) == 0;
    if (first) wake_all();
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
