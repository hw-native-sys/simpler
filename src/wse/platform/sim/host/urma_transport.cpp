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
#include "peer_liveness.h"
#include <algorithm>
#include <cerrno>
#include <climits>
#include <fcntl.h>
#include <stdexcept>
#include <system_error>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/futex.h>
#include <sys/syscall.h>
#endif

namespace wse {
namespace {
constexpr uint64_t Magic = 0x55524d4100000006ull;
static_assert(__atomic_always_lock_free(sizeof(uint32_t), nullptr));
uint32_t load(const uint32_t &value) { return __atomic_load_n(&value, __ATOMIC_ACQUIRE); }
void store(uint32_t &value, uint32_t next) { __atomic_store_n(&value, next, __ATOMIC_RELEASE); }
struct Slot {
    uint32_t target;
    uint64_t order;
    UrmaTransport::Packet message;
};
static_assert(std::is_trivially_copyable_v<Slot> && std::is_standard_layout_v<Slot>);
}  // namespace

struct alignas(64) UrmaTransport::Header {
    uint64_t magic;
    uint32_t bell, aborted;
};
struct alignas(64) UrmaTransport::Endpoint {
    uint32_t tickets, active, retired, quiesced, device;
    pid_t pid;
    Slot requests[Depth], progress[Depth];
};

uint32_t UrmaTransport::index(uint32_t device) const {
    const auto it = std::find(devices_.begin(), devices_.end(), device);
    if (it == devices_.end()) throw std::invalid_argument("unknown WSE URMA Device");
    return static_cast<uint32_t>(it - devices_.begin());
}

UrmaTransport::UrmaTransport(
    const std::string &path, const std::vector<int32_t> &devices, uint32_t device, uint32_t tickets
) :
    path_(path),
    devices_(devices),
    self_(index(device)) {
    static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
    static_assert(std::is_trivially_copyable_v<Endpoint> && std::is_standard_layout_v<Endpoint>);
    if (size() < 2 || size() > UINT16_MAX + uint64_t{1} || !tickets ||
        size() > (SIZE_MAX - sizeof(Header)) / sizeof(Endpoint))
        throw std::invalid_argument("invalid WSE URMA topology");
    auto sorted = devices_;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.front() < 0 || sorted.back() > UINT16_MAX ||
        std::adjacent_find(sorted.begin(), sorted.end()) != sorted.end())
        throw std::invalid_argument("invalid WSE URMA Device IDs");
    bytes_ = sizeof(Header) + size() * sizeof(Endpoint);
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open WSE URMA transport");
    bool initializing = false;
    try {
        struct stat info{};
        if (flock(fd_, LOCK_EX) || fstat(fd_, &info))
            throw std::system_error(errno, std::generic_category(), "lock WSE URMA transport");
        if (!S_ISREG(info.st_mode)) throw std::invalid_argument("invalid WSE URMA transport backing");
        initializing = info.st_size == 0;
        if (initializing && ftruncate(fd_, bytes_))
            throw std::system_error(errno, std::generic_category(), "initialize WSE URMA transport");
        if (info.st_size && static_cast<uint64_t>(info.st_size) != bytes_)
            throw std::invalid_argument("conflicting WSE URMA topology");
        void *map = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (map == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE URMA transport");
        header_ = static_cast<Header *>(map);
        peers_ = reinterpret_cast<Endpoint *>(header_ + 1);
        if (initializing) {
            header_->magic = Magic;
            for (size_t i = 0; i < size(); ++i)
                peers_[i].device = devices_[i];
        }
        if (header_->magic != Magic || failed()) throw std::runtime_error("invalid WSE URMA transport");
        for (size_t i = 0; i < size(); ++i)
            if (peers_[i].device != static_cast<uint32_t>(devices_[i]))
                throw std::runtime_error("conflicting WSE URMA Device order");
        auto &mine = peers_[self_];
        if (load(mine.tickets)) throw std::runtime_error("duplicate WSE URMA endpoint");
        mine.pid = getpid();
        store(mine.tickets, tickets);
        initializing = false;
        if (flock(fd_, LOCK_UN)) throw std::system_error(errno, std::generic_category(), "unlock WSE URMA");
    } catch (...) {
        if (header_) munmap(header_, bytes_);
        if (initializing) detach();
        else close(fd_);
        throw;
    }
}

void UrmaTransport::detach() noexcept {
    if (fd_ < 0) return;
    struct stat opened{}, current{};
    if (!fstat(fd_, &opened) && !lstat(path_.c_str(), &current) && opened.st_ino == current.st_ino &&
        opened.st_dev == current.st_dev)
        unlink(path_.c_str());
    close(fd_);
    fd_ = -1;
}

UrmaTransport::~UrmaTransport() {
    detach();
    munmap(header_, bytes_);
}

uint32_t UrmaTransport::ticket_capacity(uint32_t peer) const { return load(peers_[peer].tickets); }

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
        wake();
        return true;
    }
    return false;
}

std::optional<UrmaTransport::Packet> UrmaTransport::receive(uint32_t peer, bool request) {
    if (peer == self_ || !ticket_capacity(peer)) return {};
    auto &endpoint = peers_[peer];
    auto &slots = request ? endpoint.requests : endpoint.progress;
    Slot *next = nullptr;
    for (auto &slot : slots)
        if (load(slot.target) == self_ + 1 && (!next || slot.order < next->order)) next = &slot;
    if (!next) return {};
    const auto packet = next->message;
    if (initial(packet.kind) != request) throw std::runtime_error("invalid WSE URMA message queue");
    store(next->target, 0);
    wake();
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
uint32_t UrmaTransport::snapshot() const { return load(header_->bell); }

void UrmaTransport::wake() noexcept {
    __atomic_add_fetch(&header_->bell, 1u, __ATOMIC_RELEASE);
#ifdef __linux__
    syscall(SYS_futex, &header_->bell, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#endif
}

void UrmaTransport::wait(uint32_t observed, Clock::time_point deadline, bool ignore_cancel) const {
    if (!ignore_cancel && failed()) throw std::runtime_error("WSE URMA transfer cancelled");
    const auto now = Clock::now();
    if (now >= deadline) return;
#ifdef __linux__
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(deadline - now).count();
    const timespec timeout{static_cast<time_t>(ns / 1000000000), static_cast<long>(ns % 1000000000)};
    if (syscall(SYS_futex, &header_->bell, FUTEX_WAIT, observed, &timeout, nullptr, 0) == 0 || errno == EAGAIN ||
        errno == EINTR)
        return;
    if (errno != ETIMEDOUT) throw std::system_error(errno, std::generic_category(), "wait WSE URMA");
#else
    while (snapshot() == observed && Clock::now() < deadline) {}
#endif
}

bool UrmaTransport::failed() const noexcept { return load(header_->aborted) != 0; }
bool UrmaTransport::try_commit() noexcept {
    uint32_t expected = 0;
    return __atomic_compare_exchange_n(&header_->aborted, &expected, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
bool UrmaTransport::cancel() noexcept {
    const bool first = __atomic_exchange_n(&header_->aborted, 1u, __ATOMIC_ACQ_REL) == 0;
    wake();
    return first;
}

void UrmaTransport::activate() noexcept {
    store(peers_[self_].active, 1);
    wake();
}
void UrmaTransport::retire() noexcept {
    store(peers_[self_].retired, 1);
    wake();
}
bool UrmaTransport::drained() const noexcept {
    for (size_t i = 0; i < size(); ++i)
        if (ticket_capacity(i) && !load(peers_[i].retired)) return false;
    return true;
}
void UrmaTransport::quiesce() noexcept {
    store(peers_[self_].quiesced, 1);
    wake();
}
bool UrmaTransport::all_participants_quiesced() const noexcept {
    for (size_t i = 0; i < size(); ++i)
        if (ticket_capacity(i) && !load(peers_[i].quiesced)) return false;
    return true;
}
bool UrmaTransport::all_quiesced() const noexcept {
    for (size_t i = 0; i < size(); ++i)
        if (load(peers_[i].active) && !load(peers_[i].quiesced) && !process_exited(peers_[i].pid)) return false;
    return true;
}
void UrmaTransport::check_peers() const {
    for (size_t i = 0; i < size(); ++i) {
        const auto &peer = peers_[i];
        if (i != self_ && ticket_capacity(i) && !load(peer.quiesced) && process_exited(peer.pid))
            throw std::runtime_error("WSE URMA peer Device " + std::to_string(devices_[i]) + " exited");
    }
}
}  // namespace wse
