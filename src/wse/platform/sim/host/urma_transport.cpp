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
#include <type_traits>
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
constexpr uint64_t Magic = 0x55524d4100000004ull;
constexpr uint32_t Committed = UINT32_MAX;
static_assert(__atomic_always_lock_free(sizeof(uint32_t), nullptr));

uint32_t load(const uint32_t &value) { return __atomic_load_n(&value, __ATOMIC_ACQUIRE); }
void store(uint32_t &value, uint32_t next) { __atomic_store_n(&value, next, __ATOMIC_RELEASE); }
}  // namespace

struct alignas(64) UrmaTransport::Header {
    uint64_t magic;
    uint32_t bell, aborted;
};
struct alignas(64) UrmaTransport::Endpoint {
    uint32_t count, retired;
    pid_t pid;
    Region regions[MaxWindows];
    Packet outbox[Depth];
};

uint32_t UrmaTransport::index(uint32_t device) const {
    const auto it = std::find(devices_.begin(), devices_.end(), device);
    if (it == devices_.end()) throw std::invalid_argument("unknown WSE URMA device");
    return static_cast<uint32_t>(it - devices_.begin());
}

UrmaTransport::UrmaTransport(
    const std::string &path, const std::vector<int32_t> &devices, uint32_t device, const UrmaRegistration *windows,
    size_t count, const std::vector<SramAllocation> &allocations, MemoryWindow home_gm
) :
    path_(path),
    devices_(devices),
    self_(index(device)),
    sent_(size()),
    received_(size()) {
    static_assert(std::is_trivially_copyable_v<Packet> && std::is_standard_layout_v<Packet>);
    static_assert(std::is_trivially_copyable_v<Region> && std::is_standard_layout_v<Region>);
    static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
    static_assert(std::is_trivially_copyable_v<Endpoint> && std::is_standard_layout_v<Endpoint>);
    if (size() < 2 || size() >= Committed || size() > (SIZE_MAX - sizeof(Header)) / sizeof(Endpoint) || !count ||
        count > MaxWindows || !windows)
        throw std::invalid_argument("invalid WSE URMA topology or window count");
    bytes_ = sizeof(Header) + size() * sizeof(Endpoint);
    fd_ = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd_ < 0) throw std::system_error(errno, std::generic_category(), "open WSE URMA transport");
    bool initializing = false;
    try {
        struct stat info{};
        if (flock(fd_, LOCK_EX) || fstat(fd_, &info))
            throw std::system_error(errno, std::generic_category(), "lock WSE URMA transport");
        initializing = info.st_size == 0;
        if (initializing && ftruncate(fd_, bytes_))
            throw std::system_error(errno, std::generic_category(), "initialize WSE URMA transport");
        if (info.st_size && static_cast<uint64_t>(info.st_size) != bytes_)
            throw std::invalid_argument("conflicting WSE URMA topology");
        void *map = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (map == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE URMA transport");
        header_ = static_cast<Header *>(map);
        peers_ = reinterpret_cast<Endpoint *>(header_ + 1);
        if (initializing) header_->magic = Magic;
        auto &mine = peers_[self_];
        if (header_->magic != Magic || load(mine.count) || failed())
            throw std::runtime_error("invalid or duplicate WSE URMA endpoint");
        for (size_t i = 0; i < count; ++i) {
            const auto &w = windows[i];
            const auto base = w.memory == UrmaMemory::Global ? home_gm.base : allocations.at(w.core).base;
            const auto offset = urma_permits(w.access, UrmaAccess::Read) ? w.address - base : 0;
            mine.regions[i] = {w.core, w.id, w.generation, w.access, w.bytes, offset, w.memory};
        }
        mine.pid = getpid();
        store(mine.count, count);
        initializing = false;
        if (flock(fd_, LOCK_UN)) throw std::system_error(errno, std::generic_category(), "unlock WSE URMA");
    } catch (...) {
        if (header_) munmap(header_, bytes_);
        // Only the initializer may unlink an unpublished mapping, while still holding the lock.
        if (initializing) detach();
        else close(fd_);
        throw;
    }
}

// Apart from failed initialization, admission ensures all mappings exist before unlink.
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

const UrmaTransport::Region &UrmaTransport::resolve(UrmaWindow window, UrmaAccess access) const {
    const auto &endpoint = peers_[index(window.device)];
    const auto count = load(endpoint.count);
    for (uint32_t i = 0; i < count; ++i) {
        const auto &r = endpoint.regions[i];
        if (r.core == window.core && r.id == window.id && r.generation == window.generation &&
            urma_permits(r.access, access) && r.memory == window.memory)
            return r;
    }
    throw std::invalid_argument("unknown, stale or unauthorized WSE URMA window");
}

UrmaTransport::Packet &UrmaTransport::outgoing(uint32_t slot) { return peers_[self_].outbox[slot]; }

void UrmaTransport::publish(uint32_t slot) {
    auto &p = outgoing(slot);
    const auto target =
        index(p.transfer.operation == UrmaOperation::Read ? p.transfer.src.device : p.transfer.dst.device);
    p.sequence = ++sent_[target];
    store(p.destination, target + 1);
    wake();
}

bool UrmaTransport::acknowledged(uint32_t slot) const {
    return load(peers_[self_].outbox[slot].destination) == Committed;
}

UrmaTransport::Packet *UrmaTransport::incoming(uint32_t peer) {
    if (peer == self_ || !load(peers_[peer].count)) return nullptr;
    for (auto &p : peers_[peer].outbox)
        if (load(p.destination) == self_ + 1 && p.sequence == received_[peer] + 1) return &p;
    return nullptr;
}

void UrmaTransport::commit(uint32_t peer, Packet &packet) {
    ++received_[peer];
    store(packet.destination, Committed);
    wake();
}

uint32_t UrmaTransport::snapshot() const { return load(header_->bell); }

void UrmaTransport::wake() noexcept {
    __atomic_add_fetch(&header_->bell, 1u, __ATOMIC_RELEASE);
#ifdef __linux__
    syscall(SYS_futex, &header_->bell, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
#endif
}

void UrmaTransport::wait(uint32_t observed, Clock::time_point deadline) const {
    if (failed()) throw std::runtime_error("WSE URMA transfer cancelled");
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
void UrmaTransport::cancel() noexcept {
    store(header_->aborted, 1);
    wake();
}

// Retirement closes local submission. Every sender has released all tickets
// before retiring, so only collective retirement makes receive services idle.
void UrmaTransport::retire() noexcept {
    store(peers_[self_].retired, 1);
    wake();
}

bool UrmaTransport::drained() const noexcept {
    for (size_t i = 0; i < size(); ++i)
        if (load(peers_[i].count) && !load(peers_[i].retired)) return false;
    return true;
}

void UrmaTransport::check_peers() const {
    for (size_t i = 0; i < size(); ++i) {
        const auto &peer = peers_[i];
        // A peer can exit normally between the service's drain check and this probe.
        if (i != self_ && load(peer.count) && process_exited(peer.pid) && !drained())
            throw std::runtime_error("WSE URMA peer device " + std::to_string(devices_[i]) + " exited");
    }
}
}  // namespace wse
