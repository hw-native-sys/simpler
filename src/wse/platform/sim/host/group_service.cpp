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
#include "group_service.h"
#include "wse/host/barrier.h"
#include "barrier_trace.h"
#include <signal.h>
#if defined(__linux__)
#include <poll.h>
#include <sys/syscall.h>
#endif
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <cerrno>
#include <cstring>
#include <climits>
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <limits>
#include <sstream>
#include <set>
#include <stdexcept>
#include <system_error>
#include <new>
#include <type_traits>
#include <utility>
namespace wse {
struct GroupService::Arrival {
    GroupMember member;
    bool departed;
    uint64_t epoch;
    CollectiveSlot collective;
};
struct GroupService::Slot {
    Key key;
    uint64_t generation;
    uint32_t active, count, joined, ready, finished, expected, failed, root;
    uint64_t root_generation;
    pid_t participant_pid;
    char error[512];
};
struct GroupService::Header {
    uint64_t magic, session;
    uint32_t capacity, cores, devices, domain_width;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    Key owner_key;
    uint32_t owner_valid, owner_device;
};
namespace {
bool process_exited(pid_t pid) noexcept {
    if (pid == getpid()) return false;
#if defined(__linux__) && defined(SYS_pidfd_open)
    // An unreaped child still answers kill(pid, 0), but its pidfd is readable at exit.
    const int fd = static_cast<int>(syscall(SYS_pidfd_open, pid, 0));
    if (fd >= 0) {
        pollfd peer{fd, POLLIN, 0};
        const bool exited = poll(&peer, 1, 0) > 0 && (peer.revents & (POLLIN | POLLHUP));
        close(fd);
        return exited;
    }
#endif
    siginfo_t info{};
    if (waitid(P_PID, pid, &info, WEXITED | WNOHANG | WNOWAIT) == 0 && info.si_pid == pid) return true;
    return kill(pid, 0) == -1 && errno == ESRCH;
}

constexpr uint64_t Magic = 0x575345475250000dull;
timespec deadline() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += 15;
    return t;
}
template <class T>
const T *table(const WseGraphDescriptor &d, uint64_t offset, size_t count) {
    if (offset > d.descriptor_bytes || count > (d.descriptor_bytes - offset) / sizeof(T) || offset % alignof(T))
        throw std::invalid_argument("invalid WSE group descriptor table");
    return reinterpret_cast<const T *>(reinterpret_cast<const char *>(&d) + offset);
}
uint64_t now_ns() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec;
}
}  // namespace
GroupService::GroupService(
    std::string directory, std::vector<int32_t> devices, uint32_t cores, uint32_t device, uint32_t domain_width
) :
    root_directory_(directory),
    directory_(std::move(directory)),
    cores_(cores),
    device_(device),
    domain_width_(domain_width),
    devices_(std::move(devices)) {
    if (devices_.empty()) devices_.push_back(device);
    std::sort(devices_.begin(), devices_.end());
    if (!cores || !domain_width ||
        std::any_of(
            devices_.begin(), devices_.end(),
            [](int32_t id) {
                return id < 0;
            }
        ) ||
        std::adjacent_find(devices_.begin(), devices_.end()) != devices_.end() ||
        std::find(devices_.begin(), devices_.end(), int32_t(device)) == devices_.end())
        throw std::invalid_argument("invalid WSE group topology");
    for (const auto id : devices_)
        if (uint32_t(id) / domain_width == device / domain_width) domain_devices_.push_back(id);
    if (!directory_.empty()) directory_ += "/domain-" + std::to_string(device_ / domain_width);
}
void GroupService::initialize_storage() {
    std::lock_guard setup(setup_mutex_);
    if (header_) return;
    if (domain_devices_.size() > 32 || cores_ > UINT32_MAX / PE_PER_CORE / domain_devices_.size())
        throw std::invalid_argument("WSE collective domain capacity overflow");
    const auto &directory = directory_;
    const auto cores = cores_;
    capacity_ = cores * PE_PER_CORE * domain_devices_.size();
    const size_t slots = domain_devices_.size() * WSE_GROUP_COUNT;
    const size_t prefix =
        (sizeof(Header) + domain_devices_.size() * sizeof(int32_t) + alignof(Slot) - 1) & ~(alignof(Slot) - 1);
    if (slots > (SIZE_MAX - prefix) / (sizeof(Slot) + size_t(capacity_) * sizeof(Arrival)))
        throw std::overflow_error("WSE group storage size overflow");
    bytes_ = prefix + slots * (sizeof(Slot) + size_t(capacity_) * sizeof(Arrival));
    // Sparse simulator validation storage for sender-authored write intervals.
    // Index by group ID and physical sender so disjoint groups can reuse the same ID.
    constexpr size_t row_unit = WSE_GROUP_COUNT * sizeof(CollectiveBlock);
    if (capacity_ > (SIZE_MAX - bytes_) / row_unit / capacity_)
        throw std::overflow_error("WSE variable collective storage overflow");
    bytes_ += row_unit * capacity_ * capacity_;
    static_assert(std::is_trivially_copyable_v<Key> && std::is_standard_layout_v<Key>);
    static_assert(std::is_trivially_copyable_v<Slot> && std::is_standard_layout_v<Slot>);
    static_assert(std::is_trivially_copyable_v<Arrival> && std::is_standard_layout_v<Arrival>);
    static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
    static_assert(alignof(Slot) >= alignof(Arrival) && sizeof(Slot) % alignof(Arrival) == 0);
    int fd = -1;
    try {
        if (!directory.empty()) {
            if (mkdir(directory.c_str(), 0700) && errno != EEXIST)
                throw std::system_error(errno, std::generic_category(), "create WSE Device control directory");
            fd = open((directory + "/groups").c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
            if (fd < 0 || flock(fd, LOCK_EX))
                throw std::system_error(errno, std::generic_category(), "open WSE group storage");
            struct stat st{};
            if (fstat(fd, &st) || (st.st_size && uint64_t(st.st_size) != bytes_))
                throw std::runtime_error("incompatible WSE group storage");
            if (!st.st_size && ftruncate(fd, bytes_))
                throw std::system_error(errno, std::generic_category(), "size WSE groups");
        }
        mapping_ = mmap(nullptr, bytes_, PROT_READ | PROT_WRITE, MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0), fd, 0);
        if (mapping_ == MAP_FAILED) {
            mapping_ = nullptr;
            throw std::system_error(errno, std::generic_category(), "map WSE groups");
        }
        header_ = static_cast<Header *>(mapping_);
        if (!header_->magic) {
            new (mapping_) Header{};
            pthread_mutexattr_t ma;
            pthread_mutexattr_init(&ma);
            pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
#if defined(__linux__)
            pthread_mutexattr_setrobust(&ma, PTHREAD_MUTEX_ROBUST);
#endif
            const int mr = pthread_mutex_init(&header_->mutex, &ma);
            pthread_mutexattr_destroy(&ma);
            pthread_condattr_t ca;
            pthread_condattr_init(&ca);
            pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_SHARED);
#if !defined(__APPLE__)
            const int clock_rc = pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
#else
            const int clock_rc = 0;
#endif
            const int cr = clock_rc ? clock_rc : pthread_cond_init(&header_->changed, &ca);
            pthread_condattr_destroy(&ca);
            if (mr || cr) {
                if (!cr) pthread_cond_destroy(&header_->changed);
                if (!mr) pthread_mutex_destroy(&header_->mutex);
                throw std::runtime_error("WSE process-shared group primitives are unavailable");
            }
            header_->capacity = capacity_;
            header_->cores = cores;
            header_->devices = domain_devices_.size();
            header_->domain_width = domain_width_;
            std::copy(domain_devices_.begin(), domain_devices_.end(), reinterpret_cast<int32_t *>(header_ + 1));
            for (uint32_t i = 0; i < slots; ++i)
                new (&slot(i)) Slot{};
            header_->session = now_ns() ^ uint64_t(getpid());
            header_->magic = Magic;
        }
        if (header_->magic != Magic || header_->capacity != capacity_ || header_->cores != cores_ ||
            header_->devices != domain_devices_.size() || header_->domain_width != domain_width_ ||
            !std::equal(domain_devices_.begin(), domain_devices_.end(), reinterpret_cast<const int32_t *>(header_ + 1)))
            throw std::invalid_argument("WSE group topology mismatch");
        if (fd >= 0) {
            flock(fd, LOCK_UN);
            close(fd);
        }
    } catch (...) {
        if (fd >= 0) close(fd);
        if (mapping_) munmap(mapping_, bytes_);
        mapping_ = nullptr;
        header_ = nullptr;
        throw;
    }
}
GroupService::~GroupService() {
    if (mapping_) munmap(mapping_, bytes_);
}
uint32_t GroupService::device_bit(uint32_t d) const {
    if (std::find(devices_.begin(), devices_.end(), int32_t(d)) == devices_.end())
        throw std::invalid_argument("WSE group member device is outside this Worker system");
    const auto member = std::find(domain_devices_.begin(), domain_devices_.end(), int32_t(d));
    if (member == domain_devices_.end()) throw std::invalid_argument("WSE Group members cross a GM domain");
    return uint32_t(1) << std::distance(domain_devices_.begin(), member);
}
uint32_t GroupService::resource(uint32_t device, uint32_t id) const {
    (void)device_bit(device);
    return std::distance(
               domain_devices_.begin(), std::find(domain_devices_.begin(), domain_devices_.end(), int32_t(device))
           ) * WSE_GROUP_COUNT +
           id;
}
GroupService::Slot &GroupService::slot(uint32_t index) const {
    const size_t prefix =
        (sizeof(Header) + domain_devices_.size() * sizeof(int32_t) + alignof(Slot) - 1) & ~(alignof(Slot) - 1);
    return reinterpret_cast<Slot *>(static_cast<char *>(mapping_) + prefix)[index];
}
GroupService::Arrival *GroupService::arrivals(uint32_t id) const {
    const size_t prefix =
        (sizeof(Header) + domain_devices_.size() * sizeof(int32_t) + alignof(Slot) - 1) & ~(alignof(Slot) - 1);
    return reinterpret_cast<Arrival *>(
               static_cast<char *>(mapping_) + prefix + domain_devices_.size() * WSE_GROUP_COUNT * sizeof(Slot)
           ) +
           size_t(id) * capacity_;
}
void GroupService::release(uint32_t index) noexcept {
    auto &root = slot(index);
    for (uint32_t i = 0; i < domain_devices_.size() * WSE_GROUP_COUNT; ++i) {
        auto &lease = slot(i);
        if (lease.active && lease.root == index && lease.root_generation == root.generation) lease.active = 0;
    }
}
void GroupService::claim(const Key &key) noexcept {
    header_->owner_key = key;
    header_->owner_device = device_;
    header_->owner_valid = 1;
}
void GroupService::collect_dead_members(uint32_t index) noexcept {
    const auto current = getpid();
    bool changed = false;
    const auto count = domain_devices_.size() * WSE_GROUP_COUNT;
    const auto first = index == UINT32_MAX ? 0 : index;
    const auto end = index == UINT32_MAX ? count : std::min<size_t>(count, size_t(index) + 1);
    for (uint32_t i = first; i < end; ++i) {
        auto &root = slot(i);
        if (!root.active || root.root != i) continue;
        for (uint32_t d = 0; d < domain_devices_.size(); ++d) {
            const uint32_t bit = uint32_t(1) << d;
            if (!(root.joined & bit) || root.finished & bit) continue;
            const auto pid = slot(d * WSE_GROUP_COUNT + i % WSE_GROUP_COUNT).participant_pid;
            if (pid > 0 && pid != current && process_exited(pid)) {
                fail(root, "WSE Group Device process exited before collective completion");
                root.finished |= bit;
                changed = true;
            }
        }
        if (root.failed && root.finished == root.joined) {
            release(i);
            changed = true;
        }
    }
    if (changed) wake();
}
void GroupService::recover_owner() noexcept {
    if (!header_->owner_valid) return;
    const auto dead = std::find(domain_devices_.begin(), domain_devices_.end(), int32_t(header_->owner_device));
    const uint32_t bit =
        dead == domain_devices_.end() ? 0u : uint32_t(1) << std::distance(domain_devices_.begin(), dead);
    for (uint32_t i = 0; i < domain_devices_.size() * WSE_GROUP_COUNT; ++i) {
        auto &root = slot(i);
        if (root.active && root.root == i && root.key == header_->owner_key &&
            (root.key.owner || uint32_t(domain_devices_[i / WSE_GROUP_COUNT]) == header_->owner_device)) {
            fail(root, "WSE group process died while owning the control mutex");
            root.finished |= root.joined & bit;
            if (root.finished == root.joined) release(i);
        }
    }
    for (uint32_t i = 0; i < domain_devices_.size() * WSE_GROUP_COUNT; ++i) {
        auto &lease = slot(i);
        if (lease.active && lease.key == header_->owner_key &&
            (!slot(lease.root).active || slot(lease.root).generation != lease.root_generation))
            lease.active = 0;
    }
    header_->owner_valid = 0;
    wake();
}
void GroupService::lock(const Key &key) {
    const int rc = pthread_mutex_lock(&header_->mutex);
#if defined(__linux__)
    if (rc == EOWNERDEAD) {
        recover_owner();
        pthread_mutex_consistent(&header_->mutex);
    } else
#endif
        if (rc)
        throw std::system_error(rc, std::generic_category(), "lock WSE groups");
    claim(key);
}
void GroupService::unlock() noexcept {
    header_->owner_valid = 0;
    pthread_mutex_unlock(&header_->mutex);
}
void GroupService::wake() noexcept { pthread_cond_broadcast(&header_->changed); }
void GroupService::fail(Slot &slot, const char *reason) noexcept {
    if (slot.failed) return;
    slot.failed = 1;
    size_t i = 0;
    for (; reason[i] && i + 1 < sizeof(slot.error); ++i)
        slot.error[i] = reason[i];
    slot.error[i] = 0;
}
void GroupService::missing(uint32_t id, uint64_t epoch, char *output, size_t bytes) const noexcept {
    const auto &slot = this->slot(id);
    int used = std::snprintf(
        output, bytes, "WSE group timeout: group=%u run=%llu task=%llu epoch=%llu missing=", id % WSE_GROUP_COUNT,
        static_cast<unsigned long long>(slot.key.run), static_cast<unsigned long long>(slot.key.task),
        static_cast<unsigned long long>(epoch)
    );
    for (uint32_t i = 0; i < slot.count && used >= 0 && size_t(used) < bytes; ++i) {
        const auto &arrival = arrivals(id)[i];
        const auto member =
            std::find(domain_devices_.begin(), domain_devices_.end(), int32_t(arrival.member.device_id));
        const auto bit =
            member == domain_devices_.end() ? 0u : uint32_t(1) << std::distance(domain_devices_.begin(), member);
        if ((!epoch && !(slot.ready & bit)) || (epoch && arrival.epoch < epoch))
            used += std::snprintf(
                output + used, bytes - used, "(device=%u,core=%u,pe=%u)", arrival.member.device_id,
                arrival.member.core_id, arrival.member.pe_id
            );
    }
}
void GroupService::wait(uint32_t id, uint64_t epoch, const timespec &end, const Key &key, uint32_t source) {
    header_->owner_valid = 0;
#if defined(__APPLE__)
    timespec current{};
    clock_gettime(CLOCK_MONOTONIC, &current);
    timespec remaining{end.tv_sec - current.tv_sec, end.tv_nsec - current.tv_nsec};
    if (remaining.tv_nsec < 0) {
        --remaining.tv_sec;
        remaining.tv_nsec += 1000000000;
    }
    const int rc = remaining.tv_sec < 0 ?
                       ETIMEDOUT :
                       pthread_cond_timedwait_relative_np(&header_->changed, &header_->mutex, &remaining);
#else
    const int rc = pthread_cond_timedwait(&header_->changed, &header_->mutex, &end);
#endif
#if defined(__linux__)
    if (rc == EOWNERDEAD) {
        pthread_mutex_consistent(&header_->mutex);
        recover_owner();
        claim(key);
        wake();
        return;
    }
#endif
    claim(key);
    collect_dead_members(id);
    if (rc == ETIMEDOUT) {
        auto &slot = this->slot(id);
        if (source != UINT32_MAX) {
            if (slot.active && !slot.failed && arrivals(id)[source].collective.published < epoch) {
                fail(slot, "WSE collective receiver descriptor timeout");
                wake();
            }
            return;
        }
        bool ready = !epoch ? slot.ready == slot.expected : true;
        if (epoch)
            for (uint32_t m = 0; m < slot.count; ++m)
                ready &= arrivals(id)[m].epoch >= epoch;
        // The condition may become true before timedwait reacquires this mutex.
        if (slot.active && !slot.failed && !ready) {
            char detail[512]{};
            missing(id, epoch, detail, sizeof(detail));
            fail(slot, detail);
            wake();
        }
    } else if (rc) throw std::system_error(rc, std::generic_category(), "wait WSE groups");
}

class GroupService::Guard {
public:
    explicit Guard(GroupService &service, const Key &key) :
        service_(service),
        key_(key) {
        lock();
    }
    ~Guard() { unlock(); }
    void lock() {
        service_.lock(key_);
        owned_ = true;
    }
    void unlock() noexcept {
        if (owned_) {
            owned_ = false;
            service_.unlock();
        }
    }
    Guard(const Guard &) = delete;
    Guard &operator=(const Guard &) = delete;

private:
    GroupService &service_;
    Key key_;
    bool owned_ = false;
};

// Parent admission spans submitted Devices, including peers with no Group binding.
struct GroupService::Invocation {
    struct State {
        uint64_t magic;
        Key key;
        uint32_t count, topology_count, cores, failed, ready, done, contracts, domain_width;
        pthread_mutex_t mutex;
        pthread_cond_t changed;
        char error[512];
    };
    struct Peer {
        int32_t device;
        pid_t pid;
        uint32_t registered, ready, done;
    };
    struct Contract {
        uint32_t root_device, id, expected, ready;
        uint64_t generation;
    };
    static_assert(std::is_trivially_copyable_v<Contract> && std::is_standard_layout_v<Contract>);
    static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);
    static_assert(std::is_trivially_copyable_v<Peer> && std::is_standard_layout_v<Peer>);
    State *state = nullptr;
    size_t bytes = 0;
    std::string path;
    int fd = -1;
    uint32_t participant = 0;
    bool owned = false;
    Peer *peers() const { return reinterpret_cast<Peer *>(state + 1); }
    static size_t contract_offset(uint32_t count) {
        return (sizeof(State) + size_t(count) * sizeof(Peer) + alignof(Contract) - 1) & ~(alignof(Contract) - 1);
    }
    Contract *contracts() const {
        return reinterpret_cast<Contract *>(reinterpret_cast<char *>(state) + contract_offset(state->count));
    }
    int32_t *topology() const {
        return reinterpret_cast<int32_t *>(contracts() + size_t(state->count) * WSE_GROUP_COUNT);
    }
    void fail_locked(const char *reason) noexcept {
        if (state->failed) return;
        state->failed = 1;
        size_t i = 0;
        for (; reason[i] && i + 1 < sizeof(state->error); ++i)
            state->error[i] = reason[i];
        state->error[i] = 0;
        pthread_cond_broadcast(&state->changed);
    }
    struct Lock {
        Invocation &invocation;
        explicit Lock(Invocation &value) :
            invocation(value) {
            const int rc = pthread_mutex_lock(&value.state->mutex);
#if defined(__linux__)
            if (rc == EOWNERDEAD) {
                value.fail_locked("WSE admission owner died");
                pthread_mutex_consistent(&value.state->mutex);
                return;
            }
#endif
            if (rc) throw std::system_error(rc, std::generic_category(), "lock WSE admission");
        }
        ~Lock() { pthread_mutex_unlock(&invocation.state->mutex); }
        Lock(const Lock &) = delete;
        Lock &operator=(const Lock &) = delete;
    };
    void unlink_complete_locked() noexcept {
        if (state->done != state->count || fd < 0) return;
        struct stat current{}, opened{};
        if (!fstat(fd, &opened) && !lstat(path.c_str(), &current) && current.st_ino == opened.st_ino &&
            current.st_dev == opened.st_dev)
            unlink(path.c_str());
    }
    void finish_peer_locked(uint32_t index) noexcept {
        auto &peer = peers()[index];
        if (peer.done) return;
        peer.done = 1;
        ++state->done;
        unlink_complete_locked();
    }
    void finish_locked() noexcept {
        if (owned) finish_peer_locked(participant);
    }
    Invocation(GroupService &service, const Key &key, const NativeRunDescriptor &native) {
        const bool grouped = key.owner && native.provenance.group_size;
        const uint32_t count = grouped ? native.provenance.group_size : 1;
        participant = grouped ? native.provenance.group_index : 0;
        if (count > service.devices_.size() || participant >= count)
            throw std::invalid_argument("invalid WSE submission participant identity");
        if (count > 1 && service.root_directory_.empty())
            throw std::invalid_argument("WSE grouped submission requires Worker control storage");
        // Direct calls have no peer process. Their local admission lives and
        // dies with this object, even if the next call reuses every lease field.
        if (key.owner && !service.root_directory_.empty()) {
            std::ostringstream name;
            name << service.root_directory_ << "/invocation-" << std::hex << key.owner << '-' << key.run << '-'
                 << key.task;
            if (count == 1) name << "-device-" << service.device_;
            path = name.str();
        }
        const size_t prefix = contract_offset(count) + size_t(count) * WSE_GROUP_COUNT * sizeof(Contract);
        if (service.devices_.size() > UINT32_MAX || service.devices_.size() > (SIZE_MAX - prefix) / sizeof(int32_t))
            throw std::overflow_error("WSE admission topology size overflow");
        const size_t requested = prefix + service.devices_.size() * sizeof(int32_t);
        bytes = requested;
        try {
            if (!path.empty()) {
                fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
                if (fd < 0 || flock(fd, LOCK_EX))
                    throw std::system_error(errno, std::generic_category(), "open WSE submission admission");
                struct stat info{};
                if (fstat(fd, &info) || (info.st_size && uint64_t(info.st_size) < sizeof(State)))
                    throw std::runtime_error("invalid WSE submission storage");
                if (!info.st_size) {
                    if (ftruncate(fd, requested))
                        throw std::system_error(errno, std::generic_category(), "size WSE admission");
                } else bytes = info.st_size;
            }
            void *memory =
                mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0), fd, 0);
            if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE admission");
            state = static_cast<State *>(memory);
            if (!state->magic) {
                if (bytes != requested) throw std::runtime_error("invalid WSE admission size");
                new (state) State{};
                state->key = key;
                state->count = count;
                state->topology_count = service.devices_.size();
                state->cores = service.cores_;
                state->domain_width = service.domain_width_;
                pthread_mutexattr_t ma;
                pthread_mutexattr_init(&ma);
                pthread_mutexattr_setpshared(&ma, PTHREAD_PROCESS_SHARED);
#if defined(__linux__)
                pthread_mutexattr_setrobust(&ma, PTHREAD_MUTEX_ROBUST);
#endif
                const int mr = pthread_mutex_init(&state->mutex, &ma);
                pthread_mutexattr_destroy(&ma);
                pthread_condattr_t ca;
                pthread_condattr_init(&ca);
                pthread_condattr_setpshared(&ca, PTHREAD_PROCESS_SHARED);
#if !defined(__APPLE__)
                const int clock_rc = pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
#else
                const int clock_rc = 0;
#endif
                const int cr = clock_rc ? clock_rc : pthread_cond_init(&state->changed, &ca);
                pthread_condattr_destroy(&ca);
                if (mr || cr) {
                    if (!cr) pthread_cond_destroy(&state->changed);
                    if (!mr) pthread_mutex_destroy(&state->mutex);
                    throw std::runtime_error("WSE admission synchronization unavailable");
                }
                for (uint32_t i = 0; i < count; ++i)
                    new (peers() + i) Peer{};
                std::copy(service.devices_.begin(), service.devices_.end(), topology());
                state->magic = Magic;
            }
            if (state->magic != Magic) throw std::runtime_error("invalid WSE admission format");
            {
                Lock lock(*this);
                if (!(state->key == key) || bytes != requested || state->count != count ||
                    state->topology_count != service.devices_.size() || state->cores != service.cores_ ||
                    state->domain_width != service.domain_width_ ||
                    !std::equal(service.devices_.begin(), service.devices_.end(), topology())) {
                    fail_locked("conflicting WSE submission identity or topology");
                    throw std::invalid_argument(state->error);
                }
                auto &peer = peers()[participant];
                if (peer.registered) {
                    fail_locked("duplicate WSE submission participant");
                    throw std::invalid_argument(state->error);
                }
                for (uint32_t i = 0; i < count; ++i)
                    if (peers()[i].registered && peers()[i].device == int32_t(service.device_)) {
                        fail_locked("duplicate physical Device in WSE submission");
                        throw std::invalid_argument(state->error);
                    }
                peer.device = service.device_;
                peer.pid = getpid();
                peer.registered = 1;
                owned = true;
                if (state->failed) {
                    finish_locked();
                    throw std::runtime_error(state->error);
                }
            }
            if (fd >= 0) flock(fd, LOCK_UN);
        } catch (...) {
            if (state) munmap(state, bytes);
            state = nullptr;
            if (fd >= 0) close(fd);
            fd = -1;
            throw;
        }
    }
    void check() {
        Lock lock(*this);
        if (state->failed) throw std::runtime_error(state->error);
    }
    bool failed() {
        Lock lock(*this);
        return state->failed;
    }
    void fail(const char *reason) noexcept {
        try {
            Lock lock(*this);
            fail_locked(reason);
        } catch (...) {}
    }
    void register_group(uint32_t root_device, uint32_t id, uint64_t generation, uint32_t expected) {
        Lock lock(*this);
        if (state->failed) throw std::runtime_error(state->error);
        if (expected > state->count) throw std::invalid_argument("WSE Group members require a joint submission");
        for (uint32_t i = 0; i < state->contracts; ++i)
            if (contracts()[i].root_device == root_device && contracts()[i].id == id &&
                contracts()[i].generation == generation)
                return;
        if (size_t(state->contracts) == size_t(state->count) * WSE_GROUP_COUNT)
            throw std::runtime_error("WSE Group admission capacity exceeded");
        new (&contracts()[state->contracts++]) Contract{root_device, id, expected, 0, generation};
    }
    void prepared_group(uint32_t root_device, uint32_t id, uint64_t generation) {
        Lock lock(*this);
        for (uint32_t i = 0; i < state->contracts; ++i) {
            auto &contract = contracts()[i];
            if (contract.root_device == root_device && contract.id == id && contract.generation == generation) {
                ++contract.ready;
                return;
            }
        }
        throw std::logic_error("unregistered WSE Group admission contract");
    }
    void prepared() {
        Lock lock(*this);
        if (state->failed) throw std::runtime_error(state->error);
        auto &peer = peers()[participant];
        if (!peer.ready) {
            peer.ready = 1;
            ++state->ready;
        }
        if (state->ready == state->count)
            for (uint32_t i = 0; i < state->contracts; ++i)
                if (contracts()[i].ready != contracts()[i].expected)
                    fail_locked("WSE Group has missing Device bindings");
        finish_locked();
        pthread_cond_broadcast(&state->changed);
    }
    void finish() noexcept {
        try {
            Lock lock(*this);
            finish_locked();
        } catch (...) {}
    }
    void await_ready(const int32_t *cancel_request) {
        Lock lock(*this);
        while (!state->failed && state->ready != state->count) {
            if (cancel_request && __atomic_load_n(cancel_request, __ATOMIC_ACQUIRE)) {
                fail_locked("WSE submission cancelled before Device launch");
                break;
            }
            // A parent publishes cancellation through its mailbox word. Wake periodically only to
            // observe that word or a dead peer. Healthy Devices can take arbitrarily long to prepare.
            constexpr long poll_ns = 100000000;
#if defined(__APPLE__)
            const timespec interval{0, poll_ns};
            const int rc = pthread_cond_timedwait_relative_np(&state->changed, &state->mutex, &interval);
#else
            timespec end{};
            clock_gettime(CLOCK_MONOTONIC, &end);
            end.tv_nsec += poll_ns;
            if (end.tv_nsec >= 1000000000L) {
                ++end.tv_sec;
                end.tv_nsec -= 1000000000L;
            }
            const int rc = pthread_cond_timedwait(&state->changed, &state->mutex, &end);
#endif
#if defined(__linux__)
            if (rc == EOWNERDEAD) {
                pthread_mutex_consistent(&state->mutex);
                fail_locked("WSE admission control owner died");
                break;
            }
#endif
            if (rc == ETIMEDOUT) {
                if (state->ready == state->count) break;
                for (uint32_t i = 0; i < state->count; ++i) {
                    const auto &peer = peers()[i];
                    if (peer.registered && process_exited(peer.pid)) {
                        finish_peer_locked(i);
                        fail_locked("WSE Device process exited before submission launch");
                    }
                }
            } else if (rc) {
                throw std::system_error(rc, std::generic_category(), "wait WSE admission");
            }
        }
        if (cancel_request && __atomic_load_n(cancel_request, __ATOMIC_ACQUIRE))
            fail_locked("WSE submission cancelled before Device launch");
        if (state->failed) throw std::runtime_error(state->error);
    }
    ~Invocation() {
        if (owned) finish();
        if (state) munmap(state, bytes);
        if (fd >= 0) close(fd);
    }
};

GroupRun::GroupRun(GroupService &service) :
    service_(service) {}

std::unique_ptr<GroupRun> GroupService::begin_submission(const NativeRunDescriptor &native, bool required) {
    uint64_t owner = 0;
    static_assert(sizeof(owner) == sizeof(native.provenance.owner_instance_id));
    std::memcpy(&owner, native.provenance.owner_instance_id, sizeof(owner));
    if (!required && !(owner && native.provenance.group_size > 1)) return {};
    auto run = std::unique_ptr<GroupRun>(new GroupRun(*this));
    run->key_ = {owner, native.run_id, native.provenance.task_slot};
    run->invocation_ = std::make_unique<Invocation>(*this, run->key_, native);
    return run;
}

namespace {
// The nth placement of each member belongs to the nth use of the same declaration.
// A task waiting for another participant's completion cannot join its barrier.
struct GroupUse {
    std::map<uint32_t, uint64_t> core_tasks;
    void add(uint32_t core, uint64_t task) {
        if (core_tasks.emplace(core, task).first->second != task)
            throw std::invalid_argument("WSE Group tasks sharing a barrier require distinct Cores");
    }
    void validate(const WseGraphDescriptor &d, const WseNodePlan *nodes) const {
        std::set<uint64_t> participants;
        for (const auto &[core, task] : core_tasks)
            participants.insert(task);
        if (participants.size() < 2) return;
        std::vector<uint64_t> pending(participants.begin(), participants.end());
        std::set<uint64_t> visited;
        while (!pending.empty()) {
            const auto task = pending.back();
            pending.pop_back();
            const auto &node = nodes[task];
            const auto *waits = table<uint32_t>(d, node.waits_offset, node.wait_count);
            for (uint32_t i = 0; i < node.wait_count; ++i) {
                const auto producer = waits[i];
                if (producer >= task || participants.count(producer))
                    throw std::invalid_argument("WSE Group tasks cannot wait for a member of the same barrier");
                if (visited.insert(producer).second) pending.push_back(producer);
            }
        }
    }
};
}  // namespace

void GroupRun::bind_tasks(const WseGraphDescriptor &d) {
    const auto *definitions = table<WseGroupPlan>(d, d.groups_offset, d.group_count);
    const auto *nodes = reinterpret_cast<const WseNodePlan *>(d.nodes_address);
    bindings_.resize(d.group_count);
    std::vector<std::vector<GroupUse>> uses(d.group_count);
    for (uint32_t i = 0; i < d.group_count; ++i) {
        const auto &def = definitions[i];
        if (def.id >= WSE_GROUP_COUNT || !def.member_count || def.member_count > service_.capacity_)
            throw std::invalid_argument("invalid WSE group ID or member count");
        auto &binding = bindings_[i];
        binding.id = def.id;
        const auto *members = table<GroupMember>(d, def.members_offset, def.member_count);
        binding.members.assign(members, members + def.member_count);
        binding.remaining.resize(def.member_count);
        for (uint32_t m = 0; m < def.member_count; ++m) {
            (void)service_.device_bit(members[m].device_id);
            if (members[m].core_id >= service_.cores_ || members[m].pe_id >= PE_PER_CORE)
                throw std::invalid_argument("invalid WSE group endpoint");
            for (uint32_t previous = 0; previous < m; ++previous)
                if (members[m].device_id == members[previous].device_id &&
                    members[m].core_id == members[previous].core_id && members[m].pe_id == members[previous].pe_id)
                    throw std::invalid_argument("duplicate WSE group member");
        }
    }
    for (uint64_t n = 0; n < d.graph.task_count; ++n) {
        const auto *indices = table<uint32_t>(d, nodes[n].groups_offset, nodes[n].group_count);
        uint32_t mask = 0;
        for (uint32_t i = 0; i < nodes[n].group_count; ++i) {
            if (indices[i] >= d.group_count) throw std::invalid_argument("invalid WSE Group binding index");
            auto &binding = bindings_[indices[i]];
            if (binding.first_task == UINT64_MAX) binding.first_task = n;
            if (!task_bindings_[n].emplace(binding.id, indices[i]).second)
                throw std::invalid_argument("duplicate WSE task Group ID");
            mask |= 1u << binding.id;
        }
        const auto *blocks = table<WseBlockPlan>(d, nodes[n].block_plans_offset, nodes[n].block_plan_count);
        for (uint32_t b = 0; b < nodes[n].block_plan_count; ++b) {
            const auto &block = blocks[b];
            if (block.group_mask != mask) throw std::invalid_argument("WSE launch binds an undeclared Group");
            if (!mask) continue;
            if (!block.thread_num || block.thread_num > PE_PER_CORE || block.core_id >= service_.cores_)
                throw std::invalid_argument("invalid WSE group Block placement");
            for (uint32_t p = 0; p < block.thread_num; ++p) {
                const auto pe = block.thread_pes[p];
                if (pe >= PE_PER_CORE) throw std::invalid_argument("invalid WSE group selected PE");
                if (!blocks_.emplace(std::make_tuple(n, block.core_id, pe), b).second)
                    throw std::invalid_argument("duplicate WSE task Group PE placement");
                for (const auto &[id, index] : task_bindings_.at(n)) {
                    auto &binding = bindings_[index];
                    for (uint32_t rank = 0; rank < binding.members.size(); ++rank) {
                        const auto &member = binding.members[rank];
                        if (member.device_id == service_.device_ && member.core_id == block.core_id &&
                            member.pe_id == pe) {
                            const auto use = binding.remaining[rank]++;
                            if (use == uses[index].size()) uses[index].emplace_back();
                            uses[index][use].add(block.core_id, n);
                        }
                    }
                }
            }
        }
    }

    // Admission reserves one physical slot per ID. Only a Device-local declaration
    // can change membership without a new joint admission on the other Devices.
    std::map<uint32_t, uint32_t> last;
    for (uint32_t i = 0; i < bindings_.size(); ++i) {
        auto &binding = bindings_[i];
        if (binding.first_task == UINT64_MAX) continue;
        bool local = false;
        for (size_t rank = 0; rank < binding.members.size(); ++rank) {
            if (binding.members[rank].device_id != service_.device_) continue;
            local = true;
            if (!binding.remaining[rank])
                throw std::invalid_argument("WSE group member must have a concurrently resident kernel binding");
        }
        if (!local) throw std::invalid_argument("WSE launch binds an undeclared Group");
        for (const auto &use : uses[i])
            use.validate(d, nodes);
        const auto id = binding.id;
        if (!active_.emplace(id, i).second) {
            binding.previous = last.at(id);
            const auto remote = [&](const GroupMember &m) {
                return m.device_id != service_.device_;
            };
            const auto &prior = bindings_[binding.previous].members;
            if (std::any_of(prior.begin(), prior.end(), remote) ||
                std::any_of(binding.members.begin(), binding.members.end(), remote))
                throw std::invalid_argument("WSE cross-Device Group requires one ordered declaration per submission");
        }
        last[id] = i;
    }
}

std::unique_ptr<GroupRun> GroupService::prepare(
    const WseGraphDescriptor &d, const NativeRunDescriptor &native, const char *output, const BarrierTracePort *trace,
    std::unique_ptr<GroupRun> run
) {
    if (!run) run = begin_submission(native, d.group_count != 0);
    if (!run) return {};
    try {
        if (d.group_count) initialize_storage();
        run->bind_tasks(d);
        if (run->active_.empty()) return run;
        if (trace) run->trace_port_ = *trace;
        else if (output && *output) {
            run->trace_ = std::make_unique<BarrierTrace>(output, native, device_);
            run->trace_port_ = run->trace_->port();
        }
        for (const auto &[id, first] : run->active_) {
            const auto &members = run->bindings_[first].members;
            const auto leader = std::min_element(members.begin(), members.end(), [](const auto &a, const auto &b) {
                                    return a.device_id < b.device_id;
                                })->device_id;
            run->generations_.emplace(id, 0);
            run->slot_indices_.emplace(id, resource(leader, id));
        }
        {
            Guard guard(*this, run->key_);
            collect_dead_members();
            for (const auto &[id, first] : run->active_) {
                const auto &members = run->bindings_[first].members;
                const auto index = run->slot_indices_.at(id);
                const auto &root = slot(index);
                for (const auto &member : members) {
                    const auto &lease = slot(resource(member.device_id, id));
                    if (lease.active && (!run->key_.owner || !(lease.key == run->key_) || lease.root != index ||
                                         lease.root_generation != root.generation))
                        throw std::runtime_error("WSE group ID is occupied by another collective invocation");
                }
                if (root.active && root.failed) throw std::runtime_error(root.error);
                if (root.active) {
                    if (root.count != members.size()) throw std::invalid_argument("conflicting WSE group definitions");
                    for (size_t m = 0; m < members.size(); ++m)
                        if (std::memcmp(&arrivals(index)[m].member, &members[m], sizeof(GroupMember)) != 0)
                            throw std::invalid_argument("conflicting ordered WSE group membership");
                } else if (root.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
                run->invocation_->check();
            }
            for (const auto &[id, first] : run->active_) {
                const auto &members = run->bindings_[first].members;
                const auto index = run->slot_indices_.at(id);
                auto &root = slot(index);
                if (!root.active) {
                    const auto generation = root.generation + 1;
                    root = {};
                    root.key = run->key_;
                    root.generation = root.root_generation = generation;
                    root.root = index;
                    root.count = members.size();
                    for (size_t m = 0; m < members.size(); ++m) {
                        new (&arrivals(index)[m]) Arrival{members[m], false, 0, {}};
                        root.expected |= device_bit(members[m].device_id);
                        const auto resource_index = resource(members[m].device_id, id);
                        if (resource_index != index) {
                            auto &lease = slot(resource_index);
                            lease.key = run->key_;
                            lease.root = index;
                            lease.root_generation = generation;
                            lease.participant_pid = 0;
                            lease.active = 1;
                        }
                    }
                    root.active = 1;
                }
                if (root.joined & device_bit(device_))
                    throw std::runtime_error("WSE group device has a conflicting live binding");
                run->bindings_[first].generation = run->generations_.at(id) = root.generation;
                slot(resource(device_, id)).participant_pid = getpid();
                root.joined |= device_bit(device_);
                run->invocation_->register_group(
                    domain_devices_[index / WSE_GROUP_COUNT], id, root.generation, __builtin_popcount(root.expected)
                );
            }
            wake();
            return run;
        }
    } catch (const std::exception &error) {
        run->abort(error.what());
        throw;
    } catch (...) {
        run->abort("WSE collective admission failed");
        throw;
    }
}
GroupRun::Binding &GroupRun::binding(uint64_t task, uint32_t id) {
    return bindings_.at(task_bindings_.at(task).at(id));
}
void GroupRun::activate_locked(Binding &binding) {
    const auto id = binding.id;
    auto &s = service_;
    auto index = slot_indices_.at(id);
    auto &slot = s.slot(index);
    if (!slot.active || !(slot.key == key_) || slot.generation != generations_.at(id) || slot.failed ||
        invocation_->failed())
        throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group binding");
    auto &current = active_.at(id);
    if (binding.generation == slot.generation) return;
    if (binding.previous != current || binding.generation)
        throw std::runtime_error("out-of-order WSE Group declaration");
    for (uint32_t m = 0; m < slot.count; ++m)
        if (!s.arrivals(index)[m].departed)
            throw std::runtime_error("WSE Group reconfigured before prior members departed");
    if (slot.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
    current = &binding - bindings_.data();
    binding.generation = generations_.at(id) = slot.root_generation = ++slot.generation;
    slot.count = binding.members.size();
    for (uint32_t m = 0; m < slot.count; ++m)
        new (&s.arrivals(index)[m]) GroupService::Arrival{binding.members[m], false, 0, {}};
}
uint32_t GroupRun::rank(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto &members = binding(task, id).members;
    for (uint32_t r = 0; r < members.size(); ++r) {
        const auto &m = members[r];
        if (m.device_id == service_.device_ && m.core_id == core && m.pe_id == pe) return r;
    }
    throw std::invalid_argument("executing PE is not a WSE group member");
}
GroupPort GroupRun::port() {
    return {
        this,
        [](void *p, uint64_t task, uint32_t id, uint32_t c, uint32_t pe) {
            return static_cast<GroupRun *>(p)->rank(task, id, c, pe);
        },
        [](void *p, uint64_t task, uint32_t id) -> uint32_t {
            return static_cast<GroupRun *>(p)->binding(task, id).members.size();
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t r) {
            return static_cast<GroupRun *>(p)->binding(task, id).members.at(r);
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t c, uint32_t pe) {
            static_cast<GroupRun *>(p)->sync(task, id, c, pe);
        },
        [](void *p, const char *why) {
            static_cast<GroupRun *>(p)->abort(why);
        },
        [](void *p, uint64_t task, uint32_t mask, uint32_t core, uint32_t pe) {
            static_cast<GroupRun *>(p)->depart(task, mask, core, pe);
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t rank) -> CollectiveSlot * {
            auto &run = *static_cast<GroupRun *>(p);
            auto &group = run.binding(task, id);
            if (rank >= group.members.size()) throw std::out_of_range("invalid collective rank");
            GroupService::Guard guard(run.service_, run.key_);
            run.activate_locked(group);
            return &run.service_.arrivals(run.slot_indices_.at(id))[rank].collective;
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t rank) -> CollectiveBlock * {
            auto &run = *static_cast<GroupRun *>(p);
            auto &service = run.service_;
            const auto source = run.binding(task, id).members.at(rank);
            const size_t device = service.resource(source.device_id, id) / WSE_GROUP_COUNT;
            const size_t sender = (device * service.cores_ + source.core_id) * PE_PER_CORE + source.pe_id;
            const size_t capacity = service.capacity_;
            auto *end = static_cast<char *>(service.mapping_) + service.bytes_;
            auto *begin = end - WSE_GROUP_COUNT * capacity * capacity * sizeof(CollectiveBlock);
            return reinterpret_cast<CollectiveBlock *>(begin) + (id * capacity + sender) * capacity;
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t rank, uint64_t epoch, bool publish) {
            static_cast<GroupRun *>(p)->descriptor_ready(task, id, rank, epoch, publish);
        }
    };
}
void GroupRun::prepared() {
    if (prepared_) return;
    auto &s = service_;
    if (!generations_.empty()) {
        GroupService::Guard guard(s, key_);
        s.collect_dead_members();
        for (const auto &[id, generation] : generations_) {
            auto &slot = s.slot(slot_indices_.at(id));
            if (slot.active && slot.key == key_ && slot.generation == generation) {
                if (slot.failed) {
                    invocation_->fail(slot.error);
                    throw std::runtime_error(slot.error);
                }
                invocation_->prepared_group(s.domain_devices_[slot_indices_.at(id) / WSE_GROUP_COUNT], id, generation);
                slot.ready |= s.device_bit(s.device_);
            }
        }
        s.wake();
    }
    invocation_->prepared();
    prepared_ = true;
}
void GroupRun::await_ready(const int32_t *cancel_request) {
    try {
        invocation_->await_ready(cancel_request);
    } catch (const std::exception &error) {
        abort(error.what());
        throw;
    }
    if (generations_.empty()) return;
    auto &s = service_;
    GroupService::Guard guard(s, key_);
    for (const auto &[id, generation] : generations_) {
        auto &slot = s.slot(slot_indices_.at(id));
        if (slot.failed && slot.key == key_ && slot.generation == generation) invocation_->fail(slot.error);
        invocation_->check();
        if (slot.failed || !slot.active || !(slot.key == key_) || slot.generation != generation ||
            slot.ready != slot.expected)
            throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group invocation");
    }
}

void GroupRun::trace(
    uint64_t task, const char *phase, const Binding &binding, uint64_t epoch, uint32_t r, uint64_t stamp,
    const char *error
) noexcept {
    try {
        if (!trace_port_.context) return;
        const auto id = binding.id;
        GroupMember endpoint{service_.device_, UINT32_MAX, UINT32_MAX};
        uint32_t block = UINT32_MAX;
        if (r < binding.members.size()) {
            endpoint = binding.members[r];
            block = blocks_.at({task, endpoint.core_id, endpoint.pe_id});
        }
        const BarrierRecord record{
            stamp,
            task,
            epoch,
            binding.generation,
            block,
            endpoint.core_id,
            endpoint.pe_id,
            id,
            r,
            uint32_t(binding.members.size()),
            BarrierKind::GROUP,
            error                             ? BarrierEventPhase::ABORT :
            std::strcmp(phase, "arrive") == 0 ? BarrierEventPhase::ARRIVE :
                                                BarrierEventPhase::RELEASE,
            uint32_t(service_.domain_devices_[slot_indices_.at(id) / WSE_GROUP_COUNT]),
            uint32_t(__builtin_popcount(service_.slot(slot_indices_.at(id)).expected))
        };
        trace_port_.record(trace_port_.context, &record, error);
    } catch (...) {
        std::fprintf(stderr, "WSE barrier trace unavailable\n");
    }
}
// A sender can push once its receiver publishes, without advancing the barrier epoch.
void GroupRun::descriptor_ready(uint64_t task, uint32_t id, uint32_t rank, uint64_t epoch, bool publish) {
    auto &group = binding(task, id);
    if (rank >= group.members.size()) throw std::out_of_range("invalid collective rank");
    auto &s = service_;
    const auto index = slot_indices_.at(id);
    GroupService::Guard guard(s, key_);
    const auto &slot = s.slot(index);
    auto &source = s.arrivals(index)[rank];
    const auto end = deadline();
    for (;;) {
        if (!slot.active || !(slot.key == key_) || slot.generation != group.generation || slot.failed)
            throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE collective binding");
        invocation_->check();
        if (publish) {
            // Check even send-only ranks without adding a group rendezvous.
            for (uint32_t i = 0; i < slot.count; ++i) {
                const auto &peer = s.arrivals(index)[i].collective;
                const auto &current = source.collective;
                if (peer.published == epoch &&
                    (peer.tag_id != current.tag_id || peer.bytes != current.bytes || peer.kind != current.kind ||
                     peer.reduce != current.reduce || peer.dtype != current.dtype || peer.traffic != current.traffic))
                    throw std::invalid_argument("mismatched WSE collective round");
                if (peer.published != epoch || !current.has_layout) continue;
                // Each source describes one write per destination. These intervals are
                // simulator diagnostics only, never inputs to DMA address generation.
                const auto *a = port().send_blocks(this, task, id, i);
                const auto *b = port().send_blocks(this, task, id, rank);
                for (uint32_t j = 0; j < slot.count; ++j) {
                    if (!a[j].bytes || !b[j].bytes) continue;
                    if (a[j].offset < uint64_t(b[j].offset) + b[j].bytes &&
                        b[j].offset < uint64_t(a[j].offset) + a[j].bytes)
                        throw std::invalid_argument("overlapping collective writes");
                }
            }
            source.collective.published = epoch;
            s.wake();
            return;
        }
        if (source.collective.published == epoch) return;
        if (source.departed || source.collective.published > epoch)
            throw std::runtime_error("missing WSE collective receiver descriptor");
        s.wait(index, epoch, end, key_, rank);
    }
}

void GroupRun::sync(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto r = rank(task, id, core, pe);
    auto &group = binding(task, id);
    auto &s = service_;
    GroupService::Guard guard(s, key_);
    s.collect_dead_members(slot_indices_.at(id));
    auto &slot = s.slot(slot_indices_.at(id));
    if (slot.failed && slot.key == key_ && slot.generation == generations_.at(id)) invocation_->fail(slot.error);
    activate_locked(group);
    auto *arrivals = s.arrivals(slot_indices_.at(id));
    const auto end = deadline();
    barrier_round(
        r, slot.count,
        [&](uint32_t m) -> uint64_t & {
            return arrivals[m].epoch;
        },
        [&] {
            if (slot.failed) invocation_->fail(slot.error);
            invocation_->check();
        },
        [&](uint64_t epoch) {
            for (uint32_t m = 0; m < slot.count; ++m)
                if (arrivals[m].epoch < epoch && arrivals[m].departed) {
                    s.fail(slot, "WSE group member exited before barrier");
                    s.wake();
                    return;
                }
            s.wait(slot_indices_.at(id), epoch, end, key_);
        },
        [&] {
            s.wake();
        },
        [&](uint32_t member, uint64_t epoch, BarrierPhase phase) {
            if (phase == BarrierPhase::READY) return;
            const auto stamp = now_ns();
            s.wake();
            guard.unlock();
            trace(task, phase == BarrierPhase::ARRIVE ? "arrive" : "release", group, epoch, member, stamp);
            guard.lock();
        }
    );
}
void GroupRun::depart(uint64_t task, uint32_t group_mask, uint32_t core, uint32_t pe) {
    auto &s = service_;
    GroupService::Guard guard(s, key_);
    for (const auto &[id, index] : task_bindings_.at(task)) {
        if (!(group_mask & (1u << id))) continue;
        auto &group = bindings_[index];
        // A task may bind multiple lane Groups. Depart only this PE's own memberships.
        for (uint32_t i = 0; i < group.members.size(); ++i) {
            const auto &member = group.members[i];
            if (member.device_id != s.device_ || member.core_id != core || member.pe_id != pe) continue;
            activate_locked(group);
            if (!group.remaining[i]) throw std::runtime_error("duplicate WSE Group member departure");
            s.arrivals(slot_indices_.at(id))[i].departed = --group.remaining[i] == 0;
            break;
        }
    }
    s.wake();
}
void GroupRun::abort(const char *reason) noexcept {
    try {
        auto &s = service_;
        uint64_t stamp;
        {
            if (invocation_) invocation_->fail(reason);
            if (!s.header_) return;
            GroupService::Guard guard(s, key_);
            s.collect_dead_members();
            for (const auto &[id, generation] : generations_) {
                auto &slot = s.slot(slot_indices_.at(id));
                if (generation && slot.active && slot.key == key_ && slot.generation == generation)
                    s.fail(slot, reason);
            }
            stamp = now_ns();
            s.wake();
        }
        for (const auto &[id, generation] : generations_)
            if (generation) {
                const auto &group = bindings_[active_.at(id)];
                trace(group.first_task, "abort", group, 0, UINT32_MAX, stamp, reason);
            }
    } catch (...) {}
}
GroupRun::~GroupRun() {
    if (!invocation_) return;
    if (!prepared_) abort("WSE collective local preparation failed");
    try {
        auto &s = service_;
        const bool admission_failed = invocation_->failed();
        invocation_->finish();
        if (generations_.empty()) return;
        GroupService::Guard guard(s, key_);
        s.collect_dead_members();
        for (const auto &[id, generation] : generations_) {
            auto &slot = s.slot(slot_indices_.at(id));
            if (generation && slot.active && slot.key == key_ && slot.generation == generation) {
                if (admission_failed) s.fail(slot, "WSE submission admission failed");
                if (slot.failed) invocation_->fail(slot.error);
                slot.finished |= s.device_bit(s.device_);
                if (slot.finished == (slot.failed ? slot.joined : slot.expected)) s.release(slot_indices_.at(id));
            }
        }
        s.wake();
    } catch (...) {}
}
}  // namespace wse
