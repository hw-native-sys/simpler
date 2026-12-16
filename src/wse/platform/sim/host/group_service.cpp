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
    uint32_t remaining;
};
struct GroupService::Slot {
    Key key;
    uint64_t generation, binding;
    uint32_t active, count, joined, ready, finished, expected, failed;
    char error[512];
};
struct GroupService::Header {
    uint64_t magic, session;
    uint32_t capacity, cores, devices;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    Slot slots[WSE_GROUP_COUNT];
};
namespace {
constexpr uint64_t Magic = 0x5753454752500005ull;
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
GroupService::GroupService(std::string directory, std::vector<int32_t> devices, uint32_t cores, uint32_t device) :
    root_directory_(directory),
    directory_(std::move(directory)),
    cores_(cores),
    device_(device),
    devices_(std::move(devices)) {
    if (devices_.empty()) devices_.push_back(device);
    std::sort(devices_.begin(), devices_.end());
    if (!cores || std::adjacent_find(devices_.begin(), devices_.end()) != devices_.end() ||
        std::find(devices_.begin(), devices_.end(), int32_t(device)) == devices_.end())
        throw std::invalid_argument("invalid WSE group topology");
    if (!directory_.empty()) directory_ += "/device-" + std::to_string(device_);
}
void GroupService::initialize_storage() {
    std::lock_guard setup(setup_mutex_);
    if (header_) return;
    if (cores_ > UINT32_MAX / PE_PER_CORE) throw std::invalid_argument("WSE group capacity overflow");
    const auto &directory = directory_;
    const auto cores = cores_;
    capacity_ = cores * PE_PER_CORE;
    const size_t prefix =
        (sizeof(Header) + devices_.size() * sizeof(int32_t) + alignof(Arrival) - 1) & ~(alignof(Arrival) - 1);
    if (capacity_ > (SIZE_MAX - prefix) / WSE_GROUP_COUNT / sizeof(Arrival))
        throw std::overflow_error("WSE group storage size overflow");
    bytes_ = prefix + WSE_GROUP_COUNT * capacity_ * sizeof(Arrival);
    static_assert(std::is_trivially_copyable_v<Key> && std::is_standard_layout_v<Key>);
    static_assert(std::is_trivially_copyable_v<Slot> && std::is_standard_layout_v<Slot>);
    static_assert(std::is_trivially_copyable_v<Arrival> && std::is_standard_layout_v<Arrival>);
    static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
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
            header_->devices = devices_.size();
            std::copy(devices_.begin(), devices_.end(), reinterpret_cast<int32_t *>(header_ + 1));
            header_->session = now_ns() ^ uint64_t(getpid());
            header_->magic = Magic;
        }
        if (header_->magic != Magic || header_->capacity != capacity_ || header_->cores != cores_ ||
            header_->devices != devices_.size() ||
            !std::equal(devices_.begin(), devices_.end(), reinterpret_cast<const int32_t *>(header_ + 1)))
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
    if (d != device_) throw std::invalid_argument("WSE Group members must belong to the executing Device");
    return 1;
}

GroupService::Arrival *GroupService::arrivals(uint32_t id) const {
    const size_t prefix =
        (sizeof(Header) + devices_.size() * sizeof(int32_t) + alignof(Arrival) - 1) & ~(alignof(Arrival) - 1);
    return reinterpret_cast<Arrival *>(static_cast<char *>(mapping_) + prefix) + id * capacity_;
}
void GroupService::lock() {
    const int rc = pthread_mutex_lock(&header_->mutex);
#if defined(__linux__)
    if (rc == EOWNERDEAD) {
        for (auto &slot : header_->slots)
            if (slot.active) fail(slot, "WSE group process died while owning the control mutex");
        pthread_mutex_consistent(&header_->mutex);
        wake();
        return;
    }
#endif
    if (rc) throw std::system_error(rc, std::generic_category(), "lock WSE groups");
}
void GroupService::unlock() noexcept { pthread_mutex_unlock(&header_->mutex); }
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
    const auto &slot = header_->slots[id];
    int used = std::snprintf(
        output, bytes, "WSE group timeout: group=%u run=%llu task=%llu epoch=%llu missing=", id,
        static_cast<unsigned long long>(slot.key.run), static_cast<unsigned long long>(slot.key.task),
        static_cast<unsigned long long>(epoch)
    );
    for (uint32_t i = 0; i < slot.count && used >= 0 && size_t(used) < bytes; ++i) {
        const auto &arrival = arrivals(id)[i];
        const auto device = std::find(devices_.begin(), devices_.end(), int32_t(arrival.member.device_id));
        const auto bit = device == devices_.end() ? 0u : 1u;
        if ((!epoch && !(slot.ready & bit)) || (epoch && arrival.epoch < epoch))
            used += std::snprintf(
                output + used, bytes - used, "(device=%u,core=%u,pe=%u)", arrival.member.device_id,
                arrival.member.core_id, arrival.member.pe_id
            );
    }
}
void GroupService::wait(uint32_t id, uint64_t epoch, const timespec &end) {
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
        for (auto &slot : header_->slots)
            if (slot.active) fail(slot, "WSE group control owner died");
        wake();
        return;
    }
#endif
    if (rc == ETIMEDOUT) {
        auto &slot = header_->slots[id];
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
    explicit Guard(GroupService &service) :
        service_(service) {
        lock();
    }
    ~Guard() { unlock(); }
    void lock() {
        service_.lock();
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
    bool owned_ = false;
};

// Parent admission spans the submitted Devices; Group ID leases remain Device-local.
struct GroupService::Invocation {
    struct State {
        uint64_t magic;
        Key key;
        uint32_t count, topology_count, cores, failed, ready, done;
        pthread_mutex_t mutex;
        pthread_cond_t changed;
        char error[512];
    };
    struct Peer {
        int32_t device;
        pid_t pid;
        uint32_t registered, ready, done;
    };
    static_assert(std::is_trivially_copyable_v<State> && std::is_standard_layout_v<State>);
    static_assert(std::is_trivially_copyable_v<Peer> && std::is_standard_layout_v<Peer>);
    State *state = nullptr;
    size_t bytes = 0;
    std::string path;
    int fd = -1;
    uint32_t participant = 0;
    bool owned = false;
    Peer *peers() const { return reinterpret_cast<Peer *>(state + 1); }
    int32_t *topology() const { return reinterpret_cast<int32_t *>(peers() + state->count); }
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
    static bool process_exited(pid_t pid) noexcept {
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
        const size_t prefix = sizeof(State) + size_t(count) * sizeof(Peer);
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
    void prepared() {
        Lock lock(*this);
        if (state->failed) throw std::runtime_error(state->error);
        auto &peer = peers()[participant];
        if (!peer.ready) {
            peer.ready = 1;
            ++state->ready;
        }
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

std::unique_ptr<GroupRun> GroupService::prepare(
    const WseGraphDescriptor &d, const NativeRunDescriptor &native, const char *output, const BarrierTracePort *trace,
    std::unique_ptr<GroupRun> run
) {
    if (!run) run = begin_submission(native, d.group_count != 0);
    if (!run) return {};
    try {
        if (d.group_count) initialize_storage();
        const auto *definitions = table<WseGroupPlan>(d, d.groups_offset, d.group_count);
        const auto *nodes = reinterpret_cast<const WseNodePlan *>(d.nodes_address);
        run->bindings_.resize(d.group_count);
        for (uint32_t i = 0; i < d.group_count; ++i) {
            const auto &def = definitions[i];
            if (def.id >= WSE_GROUP_COUNT || !def.member_count || def.member_count > capacity_)
                throw std::invalid_argument("invalid WSE group ID or member count");
            auto &binding = run->bindings_[i];
            binding.id = def.id;
            const auto *members = table<GroupMember>(d, def.members_offset, def.member_count);
            binding.members.assign(members, members + def.member_count);
            binding.uses.resize(def.member_count);
            for (uint32_t m = 0; m < def.member_count; ++m) {
                (void)device_bit(members[m].device_id);
                if (members[m].core_id >= cores_ || members[m].pe_id >= PE_PER_CORE)
                    throw std::invalid_argument("invalid WSE group endpoint");
                for (uint32_t previous = 0; previous < m; ++previous)
                    if (members[m].core_id == members[previous].core_id && members[m].pe_id == members[previous].pe_id)
                        throw std::invalid_argument("duplicate WSE group member");
            }
        }
        for (uint64_t n = 0; n < d.graph.task_count; ++n) {
            const auto *indices = table<uint32_t>(d, nodes[n].groups_offset, nodes[n].group_count);
            auto &bindings = run->task_bindings_[n];
            for (uint32_t i = 0; i < nodes[n].group_count; ++i) {
                if (indices[i] >= d.group_count) throw std::invalid_argument("invalid WSE Group binding index");
                auto &binding = run->bindings_[indices[i]];
                binding.bound = true;
                if (!bindings.emplace(binding.id, indices[i]).second)
                    throw std::invalid_argument("duplicate WSE task Group ID");
                run->generations_.emplace(binding.id, 0);
            }
            const auto *blocks = table<WseBlockPlan>(d, nodes[n].block_plans_offset, nodes[n].block_plan_count);
            for (uint32_t b = 0; b < nodes[n].block_plan_count; ++b) {
                const auto &block = blocks[b];
                if (!block.group_mask) continue;
                if (!block.thread_num || block.thread_num > PE_PER_CORE || block.core_id >= cores_)
                    throw std::invalid_argument("invalid WSE group Block placement");
                if (block.group_mask & ~((1u << WSE_GROUP_COUNT) - 1))
                    throw std::invalid_argument("invalid WSE group binding mask");
                for (uint32_t p = 0; p < block.thread_num; ++p) {
                    const auto pe = block.thread_pes[p];
                    if (pe >= PE_PER_CORE) throw std::invalid_argument("invalid WSE group selected PE");
                    if (!run->blocks_.emplace(std::make_tuple(n, block.core_id, pe), b).second)
                        throw std::invalid_argument("duplicate WSE task Group PE placement");
                    for (uint32_t id = 0; id < WSE_GROUP_COUNT; ++id) {
                        if (!(block.group_mask & (1u << id))) continue;
                        const auto found = bindings.find(id);
                        if (found == bindings.end())
                            throw std::invalid_argument("WSE launch binds an undeclared Group");
                        auto &binding = run->bindings_[found->second];
                        for (uint32_t rank = 0; rank < binding.members.size(); ++rank) {
                            const auto &member = binding.members[rank];
                            if (member.core_id == block.core_id && member.pe_id == pe) ++binding.uses[rank];
                        }
                    }
                }
            }
        }
        for (const auto &binding : run->bindings_) {
            if (binding.bound && std::any_of(binding.uses.begin(), binding.uses.end(), [](uint32_t n) {
                    return n == 0;
                }))
                throw std::invalid_argument("WSE group member must have a concurrently resident kernel binding");
        }
        if (run->generations_.empty()) return run;
        if (trace) run->trace_port_ = *trace;
        else if (output && *output) {
            run->trace_ = std::make_unique<BarrierTrace>(output, native, device_);
            run->trace_port_ = run->trace_->port();
        }
        Guard guard(*this);
        for (const auto &[id, generation] : run->generations_) {
            const auto &slot = header_->slots[id];
            if (slot.active) throw std::runtime_error("WSE group ID is occupied by another collective invocation");
            if (slot.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
            run->invocation_->check();
        }
        for (auto &[id, generation] : run->generations_) {
            auto &slot = header_->slots[id];
            const auto next = slot.generation + 1;
            slot = {};
            slot.key = run->key_;
            slot.active = 1;
            slot.generation = generation = next;
            slot.binding = UINT64_MAX;
            slot.expected = slot.joined = device_bit(device_);
        }
        wake();
        return run;
    } catch (const std::exception &error) {
        run->abort(error.what());
        throw;
    } catch (...) {
        run->abort("WSE collective admission failed");
        throw;
    }
}
GroupRun::Binding &GroupRun::activate(uint64_t task, uint32_t id) {
    const auto index = task_bindings_.at(task).at(id);
    auto &binding = bindings_.at(index);
    auto &s = service_;
    GroupService::Guard guard(s);
    invocation_->check();
    auto &slot = s.header_->slots[id];
    if (!slot.active || !(slot.key == key_) || slot.failed)
        throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group invocation");
    if (binding.generation) {
        if (slot.generation != binding.generation || slot.binding != index)
            throw std::runtime_error("stale WSE Group declaration binding");
        return binding;
    }
    for (uint32_t m = 0; m < slot.count; ++m)
        if (!s.arrivals(id)[m].departed)
            throw std::runtime_error("WSE Group reconfigured before prior members departed");
    if (slot.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
    binding.generation = ++slot.generation;
    generations_.at(id) = slot.generation;
    slot.binding = index;
    slot.count = binding.members.size();
    for (size_t m = 0; m < binding.members.size(); ++m)
        s.arrivals(id)[m] = GroupService::Arrival{binding.members[m], false, 0, binding.uses[m]};
    return binding;
}
uint32_t GroupRun::size(uint64_t task, uint32_t id) { return activate(task, id).members.size(); }
GroupMember GroupRun::member(uint64_t task, uint32_t id, uint32_t rank) { return activate(task, id).members.at(rank); }
uint32_t GroupRun::rank(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto &members = activate(task, id).members;
    for (uint32_t r = 0; r < members.size(); ++r) {
        const auto m = members[r];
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
        [](void *p, uint64_t task, uint32_t id) {
            return static_cast<GroupRun *>(p)->size(task, id);
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t r) {
            return static_cast<GroupRun *>(p)->member(task, id, r);
        },
        [](void *p, uint64_t task, uint32_t id, uint32_t c, uint32_t pe) {
            static_cast<GroupRun *>(p)->sync(task, id, c, pe);
        },
        [](void *p, const char *why) {
            static_cast<GroupRun *>(p)->abort(why);
        },
        [](void *p, uint64_t task, uint32_t mask, uint32_t core, uint32_t pe) {
            static_cast<GroupRun *>(p)->depart(task, mask, core, pe);
        }
    };
}
void GroupRun::prepared() {
    auto &s = service_;
    if (!generations_.empty()) {
        GroupService::Guard guard(s);
        for (const auto &[id, generation] : generations_) {
            auto &slot = s.header_->slots[id];
            if (slot.active && slot.key == key_ && slot.generation == generation) {
                if (slot.failed) {
                    invocation_->fail(slot.error);
                    throw std::runtime_error(slot.error);
                }
                slot.ready |= s.device_bit(s.device_);
            }
        }
        s.wake();
    }
    invocation_->prepared();
    prepared_ = true;
}
void GroupRun::await_ready(const int32_t *cancel_request) {
    invocation_->await_ready(cancel_request);
    if (generations_.empty()) return;
    auto &s = service_;
    GroupService::Guard guard(s);
    for (const auto &[id, generation] : generations_) {
        auto &slot = s.header_->slots[id];
        if (slot.failed && slot.key == key_ && slot.generation == generation) invocation_->fail(slot.error);
        invocation_->check();
        if (slot.failed || !slot.active || !(slot.key == key_) || slot.generation != generation ||
            slot.ready != slot.expected)
            throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group invocation");
    }
}

void GroupRun::trace(
    uint64_t task, const char *phase, uint32_t id, uint64_t epoch, uint32_t r, uint64_t stamp, const char *error
) noexcept {
    try {
        if (!trace_port_.context) return;
        GroupMember endpoint{service_.device_, UINT32_MAX, UINT32_MAX};
        uint32_t block = UINT32_MAX;
        const auto &binding = bindings_.at(task_bindings_.at(task).at(id));
        const auto &members = binding.members;
        if (r < members.size()) {
            endpoint = members[r];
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
            uint32_t(members.size()),
            BarrierKind::GROUP,
            error                             ? BarrierEventPhase::ABORT :
            std::strcmp(phase, "arrive") == 0 ? BarrierEventPhase::ARRIVE :
                                                BarrierEventPhase::RELEASE
        };
        trace_port_.record(trace_port_.context, &record, error);
    } catch (...) {
        std::fprintf(stderr, "WSE barrier trace unavailable\n");
    }
}
void GroupRun::sync(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto r = rank(task, id, core, pe);
    const auto generation = bindings_.at(task_bindings_.at(task).at(id)).generation;
    auto &s = service_;
    GroupService::Guard guard(s);
    auto &slot = s.header_->slots[id];
    if (slot.failed && slot.key == key_ && slot.generation == generation) invocation_->fail(slot.error);
    if (!slot.active || !(slot.key == key_) || slot.generation != generation || slot.failed || invocation_->failed())
        throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group binding");
    auto *arrivals = s.arrivals(id);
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
            s.wait(id, epoch, end);
        },
        [&] {
            s.wake();
        },
        [&](uint32_t member, uint64_t epoch, BarrierPhase phase) {
            if (phase == BarrierPhase::READY) return;
            const auto stamp = now_ns();
            s.wake();
            guard.unlock();
            trace(task, phase == BarrierPhase::ARRIVE ? "arrive" : "release", id, epoch, member, stamp);
            guard.lock();
        }
    );
}
void GroupRun::depart(uint64_t task, uint32_t group_mask, uint32_t core, uint32_t pe) {
    for (const auto &[id, index] : task_bindings_.at(task)) {
        if (!(group_mask & (1u << id))) continue;
        const auto &members = bindings_[index].members;
        const auto member = std::find_if(members.begin(), members.end(), [&](const GroupMember &m) {
            return m.core_id == core && m.pe_id == pe;
        });
        // A launch can bind several lane Groups; this PE only departs its own memberships.
        if (member == members.end()) continue;
        (void)activate(task, id);
        auto &s = service_;
        GroupService::Guard guard(s);
        auto &arrival = s.arrivals(id)[member - members.begin()];
        if (!arrival.remaining) throw std::runtime_error("duplicate WSE Group member departure");
        arrival.departed = --arrival.remaining == 0;
        s.wake();
    }
}
void GroupRun::abort(const char *reason) noexcept {
    try {
        auto &s = service_;
        uint64_t stamp;
        {
            if (invocation_) invocation_->fail(reason);
            if (!s.header_) return;
            GroupService::Guard guard(s);
            for (const auto &[id, generation] : generations_) {
                auto &slot = s.header_->slots[id];
                if (generation && slot.active && slot.key == key_ && slot.generation == generation)
                    s.fail(slot, reason);
            }
            stamp = now_ns();
            s.wake();
        }
        for (const auto &[task, groups] : task_bindings_)
            for (const auto &[id, index] : groups) {
                const auto generation = bindings_[index].generation;
                if (generation && generation == generations_.at(id))
                    trace(task, "abort", id, 0, UINT32_MAX, stamp, reason);
            }
    } catch (...) {}
}
GroupRun::~GroupRun() {
    if (!invocation_) return;
    if (!prepared_) abort("WSE collective local preparation failed");
    try {
        auto &s = service_;
        invocation_->finish();
        if (generations_.empty()) return;
        GroupService::Guard guard(s);
        for (const auto &[id, generation] : generations_) {
            auto &slot = s.header_->slots[id];
            if (generation && slot.active && slot.key == key_ && slot.generation == generation) {
                if (slot.failed) invocation_->fail(slot.error);
                slot.finished |= s.device_bit(s.device_);
                if (slot.finished == (slot.failed ? slot.joined : slot.expected)) slot.active = 0;
            }
        }
        s.wake();
    } catch (...) {}
}
}  // namespace wse
