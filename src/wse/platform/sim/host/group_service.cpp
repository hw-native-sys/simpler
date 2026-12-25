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
#include "barrier_trace.h"
#include "wse/host/barrier.h"
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#if defined(__linux__)
#include <poll.h>
#include <sys/syscall.h>
#endif
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <new>
#include <set>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <type_traits>
#include <utility>

namespace wse {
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

constexpr uint64_t Magic = 0x5753454752500007ull;

timespec deadline() {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += GROUP_WAIT_SECONDS;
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
    root_directory_(std::move(directory)),
    cores_(cores),
    device_(device),
    devices_(std::move(devices)) {
    if (devices_.empty()) devices_.push_back(device);
    std::sort(devices_.begin(), devices_.end());
    if (!cores || cores > UINT32_MAX / PE_PER_CORE ||
        std::any_of(
            devices_.begin(), devices_.end(),
            [](int32_t id) {
                return id < 0;
            }
        ) ||
        std::adjacent_find(devices_.begin(), devices_.end()) != devices_.end() ||
        std::find(devices_.begin(), devices_.end(), int32_t(device)) == devices_.end())
        throw std::invalid_argument("invalid WSE group topology");
    capacity_ = cores_ * PE_PER_CORE;
    const int mr = pthread_mutex_init(&mutex_, nullptr);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
#if !defined(__APPLE__)
    const int clock_rc = pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
#else
    const int clock_rc = 0;
#endif
    const int cr = clock_rc ? clock_rc : pthread_cond_init(&changed_, &ca);
    pthread_condattr_destroy(&ca);
    if (mr || cr) {
        if (!cr) pthread_cond_destroy(&changed_);
        if (!mr) pthread_mutex_destroy(&mutex_);
        throw std::runtime_error("WSE group synchronization primitives are unavailable");
    }
}

GroupService::~GroupService() {
    pthread_cond_destroy(&changed_);
    pthread_mutex_destroy(&mutex_);
}

void GroupService::lock() {
    const int rc = pthread_mutex_lock(&mutex_);
    if (rc) throw std::system_error(rc, std::generic_category(), "lock WSE groups");
}

void GroupService::unlock() noexcept { pthread_mutex_unlock(&mutex_); }

void GroupService::wake() noexcept { pthread_cond_broadcast(&changed_); }

void GroupService::fail(Slot &slot, const char *reason) noexcept {
    if (slot.failed) return;
    slot.failed = 1;
    size_t i = 0;
    for (; reason[i] && i + 1 < sizeof(slot.error); ++i)
        slot.error[i] = reason[i];
    slot.error[i] = 0;
}

void GroupService::missing(uint32_t id, uint64_t epoch, const Key &key, char *output, size_t bytes) const noexcept {
    const auto &slot = slots_[id];
    int used = std::snprintf(
        output, bytes, "WSE group timeout: group=%u run=%llu task=%llu epoch=%llu missing=", slot.logical_id,
        static_cast<unsigned long long>(key.run), static_cast<unsigned long long>(key.task),
        static_cast<unsigned long long>(epoch)
    );
    for (uint32_t i = 0; i < slot.arrivals.size() && used >= 0 && size_t(used) < bytes; ++i) {
        const auto &arrival = slot.arrivals[i];
        if (arrival.epoch < epoch)
            used += std::snprintf(
                output + used, bytes - used, "(device=%u,core=%u,pe=%u)", device_, arrival.member.core_id,
                arrival.member.pe_id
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
    const int rc =
        remaining.tv_sec < 0 ? ETIMEDOUT : pthread_cond_timedwait_relative_np(&changed_, &mutex_, &remaining);
#else
    const int rc = pthread_cond_timedwait(&changed_, &mutex_, &end);
#endif
    if (rc == ETIMEDOUT) {
        auto &slot = slots_[id];
        bool ready = true;
        for (uint32_t m = 0; m < slot.arrivals.size(); ++m)
            ready &= slot.arrivals[m].epoch >= epoch;
        // The condition may become true before timedwait reacquires this mutex.
        if (slot.owner && !slot.failed && !ready) {
            char detail[512]{};
            const Key key = slot.owner->key_;
            missing(id, epoch, key, detail, sizeof(detail));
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

// Parent admission spans submitted Devices in an L3 grouped submission.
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
    size_t bytes = 0, shared_offset = 0;
    std::string path;
    int fd = -1;
    uint32_t participant = 0;
    bool owned = false;
    Peer *peers() const { return reinterpret_cast<Peer *>(state + 1); }
    static size_t topology_offset(uint32_t count) {
        return (sizeof(State) + size_t(count) * sizeof(Peer) + alignof(int32_t) - 1) & ~(alignof(int32_t) - 1);
    }
    int32_t *topology() const {
        return reinterpret_cast<int32_t *>(reinterpret_cast<char *>(state) + topology_offset(state->count));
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
    Invocation(GroupService &service, const Key &key, const NativeRunDescriptor &native, size_t shared_bytes) {
        const bool grouped = key.owner && native.provenance.group_size;
        const uint32_t count = grouped ? native.provenance.group_size : 1;
        participant = grouped ? native.provenance.group_index : 0;
        if (count > service.devices_.size() || participant >= count)
            throw std::invalid_argument("invalid WSE submission participant identity");
        if (count > 1 && service.root_directory_.empty())
            throw std::invalid_argument("WSE grouped submission requires Worker control storage");
        if (key.owner && !service.root_directory_.empty() && count > 1) {
            std::ostringstream name;
            name << service.root_directory_ << "/invocation-" << std::hex << key.owner << '-' << key.run << '-'
                 << key.task;
            path = name.str();
        }
        const size_t prefix = topology_offset(count);
        if (service.devices_.size() > UINT32_MAX || service.devices_.size() > (SIZE_MAX - prefix) / sizeof(int32_t))
            throw std::overflow_error("WSE admission topology size overflow");
        // The optional zero-filled tail belongs to this invocation and stays mapped after unlink.
        const size_t end = prefix + service.devices_.size() * sizeof(int32_t);
        shared_offset = shared_bytes ? (end + 63) & ~size_t{63} : end;
        if (shared_offset < end || shared_bytes > SIZE_MAX - shared_offset)
            throw std::overflow_error("WSE submission storage size overflow");
        const size_t requested = shared_offset + shared_bytes;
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

std::unique_ptr<GroupRun>
GroupService::begin_submission(const NativeRunDescriptor &native, bool required, size_t shared_bytes) {
    uint64_t owner = 0;
    static_assert(sizeof(owner) == sizeof(native.provenance.owner_instance_id));
    std::memcpy(&owner, native.provenance.owner_instance_id, sizeof(owner));
    if (!required && !(owner && native.provenance.group_size > 1)) return {};
    auto run = std::unique_ptr<GroupRun>(new GroupRun(*this));
    run->key_ = {owner, native.run_id, native.provenance.task_slot};
    run->invocation_ = std::make_unique<Invocation>(*this, run->key_, native, shared_bytes);
    return run;
}

namespace {
// The nth placement of each member belongs to the nth use of the same declaration.
// A task waiting for another participant's completion cannot join its barrier.
struct GroupUse {
    std::map<uint32_t, std::pair<uint64_t, uint32_t>> core_rows;
    void add(uint32_t core, uint64_t task, uint32_t block) {
        const auto row = std::make_pair(task, block);
        if (core_rows.emplace(core, row).first->second != row)
            throw std::invalid_argument("WSE Group members on one Core must belong to the same Block");
    }
    void validate(const WseGraphDescriptor &d, const WseNodePlan *nodes) const {
        std::set<uint64_t> participants;
        for (const auto &[core, row] : core_rows)
            participants.insert(row.first);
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
        binding.resource = def.resource;
        const auto *members = table<GroupMember>(d, def.members_offset, def.member_count);
        binding.members.assign(members, members + def.member_count);
        binding.remaining.resize(def.member_count);
        for (uint32_t m = 0; m < def.member_count; ++m) {
            if (members[m].core_id >= service_.cores_ || members[m].pe_id >= PE_PER_CORE)
                throw std::invalid_argument("invalid WSE group endpoint");
            for (uint32_t previous = 0; previous < m; ++previous)
                if (members[m].core_id == members[previous].core_id && members[m].pe_id == members[previous].pe_id)
                    throw std::invalid_argument("duplicate WSE group member");
        }
    }
    std::vector<uint32_t> order;
    for (uint64_t n = 0; n < d.graph.task_count; ++n) {
        const auto *indices = table<uint32_t>(d, nodes[n].groups_offset, nodes[n].group_count);
        for (uint32_t i = 0; i < nodes[n].group_count; ++i) {
            if (indices[i] >= d.group_count) throw std::invalid_argument("invalid WSE Group binding index");
            auto &binding = bindings_[indices[i]];
            if (binding.first_task == UINT64_MAX) {
                binding.first_task = n;
                order.push_back(indices[i]);
            }
            if (!task_bindings_[n].emplace(binding.id, indices[i]).second)
                throw std::invalid_argument("duplicate WSE task Group ID");
        }
        const auto *blocks = table<WseBlockPlan>(d, nodes[n].block_plans_offset, nodes[n].block_plan_count);
        for (uint32_t b = 0; b < nodes[n].block_plan_count; ++b) {
            const auto &block = blocks[b];
            if (block.group_count != nodes[n].group_count)
                throw std::invalid_argument("WSE launch binds an undeclared Group");
            if (!block.group_count) continue;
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
                        if (member.core_id == block.core_id && member.pe_id == pe) {
                            const auto use = binding.remaining[rank]++;
                            if (use == uses[index].size()) uses[index].emplace_back();
                            uses[index][use].add(block.core_id, n, b);
                        }
                    }
                }
            }
        }
    }

    // Each physical slot has its own chain of ordered declarations.
    std::map<uint32_t, uint32_t> last;
    const auto region_cores = group_region_cores(service_.cores_);
    for (auto i : order) {
        auto &binding = bindings_[i];
        const auto pool = group_pool(binding.members.data(), binding.members.size(), region_cores);
        if (binding.resource < pool.begin || binding.resource - pool.begin >= pool.count ||
            binding.resource >= WSE_GROUP_COUNT)
            throw std::invalid_argument("WSE Group resource does not match its members");
        for (size_t rank = 0; rank < binding.members.size(); ++rank) {
            if (!binding.remaining[rank])
                throw std::invalid_argument("WSE group member must have a concurrently resident kernel binding");
        }
        for (const auto &use : uses[i])
            use.validate(d, nodes);
        const auto id = binding.resource;
        if (!active_.emplace(id, i).second) binding.previous = last.at(id);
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
        run->bind_tasks(d);
        if (run->active_.empty()) return run;
        if (trace) run->trace_port_ = *trace;
        else if (output && *output) {
            run->trace_ = std::make_unique<BarrierTrace>(output, native, device_, cores_);
            run->trace_port_ = run->trace_->port();
        }
        for (const auto &[id, first] : run->active_) {
            (void)first;
            run->generations_.emplace(id, 0);
        }
        {
            Guard guard(*this);
            for (const auto &[id, first] : run->active_) {
                (void)first;
                const auto &slot = slots_[id];
                if (slot.owner) throw std::runtime_error("WSE group ID is occupied by another collective invocation");
                if (slot.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
                run->invocation_->check();
            }
            // Pre-allocate arrival buffers before mutating slot ownership so OOM leaves no half-owned lease.
            for (const auto &binding : run->bindings_) {
                if (binding.first_task != UINT64_MAX &&
                    slots_[binding.resource].arrivals.capacity() < binding.members.size())
                    slots_[binding.resource].arrivals.reserve(binding.members.size());
            }
            for (const auto &[id, first] : run->active_) {
                const auto &members = run->bindings_[first].members;
                auto &slot = slots_[id];
                const auto generation = slot.generation + 1;
                slot.owner = run.get();
                slot.generation = generation;
                slot.failed = 0;
                slot.error[0] = 0;
                slot.logical_id = run->bindings_[first].id;
                slot.arrivals.resize(members.size());
                for (size_t m = 0; m < members.size(); ++m)
                    slot.arrivals[m] = Arrival{members[m], UINT64_MAX, 0};
                run->bindings_[first].generation = run->generations_.at(id) = generation;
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
    const auto &assigned = task_bindings_.at(task);
    const auto it = assigned.find(id);
    if (it == assigned.end()) throw std::invalid_argument("WSE group is not bound to this kernel invocation");
    return bindings_.at(it->second);
}

void GroupRun::activate_locked(Binding &binding) {
    const auto id = binding.resource;
    auto &s = service_;
    auto &slot = s.slots_[id];
    if (!slot.owner || slot.owner != this || slot.generation != generations_.at(id) || slot.failed ||
        invocation_->failed())
        throw std::runtime_error(slot.error[0] ? slot.error : "stale WSE group binding");
    auto &current = active_.at(id);
    if (binding.generation == slot.generation) return;
    if (binding.previous != current || binding.generation)
        throw std::runtime_error("out-of-order WSE Group declaration");
    for (uint32_t m = 0; m < slot.arrivals.size(); ++m)
        if (slot.arrivals[m].departed_task == UINT64_MAX)
            throw std::runtime_error("WSE Group reconfigured before prior members departed");
    if (slot.generation == UINT64_MAX) throw std::overflow_error("WSE group generation exhausted");
    slot.arrivals.resize(binding.members.size());
    current = &binding - bindings_.data();
    binding.generation = generations_.at(id) = ++slot.generation;
    slot.logical_id = binding.id;
    for (uint32_t m = 0; m < slot.arrivals.size(); ++m)
        slot.arrivals[m] = GroupService::Arrival{binding.members[m], UINT64_MAX, 0};
}

uint32_t GroupRun::rank(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto &members = binding(task, id).members;
    for (uint32_t r = 0; r < members.size(); ++r) {
        const auto &m = members[r];
        if (m.core_id == core && m.pe_id == pe) return r;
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
        [](void *p, uint64_t task, uint32_t core, uint32_t pe) {
            static_cast<GroupRun *>(p)->depart(task, core, pe);
        }
    };
}

void GroupRun::prepared() {
    if (prepared_) return;
    auto &s = service_;
    if (!generations_.empty()) {
        GroupService::Guard guard(s);
        for (const auto &[id, generation] : generations_) {
            const auto &slot = s.slots_[id];
            if (slot.owner && slot.owner == this && slot.generation == generation && slot.failed) {
                invocation_->fail(slot.error);
                throw std::runtime_error(slot.error);
            }
        }
    }
    invocation_->prepared();
    prepared_ = true;
}

uint32_t GroupRun::participant_rank() const { return invocation_->participant; }
uint32_t GroupRun::participant_count() const { return invocation_->state->count; }
uint32_t GroupRun::participant_device(uint32_t rank) const { return invocation_->peers()[rank].device; }
bool GroupRun::participant_exited(uint32_t rank) const { return process_exited(invocation_->peers()[rank].pid); }

void *GroupRun::shared_storage(size_t bytes) const {
    const auto &run = *invocation_;
    if (bytes != run.bytes - run.shared_offset || !bytes || participant_count() < 2)
        throw std::invalid_argument("missing WSE grouped submission storage");
    return reinterpret_cast<char *>(run.state) + run.shared_offset;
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
    GroupService::Guard guard(s);
    for (const auto &[id, generation] : generations_) {
        const auto &slot = s.slots_[id];
        if (slot.failed && slot.owner == this && slot.generation == generation) invocation_->fail(slot.error);
        invocation_->check();
        if (slot.failed || !slot.owner || slot.owner != this || slot.generation != generation)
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
        GroupMember member{UINT32_MAX, UINT32_MAX};
        uint32_t block = UINT32_MAX;
        if (r < binding.members.size()) {
            member = binding.members[r];
            block = blocks_.at({task, member.core_id, member.pe_id});
        }
        const BarrierRecord record{
            stamp,
            task,
            epoch,
            binding.generation,
            block,
            member.core_id,
            member.pe_id,
            id,
            r,
            uint32_t(binding.members.size()),
            BarrierKind::GROUP,
            error                             ? BarrierEventPhase::ABORT :
            std::strcmp(phase, "arrive") == 0 ? BarrierEventPhase::ARRIVE :
                                                BarrierEventPhase::RELEASE,
            service_.device_,
            1u,
            binding.resource
        };
        trace_port_.record(trace_port_.context, &record, error);
    } catch (...) {
        std::fprintf(stderr, "WSE barrier trace unavailable\n");
    }
}

void GroupRun::sync(uint64_t task, uint32_t id, uint32_t core, uint32_t pe) {
    const auto r = rank(task, id, core, pe);
    auto &group = binding(task, id);
    auto &s = service_;
    GroupService::Guard guard(s);
    auto &slot = s.slots_[group.resource];
    if (slot.failed && slot.owner == this && slot.generation == generations_.at(group.resource))
        invocation_->fail(slot.error);
    activate_locked(group);
    auto *arrivals = slot.arrivals.data();
    const auto end = deadline();
    barrier_round(
        r, slot.arrivals.size(),
        [&](uint32_t m) -> uint64_t & {
            return arrivals[m].epoch;
        },
        [&] {
            if (slot.failed) invocation_->fail(slot.error);
            invocation_->check();
        },
        [&](uint64_t epoch) {
            for (uint32_t m = 0; m < slot.arrivals.size(); ++m)
                if (arrivals[m].epoch < epoch && arrivals[m].departed_task != UINT64_MAX) {
                    const auto &member = arrivals[m].member;
                    char reason[sizeof(slot.error)];
                    std::snprintf(
                        reason, sizeof(reason),
                        "WSE group member exited before barrier: group=%u epoch=%llu task=%llu device=%u core=%u pe=%u",
                        id, static_cast<unsigned long long>(epoch),
                        static_cast<unsigned long long>(arrivals[m].departed_task), s.device_, member.core_id,
                        member.pe_id
                    );
                    s.fail(slot, reason);
                    s.wake();
                    return;
                }
            s.wait(group.resource, epoch, end);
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

void GroupRun::depart(uint64_t task, uint32_t core, uint32_t pe) {
    auto &s = service_;
    GroupService::Guard guard(s);
    for (const auto &[id, index] : task_bindings_.at(task)) {
        auto &group = bindings_[index];
        // A task may bind multiple lane Groups. Depart only this PE's own memberships.
        for (uint32_t i = 0; i < group.members.size(); ++i) {
            const auto &member = group.members[i];
            if (member.core_id != core || member.pe_id != pe) continue;
            activate_locked(group);
            if (!group.remaining[i]) throw std::runtime_error("duplicate WSE Group member departure");
            if (--group.remaining[i] == 0) s.slots_[group.resource].arrivals[i].departed_task = task;
            break;
        }
    }
    s.wake();
}

void GroupRun::abort(const char *reason) noexcept {
    // Worker failure, launch rollback and teardown can all report the same abort.
    if (aborted_.exchange(true)) return;
    try {
        auto &s = service_;
        uint64_t stamp;
        {
            if (invocation_) invocation_->fail(reason);
            GroupService::Guard guard(s);
            for (const auto &[id, generation] : generations_) {
                auto &slot = s.slots_[id];
                if (generation && slot.owner && slot.owner == this && slot.generation == generation)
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
        GroupService::Guard guard(s);
        for (const auto &[id, generation] : generations_) {
            auto &slot = s.slots_[id];
            if (generation && slot.owner && slot.owner == this && slot.generation == generation) {
                if (admission_failed) s.fail(slot, "WSE submission admission failed");
                if (slot.failed) invocation_->fail(slot.error);
                slot.owner = nullptr;
            }
        }
        s.wake();
    } catch (...) {}
}
}  // namespace wse
