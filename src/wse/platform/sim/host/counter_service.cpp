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
#include "counter_service.h"
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <pthread.h>
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <limits>
#include <new>
#include <stdexcept>
#include <system_error>
#include <type_traits>

namespace wse {
namespace {
constexpr uint64_t Magic = 0x575345434e540001ull;
struct DeviceState {
    uint32_t joined, finished;
};
struct Header {
    uint64_t magic, value, initial;
    uint32_t devices, key_bytes, timeout_ms, failed;
    pthread_mutex_t mutex;
    pthread_cond_t changed;
    char error[512];
};
static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);
static_assert(std::is_trivially_copyable_v<DeviceState> && std::is_standard_layout_v<DeviceState>);
uint64_t key_hash(const std::string &key) {
    uint64_t hash = 14695981039346656037ull;
    for (unsigned char c : key)
        hash = (hash ^ c) * 1099511628211ull;
    return hash;
}
template <class T>
const T *table(const WseGraphDescriptor &d, uint64_t offset, size_t count) {
    if (offset < sizeof(d) || offset > d.descriptor_bytes || offset % alignof(T) ||
        count > (d.descriptor_bytes - offset) / sizeof(T))
        throw std::invalid_argument("invalid WSE counter descriptor table");
    return reinterpret_cast<const T *>(reinterpret_cast<const char *>(&d) + offset);
}
timespec deadline(uint32_t ms) {
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC, &t);
    t.tv_sec += ms / 1000;
    t.tv_nsec += long(ms % 1000) * 1000000;
    if (t.tv_nsec >= 1000000000) {
        ++t.tv_sec;
        t.tv_nsec -= 1000000000;
    }
    return t;
}
}  // namespace

struct CounterService::Mapping {
    std::string path;
    Header *header{};
    size_t bytes{};
    uint32_t device{}, index{};
    bool joined{};
    uint64_t file_device{}, file_inode{};
    BarrierTracePort trace_port{};
    uint64_t key{}, generation{};
    void trace(
        CounterEndpoint endpoint, CounterEventPhase phase, uint64_t value, uint64_t threshold,
        const char *error = nullptr
    ) const noexcept {
        if (!trace_port.counter) return;
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        const CounterRecord record{
            endpoint, uint64_t(now.tv_sec) * 1000000000ull + now.tv_nsec, key, generation, value, threshold, phase
        };
        trace_port.counter(trace_port.context, &record, error);
    }
    struct Guard {
        Mapping &mapping;
        explicit Guard(Mapping &m) :
            mapping(m) {
            mapping.lock();
        }
        ~Guard() { pthread_mutex_unlock(&mapping.header->mutex); }
    };
    DeviceState *states() const { return reinterpret_cast<DeviceState *>(header + 1); }
    uint32_t *ids() const { return reinterpret_cast<uint32_t *>(states() + header->devices); }
    char *key_data() const { return reinterpret_cast<char *>(ids() + header->devices); }
    void fail(const char *reason) noexcept {
        if (!header->failed) {
            header->failed = 1;
            std::snprintf(header->error, sizeof(header->error), "%s", reason);
        }
        pthread_cond_broadcast(&header->changed);
    }
    void check() const {
        if (header->failed) throw std::runtime_error(header->error);
    }
    void lock() {
        const int rc = pthread_mutex_lock(&header->mutex);
#if defined(__linux__)
        if (rc == EOWNERDEAD) {
            fail("WSE counter process died holding the control mutex");
            pthread_mutex_consistent(&header->mutex);
            return;
        }
#endif
        if (rc) throw std::system_error(rc, std::generic_category(), "lock WSE counter");
    }
    void wait(const timespec &end) {
#if defined(__APPLE__)
        timespec now{};
        clock_gettime(CLOCK_MONOTONIC, &now);
        timespec remaining{end.tv_sec - now.tv_sec, end.tv_nsec - now.tv_nsec};
        if (remaining.tv_nsec < 0) {
            --remaining.tv_sec;
            remaining.tv_nsec += 1000000000;
        }
        const int rc = remaining.tv_sec < 0 ?
                           ETIMEDOUT :
                           pthread_cond_timedwait_relative_np(&header->changed, &header->mutex, &remaining);
#else
        const int rc = pthread_cond_timedwait(&header->changed, &header->mutex, &end);
#endif
#if defined(__linux__)
        if (rc == EOWNERDEAD) {
            pthread_mutex_consistent(&header->mutex);
            fail("WSE counter process died during counter wait");
            return;
        }
#endif
        if (rc && rc != ETIMEDOUT) throw std::system_error(rc, std::generic_category(), "wait WSE counter");
    }
    void initialize(
        const std::string &name, uint64_t initial, const std::vector<uint32_t> &visible, uint32_t local,
        uint32_t timeout, const std::string &filename
    ) {
        device = local;
        index = std::lower_bound(visible.begin(), visible.end(), local) - visible.begin();
        bytes = sizeof(Header) + visible.size() * (sizeof(DeviceState) + sizeof(uint32_t)) + name.size();
        path = filename;
        int fd = -1;
        try {
            if (!path.empty()) {
                std::filesystem::create_directories(std::filesystem::path(path).parent_path());
                fd = open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
                if (fd < 0 || flock(fd, LOCK_EX))
                    throw std::system_error(errno, std::generic_category(), "open WSE counter");
                struct stat st{};
                if (fstat(fd, &st) || (st.st_size && uint64_t(st.st_size) != bytes))
                    throw std::invalid_argument("WSE counter declaration size mismatch");
                if (!st.st_size && ftruncate(fd, bytes))
                    throw std::system_error(errno, std::generic_category(), "size WSE counter");
                file_device = st.st_dev;
                file_inode = st.st_ino;
            }
            auto *memory =
                mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0), fd, 0);
            if (memory == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "map WSE counter");
            header = static_cast<Header *>(memory);
            if (!header->magic) {
                new (memory) Header{};
                pthread_mutexattr_t mutex_attr;
                pthread_mutexattr_init(&mutex_attr);
                pthread_mutexattr_setpshared(&mutex_attr, PTHREAD_PROCESS_SHARED);
#if defined(__linux__)
                pthread_mutexattr_setrobust(&mutex_attr, PTHREAD_MUTEX_ROBUST);
#endif
                const int mr = pthread_mutex_init(&header->mutex, &mutex_attr);
                pthread_mutexattr_destroy(&mutex_attr);
                pthread_condattr_t cond_attr;
                pthread_condattr_init(&cond_attr);
                pthread_condattr_setpshared(&cond_attr, PTHREAD_PROCESS_SHARED);
#if !defined(__APPLE__)
                const int clock_rc = pthread_condattr_setclock(&cond_attr, CLOCK_MONOTONIC);
#else
                const int clock_rc = 0;
#endif
                const int cr = clock_rc ? clock_rc : pthread_cond_init(&header->changed, &cond_attr);
                pthread_condattr_destroy(&cond_attr);
                if (mr || cr) throw std::runtime_error("WSE process-shared counters unavailable");
                header->value = header->initial = initial;
                header->devices = visible.size();
                header->key_bytes = name.size();
                header->timeout_ms = timeout;
                for (uint32_t i = 0; i < header->devices; ++i)
                    new (&states()[i]) DeviceState{};
                std::copy(visible.begin(), visible.end(), ids());
                std::copy(name.begin(), name.end(), key_data());
                header->magic = Magic;
            }
            if (header->magic != Magic || header->devices != visible.size() || header->key_bytes != name.size())
                throw std::invalid_argument("incompatible WSE counter storage");
            {
                Guard guard(*this);
                if (header->initial != initial || header->timeout_ms != timeout ||
                    !std::equal(visible.begin(), visible.end(), ids()) ||
                    !std::equal(name.begin(), name.end(), key_data())) {
                    fail("conflicting WSE counter declaration");
                    throw std::invalid_argument(header->error);
                }
                if (states()[index].joined) throw std::invalid_argument("duplicate WSE counter Device binding");
                states()[index].joined = 1;
                joined = true;
                pthread_cond_broadcast(&header->changed);
                check();
            }
            if (fd >= 0) {
                flock(fd, LOCK_UN);
                close(fd);
            }
        } catch (...) {
            if (fd >= 0) close(fd);
            throw;
        }
    }
    uint64_t arrive(CounterEndpoint endpoint) {
        Guard guard(*this);
        check();
        if (header->value == UINT64_MAX) {
            fail("WSE counter overflow");
            throw std::overflow_error(header->error);
        }
        const auto previous = header->value++;
        trace(endpoint, CounterEventPhase::ARRIVE, header->value, 0);
        pthread_cond_broadcast(&header->changed);
        return previous;
    }
    uint64_t wait_until(uint64_t threshold, CounterEndpoint endpoint) {
        Guard guard(*this);
        const auto end = deadline(header->timeout_ms);
        trace(endpoint, CounterEventPhase::WAIT, header->value, threshold);
        while (!header->failed && header->value < threshold) {
            wait(end);
            timespec now{};
            clock_gettime(CLOCK_MONOTONIC, &now);
            if ((now.tv_sec > end.tv_sec || (now.tv_sec == end.tv_sec && now.tv_nsec >= end.tv_nsec)) &&
                header->value < threshold) {
                char reason[512];
                std::snprintf(
                    reason, sizeof(reason), "WSE counter timeout: device=%u value=%llu threshold=%llu", device,
                    static_cast<unsigned long long>(header->value), static_cast<unsigned long long>(threshold)
                );
                fail(reason);
            }
        }
        trace(
            endpoint, header->failed ? CounterEventPhase::ABORT : CounterEventPhase::RELEASE, header->value, threshold,
            header->failed ? header->error : nullptr
        );
        check();
        return header->value;
    }
    void await_ready() {
        Guard guard(*this);
        const auto end = deadline(header->timeout_ms);
        while (true) {
            check();
            bool ready = true;
            for (uint32_t i = 0; i < header->devices; ++i)
                ready &= states()[i].joined != 0;
            if (ready) return;
            wait(end);
            timespec now{};
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (now.tv_sec > end.tv_sec || (now.tv_sec == end.tv_sec && now.tv_nsec >= end.tv_nsec)) {
                ready = true;
                for (uint32_t i = 0; i < header->devices; ++i)
                    ready &= states()[i].joined != 0;
                if (!ready) fail("WSE counter declaration missing from a participating Device");
            }
        }
    }
    void abort(const char *reason) noexcept {
        try {
            Guard guard(*this);
            fail(reason);
        } catch (...) {}
    }
    ~Mapping() {
        if (!header) return;
        if (joined && header->magic == Magic) {
            try {
                Guard guard(*this);
                states()[index].finished = 1;
                bool finished = true;
                for (uint32_t i = 0; i < header->devices; ++i)
                    finished &= states()[i].finished != 0;
                if (finished && !path.empty()) {
                    struct stat live{};
                    if (!lstat(path.c_str(), &live) && uint64_t(live.st_dev) == file_device &&
                        uint64_t(live.st_ino) == file_inode)
                        unlink(path.c_str());
                }
            } catch (...) {}
        }
        munmap(header, bytes);
    }
};

CounterService::CounterService(std::string directory, std::vector<int32_t> devices, uint32_t device) :
    directory_(std::move(directory)),
    devices_(std::move(devices)),
    device_(device) {
    if (devices_.empty()) devices_.push_back(device);
    std::sort(devices_.begin(), devices_.end());
}
std::unique_ptr<CounterRun>
CounterService::prepare(const WseGraphDescriptor &d, const NativeRunDescriptor &native, const BarrierTracePort &trace) {
    if (!d.counter_count) return {};
    auto run = std::unique_ptr<CounterRun>(new CounterRun(*this));
    {
        std::lock_guard lock(mutex_);
        if (!active_.empty() || generation_ == UINT64_MAX)
            throw std::logic_error("WSE counter service is already bound");
        run->generation_ = ++generation_;
    }
    const auto *plans = table<WseCounterPlan>(d, d.counters_offset, d.counter_count);
    std::string owner;
    for (auto value : native.provenance.owner_instance_id) {
        char byte[3];
        std::snprintf(byte, sizeof(byte), "%02x", value);
        owner += byte;
    }
    for (uint32_t i = 0; i < d.counter_count; ++i) {
        const auto &plan = plans[i];
        if (!plan.key_bytes || plan.key_bytes > 128 || !plan.device_count || !plan.wait_timeout_ms)
            throw std::invalid_argument("invalid WSE counter definition");
        const auto *key = table<char>(d, plan.key_offset, plan.key_bytes);
        std::string name(key, plan.key_bytes);
        const auto *ids = table<uint32_t>(d, plan.devices_offset, plan.device_count);
        std::vector<uint32_t> visible(ids, ids + plan.device_count);
        if (!std::is_sorted(visible.begin(), visible.end()) ||
            std::adjacent_find(visible.begin(), visible.end()) != visible.end() ||
            !std::binary_search(visible.begin(), visible.end(), device_))
            throw std::invalid_argument("invalid WSE counter Device set");
        for (uint32_t device : visible)
            if (!std::binary_search(devices_.begin(), devices_.end(), int32_t(device)))
                throw std::invalid_argument("WSE counter Device is outside this Worker");
        if (visible.size() > 1 && directory_.empty())
            throw std::invalid_argument("cross-Device counter requires a shared Worker");
        std::string path;
        if (!directory_.empty())
            path = directory_ + "/counters/" + owner + "-" + std::to_string(native.run_id) + "-" +
                   std::to_string(native.provenance.task_slot) + "-" + std::to_string(key_hash(name));
        auto mapping = std::make_shared<Mapping>();
        run->mappings_.push_back(mapping);
        mapping->trace_port = trace;
        mapping->key = key_hash(name);
        mapping->generation = run->generation_;
        mapping->initialize(name, plan.initial_value, visible, device_, plan.wait_timeout_ms, path);
    }
    {
        std::lock_guard lock(mutex_);
        active_ = run->mappings_;
    }
    return run;
}
CounterRef CounterService::bind(uint32_t index) {
    std::lock_guard lock(mutex_);
    if (index >= active_.size()) throw std::invalid_argument("unbound WSE counter");
    return {generation_, index};
}
std::shared_ptr<CounterService::Mapping> CounterService::lookup(CounterRef ref) {
    std::lock_guard lock(mutex_);
    if (ref.generation != generation_ || ref.index >= active_.size())
        throw std::invalid_argument("stale WSE counter binding");
    return active_[ref.index];
}
void CounterService::clear(uint64_t generation) noexcept {
    std::lock_guard lock(mutex_);
    if (generation == generation_) active_.clear();
}
CounterPort CounterService::port() {
    return {
        this,
        [](void *p, uint32_t index) {
            return static_cast<CounterService *>(p)->bind(index);
        },
        [](void *p, CounterRef ref, CounterEndpoint endpoint) {
            return static_cast<CounterService *>(p)->lookup(ref)->arrive(endpoint);
        },
        [](void *p, CounterRef ref, uint64_t target, CounterEndpoint endpoint) {
            return static_cast<CounterService *>(p)->lookup(ref)->wait_until(target, endpoint);
        },
        [](void *p, const char *reason) noexcept {
            static_cast<CounterService *>(p)->abort(reason);
        }
    };
}
void CounterService::abort(const char *reason) noexcept {
    try {
        std::lock_guard lock(mutex_);
        for (const auto &mapping : active_)
            mapping->abort(reason);
    } catch (...) {}
}
void CounterRun::await_ready() {
    for (const auto &mapping : mappings_)
        mapping->await_ready();
    ready_ = true;
}
CounterRun::~CounterRun() {
    if (!ready_)
        for (const auto &mapping : mappings_)
            mapping->abort("WSE counter preparation failed");
    service_.clear(generation_);
}
}  // namespace wse
