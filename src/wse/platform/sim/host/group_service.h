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
#pragma once
#include "launch.h"
#include "runtime_c_api.h"
#include "wse/barrier_trace.h"
#include "wse/group.h"
#include <pthread.h>
#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace wse {
class GroupRun;
class BarrierTrace;

class GroupService {
public:
    GroupService(std::string directory, std::vector<int32_t> devices, uint32_t cores, uint32_t device);
    ~GroupService();
    GroupService(const GroupService &) = delete;
    GroupService &operator=(const GroupService &) = delete;
    std::unique_ptr<GroupRun>
    begin_submission(const NativeRunDescriptor &, bool required = false, size_t shared_bytes = 0);
    std::unique_ptr<GroupRun> prepare(
        const WseGraphDescriptor &, const NativeRunDescriptor &, const char *output,
        const BarrierTracePort *trace = nullptr, std::unique_ptr<GroupRun> admission = {}
    );

private:
    friend class GroupRun;
    struct Arrival {
        GroupMember member;
        uint64_t departed_task;
        uint64_t epoch;
    };
    struct Slot {
        const GroupRun *owner{};
        uint64_t generation{};
        uint32_t logical_id{}, failed{};
        char error[512]{};
        std::vector<Arrival> arrivals;
    };
    struct Key {
        uint64_t owner, run, task;
        bool operator==(const Key &o) const { return owner == o.owner && run == o.run && task == o.task; }
    };
    struct Invocation;
    class Guard;
    void lock();
    void unlock() noexcept;
    void wake() noexcept;
    void wait(uint32_t id, uint64_t epoch, const struct timespec &deadline);
    void fail(Slot &, const char *) noexcept;
    void missing(uint32_t id, uint64_t epoch, const Key &key, char *output, size_t bytes) const noexcept;
    std::string root_directory_;
    pthread_mutex_t mutex_{};
    pthread_cond_t changed_{};
    std::array<Slot, WSE_GROUP_COUNT> slots_{};
    uint32_t capacity_{}, cores_{}, device_{};
    std::vector<int32_t> devices_;
};

class GroupRun {
public:
    ~GroupRun();
    GroupPort port();
    void prepared();
    void await_ready(const int32_t *cancel_request = nullptr);
    // Rank and storage are reserved at admission. Device and PID are immutable after await_ready().
    uint32_t participant_rank() const;
    uint32_t participant_count() const;
    uint32_t participant_device(uint32_t rank) const;
    bool participant_exited(uint32_t rank) const;
    void *shared_storage(size_t bytes) const;
    void abort(const char *reason) noexcept;

private:
    friend class GroupService;
    explicit GroupRun(GroupService &service);
    struct Binding {
        uint32_t id{}, resource{};
        std::vector<GroupMember> members;
        std::vector<uint32_t> remaining;
        uint64_t first_task{UINT64_MAX};
        uint64_t generation{};
        uint32_t previous{UINT32_MAX};
    };
    void bind_tasks(const WseGraphDescriptor &);
    Binding &binding(uint64_t task, uint32_t id);
    void activate_locked(Binding &binding);
    uint32_t rank(uint64_t task, uint32_t id, uint32_t core, uint32_t pe);
    void sync(uint64_t task, uint32_t id, uint32_t core, uint32_t pe);
    void depart(uint64_t task, uint32_t core, uint32_t pe);
    void trace(
        uint64_t task, const char *phase, const Binding &binding, uint64_t epoch, uint32_t rank, uint64_t stamp,
        const char *error = nullptr
    ) noexcept;
    GroupService &service_;
    GroupService::Key key_{};
    std::vector<Binding> bindings_;
    std::map<uint64_t, std::map<uint32_t, uint32_t>> task_bindings_;
    std::map<uint32_t, uint32_t> active_;
    std::map<uint32_t, uint64_t> generations_;
    std::unique_ptr<GroupService::Invocation> invocation_;
    std::unique_ptr<BarrierTrace> trace_;
    BarrierTracePort trace_port_{};
    std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t> blocks_;
    bool prepared_ = false;
    std::atomic<bool> aborted_{false};
};
}  // namespace wse
