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
#include "wse/group.h"
#include "wse/barrier_trace.h"
#include <memory>
#include <map>
#include <tuple>
#include <vector>
#include <string>
#include <mutex>
namespace wse {
class GroupRun;
class BarrierTrace;
class GroupService {
public:
    GroupService(
        std::string directory, std::vector<int32_t> devices, uint32_t cores, uint32_t device, uint32_t domain_width
    );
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
    struct Header;
    struct Slot;
    struct Arrival;
    struct Invocation;
    class Guard;
    struct Key {
        uint64_t owner, run, task;
        bool operator==(const Key &o) const { return owner == o.owner && run == o.run && task == o.task; }
    };
    void initialize_storage();
    void lock(const Key &key);
    void claim(const Key &key) noexcept;
    void recover_owner() noexcept;
    void collect_dead_members(uint32_t index = UINT32_MAX) noexcept;
    void unlock() noexcept;
    void wake() noexcept;
    void wait(uint32_t id, uint64_t epoch, const struct timespec &deadline, const Key &key);
    void fail(Slot &, const char *) noexcept;
    Slot &slot(uint32_t index) const;
    uint32_t resource(uint32_t device, uint32_t id) const;
    void release(uint32_t index) noexcept;
    Arrival *arrivals(uint32_t id) const;
    uint32_t device_bit(uint32_t device) const;
    void missing(uint32_t id, uint64_t epoch, char *output, size_t bytes) const noexcept;
    std::string root_directory_, directory_;
    std::mutex setup_mutex_;
    void *mapping_{};
    size_t bytes_{};
    Header *header_{};
    uint32_t capacity_{}, cores_{}, device_{}, domain_width_{};
    std::vector<int32_t> devices_, domain_devices_;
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
        std::vector<GroupEndpoint> members;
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
    std::map<uint32_t, uint32_t> slot_indices_;
    std::unique_ptr<GroupService::Invocation> invocation_;
    std::unique_ptr<BarrierTrace> trace_;
    BarrierTracePort trace_port_{};
    std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t> blocks_;
    bool prepared_ = false;
};
}  // namespace wse
