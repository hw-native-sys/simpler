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
#include <vector>
#include <string>
#include <mutex>
#include <tuple>
namespace wse {
class GroupRun;
class BarrierTrace;
class GroupService {
public:
    GroupService(std::string directory, std::vector<int32_t> devices, uint32_t cores, uint32_t device);
    ~GroupService();
    GroupService(const GroupService &) = delete;
    GroupService &operator=(const GroupService &) = delete;
    std::unique_ptr<GroupRun> begin_submission(const NativeRunDescriptor &, bool required = false);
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
    void lock();
    void unlock() noexcept;
    void wake() noexcept;
    void wait(uint32_t id, uint64_t epoch, const struct timespec &deadline);
    void fail(Slot &, const char *) noexcept;
    Arrival *arrivals(uint32_t id) const;
    uint32_t device_bit(uint32_t device) const;
    void missing(uint32_t id, uint64_t epoch, char *output, size_t bytes) const noexcept;
    std::string root_directory_, directory_;
    std::mutex setup_mutex_;
    void *mapping_{};
    size_t bytes_{};
    Header *header_{};
    uint32_t capacity_{}, cores_{}, device_{};
    std::vector<int32_t> devices_;
};
class GroupRun {
public:
    ~GroupRun();
    GroupPort port();
    void prepared();
    void await_ready(const int32_t *cancel_request = nullptr);
    void abort(const char *reason) noexcept;

private:
    friend class GroupService;
    explicit GroupRun(GroupService &service);
    struct Binding {
        uint32_t id{};
        bool bound{};
        std::vector<GroupMember> members;
        std::vector<uint32_t> uses;
        uint64_t generation{};
    };
    Binding &activate(uint64_t task, uint32_t id);
    uint32_t rank(uint64_t task, uint32_t id, uint32_t core, uint32_t pe);
    uint32_t size(uint64_t task, uint32_t id);
    GroupMember member(uint64_t task, uint32_t id, uint32_t rank);
    void sync(uint64_t task, uint32_t id, uint32_t core, uint32_t pe);
    void depart(uint64_t task, uint32_t group_mask, uint32_t core, uint32_t pe);
    void trace(
        uint64_t task, const char *phase, uint32_t id, uint64_t epoch, uint32_t rank, uint64_t stamp,
        const char *error = nullptr
    ) noexcept;
    GroupService &service_;
    GroupService::Key key_{};
    std::vector<Binding> bindings_;
    std::map<uint64_t, std::map<uint32_t, uint32_t>> task_bindings_;
    std::map<std::tuple<uint64_t, uint32_t, uint32_t>, uint32_t> blocks_;
    std::map<uint32_t, uint64_t> generations_;
    std::unique_ptr<GroupService::Invocation> invocation_;
    std::unique_ptr<BarrierTrace> trace_;
    BarrierTracePort trace_port_{};
    bool prepared_ = false;
};
}  // namespace wse
