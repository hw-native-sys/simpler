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

#include <algorithm>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "native_arguments.h"
#include "orchestration_api.h"

namespace dsv41::orchestration {
using Tasks = std::vector<TaskId>;

inline Tasks joined(Tasks left, const Tasks &right) {
    left.insert(left.end(), right.begin(), right.end());
    std::sort(left.begin(), left.end());
    left.erase(std::unique(left.begin(), left.end()), left.end());
    return left;
}

class Composition {
public:
    using KernelResolver = int32_t (*)(int32_t);
    explicit Composition(KernelResolver resolve = nullptr) :
        resolve_(resolve) {}

    template <class Entry>
    Tasks call(const RootViewArguments &args, Entry &&entry, const Tasks &dependencies = {}) {
        return call(
            args.root(),
            [&](const ChipTaskArgs &root) {
                if constexpr (std::is_invocable_v<Entry, const RootViewArguments &>) entry(args);
                else entry(root);
            },
            dependencies
        );
    }
    Tasks call(
        const ChipTaskArgs &args, const std::function<void(const ChipTaskArgs &)> &entry, const Tasks &dependencies = {}
    ) {
        if (!entry || current_) throw std::logic_error("native composition requires one active operator call");
        Tasks incoming = dependencies;
        for (uint32_t i = 0; i < args.explicit_dep_count(); ++i)
            incoming.push_back(args.explicit_dep(i));
        Call call{*this, joined({}, incoming), {}};
        struct Guard {
            explicit Guard(Call &call) { current_ = &call; }
            ~Guard() { current_ = nullptr; }
        } guard(call);
        entry(args);
        if (rt_is_fatal()) throw std::runtime_error("native operator preparation left a fatal context");
        return call.terminal.empty() ? call.dependencies : joined({}, call.terminal);
    }

private:
    struct Call {
        Composition &graph;
        Tasks dependencies;
        Tasks terminal;
    };
    inline static thread_local Call *current_ = nullptr;
    KernelResolver resolve_;
    std::map<uint32_t, TaskId> core_tail_;
    std::map<uint32_t, std::vector<wse::GroupEndpoint>> groups_;
    friend void define_group(uint32_t, const std::vector<wse::GroupEndpoint> &, bool);
    friend TaskOutputTensors submit(int32_t, CoreTaskArgs &, const WseLaunchSpec &);
};

inline void define_group(uint32_t id, const std::vector<wse::GroupEndpoint> &requested, bool canonical = false) {
    std::vector<wse::GroupEndpoint> sorted;
    if (canonical) {
        sorted = requested;
        std::sort(sorted.begin(), sorted.end(), [](const auto &a, const auto &b) {
            if (a.device_id != b.device_id) return a.device_id < b.device_id;
            if (a.core_id != b.core_id) return a.core_id < b.core_id;
            return a.pe_id < b.pe_id;
        });
    }
    const auto &members = canonical ? sorted : requested;
    auto *call = Composition::current_;
    if (call) {
        const auto &definitions = call->graph.groups_;
        const auto previous = definitions.find(id);
        const auto same_member = [](const wse::GroupEndpoint &a, const wse::GroupEndpoint &b) {
            return a.device_id == b.device_id && a.core_id == b.core_id && a.pe_id == b.pe_id;
        };
        if (previous != definitions.end() && previous->second.size() == members.size() &&
            std::equal(members.begin(), members.end(), previous->second.begin(), same_member))
            return;
    }
    // Shared-domain groups preserve the Device of each ordered endpoint.
    auto *ctx = current_orch_context();
    if (!rt_is_fatal()) static_cast<const WseOrchOps *>(ctx->ops)->define_group(ctx, id, members);
    if (rt_is_fatal()) throw std::runtime_error("native Group declaration failed: " + std::to_string(id));
    if (call) call->graph.groups_[id] = members;
}

inline TaskOutputTensors submit(int32_t kernel, CoreTaskArgs &source, const WseLaunchSpec &launch) {
    auto *call = Composition::current_;
    if (!call) return rt_submit_wse_task(kernel, source, launch);
    if (source.has_error())
        throw std::invalid_argument(source.error_msg() ? source.error_msg() : "invalid native operator arguments");
    CoreTaskArgs args;
    args.launch_spec = source.launch_spec;
    for (int32_t i = 0; i < source.tensor_count(); ++i) {
        const auto &tensor = source.tensor(i).ref();
        switch (source.tag(i)) {
        case TensorArgType::INPUT:
            args.add_input(tensor);
            break;
        case TensorArgType::INOUT:
            args.add_inout(tensor);
            break;
        case TensorArgType::OUTPUT_EXISTING:
            args.add_output(tensor);
            break;
        case TensorArgType::NO_DEP:
            args.add_no_dep(tensor);
            break;
        default:
            throw std::invalid_argument("native composition requires preallocated tensor outputs");
        }
    }
    std::vector<uint64_t> scalars(source.scalar_count());
    source.pack_scalars(scalars.data());
    args.add_scalars(scalars.data(), source.scalar_count());
    args.set_predicate(source.predicate());
    args.set_allow_early_resolve(source.allow_early_resolve());
    if (source.task_timing_slot() >= 0) args.set_task_timing_slot(source.task_timing_slot());
    Tasks dependencies = call->dependencies;
    for (uint32_t i = 0; i < source.explicit_dep_count(); ++i)
        dependencies.push_back(source.explicit_dep(i));
    for (const auto &placement : launch.placement) {
        const auto previous = call->graph.core_tail_.find(placement.core_id);
        if (previous != call->graph.core_tail_.end()) dependencies.push_back(previous->second);
    }
    dependencies = joined({}, dependencies);
    args.set_dependencies(dependencies.data(), dependencies.size());
    if (call->graph.resolve_) kernel = call->graph.resolve_(kernel);
    auto task = rt_submit_wse_task(kernel, args, launch);
    if (rt_is_fatal()) throw std::runtime_error("native task preparation failed: " + std::to_string(kernel));
    for (const auto &placement : launch.placement)
        call->graph.core_tail_[placement.core_id] = task.task_id();
    auto &terminal = call->terminal;
    terminal.erase(
        std::remove_if(
            terminal.begin(), terminal.end(),
            [&](TaskId id) {
                return std::binary_search(dependencies.begin(), dependencies.end(), id);
            }
        ),
        terminal.end()
    );
    terminal.push_back(task.task_id());
    return task;
}
}  // namespace dsv41::orchestration
