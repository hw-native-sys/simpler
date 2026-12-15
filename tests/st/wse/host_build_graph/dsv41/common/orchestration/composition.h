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
#include "native_arguments.h"
#include "submission.h"
#include <string>

namespace dsv41::orchestration {
inline Tasks joined(const Tasks &a, const Tasks &b) {
    Tasks result = a;
    result.insert(result.end(), b.begin(), b.end());
    return result;
}
struct CompositionConfig {
    std::vector<uint32_t> devices;
    WseBlockPlacement fence_placement;
    int32_t fence_kernel = -1;
    std::string name_prefix;
    Operator transfer = nullptr;
    Operator gather = nullptr;
};
class Composition {
public:
    explicit Composition(CompositionConfig config) :
        config_(std::move(config)) {
        if (config_.fence_kernel < 0 || config_.name_prefix.empty())
            throw std::invalid_argument("composition requires a fence kernel and namespace");
        auto members = config_.devices;
        std::sort(members.begin(), members.end());
        if (members.empty() || std::adjacent_find(members.begin(), members.end()) != members.end())
            throw std::invalid_argument("composition requires unique physical Devices");
        if (config_.fence_placement.thread_pes.size() != 1)
            throw std::invalid_argument("composition fence requires one PE per Device");
    }
    Tasks call(NativeArgs arguments, Operator orchestration, const Tasks &dependencies) {
        if (!orchestration) throw std::invalid_argument("composition operator is not configured");
        Tasks tasks;
        for (auto &args : arguments) {
            args->value.set_dependencies(dependencies.data(), dependencies.size());
            CallScope scope(submission_, args->value);
            auto completed = orchestration(args->value);
            tasks.insert(tasks.end(), completed.begin(), completed.end());
        }
        return tasks.empty() ? dependencies : tasks;
    }
    Tasks fence(const std::string &name, const Tasks &dependencies) {
        auto counter = rt_alloc_wse_counter(config_.name_prefix + "/" + name, {.device_ids = config_.devices});
        CoreTaskArgs fence;
        // All Devices retain the same order when fences reuse their control Core.
        auto ordered = joined(dependencies, control_);
        WseLaunchSpec launch;
        launch.placement = {config_.fence_placement};
        fence.add_scalar(uint32_t(config_.devices.size()));
        launch.counters = {counter};
        control_ = {submit_on_cores(submission_, config_.fence_kernel, fence, launch, std::move(ordered)).task_id()};
        return control_;
    }
    Tasks step(const std::string &name, NativeArgs arguments, Operator orchestration, const Tasks &dependencies) {
        return fence(name, call(std::move(arguments), orchestration, dependencies));
    }
    Tasks
    transfer(const std::string &name, NativeArgs publications, NativeArgs consumptions, const Tasks &dependencies) {
        if (!config_.transfer) throw std::invalid_argument("composition transfer is not configured");
        auto published = step(name + ".pub", std::move(publications), config_.transfer, dependencies);
        return step(name + ".get", std::move(consumptions), config_.transfer, published);
    }
    Tasks gather(const std::string &name, NativeArgs publications, NativeArgs consumptions, const Tasks &dependencies) {
        if (!config_.gather) throw std::invalid_argument("composition gather is not configured");
        auto published = step(name + ".pub", std::move(publications), config_.gather, dependencies);
        return step(name + ".get", std::move(consumptions), config_.gather, published);
    }

private:
    CompositionConfig config_;
    SubmissionState submission_;
    Tasks control_;
};
}  // namespace dsv41::orchestration
