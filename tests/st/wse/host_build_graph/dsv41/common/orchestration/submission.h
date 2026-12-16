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
#include "orchestration_api.h"
#include <algorithm>
#include <map>

namespace dsv41::orchestration {
using Tasks = std::vector<TaskId>;
using Operator = Tasks (*)(const ChipTaskArgs &);
struct SubmissionState {
    std::map<uint32_t, TaskId> core_tail;
};
struct CallScope {
    inline static thread_local CallScope *active = nullptr;
    SubmissionState &state;
    const ChipTaskArgs &incoming;
    Tasks submitted;
    int32_t mapped_kernel = -1;
    bool invoked = false;
    CallScope(SubmissionState &state, const ChipTaskArgs &incoming) :
        state(state),
        incoming(incoming) {
        if (active) throw std::logic_error("nested composition calls are unsupported");
        active = this;
    }
    CallScope(const CallScope &) = delete;
    CallScope &operator=(const CallScope &) = delete;
    ~CallScope() { active = nullptr; }
};
inline TaskOutputTensors submit_on_cores(
    SubmissionState &state, int32_t kernel, CoreTaskArgs &args, const WseLaunchSpec &launch, Tasks dependencies
) {
    for (uint32_t i = 0; i < args.explicit_dep_count(); ++i)
        dependencies.push_back(args.explicit_dep(i));
    for (const auto &placement : launch.placement) {
        const auto previous = state.core_tail.find(placement.core_id);
        if (previous != state.core_tail.end()) dependencies.push_back(previous->second);
    }
    std::sort(dependencies.begin(), dependencies.end());
    dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
    args.set_dependencies(dependencies.data(), dependencies.size());
    auto result = rt_submit_wse_task(kernel, args, launch);
    for (const auto &placement : launch.placement)
        state.core_tail[placement.core_id] = result.task_id();
    return result;
}
inline TaskOutputTensors submit(int32_t kernel, const CoreTaskArgs &source, const WseLaunchSpec &launch) {
    auto *scope = CallScope::active;
    if (!scope) throw std::logic_error("native composition call scope is missing");
    if (source.has_error())
        throw std::invalid_argument(source.error_msg() ? source.error_msg() : "invalid composition operator arguments");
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
            throw std::invalid_argument("composition operators require preallocated Tensor bindings");
        }
    }
    uint64_t scalars[MAX_SCALAR_ARGS]{};
    source.pack_scalars(scalars);
    args.add_scalars(scalars, source.scalar_count());
    Tasks dependencies;
    for (uint32_t i = 0; i < scope->incoming.explicit_dep_count(); ++i)
        dependencies.push_back(scope->incoming.explicit_dep(i));
    for (uint32_t i = 0; i < source.explicit_dep_count(); ++i)
        dependencies.push_back(source.explicit_dep(i));
    args.set_predicate(source.predicate());
    args.set_allow_early_resolve(source.allow_early_resolve());
    if (source.task_timing_slot() >= 0) args.set_task_timing_slot(source.task_timing_slot());
    auto result = submit_on_cores(
        scope->state, scope->mapped_kernel < 0 ? kernel : scope->mapped_kernel, args, launch, std::move(dependencies)
    );
    scope->submitted.push_back(result.task_id());
    return result;
}
inline Tasks invoke(const ChipTaskArgs &args, void (*entry)(const ChipTaskArgs &), int32_t kernel = -1) {
    auto *scope = CallScope::active;
    if (!scope || &scope->incoming != &args) throw std::logic_error("native composition argument scope is missing");
    if (scope->invoked) throw std::logic_error("nested native orchestration invocation is unsupported");
    scope->invoked = true;
    scope->mapped_kernel = kernel;
    entry(args);
    return scope->submitted;
}
}  // namespace dsv41::orchestration
