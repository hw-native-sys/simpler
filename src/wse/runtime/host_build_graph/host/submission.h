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
#include <mutex>
#include <unordered_map>
#include <vector>
#include "../common/launch_spec.h"
#include "host_build_graph/host/orchestrator.h"
#include "launch.h"
#include "auto_sram.h"

struct WseBlockArguments {
    WseBlockPlan plan{};
    std::vector<simpler::hbg::Tensor> tensors;
    std::vector<uint64_t> scalars;
    std::vector<int32_t> scalar_parameters;
};
struct WseGroupDefinition {
    uint32_t id;
    std::vector<wse::GroupEndpoint> members;
};
struct WseKernelLaunch {
    WseCommPlan comm{};
    WseKernelMode mode{WseKernelMode::MULTI_THREAD};
    bool shared_arguments{};
    std::vector<uint32_t> groups;
    std::vector<WseBlockArguments> blocks;
    std::vector<wse::CollectiveMember> collective_peers;
};
// Host-only proof obligations for two consecutive versions of one root.
struct WseRoundCheck {
    std::vector<std::pair<uint32_t, uint32_t>> readers;  // Task and Block, or ALL_BLOCKS
    std::vector<uint32_t> writers;                       // Output notification indices
};
struct WseLaunchRecords {
    uint32_t device_id{};
    std::vector<WsePoolPlan> pools;
    std::vector<WseStoragePlan> storage;
    std::vector<WseTensorNotify> notifications;
    std::vector<WseTensorWait> tensor_waits;
    std::vector<WseRoundCheck> round_checks;
    // Host-only order for rows sharing a local slot. Never a Device wait.
    std::vector<std::pair<uint32_t, uint32_t>> local_order;
    std::vector<WseGroupDefinition> groups;
    std::unordered_map<uint32_t, uint32_t> current_groups;
    std::unordered_map<uint32_t, WseKernelLaunch> ordinary;
    std::unordered_map<uint64_t, std::unordered_map<uint32_t, WseKernelLaunch>> graphs;
};
struct WseLaunchState {
    explicit WseLaunchState(
        const std::vector<wse::GlobalMemoryWindow> &windows, const std::vector<wse::KernelSyncWindow> &sync,
        const std::vector<wse::SramAllocation> &local_windows, uint32_t device, const ChipTaskArgs &boundary,
        const PlatformChipArgs &accepted, int32_t pool_count
    ) :
        global_windows(windows),
        sync_windows(sync),
        sram(local_windows, device, boundary, accepted, pool_count) {
        launches.device_id = device;
    }
    const std::vector<wse::GlobalMemoryWindow> &global_windows;
    const std::vector<wse::KernelSyncWindow> &sync_windows;
    std::mutex launches_mutex;
    WseLaunchRecords launches;
    wse::AutoSram sram;
    // Borrowed from the callable's entry table for the duration of this bind.
    const uint64_t *registered_modes{};
    size_t kernel_count{};
};

namespace wse {
// Submission and graph replay both validate the mode against the bound callable.
// The caller checks the kernel index before reading the mode table.
inline const char *launch_mode_error(WseKernelMode mode, uint64_t registered, bool sync_start, bool has_groups) {
    if (const auto *error = kernel_mode_error(mode, sync_start, has_groups)) return error;
    if (static_cast<uint64_t>(mode) != registered) return "WSE kernel mode conflicts with the registered variant";
    return nullptr;
}

void bind_ops(OrchContext *, WseOrchOps &, WseLaunchState &);
}  // namespace wse
