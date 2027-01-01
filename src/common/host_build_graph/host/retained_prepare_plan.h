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

#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include "common/host_api.h"

#include "host_build_graph/runtime.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "host_build_graph/shared_memory.h"
#include "utils/device_arena.h"

// The callback's result belongs to the slot, while each commit attempt has a
// fresh Runtime and HostApi. No attempt pointer is retained here. Graph
// sources and the SM mirror belong to the same exclusive slot; publication
// storage and bound arguments move between this owner and the current attempt.
struct RetainedHostPrepareState {
    bool committed{false};
    void *host_sm{nullptr};
    uint64_t sm_size{0};
    uint64_t task_capacity{0};
    uint64_t heap_bytes{0};
    uint64_t heap_alloc_bytes{0};
    uint64_t image_bytes{0};
    int32_t total_tasks{0};
    sm_layout::BindUsage bind_usage{};
    void *staging_backing{nullptr};
    size_t staging_bytes{0};
    GraphSectionSource graph_section_source{GraphSectionSource::None};
    uint64_t graph_section_base{0};
    uint32_t graph_section_bytes{0};
    simpler::dfx::host_graph::HostGraphExport diagnostic_graph;
    int diagnostic_outcome{static_cast<int>(simpler::dfx::host_graph::TakeOutcome::NotCaptured)};

    Runtime::RunImagePublication publication{};
    std::unique_ptr<simpler::hbg::EntryArgsStorage> bound_args;
    void *retained_temp_base{nullptr};
    size_t retained_temp_size{0};

    // The saved graph already names its device inputs. A retry skips binding,
    // so the upload leases must move with the bound addresses.
    std::vector<ProgramInputUpload> program_uploads;

    void park(Runtime &runtime, const HostApi &api) {
        api.swap_program_uploads(program_uploads);
        graph_section_source = runtime.get_graph_section_source();
        graph_section_base = runtime.get_graph_section_base();
        graph_section_bytes = runtime.get_graph_section_bytes();
        publication = runtime.take_pending_publication();
        bound_args = runtime.take_orch_args();
        retained_temp_base = runtime.retained_temp_base();
        retained_temp_size = runtime.retained_temp_size();
        runtime.clear_retained_temp_bounds();
    }
    void resume(Runtime &runtime, const HostApi &api) {
        api.swap_program_uploads(program_uploads);
        runtime.publish_graph_section(graph_section_source, graph_section_base, graph_section_bytes);
        runtime.restore_pending_publication(std::move(publication));
        publication = {};
        runtime.restore_orch_args(std::move(bound_args));
        runtime.set_retained_temp_bounds(retained_temp_base, retained_temp_size);
        retained_temp_base = nullptr;
        retained_temp_size = 0;
    }
};

// A2A3 and WSE publish an arena header alongside their task image.
template <class Layout>
struct RetainedHostPreparePlan : RetainedHostPrepareState {
    DeviceArena host_arena;
    Layout layout{};
};
