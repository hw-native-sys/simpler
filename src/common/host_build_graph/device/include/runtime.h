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

#include "host_build_graph/device_runtime.h"

// Device launch storage contains exactly the descriptor published by the Host.
class Runtime {
public:
    DeviceRuntimeLaunchDesc dev;
    void *get_gm_sm_ptr() const { return dev.gm_sm_ptr_; }
    bool has_recorded_graphs() const { return dev.graph_section_bytes != 0; }
    void *get_prebuilt_arena_base() const { return dev.prebuilt_arena_base_; }
    size_t get_prebuilt_runtime_offset() const { return dev.prebuilt_runtime_offset_; }
    int get_worker_count() const { return dev.worker_count; }
    Handshake *get_workers() { return reinterpret_cast<RuntimeSharedState *>(dev.shared_state_addr)->workers; }
    const Handshake *get_workers() const {
        return reinterpret_cast<const RuntimeSharedState *>(dev.shared_state_addr)->workers;
    }

    AicoreTeardownControl *get_teardown_gates() {
        return reinterpret_cast<RuntimeSharedState *>(dev.shared_state_addr)->teardown_gates;
    }
    int32_t get_aicpu_allowed_cpu_count() const { return dev.aicpu_allowed_cpu_count; }
    int32_t get_aicpu_launch_count() const { return dev.aicpu_launch_count; }
    int32_t *get_aicpu_allowed_cpus() { return dev.aicpu_allowed_cpus; }
    size_t aicpu_allowed_cpus_capacity() const {
        return sizeof(dev.aicpu_allowed_cpus) / sizeof(dev.aicpu_allowed_cpus[0]);
    }

    GraphSectionSource get_graph_section_source() const {
        return static_cast<GraphSectionSource>(dev.graph_section_source);
    }
    uint64_t get_graph_section_base() const { return dev.graph_section_base; }
    uint32_t get_graph_section_bytes() const { return dev.graph_section_bytes; }
};
static_assert(sizeof(Runtime) == sizeof(DeviceRuntimeLaunchDesc) && offsetof(Runtime, dev) == 0);
