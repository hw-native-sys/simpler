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

#include <cstdio>
#include <string_view>

#include "common/host_span.h"
#include "common/runtime_phase.h"
#include "common/strace.h"

namespace simpler::device_trace {

inline constexpr char kWallName[] = "chip.run.runner_run.device_wall";
inline constexpr char kWallAttributes[] = "clk=dev di=wall dt=AICPU_Stream dl=AICPU_RunWall";

struct DevicePhaseDescriptor {
    AicpuPhase slot;
    AicpuPhase parent;
    const char *track;
    const char *label;
    char id[SIMPLER_HOST_SPAN_NAME_CAPACITY]{};
};

// Derive the STRACE ID from the C++ phase name at compile time (GraphBuild -> graph_build).
template <size_t N>
constexpr DevicePhaseDescriptor describe_device_phase(
    AicpuPhase slot, AicpuPhase parent, const char *track, const char (&name)[N], const char *default_label,
    const char *label = nullptr
) {
    static_assert(2 * (N - 1) <= SIMPLER_HOST_SPAN_NAME_CAPACITY, "phase name too long");
    DevicePhaseDescriptor phase{slot, parent, track, label ? label : default_label};
    size_t pos = 0;
    for (size_t i = 0; i < N - 1; ++i) {
        const char c = name[i];
        const bool upper = c >= 'A' && c <= 'Z';
        if (i && upper) phase.id[pos++] = '_';
        phase.id[pos++] = upper ? static_cast<char>(c - 'A' + 'a') : c;
    }
    return phase;
}

inline constexpr DevicePhaseDescriptor kRuntimeDevicePhases[] = {
#define SIMPLER_PHASE_DESCRIPTOR(name, parent, track, ...)                                              \
    describe_device_phase(                                                                              \
        device_phase::name, device_phase::parent, "AICPU_" #track, #name, "AICPU_" #name, ##__VA_ARGS__ \
    ),
    SIMPLER_RUNTIME_PHASES(SIMPLER_PHASE_DESCRIPTOR)
#undef SIMPLER_PHASE_DESCRIPTOR
};

// Parent-first declarations rule out cycles and let us resolve depth in one pass.
constexpr bool valid_schema() {
    using std::string_view;
    for (const auto &phase : kRuntimeDevicePhases) {
        const string_view id = phase.id;
        if (phase.parent != AicpuPhase::Executor && phase.parent >= phase.slot) return false;
        if (id == "wall" || id == "entry" || id == "execute" || id == "exit" || id.substr(0, 10) == "task_slot_")
            return false;
        for (const string_view field : {id, string_view(phase.track), string_view(phase.label)}) {
            if (field.empty() ||
                field.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") !=
                    string_view::npos)
                return false;
        }
        for (const auto &other : kRuntimeDevicePhases) {
            if (&other != &phase && id == other.id) return false;
        }
        constexpr size_t max_id = SIMPLER_HOST_SPAN_NAME_CAPACITY - sizeof(kWallName) - 1;
        if (id.size() > max_id || sizeof("clk=dev di= dp= dt= dl=") + id.size() + max_id +
                                          string_view(phase.track).size() + string_view(phase.label).size() >
                                      SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY)
            return false;
    }
    return true;
}
static_assert(valid_schema(), "invalid runtime device phase descriptors");

inline void emit_phase(
    const char *id, const char *parent, const char *track, const char *label, uint64_t start, uint64_t duration,
    int depth
) {
    if (duration == 0) return;
    char name[SIMPLER_HOST_SPAN_NAME_CAPACITY];
    char attrs[SIMPLER_HOST_SPAN_ATTRIBUTES_CAPACITY];
    std::snprintf(name, sizeof(name), "%s.%s", kWallName, id);
    std::snprintf(attrs, sizeof(attrs), "clk=dev di=%s dp=%s dt=%s dl=%s", id, parent, track, label);
    STRACE_DEV_SPAN_AT_A(name, static_cast<long long>(start), static_cast<long long>(duration), depth, attrs);
}

// Only onboard callbacks bracket the executor. Sim runs the runtime directly.
inline void emit_executor(uint64_t wall, uint64_t start, uint64_t duration) {
    if (!duration || start > wall || duration > wall - start) return;
    emit_phase("entry", "wall", "AICPU_Stream", "AICPU_Entry", 0, start, 3);
    emit_phase("execute", "wall", "AICPU_Stream", "AICPU_Execute", start, duration, 3);
    emit_phase("exit", "wall", "AICPU_Stream", "AICPU_Exit", start + duration, wall - start - duration, 3);
}

template <typename Start, typename Duration>
inline void emit_runtime_phases(bool onboard, Start start, Duration duration) {
    struct Parent {
        const char *id;
        int depth;
    };
    Parent parents[NUM_AICPU_PHASES]{};
    parents[static_cast<int>(AicpuPhase::Executor)] = onboard ? Parent{"execute", 3} : Parent{"wall", 2};
    for (const auto &phase : kRuntimeDevicePhases) {
        const auto &parent = parents[static_cast<int>(phase.parent)];
        parents[static_cast<int>(phase.slot)] = {phase.id, parent.depth + 1};
        emit_phase(
            phase.id, parent.id, phase.track, phase.label, start(phase.slot), duration(phase.slot), parent.depth + 1
        );
    }
}

inline void emit_task_slot(int slot, uint64_t dispatch, uint64_t finish) {
    if (finish <= dispatch) return;
    char name[SIMPLER_HOST_SPAN_NAME_CAPACITY];
    std::snprintf(name, sizeof(name), "%s.task_slot_%d", kWallName, slot);
    STRACE_DEV_SPAN_AT(name, static_cast<long long>(dispatch), static_cast<long long>(finish - dispatch), 3);
}

}  // namespace simpler::device_trace
