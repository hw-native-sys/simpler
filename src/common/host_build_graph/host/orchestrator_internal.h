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

#include <stdint.h>

#include "host_build_graph/host/dep_compute.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/task_id.h"
#include "host_build_graph/host/tensormap.h"
#include "host_build_graph/tensor.h"

// The ordinary submit path's primitives, shared by the two translation units that submit
// into one OrchestratorState: host/orchestrator.cpp, which defines them and runs the
// ordinary path, and host/graph_submit.cpp, which runs the Graph path's outer shell and
// recorded sub-tasks through the same resources. Nothing outside those two includes this
// header -- the orchestrator's public surface is orchestrator.h.
//
// The set below is what the Graph path reaches for. The orchestrator's instrumentation is
// not part of it and lives in orch_profiling.h, which both units include separately.
//
// The names sit in simpler::hbg so the host runtime does not export a symbol as generic as
// `calculate_output_layout`: the tensormap_and_ringbuffer runtime has a file-static
// function of that exact name, and of the four others here, in its own orchestrator. The
// using-declarations at the bottom keep both call sites spelling them unqualified.

struct GraphRecording;

namespace simpler::hbg {

// Validate and reserve before claiming the task. Once the submitter has
// inferred its fanins, only resource-only predecessors survive.
struct CalendarResourceSubmission {
    std::vector<int32_t> ids;
    std::vector<int32_t> scratch;
    bool prepare(OrchestratorState &orch, GraphRecording *recording, ResourcePredecessors deps);
    void finish(OrchestratorState &orch, GraphRecording *recording, int32_t id);
};

// Raises the two edge kinds compute_task_fanin can discover, for the capture
// instantiation. Shared by the ordinary submit path and the outer GRAPH task so
// both describe an edge the same way.
struct DepGraphAnnotate {
    void creator(int32_t arg_idx, const simpler::hbg::Tensor &consumer, TaskId producer) const {
        dep_gen_host_graph_add_creator_edge(producer, arg_idx, consumer);
    }
    void tensormap(
        int32_t arg_idx, const simpler::hbg::Tensor &consumer, const ChipTensorMapEntry &entry, OverlapStatus overlap
    ) const {
        dep_gen_host_graph_add_tensormap_edge(entry.producer_task_id, arg_idx, consumer, entry, overlap);
    }
};

template <typename Args>
bool require_device_arguments(OrchestratorState *orch, const Args &args) {
    if (orch->is_fatal()) return false;
    if (args.has_error()) return true;
    for (int i = 0; i < args.tensor_count(); ++i) {
        if (args.tag(i) != TensorArgType::OUTPUT && args.tensor(i).ref().address_space != AddressSpace::DEVICE) {
            orch->report_fatal(
                SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__,
                "device task argument %d is HOST; pass a separate HOST/H2D or DEVICE/NONE argument", i
            );
            return false;
        }
    }
    return true;
}

int32_t orch_mark_fatal(OrchestratorState *orch, int32_t error_code);

bool calculate_output_layout(const CoreTaskArgs &args, OutputLayout &layout);

bool ensure_tensormap_capacity(OrchestratorState *orch, int32_t needed);

void next_fanin_seen_epoch(OrchestratorState *orch);

bool append_fanin_or_fail(OrchestratorState &orch, TaskId producer_task_id, int32_t *fanin_slots, int32_t &fanin_count);

// Ordinary tasks and Graph shells deduplicate producers in the same task epoch.
// Only the diagnostic path handles a foreign id, an invalid slot or an overflow.
class TaskFaninWriter {
public:
    TaskFaninWriter(OrchestratorState &orch, int32_t *slots, int32_t &count) :
        orch_(orch),
        slots_(slots),
        count_(count),
        seen_(orch.fanin_seen_epoch.get()),
        epoch_(orch.fanin_seen_current_epoch),
        active_(orch.task_allocator.active_count()) {}

    bool contains(TaskId producer) const {
        const auto index = static_cast<uint32_t>(producer.local_id());
        return producer.is_global() && index < active_ && seen_[index] == epoch_;
    }

    bool operator()(TaskId producer) const {
        const auto index = static_cast<uint32_t>(producer.local_id());
        if (__builtin_expect(producer.is_global() && index < active_, 1)) {
            if (seen_[index] == epoch_) return true;
            if (__builtin_expect(count_ < CHIP_MAX_FANIN, 1)) {
                seen_[index] = epoch_;
                slots_[count_++] = producer.local_id();
                return true;
            }
        }
        return append_fanin_or_fail(orch_, producer, slots_, count_);
    }

private:
    OrchestratorState &orch_;
    int32_t *slots_;
    int32_t &count_;
    uint32_t *seen_;
    uint32_t epoch_;
    uint32_t active_;
};

// Explicit predecessors are independent of TensorMap/manual-scope tracking.
// Share this loop between ordinary tasks and GRAPH shells: DepInputs carries
// the list for creator retention, but compute_task_fanin only infers tensor
// edges and deliberately does not append the explicit list itself.
inline bool append_explicit_fanins_or_fail(
    OrchestratorState &orch, TaskId consumer, const DepInputs &inputs, int32_t *fanin_slots, int32_t &fanin_count,
    bool capture
) {
    for (int32_t i = 0; i < inputs.explicit_dep_count; ++i) {
        const TaskId producer = inputs.explicit_deps[i];
        if (!producer.is_valid()) {
            orch.report_fatal(
                SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "Arg.set_dependencies(...) requires valid task ids"
            );
            return false;
        }
        // The consumer's slot has already been claimed, so active_count alone
        // admits a forged self edge. Only previously submitted tasks can precede it.
        if (producer == consumer) {
            orch.report_fatal(
                SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "Arg.set_dependencies(...) cannot depend on its own task"
            );
            return false;
        }
        if (capture) dep_gen_host_graph_add_explicit_edge(producer);
        if (!append_fanin_or_fail(orch, producer, fanin_slots, fanin_count)) return false;
    }
    return true;
}

}  // namespace simpler::hbg

using simpler::hbg::append_explicit_fanins_or_fail;
using simpler::hbg::append_fanin_or_fail;
using simpler::hbg::calculate_output_layout;
using simpler::hbg::DepGraphAnnotate;
using simpler::hbg::ensure_tensormap_capacity;
using simpler::hbg::next_fanin_seen_epoch;
using simpler::hbg::orch_mark_fatal;
using simpler::hbg::require_device_arguments;
