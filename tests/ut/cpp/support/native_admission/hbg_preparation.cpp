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
#include "fixture.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/dep_gen_host_graph.h"

namespace native_admission_test {
namespace {
OrchContext *current_orchestrator = nullptr;
OrchContext *other_orchestrator = nullptr;
void record_entry(const ChipTaskArgs &args, OrchContext *&binding, uint32_t output_bytes) {
    ++callbacks;
    auto &orch = *binding->orchestrator;
    uint32_t shape[] = {output_bytes};
    GraphTaskArgs boundary;
    boundary.add_input(args.tensor(0).ref());
    auto graph = orch.graph_begin(0x521, boundary, simpler::hbg::GraphCalendarHint{0x521, 0, 1});
    ASSERT_TRUE(graph.recording);
    ASSERT_TRUE(orch.graph_prepare(graph.recording_handle, boundary));
    CoreTaskArgs task;
    task.add_input(graph.params->tensor(0).ref());
    TensorCreateInfo output(shape, 1, DataType::UINT8);
    task.add_output(output);
    ASSERT_TRUE(orch.submit_dummy_task(task).task_id().is_valid());
    ASSERT_TRUE(orch.graph_end());
    orch.graph_commit();
    if (outer_calendar_hash) binding->ops->set_outer_calendar_hash(binding, *outer_calendar_hash);
    binding = nullptr;
    if (auto hook = std::exchange(callback_hook, {})) hook();
    if (refuse_after_callback) control().ceiling = control().bytes;
}
void entry(const ChipTaskArgs &args) { record_entry(args, current_orchestrator, 16); }
void bind(OrchContext *ctx) { current_orchestrator = ctx; }
void other_entry(const ChipTaskArgs &args) { record_entry(args, other_orchestrator, args.tensor(0).ref().shapes[0]); }
void other_bind(OrchContext *ctx) { other_orchestrator = ctx; }
struct EntryPoints {
    void (*entry)(const ChipTaskArgs &);
    void (*bind)(OrchContext *);
    void (*finish)();
} entry_points{entry, bind, []() {}}, other_entry_points{other_entry, other_bind, []() {}};
}  // namespace

void *primary_entry_points() { return &entry_points; }
void *alternate_entry_points() { return &other_entry_points; }
uint32_t arena_bank(uint32_t slot) { return pipeline_resource_banks_for_slot(*get_pipeline_contract(), slot).image; }

}  // namespace native_admission_test
