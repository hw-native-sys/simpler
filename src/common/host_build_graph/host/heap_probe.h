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
#include <cinttypes>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <optional>
#include <unordered_map>
#include <vector>

#include "host/raii_scope_guard.h"
#include "common/unified_log.h"
#include "host_build_graph/graph_execution.h"
#include "host_build_graph/entry_args.h"
#include "host_build_graph/host/graph_host_state.h"
#include "host_build_graph/host/heap_planner.h"
#include "host_build_graph/host/heap_probe_args.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/host/orch_profiling.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/worker_capacity.h"
#include "host_build_graph/runtime_core.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/runtime_types.h"
#include "host_build_graph/shared_memory.h"
#include "task_interface/arg_direction.h"
#include "task_interface/task_args.h"
#include "utils/device_arena.h"
#include "worker/runtime_c_api.h"

namespace simpler::hbg {

// Update an immutable WorkerLayout's GM heap capacity before first commit.
template <typename LayoutT>
inline int
set_worker_heap_capacity_common(const LayoutT *current, uint64_t heap_bytes, std::shared_ptr<const LayoutT> &updated) {
    if (current == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (!validate_explicit_graph_heap_capacity(heap_bytes)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    auto candidate = std::make_shared<LayoutT>(*current);
    candidate->heap_capacity = heap_bytes;
    updated = std::move(candidate);
    return 0;
}

// Validate inline-storage recorded Graphs (A2/A3 layout) without uploading images.
inline bool validate_inline_recorded_graphs_for_heap_probe(GraphHostState &graph_state) {
    const size_t count = graph_host_upload_count(graph_state);
    if (count == 0 && graph_host_arena_used(graph_state) == 0) return true;

    std::vector<GraphHostImage> graphs = graph_host_images(graph_state);
    std::unordered_map<uint64_t, const Graph *> decoded;
    decoded.reserve(graphs.size());
    for (const GraphHostImage &entry : graphs) {
        if (entry.bytes < sizeof(Graph) || entry.spill == nullptr) continue;
        const Graph *recorded_graph = graph_from_image(entry.spill, entry.bytes);
        if (recorded_graph == nullptr) {
            LOG_ERROR("host-orch probe: invalid recorded Graph image for key %" PRIu64, entry.graph_key);
            return false;
        }
        decoded.emplace(entry.graph_key, recorded_graph);
    }

    for (size_t index = 0; index < count; ++index) {
        std::optional<GraphHostUpload> upload = graph_host_upload(graph_state, index);
        if (!upload.has_value() || upload->outer_slot == nullptr || upload->outer_slot->task_kind != TaskKind::GRAPH) {
            LOG_ERROR("host-orch probe: invalid pending Graph task");
            return false;
        }
        auto it = decoded.find(upload->graph_key);
        if (it == decoded.end() || it->second == nullptr) {
            LOG_ERROR("host-orch probe: Graph task has no matching prepared Graph object");
            return false;
        }
        const Graph *recorded_graph = it->second;
        GraphExecutionStorageLayout storage_layout{};
        if (recorded_graph->task_count <= 0 || recorded_graph->task_count > SUB_TASK_MAX_NUM ||
            recorded_graph->graph_key != upload->graph_key ||
            !graph_execution_storage_layout(
                recorded_graph->task_count, recorded_graph->tensor_arg_count, recorded_graph->scalar_arg_count,
                recorded_graph->edge_count, &storage_layout
            ) ||
            storage_layout.total_bytes != recorded_graph->execution_storage_bytes ||
            upload->outer_slot->to_payload().tensor_count != recorded_graph->boundary_tensor_count ||
            upload->outer_slot->to_payload().scalar_count != recorded_graph->boundary_scalar_count) {
            LOG_ERROR("host-orch probe: invalid recorded Graph for task");
            return false;
        }
        const uintptr_t outer_base =
            reinterpret_cast<uintptr_t>(upload->outer_slot->to_descriptor().packed_buffer_base);
        const uintptr_t outer_end = reinterpret_cast<uintptr_t>(upload->outer_slot->to_descriptor().packed_buffer_end);
        if (outer_end < outer_base || recorded_graph->required_heap > UINTPTR_MAX - outer_base ||
            storage_layout.total_bytes > outer_end - outer_base ||
            recorded_graph->required_heap > outer_end - outer_base - storage_layout.total_bytes) {
            LOG_ERROR("host-orch probe: Graph runtime storage does not fit its outer task heap");
            return false;
        }
        const uintptr_t storage_addr = outer_base + recorded_graph->required_heap;
        if (storage_addr % alignof(ChipTaskStorage) != 0) {
            LOG_ERROR("host-orch probe: Graph runtime storage address is misaligned");
            return false;
        }
        upload->outer_slot->graph_context = nullptr;
    }
    return true;
}

// Validate separate-execution-storage recorded Graphs (A5/A6 layout) and
// reserve the shared deferred packed-output tail on the virtual heap.
inline bool bind_separate_recorded_graphs_for_heap_probe(
    GraphHostState &graph_state, int32_t total_tasks, TaskAllocator &allocator,
    bool (*storage_bytes_fn)(const Graph &, uint64_t *)
) {
    if (storage_bytes_fn == nullptr) return false;
    const size_t count = graph_host_upload_count(graph_state);
    if (count == 0 && graph_host_arena_used(graph_state) == 0) return true;

    std::vector<bool> bound_invocations(static_cast<size_t>(total_tasks), false);
    std::vector<GraphHostImage> graphs = graph_host_images(graph_state);
    struct ProbedGraph {
        const Graph *graph{nullptr};
        uint64_t execution_bytes{0};
    };
    std::unordered_map<uint64_t, ProbedGraph> decoded;
    decoded.reserve(graphs.size());
    for (const GraphHostImage &entry : graphs) {
        if (entry.bytes < sizeof(Graph) || entry.spill == nullptr) continue;
        const Graph *recorded_graph = graph_from_image(entry.spill, entry.bytes);
        if (recorded_graph == nullptr) {
            LOG_ERROR("host-orch probe: invalid recorded Graph image for key %" PRIu64, entry.graph_key);
            return false;
        }
        uint64_t execution_bytes = 0;
        if (!storage_bytes_fn(*recorded_graph, &execution_bytes)) return false;
        decoded.emplace(entry.graph_key, ProbedGraph{recorded_graph, execution_bytes});
    }

    std::vector<TaskDescriptor *> graph_tasks;
    graph_tasks.reserve(count);
    uint64_t max_required_heap = 0;
    for (size_t index = 0; index < count; ++index) {
        std::optional<GraphHostUpload> upload = graph_host_upload(graph_state, index);
        if (!upload.has_value() || upload->outer_slot == nullptr || upload->outer_slot->task_kind != TaskKind::GRAPH) {
            LOG_ERROR("host-orch probe: invalid pending Graph task");
            return false;
        }
        auto it = decoded.find(upload->graph_key);
        if (it == decoded.end() || it->second.graph == nullptr) {
            LOG_ERROR("host-orch probe: Graph task has no matching prepared Graph object");
            return false;
        }
        const Graph *recorded_graph = it->second.graph;
        const uint64_t storage_bytes = it->second.execution_bytes;
        if (upload->outer_slot->to_payload().tensor_count != recorded_graph->boundary_tensor_count ||
            upload->outer_slot->to_payload().scalar_count != recorded_graph->boundary_scalar_count) {
            LOG_ERROR("host-orch probe: invalid recorded Graph for task");
            return false;
        }
        auto &task = upload->outer_slot->to_descriptor();
        const uintptr_t storage_addr = reinterpret_cast<uintptr_t>(task.packed_buffer_base);
        const uintptr_t storage_end = reinterpret_cast<uintptr_t>(task.packed_buffer_end);
        if (storage_addr < HEAP_VIRTUAL_BASE || storage_addr % alignof(ChipTaskStorage) != 0 ||
            storage_end < storage_addr || storage_bytes > storage_end - storage_addr) {
            LOG_ERROR("host-orch probe: invalid Graph execution storage");
            return false;
        }
        task.graph_execution_address = storage_addr;
        task.graph_execution_bytes = storage_end - storage_addr;
        upload->outer_slot->graph_context = nullptr;
        const TaskId shell_id = task.task_id;
        if (!shell_id.is_global() || shell_id.local_id() < 0 || shell_id.local_id() >= total_tasks ||
            bound_invocations[static_cast<size_t>(shell_id.local_id())]) {
            LOG_ERROR("host-orch probe: invalid or duplicate Graph shell identity");
            return false;
        }
        bound_invocations[static_cast<size_t>(shell_id.local_id())] = true;
        max_required_heap = std::max(max_required_heap, recorded_graph->required_heap);
        graph_tasks.push_back(&task);
    }
    if (graph_tasks.empty()) return true;

    const uint64_t top = allocator.heap_used_bytes();
    const uint64_t padding = max_required_heap == 0 ? 0 : CHIP_ALIGN_UP(top, PACKED_OUTPUT_ALIGN) - top;
    void *base = nullptr;
    void *end = nullptr;
    if (max_required_heap > static_cast<uint64_t>(INT32_MAX) - padding ||
        !allocator.reserve_deferred_heap(static_cast<int32_t>(padding + max_required_heap), &base, &end)) {
        LOG_ERROR("host-orch probe: could not reserve %" PRIu64 " bytes for Graph packed outputs", max_required_heap);
        return false;
    }
    for (TaskDescriptor *task : graph_tasks) {
        task->packed_buffer_base = static_cast<char *>(base) + padding;
        task->packed_buffer_end = end;
    }
    return true;
}

struct HeapProbeEntryPoints {
    void (*entry)(const ChipTaskArgs &){nullptr};
    void (*bind)(OrchContext *){nullptr};
    void (*finish)(){nullptr};
};

struct HeapProbeArchConfig {
    int32_t total_cluster_count{0};
    int32_t total_aiv_count{0};
    bool require_device_signature{false};
    bool require_entry_finish{false};
    bool separate_graph_execution_storage{false};
    bool (*graph_storage_bytes_fn)(const Graph &, uint64_t *){nullptr};
    bool retain_graph_config_id{false};
    bool calendar_supported{false};
    CalendarCostProfile *calendar_costs{nullptr};
    bool use_bind_plan_options{false};
    bool enable_indirect_tasks{false};
    void (*customize_ops)(OrchOps &){nullptr};
    uint64_t (*required_heap_align_fn)(uint64_t){nullptr};
    void (*log_fatal_fn)(int32_t orch_error, int32_t status, bool application_fatal){nullptr};
};

inline HeapProbeArchConfig make_calendar_graph_probe_config(
    CalendarCostProfile *calendar_costs, bool (*graph_storage_bytes_fn)(const Graph &, uint64_t *),
    void (*bind_calendar_ops)(OrchOps &), void (*log_fatal_fn)(int32_t, int32_t, bool), bool calendar_supported
) {
    HeapProbeArchConfig cfg{};
    cfg.calendar_costs = calendar_costs;
    cfg.require_entry_finish = true;
    cfg.separate_graph_execution_storage = true;
    cfg.graph_storage_bytes_fn = graph_storage_bytes_fn;
    cfg.retain_graph_config_id = true;
    cfg.calendar_supported = calendar_supported;
    cfg.enable_indirect_tasks = true;
    cfg.customize_ops = bind_calendar_ops;
    cfg.log_fatal_fn = log_fatal_fn;
    return cfg;
}

inline int probe_callable_heap_common(
    uint64_t callable_content_hash, const ChipStorageTaskArgs *orch_args, const HeapProbeEntryPoints &entry_points,
    const ArgDirection *signature, int sig_count, uint64_t task_capacity, uint64_t configured_heap_capacity,
    const HeapProbeArchConfig &cfg, SimplerHeapProbeReport *out
) {
    if (orch_args == nullptr || out == nullptr) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (entry_points.entry == nullptr || entry_points.bind == nullptr ||
        (cfg.require_entry_finish && entry_points.finish == nullptr)) {
        LOG_ERROR("host-orch probe: orchestration entry points were not resolved");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    ChipStorageTaskArgs device_args;
    HostTensorAccessor tensor_access;
    ProbeScratchStorage scratch;
    RAIIScopeGuard close_tensor_access([&tensor_access]() {
        tensor_access.close();
    });
    const int arg_rc = prepare_probe_device_args(
        *orch_args, signature, sig_count, device_args, tensor_access, scratch, cfg.require_device_signature
    );
    if (arg_rc != 0) return arg_rc;

    const uint64_t sm_size = SharedMemoryHandle::calculate_size(task_capacity);
    const sm_layout::SegmentOffsets sm_segs = sm_layout::segment_offsets(task_capacity);
    const size_t alloc_bytes = static_cast<size_t>(CHIP_ALIGN_UP(sm_size, CHIP_ALIGN_SIZE));
    void *raw_sm = nullptr;
    if (posix_memalign(&raw_sm, CHIP_ALIGN_SIZE, alloc_bytes == 0 ? CHIP_ALIGN_SIZE : alloc_bytes) != 0 ||
        raw_sm == nullptr) {
        LOG_ERROR("host-orch probe: failed to allocate %" PRIu64 "-byte host SM mirror", sm_size);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    struct FreeDeleter {
        void operator()(void *ptr) const noexcept { std::free(ptr); }
    };
    std::unique_ptr<void, FreeDeleter> host_sm(raw_sm);
    std::memset(host_sm.get(), 0, sm_segs.storage);

    OrchestratorState orchestrator{};
    if (!orchestrator.init(
            host_sm.get(), reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, task_capacity
        )) {
        LOG_ERROR("host-orch probe: orchestrator init against host SM failed");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    SharedMemoryHandle host_sm_handle;
    if (!host_sm_handle.init(host_sm.get(), sm_size, task_capacity)) {
        LOG_ERROR("host-orch probe: host SM init failed");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    GraphImageArena graph_image_arena{};
    graph_image_arena.object_prefix_bytes = sizeof(GraphImageHeader);
    graph_image_arena.object_align = GRAPH_IMAGE_OBJECT_ALIGN;
    GraphHostStatePtr graph_state = make_graph_host_state(graph_image_arena);
    if (!graph_state) {
        LOG_ERROR("host-orch probe: failed to allocate Graph host state");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (cfg.separate_graph_execution_storage) {
        graph_state->separate_execution_storage = true;
        graph_state->execution_storage_bytes = cfg.graph_storage_bytes_fn;
    }
    orchestrator.graph_host_state = graph_state.get();
    RAIIScopeGuard unbind_graph([&orchestrator]() {
        orchestrator.graph_host_state = nullptr;
    });

    std::optional<uint64_t> outer_calendar_hash;
    OrchContext orch_ctx{};
    orch_ctx.orchestrator = &orchestrator;
    if (cfg.retain_graph_config_id) {
        orch_ctx.retain_graph_config_id = true;
        orch_ctx.callable_content_hash = callable_content_hash;
        orch_ctx.outer_calendar_hash = &outer_calendar_hash;
        orch_ctx.calendar_costs = cfg.calendar_costs;
    }
    orchestrator.calendar_supported = cfg.calendar_supported;
    orchestrator.suppress_diagnostics = true;
    orch_bind_ops(&orch_ctx);
    OrchOps probe_ops = *orch_ctx.ops;
    probe_ops.record_orch_phase = nullptr;
    if (cfg.enable_indirect_tasks) {
        probe_ops.submit_indirect_task = [](OrchContext *ctx, const MixedKernels &kernels, const CoreTaskArgs &args,
                                            const IndirectTensorInput *inputs, uint32_t count) {
            return ctx->orchestrator->submit_task(kernels, args, inputs, count);
        };
    }
    if (cfg.customize_ops != nullptr) {
        cfg.customize_ops(probe_ops);
    }
    orch_ctx.ops = &probe_ops;
    orchestrator.total_cluster_count = cfg.total_cluster_count;
    orchestrator.total_aiv_count = cfg.total_aiv_count;

    orch_ctx.tensor_access = &tensor_access;
    entry_points.bind(&orch_ctx);
    RAIIScopeGuard orch_finish([entry_points]() {
        if (entry_points.finish != nullptr) entry_points.finish();
        entry_points.bind(nullptr);
    });

    auto entry_args = std::make_unique<EntryArgsStorage>(device_args);
    ChipTaskArgs orch_chip_args;
    orch_chip_args.create_from_entry_storage(*entry_args);
    {
        RAIIScopeGuard recorder_completion([&orch_ctx]() {
            orch_ctx.ops->graph_record_wait(&orch_ctx);
        });
        rt_scope_begin(&orch_ctx);
        entry_points.entry(orch_chip_args);
        rt_scope_end(&orch_ctx);
    }
    rt_orchestration_done(&orch_ctx);

    if (orchestrator.is_fatal()) {
        const int32_t orch_error = orchestrator.fatal_code.load(std::memory_order_acquire);
        const int32_t status = runtime_status_from_error_code(orch_error);
        if (cfg.log_fatal_fn != nullptr) {
            cfg.log_fatal_fn(orch_error, status, orchestrator.application_fatal);
        }
        // Keep the reserved host-ABI error band unambiguous so an application
        // rt_report_fatal code (e.g. 1001/1003/1004) cannot be misclassified
        // as UNSUPPORTED, INVALID_STATE, or INVALID_ARGUMENT by probe callers.
        if (status == 0 || (status <= PTO_RUNTIME_ERR_BASE && status >= SIMPLER_NATIVE_RUN_CANCELLED)) {
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        return status;
    }

    const int32_t total_tasks = orchestrator.task_allocator.active_count();
    if (total_tasks < 0 || static_cast<uint64_t>(total_tasks) > task_capacity) {
        LOG_ERROR("host-orch probe: total_tasks %d out of range [0, %" PRIu64 "]", total_tasks, task_capacity);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    const bool graphs_ok = cfg.separate_graph_execution_storage ?
                               bind_separate_recorded_graphs_for_heap_probe(
                                   *graph_state, total_tasks, orchestrator.task_allocator, cfg.graph_storage_bytes_fn
                               ) :
                               validate_inline_recorded_graphs_for_heap_probe(*graph_state);
    if (!graphs_ok) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    auto align_required = [&](uint64_t bytes) -> uint64_t {
        if (cfg.required_heap_align_fn != nullptr) return cfg.required_heap_align_fn(bytes);
        return CHIP_ALIGN_UP(std::max<uint64_t>(bytes, uint64_t{CHIP_ALIGN_SIZE}), DeviceArena::kDefaultBaseAlign);
    };

    HeapPlanOptions plan_options{};
    if (cfg.use_bind_plan_options) {
        const uint64_t raw_required_bytes = align_required(orchestrator.task_allocator.heap_used_bytes());
        // Pass device_capacity=0 so pre-sizing always explores the full reuse budget
        // to find the smallest achievable heap, even when the startup default is large.
        plan_options = HeapPlanOptions::for_bind(raw_required_bytes, 0);
    } else {
        plan_options.respect_early_dispatch = false;
    }
    // Keep probes side-effect free with respect to the process-global placement cache LRU.
    plan_options.use_placement_cache = false;

    HeapPlanStats heap_stats{};
    if (!plan_and_rewrite_host_heap(orchestrator, total_tasks, plan_options, &heap_stats)) {
        LOG_ERROR("host-orch probe: failed to plan the tensor heap");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    SimplerHeapProbeReport report{};
    report.schema = HEAP_PROBE_REPORT_SCHEMA;
    report.fell_back_to_raw = heap_stats.fell_back_to_raw ? 1u : 0u;
    report.total_tasks = total_tasks;
    report.reserved = 0;
    report.raw_heap_bytes = heap_stats.raw_heap_bytes;
    report.planned_heap_bytes = heap_stats.planned_heap_bytes;
    report.required_heap_bytes = align_required(heap_stats.planned_heap_bytes);
    report.configured_heap_bytes = configured_heap_capacity;
    report.committed_heap_bytes = 0;
    *out = report;
    return 0;
}

template <typename EntryPointsT, typename LayoutT>
inline int probe_callable_heap_with_layout(
    int32_t worker_count, int32_t cores_per_blockdim, uint64_t callable_content_hash,
    const ChipStorageTaskArgs *orch_args, const void *host_orch_func_ptr, const ArgDirection *signature, int sig_count,
    const LayoutT *worker_layout, int32_t aic_cores_per_blockdim, int32_t aiv_cores_per_blockdim,
    HeapProbeArchConfig cfg, SimplerHeapProbeReport *out
) {
    if (worker_layout == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (host_orch_func_ptr == nullptr) {
        LOG_ERROR("host-orch probe: orchestration entry points were not resolved");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (cores_per_blockdim < 1) return PTO_RUNTIME_ERR_INTERNAL;
    const int32_t block_dim = worker_count / cores_per_blockdim;
    if (block_dim < 1) {
        LOG_ERROR("host-orch probe: worker_count %d yields no clusters", worker_count);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    const auto *ep = static_cast<const EntryPointsT *>(host_orch_func_ptr);
    const HeapProbeEntryPoints probe_ep{ep->entry, ep->bind, ep->finish};
    cfg.total_cluster_count = block_dim * aic_cores_per_blockdim;
    cfg.total_aiv_count = block_dim * aiv_cores_per_blockdim;
    return probe_callable_heap_common(
        callable_content_hash, orch_args, probe_ep, signature, sig_count, worker_layout->task_capacity,
        worker_layout->heap_capacity, cfg, out
    );
}

}  // namespace simpler::hbg
