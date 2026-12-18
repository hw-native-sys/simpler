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

/**
 * host_build_graph orchestration ops table
 *
 * The runtime entries the orchestration .so reaches through RuntimeContext::ops,
 * and the table itself. host_build_graph orchestrates on the host, so the AICPU
 * target compiles none of this and no device code reads the ops field.
 */

#include "host_build_graph/host/host_phase_trace.h"
#include "host_build_graph/runtime_core.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>

#include "common/unified_log.h"
#include "host_build_graph/host/graph_submit.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/orch_ops.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host_build_graph/task_id.h"

// =============================================================================
// Orchestration Ops Table (function-pointer dispatch for orchestration .so)
// =============================================================================

static TaskOutputTensors
submit_task_impl(OrchContext *ctx, const MixedKernels &mixed_kernels, const CoreTaskArgs &args) {
    return ctx->orchestrator->submit_task(mixed_kernels, args);
}

static TaskOutputTensors alloc_tensors_impl(OrchContext *ctx, const CoreTaskArgs &args) {
    return ctx->orchestrator->alloc_tensors(args);
}

static TaskOutputTensors submit_dummy_task_impl(OrchContext *ctx, const CoreTaskArgs &args) {
    return ctx->orchestrator->submit_dummy_task(args);
}

static GraphScopeResult graph_begin_impl(
    OrchContext *ctx, uint64_t graph_key, const GraphTaskArgs &args,
    const std::optional<simpler::hbg::GraphCalendarHint> &calendar_hint
) {
    if (ctx == nullptr) return GraphScopeResult{};
    return ctx->orchestrator->graph_begin(graph_key, args, calendar_hint);
}

static bool graph_prepare_impl(OrchContext *ctx, void *recording_handle, const GraphTaskArgs &args) {
    return ctx != nullptr && ctx->orchestrator->graph_prepare(recording_handle, args);
}

static void graph_abort_impl(OrchContext *ctx, void *recording_handle) {
    if (ctx != nullptr) ctx->orchestrator->graph_abort(recording_handle);
}

static bool graph_end_impl(OrchContext *ctx) { return ctx != nullptr && ctx->orchestrator->graph_end(); }

// The orchestration .so's phases arrive already bracketed, so this only forwards them
// to the same pool the runtime's own records go to. Defined only at SIMPLER_DFX=1: the
// slot stays in the struct either way, but a definition the table does not reference is
// an unused-function error on the AICPU build.
#if SIMPLER_DFX
static void record_orch_phase_impl(uint32_t kind, uint64_t start_ns, uint64_t end_ns, uint64_t detail) {
    host_phase_record(start_ns, end_ns, kind, detail, 0);
}
#endif

static void graph_commit_impl(OrchContext *ctx) {
    if (ctx != nullptr) ctx->orchestrator->graph_commit();
}

void rt_scope_begin(OrchContext *ctx, ScopeMode mode) { ctx->orchestrator->begin_scope(mode); }

void rt_scope_end(OrchContext *ctx) { ctx->orchestrator->end_scope(); }

void rt_orchestration_done(OrchContext *ctx) {
    // Host orchestration calls this runtime entry directly rather than the
    // orchestration-SO wrapper. Commit here as well so an all-Graph entry has a
    // final synchronization point for its asynchronous recording and deferred
    // outer shells even when no later non-Graph task forced an earlier commit.
    ctx->orchestrator->graph_commit();
    ctx->orchestrator->mark_done();
}

static bool is_fatal_impl(OrchContext *ctx) { return ctx->orchestrator->is_fatal(); }

void rt_report_fatal(OrchContext *ctx, int32_t error_code, const char *func, const char *fmt, ...) {
    va_list args;
    va_start(args, fmt);
    if (fmt == nullptr || fmt[0] == '\0') {
        ctx->orchestrator->report_fatal(error_code, func, nullptr);
    } else {
        char message[1024];
        vsnprintf(message, sizeof(message), fmt, args);
        ctx->orchestrator->report_fatal(error_code, func, "%s", message);
    }
    va_end(args);
}

static bool require_host_tensor(OrchContext *ctx, const simpler::hbg::Tensor &tensor, const char *caller) {
    if (tensor.address_space == AddressSpace::HOST && !tensor.owner_task_id.is_valid()) return true;
    ctx->orchestrator->report_fatal(
        SIMPLER_ERROR_INVALID_ARGS, caller,
        "host tensor access requires an explicit HOST/NONE argument; DEVICE values need an explicit copy before submit"
    );
    return false;
}

uint64_t
get_tensor_data(OrchContext *ctx, const simpler::hbg::Tensor &tensor, uint32_t ndims, const uint32_t indices[]) {
    // A refused access cannot replace an earlier orchestration failure.
    if (ctx->orchestrator->is_fatal()) {
        return 0;
    }
    if (tensor.buffer.addr == 0) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "get_tensor_data requires a nonempty allocated HOST view"
        );
        return 0;
    }

    if (!require_host_tensor(ctx, tensor, __FUNCTION__)) {
        return 0;
    }

    uint64_t flat_offset = tensor.compute_flat_offset(indices, ndims);
    uint64_t elem_size = get_element_size(tensor.dtype);
    uint64_t elem_addr = tensor.buffer.addr + flat_offset * elem_size;
    uint64_t result = 0;
    if (!host_tensor_read(ctx->tensor_access, elem_addr, &result, elem_size)) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__,
            "HOST argument read is outside the bound view or violates its declared direction"
        );
        return 0;
    }
    return result;
}

void set_tensor_data(
    OrchContext *ctx, const simpler::hbg::Tensor &tensor, uint32_t ndims, const uint32_t indices[], uint64_t value
) {
    // Preserve the first orchestration failure.
    if (ctx->orchestrator->is_fatal()) {
        return;
    }
    if (tensor.buffer.addr == 0) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__, "set_tensor_data requires a nonempty allocated HOST view"
        );
        return;
    }

    if (!require_host_tensor(ctx, tensor, __FUNCTION__)) {
        return;
    }

    uint64_t flat_offset = tensor.compute_flat_offset(indices, ndims);
    uint64_t elem_size = get_element_size(tensor.dtype);
    uint64_t elem_addr = tensor.buffer.addr + flat_offset * elem_size;
    if (!host_tensor_write(ctx->tensor_access, elem_addr, &value, elem_size)) {
        ctx->orchestrator->report_fatal(
            SIMPLER_ERROR_INVALID_ARGS, __FUNCTION__,
            "HOST argument write is outside the bound view or violates its declared direction"
        );
        return;
    }
}

static int32_t available_cluster_count_impl(OrchContext *ctx) { return ctx->orchestrator->total_cluster_count; }
static int32_t available_aiv_count_impl(OrchContext *ctx) { return ctx->orchestrator->total_aiv_count; }

static const OrchOps s_orch_ops = {
    .submit_task = submit_task_impl,
    .scope_begin = rt_scope_begin,
    .scope_end = rt_scope_end,
    .orchestration_done = rt_orchestration_done,
    .is_fatal = is_fatal_impl,
    .report_fatal = rt_report_fatal,
    .log_error = unified_log_error,
    .log_warn = unified_log_warn,
    .log_timing = unified_log_timing,
    .log_info = unified_log_info,
    .log_debug = unified_log_debug,
    .get_tensor_data = get_tensor_data,
    .set_tensor_data = set_tensor_data,
    .alloc_tensors = alloc_tensors_impl,
    .submit_dummy_task = submit_dummy_task_impl,
    .available_cluster_count = available_cluster_count_impl,
    .available_aiv_count = available_aiv_count_impl,
    .graph_begin = graph_begin_impl,
    .graph_prepare = graph_prepare_impl,
    .graph_abort = graph_abort_impl,
    .graph_end = graph_end_impl,
    .graph_commit = graph_commit_impl,
#if SIMPLER_DFX
    .record_orch_phase = record_orch_phase_impl,
#else
    .record_orch_phase = nullptr,
#endif
    .graph_record_start = graph_record_start_impl,
    .graph_record_wait = graph_record_wait_impl,
    .retain_graph_config_id =
        [](OrchContext *ctx) {
            return ctx->retain_graph_config_id;
        },
    .set_task_cluster_pin =
        [](OrchContext *ctx, int64_t task_id, uint16_t cluster_base) {
            if (ctx == nullptr || ctx->orchestrator == nullptr || ctx->orchestrator->is_fatal()) return;
            if (active_graph_recording(ctx->orchestrator) != nullptr) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_pin",
                    "cluster pinning is not supported inside a Graph recording"
                );
                return;
            }
            if (!ctx->orchestrator->supports_cluster_affinity) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_pin",
                    "cluster pinning is not supported on this backend"
                );
                return;
            }
            if (task_id < 0 || task_id > INT32_MAX) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_pin", "invalid task_id=%" PRId64, task_id
                );
                return;
            }
            auto &aff = ctx->orchestrator->cluster_affinities;
            const auto tid = static_cast<int32_t>(task_id);
            if (!aff.empty() && aff.back().task_id == tid) {
                aff.back().fixed_cluster = true;
                aff.back().cluster_base = cluster_base;
                return;
            }
            for (auto &entry : aff) {
                if (entry.task_id == tid) {
                    entry.fixed_cluster = true;
                    entry.cluster_base = cluster_base;
                    return;
                }
            }
            TaskClusterAffinity entry{};
            entry.task_id = tid;
            entry.cluster_base = cluster_base;
            entry.fixed_cluster = true;
            aff.push_back(entry);
        },
    .set_task_cluster_lease =
        [](OrchContext *ctx, int64_t consumer_task_id, int64_t producer_task_id, uint8_t space_mask) {
            if (ctx == nullptr || ctx->orchestrator == nullptr || ctx->orchestrator->is_fatal()) return;
            if (active_graph_recording(ctx->orchestrator) != nullptr) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_lease",
                    "cluster leases are not supported inside a Graph recording"
                );
                return;
            }
            if (!ctx->orchestrator->supports_cluster_affinity) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_lease",
                    "cluster leases are not supported on this backend"
                );
                return;
            }
            if (consumer_task_id < 0 || consumer_task_id > INT32_MAX || producer_task_id < 0 ||
                producer_task_id >= consumer_task_id ||
                (space_mask & (SIMPLER_CLUSTER_LEASE_L1 | SIMPLER_CLUSTER_LEASE_UB)) == 0 ||
                (space_mask & ~SIMPLER_CLUSTER_LEASE_MASK_VALID) != 0) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_lease",
                    "invalid lease consumer=%" PRId64 " producer=%" PRId64 " mask=0x%x", consumer_task_id,
                    producer_task_id, static_cast<unsigned>(space_mask)
                );
                return;
            }
            auto &aff = ctx->orchestrator->cluster_affinities;
            const auto cid = static_cast<int32_t>(consumer_task_id);
            const auto pid = static_cast<int32_t>(producer_task_id);
            const auto update_lease = [&](TaskClusterAffinity &entry) {
                if (entry.lease_producer >= 0 && entry.lease_producer != pid) {
                    ctx->orchestrator->report_fatal(
                        SIMPLER_ERROR_INVALID_ARGS, "rt_set_task_cluster_lease",
                        "conflicting lease producers for task %d (%d vs %d)", cid, entry.lease_producer, pid
                    );
                    return;
                }
                entry.lease_producer = pid;
                entry.lease_space_mask |= space_mask;
            };
            if (!aff.empty() && aff.back().task_id == cid) {
                update_lease(aff.back());
                return;
            }
            for (auto &entry : aff) {
                if (entry.task_id == cid) {
                    update_lease(entry);
                    return;
                }
            }
            TaskClusterAffinity entry{};
            entry.task_id = cid;
            entry.lease_producer = pid;
            entry.lease_space_mask = space_mask;
            aff.push_back(entry);
        },
    .register_direct_run_chain =
        [](OrchContext *ctx, uint32_t entry_func_id, uint16_t role, uint32_t run_flags, const int64_t *task_ids,
           uint16_t count) {
            if (ctx == nullptr || ctx->orchestrator == nullptr || ctx->orchestrator->is_fatal()) return;
            if (active_graph_recording(ctx->orchestrator) != nullptr) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_register_direct_run_chain",
                    "DirectRun chain registration is not supported inside a Graph recording"
                );
                return;
            }
            if (!ctx->orchestrator->supports_cluster_affinity) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_register_direct_run_chain",
                    "DirectRun chain registration is not supported on this backend"
                );
                return;
            }
            if (task_ids == nullptr || count < 2) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_register_direct_run_chain", "invalid chain task list (count=%u)",
                    static_cast<unsigned>(count)
                );
                return;
            }
            DirectRunChainRegistration reg{};
            reg.entry_func_id = entry_func_id;
            reg.role = role;
            reg.run_flags = run_flags;
            reg.task_ids.reserve(count);
            for (uint16_t i = 0; i < count; ++i) {
                if (task_ids[i] < 0 || task_ids[i] > INT32_MAX) {
                    ctx->orchestrator->report_fatal(
                        SIMPLER_ERROR_INVALID_ARGS, "rt_register_direct_run_chain", "invalid task_id=%" PRId64,
                        task_ids[i]
                    );
                    return;
                }
                reg.task_ids.push_back(static_cast<int32_t>(task_ids[i]));
            }
            ctx->orchestrator->direct_run_chains.push_back(std::move(reg));
        },
    .set_direct_run_role_shape_v1 =
        [](OrchContext *ctx, uint32_t entry_func_id, uint32_t role_program, const char *json, uint32_t bytes) {
            if (ctx == nullptr || ctx->orchestrator == nullptr || ctx->orchestrator->is_fatal()) return;
            if (active_graph_recording(ctx->orchestrator) != nullptr) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_direct_run_role_shape_v1",
                    "DirectRun role shape registration is not supported inside a Graph recording"
                );
                return;
            }
            if (!ctx->orchestrator->supports_cluster_affinity) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_direct_run_role_shape_v1",
                    "DirectRun role shape registration is not supported on this backend"
                );
                return;
            }
            if (json == nullptr || bytes == 0 || bytes > (1U << 20)) {
                ctx->orchestrator->report_fatal(
                    SIMPLER_ERROR_INVALID_ARGS, "rt_set_direct_run_role_shape_v1",
                    "invalid role shape JSON payload (bytes=%u)", bytes
                );
                return;
            }
            DirectRunRoleShapeV1 shape{};
            shape.entry_func_id = entry_func_id;
            shape.role_program = role_program;
            shape.json.assign(json, bytes);
            ctx->orchestrator->direct_run_role_shapes.push_back(std::move(shape));
        },
};

// =============================================================================
// Runtime Lifecycle
// =============================================================================
//
// Layout / init_data / wire / destroy live in
// host_build_graph/shared/runtime_init.cpp so the host build can pre-populate the
// prebuilt arena image. Binding the ops table is host-only: the bind installs it
// for the orchestration .so and clears the field again before the RuntimeContext
// travels, so the device never receives a host address here.

void orch_bind_ops(OrchContext *ctx) { ctx->ops = &s_orch_ops; }

void runtime_set_mode(RuntimeContext *runtime, RuntimeMode mode) {
    if (runtime) {
        runtime->mode = mode;
    }
}
