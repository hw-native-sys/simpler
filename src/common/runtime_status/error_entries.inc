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

// Generated from catalogue.json by tests/lint/runtime_error_catalogue.py.
{SIMPLER_ERROR_FLOW_CONTROL_DEADLOCK, SIMPLER_SHORT_FLOW_CONTROL_DEADLOCK, "FLOW_CONTROL_DEADLOCK",
    "the task allocator could not admit another task because the task table had no available slot",
    "raise runtime_env.ring_task_window or shrink the graph; in a reclaiming runtime also check for nested submission or a stalled consumer"},
#if SIMPLER_ERROR_READY_QUEUE_BUDGET != SIMPLER_ERROR_READY_QUEUE_OVERFLOW
{SIMPLER_ERROR_READY_QUEUE_BUDGET, 0, "READY_QUEUE_BUDGET",
    "a ready queue needs more entries than the host bind limit",
    "check the queue populations in the host bind log and reduce the tasks routed to the full queue"},
#endif
{SIMPLER_ERROR_SUBMIT_CAPACITY_EXCEEDED, SIMPLER_SHORT_SUBMIT_CAPACITY_EXCEEDED, "SUBMIT_CAPACITY_EXCEEDED",
    "a submission needed more of a fixed capacity than the run has: task slots, heap bytes, the compact argument pools, or the Graph cache",
    "read the preceding line for which capacity ran out. Task slots are a run-time knob: raise runtime_env.ring_task_window. The Graph cache is not -- MAX_RECORDED_GRAPHS_PER_RUN is a compile-time constant (currently 16), so raising it means rebuilding the runtime; the preceding line lists the keys already held, and near-identical keys mean a Config field is varying when it should be fixed. Otherwise shrink the submitted boundary or its sub-task outputs"},
{SIMPLER_ERROR_REQUIRE_SYNC_START_INVALID, SIMPLER_SHORT_REQUIRE_SYNC_START_INVALID, "REQUIRE_SYNC_START_INVALID",
    "require_sync_start() asked for more blocks than the target core type physically has, which can never be satisfied",
    "lower the task's block_num to at most the physical core count of the target core type (total AIV count, or total cluster count for MIX/AIC), or drop the sync-start request"},
{SIMPLER_ERROR_SCOPE_DEADLOCK, SIMPLER_SHORT_SCOPE_DEADLOCK, "SCOPE_DEADLOCK",
    "tasks submitted in one scope reached the ring task-window cap; their fanout references are only released at scope_end, so no slot can be reclaimed",
    "raise runtime_env.ring_task_window or split the scope so slots are reclaimed sooner; enable CallConfig.enable_scope_stats to see which scope peaked"},
{SIMPLER_ERROR_SCOPE_TASKS_OVERFLOW, SIMPLER_SHORT_SCOPE_TASKS_OVERFLOW, "SCOPE_TASKS_OVERFLOW",
    "the scope task-record buffer saturated (runtime-internal; the rings normally fill first and latch SCOPE_DEADLOCK or FLOW_CONTROL_DEADLOCK)",
    "not expected in normal operation -- keep the device log and report it to the runtime maintainers; tuning the ring capacities will not help"},
{SIMPLER_ERROR_HEAP_RING_DEADLOCK, SIMPLER_SHORT_HEAP_RING_DEADLOCK, "HEAP_RING_DEADLOCK",
    "the task allocator could not reserve the heap bytes required for another task",
    "shrink per-task args / intermediate tensors; in a reclaiming runtime raise runtime_env.ring_heap"},
{SIMPLER_ERROR_FANIN_CAPACITY_EXCEEDED, SIMPLER_SHORT_FANIN_CAPACITY_EXCEEDED, "FANIN_CAPACITY_EXCEEDED",
    "a task's producer dependencies exceeded the runtime's available fanin representation capacity",
    "follow the preceding resource diagnostic: HBG has no spill pool, so reduce fanin to CHIP_MAX_FANIN or less; for a reclaiming runtime raise runtime_env.ring_dep_pool or cut fanin"},
{SIMPLER_ERROR_TENSORMAP_OVERFLOW, SIMPLER_SHORT_TENSORMAP_OVERFLOW, "TENSORMAP_OVERFLOW",
    "the tensormap could not reserve the entries required to register another task's outputs",
    "follow the preceding resource diagnostic: in HBG increase CHIP_TENSORMAP_POOL_SIZE or shrink the graph; in a reclaiming runtime also inspect entry-reclaim progress"},
{SIMPLER_ERROR_INVALID_ARGS, SIMPLER_SHORT_INVALID_ARGS, "INVALID_ARGS",
    "an orchestration API rejected its arguments (bad alloc_tensors info, illegal nested scope, unknown task id in set_dependencies or in a get/set_tensor_data dependency, or an CoreTaskArgs carrying an error flag)",
    "an orchestration bug, not a capacity problem -- resizing the rings will not help; recheck the arguments of the orchestration API calls listed above"},
{SIMPLER_ERROR_TENSOR_WAIT_TIMEOUT, SIMPLER_SHORT_TENSOR_WAIT_TIMEOUT, "TENSOR_WAIT_TIMEOUT",
    "waiting for tensor data timed out: the producing task never completed, or a consumer never released its fanout reference",
    "find the producing kernel and check it for a hang (see SCHEDULER_TIMEOUT sub_class S1); verify the consumer declares the dependency and exits; to tell a slow kernel apart from a stuck one, raise PLATFORM_{ONBOARD,SIM}_TENSOR_DATA_WAIT_TIMEOUT_MS in src/<arch>/platform/include/common/platform_config.h and rebuild (compile-time constant, no runtime knob)"},
{SIMPLER_ERROR_EXPLICIT_ORCH_FATAL, SIMPLER_SHORT_EXPLICIT_ORCH_FATAL, "EXPLICIT_ORCH_FATAL",
    "the orchestration code called rt_report_fatal() itself; every later orchestration API call short-circuits to a no-op",
    "self-inflicted -- follow the message passed to the rt_report_fatal() call site"},
#if SIMPLER_ERROR_READY_QUEUE_BUDGET != SIMPLER_ERROR_READY_QUEUE_OVERFLOW
{SIMPLER_ERROR_READY_QUEUE_OVERFLOW, 0, "READY_QUEUE_OVERFLOW",
    "the device scheduler found no free slot while enqueuing a task",
    "check which device queue rejected the task in the scheduler enqueue log"},
#endif
{SIMPLER_ERROR_SCHEDULER_TIMEOUT, SIMPLER_SHORT_SCHEDULER_TIMEOUT, "SCHEDULER_TIMEOUT",
    "the scheduler saw no forward progress within its timeout; the sub_class= line below carries the device-classified reason and locators",
    "read the sub_class= line below first, then follow the S1-S5 table in the doc; raise SIMPLER_SCHEDULER_TIMEOUT_MS to tell a true deadlock apart from a merely slow kernel"},
{SIMPLER_ERROR_KERNEL_INVALID_OUTPUT, SIMPLER_SHORT_KERNEL_INVALID_OUTPUT, "KERNEL_INVALID_OUTPUT",
    "an AICore kernel rejected its output before publishing it",
    "inspect the Kernel validation diagnostic for task, function and block, then check the reporting kernel and its input data"},
{SIMPLER_ERROR_KERNEL_INDEX_OUT_OF_RANGE, SIMPLER_SHORT_KERNEL_INDEX_OUT_OF_RANGE, "KERNEL_INDEX_OUT_OF_RANGE",
    "an AICore kernel rejected an index outside its valid range",
    "inspect the Kernel validation diagnostic for task, function and block, then check the reporting kernel and its input data"},
{SIMPLER_ERROR_KERNEL_NON_FINITE_VALUE, SIMPLER_SHORT_KERNEL_NON_FINITE_VALUE, "KERNEL_NON_FINITE_VALUE",
    "an AICore kernel rejected a non-finite value",
    "inspect the Kernel validation diagnostic for task, function and block, then check the reporting kernel and its input data"},
{SIMPLER_ERROR_ASYNC_COMPLETION_INVALID, SIMPLER_SHORT_ASYNC_COMPLETION_INVALID, "ASYNC_COMPLETION_INVALID",
    "an async completion condition is malformed (bad completion_type, null counter address, or an invalid SDMA event record)",
    "recheck the register_completion_condition() arguments in the kernel, in particular the completion type and the counter address"},
{SIMPLER_ERROR_ASYNC_WAIT_OVERFLOW, SIMPLER_SHORT_ASYNC_WAIT_OVERFLOW, "ASYNC_WAIT_OVERFLOW",
    "the async wait list filled up: in-flight async completions exceeded the per-task cap",
    "cut the number of in-flight async completions per task, and confirm the consumer side actually polls and retires them"},
{SIMPLER_ERROR_ASYNC_REGISTRATION_FAILED, SIMPLER_SHORT_ASYNC_REGISTRATION_FAILED, "ASYNC_REGISTRATION_FAILED",
    "the scheduler received an async completion message of an illegal kind (runtime-internal; ASYNC_WAIT_OVERFLOW normally intercepts this first)",
    "not expected in normal operation -- keep the device log and report it to the runtime maintainers; tuning the ring capacities will not help"},
#ifdef SIMPLER_ERROR_TMR_INSTANCE_CREATE_FAILED
{SIMPLER_ERROR_TMR_INSTANCE_CREATE_FAILED, 0, "TMR_INSTANCE_CREATE_FAILED",
    "the A2/A3 TMR instance could not be constructed in its device allocation",
    "check the worker arena addresses, alignment and capacity before retrying initialization"},
#endif
#ifdef SIMPLER_ERROR_TMR_INSTANCE_RESET_FAILED
{SIMPLER_ERROR_TMR_INSTANCE_RESET_FAILED, 0, "TMR_INSTANCE_RESET_FAILED",
    "the A2/A3 TMR instance could not be reset for this run",
    "check the reused arena and shared memory bindings before dispatching more work"},
#endif
#ifdef SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED
{SIMPLER_ERROR_TMR_AICORE_HANDSHAKE_FAILED, 0, "TMR_AICORE_HANDSHAKE_FAILED",
    "an AICore reported an invalid startup identity during handshake on A2/A3 TMR",
    "inspect the device log for the failing core and physical_core_id; on decoupled runs without a handshake barrier, earlier tasks may already have executed before teardown"},
#endif
{SIMPLER_ERROR_PEER_RUN_FAILED, SIMPLER_SHORT_PEER_RUN_FAILED, "PEER_RUN_FAILED",
    "this run was cancelled because a peer failed",
    "inspect the originating rank's first failure before retrying the group"},
{SIMPLER_SHORT_READY_QUEUE_OVERFLOW, 0, "READY_QUEUE_OVERFLOW",
    "the graph requires more ready queue capacity than allowed at bind time, or a scheduler enqueue found no free slot",
    "for a host bind failure, inspect the queue population against its capacity limit; for a device enqueue failure, keep the scheduler queue and task diagnostics"},
