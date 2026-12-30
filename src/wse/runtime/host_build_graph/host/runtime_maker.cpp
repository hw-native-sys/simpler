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
// WSE HBG prepares a Host graph, publishes its Core calendar image, then launches execution.
// Registration owns code. Each bind owns the bound arguments and graph state.
// Result delivery and resource release are separate lifecycle operations.

#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <sys/resource.h>

#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cctype>
#include <cstring>
#include <limits>
#include <map>
#include <set>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <unordered_map>
#include <vector>

#include "assert_compat.h"
#include "launch.h"
#include "dso.h"
#include "host_build_graph/runtime_status.h"
#include "host_build_graph/host/dep_gen_host_graph.h"
#include "native_graph_plan.h"
#include "calendar_plan.h"
#include "scheduler/scheduler_graph.h"
#include "scheduler/scheduler_types.h"
#include "host_build_graph/host/host_tensor_access.h"
#include "host_build_graph/host/retained_prepare_plan.h"
#include "host_build_graph/host/graph_host_state.h"
#include "host_build_graph/host/host_phase_trace.h"
#include "host_build_graph/host/orchestrator.h"
#include "host_build_graph/host/orch_ops.h"
#include "submission.h"
#include "host_build_graph/host/graph_recorder_pool.h"
#include "host_build_graph/runtime_core.h"
#include "host_build_graph/shared_memory.h"
#include "host_build_graph/host/worker_capacity.h"
#include "host_build_graph/types.h"
#include "host_build_graph/runtime.h"
#include "../../../../common/runtime_status/error_log.h"
#include "../../../../common/task_interface/call_config.h"
#include "../../../../common/worker/runtime_c_api.h"
#include "callable.h"
#include "common/chip_swimlane_profiling.h"
#include "common/host_log_binding.h"
#include "common/host_phase_kind.h"
#include "common/platform_config.h"
#include "common/unified_log.h"
#include "host_log.h"
#include "host/platform_compile_info.h"
#include "host/raii_scope_guard.h"
#include "host/kernel_pipeline_contract.h"
#include "utils/device_arena.h"
#include "utils/retained_temp_bump.h"
#include "utils/temp_buffer_plan.h"
#include "utils/program_tensor_args.h"
#include "prepare_callable_common.h"

// This file returns both kinds of negative status — a latched device code
// negated, and PTO_RUNTIME_ERR_* for a host-side failure — so a caller can
// attribute one to a mechanism only while the two bands stay disjoint. The
// second conjunct is the structural half and holds for any latched code; the
// first is a spot check on the highest one this runtime defines, so a new
// four-digit latched code needs the ceiling raised here as well.
static_assert(
    SIMPLER_ERROR_READY_QUEUE_OVERFLOW <= PTO_RUNTIME_LATCHED_CODE_MAX &&
        PTO_RUNTIME_ERR_BASE < -PTO_RUNTIME_LATCHED_CODE_MAX,
    "host-side C API codes must stay below the negation of every latched device code"
);

extern "C" const PipelineContract *get_pipeline_contract(void) {
    // Host orchestration materializes this run's own graph into the image it
    // uploads, so every device-resident region carries per-run content.
    //
    // PTO_PIPELINE_GM_SM is absent because hbg has no separate shared-memory
    // region: the image is the tail of the runtime-image region, so it shares that
    // region's classification. The arena-topology check skips an absent kind.
    // `pipeline_depth` is the maximum this runtime supports, not a configured
    // count: every device-resident region it names carries per-run content and
    // is selected by the caller's lease, so as many runs can hold one as a
    // context cares to grant. What a context actually grants is the smaller of
    // this and the request, and every per-run resource is built to that grant —
    // so declaring no limit here commits nothing.
    static const PipelineContract contract = {
        3,
        UINT32_MAX,
        {
            {PTO_PIPELINE_GM_HEAP, PTO_PIPELINE_DELIVERED, 0},
            {PTO_PIPELINE_RUNTIME_IMAGE, PTO_PIPELINE_DELIVERED, 0},
            {PTO_PIPELINE_AICORE_STREAM, PTO_PIPELINE_EXEC_HANDLE, 0},
        },
    };
    return &contract;
}

extern "C" int args_dump_capture_supported_impl(void) {
    // WSE has no task-boundary argument-dump producer.
    return 0;
}

// HBG uses the first entry of the worker's capacity arrays.
static_assert(RUNTIME_ENV_RING_COUNT >= 1, "RuntimeEnv must carry the slot host_build_graph reads");

// Host monotonic clock, shared with the record pool so spans and records can be
// read against each other.
static int64_t bind_now_ns() { return static_cast<int64_t>(host_phase_now_ns()); }

// Close one segment of the bind path, recording it and keeping its attributes for
// the line the breakdown prints at the end of the bind.
//
// The breakdown is LOG_TIMING lines rather than `[STRACE]` markers on purpose:
// the marker grammar is the platform's public per-run-stage contract (see
// runtime_c_api.h and docs/dfx/host-trace.md) whose consumers key off a fixed
// stage set, while everything below is host_build_graph's internal breakdown of
// one stage. LOG_TIMING sits at the default log threshold, so these are visible
// without a flag and at any --rounds.
// Minor faults the process has taken. First touch of a freshly mapped region traps
// once per page, and the bind maps its shared-memory mirror and arenas per call, so
// a phase's fault count is what separates work from page-table cost — a count, so it
// does not move with how loaded the box is.
//
// CPU time answers what a count cannot: whether a phase's wall time was spent running
// or waiting. It comes from per-thread CPU clocks and never from rusage —
// `ru_utime`/`ru_stime` are accounted per scheduler tick, 10 ms at CLK_TCK=100, so on
// a phase of a millisecond they quantise to either zero or a whole tick and no split
// survives. A per-thread clock reads the scheduler's running total in nanoseconds.
//
// Two CPU figures, because a phase runs on more than one thread. `cpu_ns` is the bind
// thread's own, so a phase's `dur - cpu_ns` is the time that thread spent off CPU;
// `recorder_cpu_ns` is every recording worker's summed, so its ratio to `dur` is how
// many threads' worth of work ran alongside. Only the first can be subtracted from the
// wall. `thread_minflt` is the same split applied to the fault count: it says how much
// of `minflt` the bind thread took rather than the recorders.
struct BindKernelCounters {
    uint64_t minflt;
    uint64_t thread_minflt;
    uint64_t nivcsw;  // involuntary: the scheduler took the CPU away
    uint64_t nvcsw;   // voluntary: the thread blocked
    uint64_t cpu_ns;
    uint64_t recorder_cpu_ns;
};

static uint64_t thread_cpu_ns() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0) return 0;
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

static BindKernelCounters bind_kernel_counters() {
    BindKernelCounters counters{};
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) {
        counters.minflt = static_cast<uint64_t>(usage.ru_minflt);
        counters.nivcsw = static_cast<uint64_t>(usage.ru_nivcsw);
        counters.nvcsw = static_cast<uint64_t>(usage.ru_nvcsw);
    }
#if defined(__linux__)
    // RUSAGE_THREAD is a Linux extension. Darwin has no per-thread rusage, so
    // thread_minflt stays zero there and the process total in minflt is the whole of
    // what is available.
    rusage thread_usage{};
    if (getrusage(RUSAGE_THREAD, &thread_usage) == 0) {
        counters.thread_minflt = static_cast<uint64_t>(thread_usage.ru_minflt);
    }
#endif
    counters.cpu_ns = thread_cpu_ns();
    counters.recorder_cpu_ns = graph_recorder_pool().worker_cpu_ns();
    return counters;
}

// One segment's two origins: the instant its duration measures from and the counter
// mark its faults measure from. Both live in the caller's frame, so a phase that
// opens while another is still open cannot disturb it — the two would share a single
// mark if one were held here, and the outer phase would then report counts measured
// from the inner phase's start while its duration still spanned its own.
//
// A phase's own counts are the delta since its own start, so they cover the same
// span its duration does. The marks do not partition the bind: the stretches
// between one phase's close and the next one's open belong to neither, in counts
// exactly as in time. The process-wide counters are process-wide on purpose, so a
// phase that runs while the Graph recorders are working is charged their faults too
// — it is the bind's total page-table cost that is being attributed, not one
// thread's.
struct BindPhaseMark {
    int64_t start_ns{0};
    BindKernelCounters counters{};
};

// Open one segment. Every phase start comes from here, so a phase's two spans cannot
// drift apart — a fault count taken over a wider span than the clock describes work
// the phase does not contain.
static BindPhaseMark bind_phase_begin() {
    BindPhaseMark mark{};
    if (host_phase_breakdown_enabled()) {
        mark.counters = bind_kernel_counters();
    }
    mark.start_ns = bind_now_ns();
    return mark;
}

static void
record_bind_phase(HostPhaseKind kind, const BindPhaseMark &mark, const char *attrs = "", uint64_t payload = 0) {
    const int64_t start_ns = mark.start_ns;
    if (!host_phase_breakdown_enabled()) {
        host_phase_record_bind(static_cast<uint32_t>(kind), static_cast<uint64_t>(start_ns), attrs, payload);
        return;
    }
    const BindKernelCounters now = bind_kernel_counters();
    // Closes both spans at the same instant. The counters have to be read before the
    // attribute string can be formatted, and the record path takes four early returns
    // before it would reach a clock of its own, so leaving the end timestamp to it
    // would let the duration cover work the counts do not. Both ends of the phase now
    // read counters and then the clock, one call apart.
    const int64_t end_ns = bind_now_ns();
    auto since = [](uint64_t current, uint64_t mark) {
        return current >= mark ? current - mark : 0;
    };
    // Counters first, caller attributes after. The buffer is the span attribute
    // field's own width, so an overlong segment loses its tail: a caller's
    // quantity is recoverable from the artifact's `detail` or the run's own
    // sizing, while the counters are this record's only copy and phase_time_split
    // has nothing to fall back on.
    char with_counters[kBindAttrsCapacity];
    const int formatted = snprintf(
        with_counters, sizeof(with_counters),
        "minflt=%" PRIu64 " tminflt=%" PRIu64 " nivcsw=%" PRIu64 " nvcsw=%" PRIu64 " cpu_ns=%" PRIu64
        " rec_cpu_ns=%" PRIu64 "%s%s",
        since(now.minflt, mark.counters.minflt), since(now.thread_minflt, mark.counters.thread_minflt),
        since(now.nivcsw, mark.counters.nivcsw), since(now.nvcsw, mark.counters.nvcsw),
        since(now.cpu_ns, mark.counters.cpu_ns), since(now.recorder_cpu_ns, mark.counters.recorder_cpu_ns),
        *attrs == '\0' ? "" : " ", attrs
    );
    // Mark the cut here, because nothing downstream can: this buffer is exactly
    // as wide as the span's attribute field, so the value the logger receives
    // already fits and its own `~` marker never fires. An unmarked truncation
    // reads as a complete attribute list that is one field short.
    if (formatted >= static_cast<int>(sizeof(with_counters))) {
        with_counters[sizeof(with_counters) - 2] = '~';
    }
    host_phase_record_bind(
        static_cast<uint32_t>(kind), static_cast<uint64_t>(start_ns), with_counters, payload,
        static_cast<uint64_t>(end_ns)
    );
}

struct WorkerLayout {
    uint64_t task_capacity{};
};

static bool resolve_graph_layout(const RuntimeEnv &env, WorkerLayout &layout) {
    if (env.ring_heap[0] != 0) {
        LOG_WARN("%s", "WSE ignores ring_heap and sizes its graph heap after orchestration");
    }
    return simpler::hbg::resolve_graph_task_capacity(env.ring_task_window[0], &layout.task_capacity);
}

// WSE validates the Kernel topology without supporting Kernel execution.
static PipelineContract graph_kernel_contract() {
    PipelineContract contract = *get_pipeline_contract();
    contract.pipeline_depth = 2;
    return contract;
}

int resolve_worker_layout_impl(const RuntimeEnv &env, WorkerLayoutPtr &layout, PipelineContract *kernel_contract) {
    auto candidate = std::make_shared<WorkerLayout>();
    if (!resolve_graph_layout(env, *candidate)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    if (kernel_contract) *kernel_contract = graph_kernel_contract();
    layout = std::move(candidate);
    return 0;
}

extern "C" int build_kernel_pipeline_contract_impl(const RuntimeEnv *runtime_env, PipelineContract *out) {
    if (out == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    WorkerLayout layout;
    if (!runtime_env || !resolve_graph_layout(*runtime_env, layout)) return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    *out = graph_kernel_contract();
    return 0;
}

namespace {

// Host orchestration builds the graph; copied image references are offsets or indices.

// The orchestration .so exports these (submit_task form).
typedef void (*OrchestrationEntryFunc)(const ChipTaskArgs &);
typedef void (*OrchestrationBindFunc)(OrchContext *);
typedef void (*OrchestrationFinishFunc)();

// Registration owns these resolved entries and their DSO for the callable lifetime.
// The bind entry sets the context used by the DSO's inline orchestration API.
struct HostOrchEntryPoints {
    OrchestrationEntryFunc entry{nullptr};
    OrchestrationBindFunc bind{nullptr};
    // Lets the .so release what it holds for a bind, once that bind's entry has returned.
    OrchestrationFinishFunc finish{nullptr};
    int32_t pool_count{0};
};

// host_build_graph host-orch: the orchestrator builds the task graph in a host
// shared-memory mirror, and every cross-task reference it stores is an offset or
// an index from its own block. The bytes the host wrote are therefore the bytes
// the device schedules, with no on-device or pre-copy pointer fixup.

// Native templates own the recorded images until the scheduler image is built.
bool bind_recorded_graphs(
    const HostApi *api, GraphHostState &graph_state, NativeGraphHostPlan *native_plan, int32_t total_tasks
) {
    const size_t count = graph_host_upload_count(graph_state);
    if (count == 0) return true;
    const BindPhaseMark pack_phase = bind_phase_begin();
    std::unordered_map<uint64_t, uint32_t> template_indices;
    size_t staging_bytes = graph_host_arena_used(graph_state);
    size_t spilled = 0;
    for (const GraphHostImage &entry : graph_host_images(graph_state)) {
        const auto *image = entry.spill ? entry.spill : graph_state.image_at(entry.object_offset);
        NativeGraphPlan graph_template;
        std::string error;
        if (!native_graph_plan_template(image, entry.bytes, entry.graph_key, &graph_template, &error)) {
            LOG_ERROR("host-orch: invalid recorded Graph key=%" PRIu64 ": %s", entry.graph_key, error.c_str());
            return false;
        }
        template_indices.emplace(entry.graph_key, static_cast<uint32_t>(native_plan->templates.size()));
        native_plan->templates.push_back(std::move(graph_template));
        if (entry.spill) {
            staging_bytes += CHIP_ALIGN_UP(entry.bytes, GRAPH_IMAGE_OBJECT_ALIGN);
            ++spilled;
        }
    }
    // Growing storage for the next recording can invalidate every in-place image.
    // All templates own their bytes before that happens.
    if (spilled != 0) {
        void *staging = nullptr;
        if (api->acquire_graph_staging(staging_bytes, GRAPH_IMAGE_OBJECT_ALIGN, &staging) != 0) {
            LOG_ERROR("host-orch: failed to retain %zu bytes for Graph recording", staging_bytes);
            return false;
        }
    }
    {
        char attrs[kBindAttrsCapacity];
        snprintf(
            attrs, sizeof(attrs), "graphs=%zu bytes=%zu submissions=%zu spilled=%zu", template_indices.size(),
            staging_bytes, count, spilled
        );
        record_bind_phase(HostPhaseKind::BindGraphPack, pack_phase, attrs, staging_bytes);
    }

    std::vector<uint32_t> invocation_templates(static_cast<size_t>(total_tasks), SCHEDULER_NATIVE_NO_INSTANCE);
    for (size_t index = 0; index < count; ++index) {
        std::optional<GraphHostUpload> upload = graph_host_upload(graph_state, index);
        if (!upload.has_value() || upload->outer_slot == nullptr || upload->outer_slot->task_kind != TaskKind::GRAPH) {
            LOG_ERROR("host-orch: invalid pending Graph task");
            return false;
        }
        const auto object = template_indices.find(upload->graph_key);
        if (object == template_indices.end()) {
            LOG_ERROR("host-orch: Graph task has no matching native template");
            return false;
        }
        const Graph &recorded_graph = native_plan->templates[object->second].graph;
        if (upload->outer_slot->to_payload().tensor_count != recorded_graph.boundary_tensor_count ||
            upload->outer_slot->to_payload().scalar_count != recorded_graph.boundary_scalar_count) {
            LOG_ERROR("host-orch: invalid recorded Graph for task");
            return false;
        }
        const uintptr_t outer_base =
            reinterpret_cast<uintptr_t>(upload->outer_slot->to_descriptor().packed_buffer_base);
        const uintptr_t outer_end = reinterpret_cast<uintptr_t>(upload->outer_slot->to_descriptor().packed_buffer_end);
        if (outer_end < outer_base || recorded_graph.required_heap > UINTPTR_MAX - outer_base ||
            recorded_graph.execution_storage_bytes > outer_end - outer_base ||
            recorded_graph.required_heap > outer_end - outer_base - recorded_graph.execution_storage_bytes) {
            LOG_ERROR("host-orch: Graph runtime storage does not fit its outer task heap");
            return false;
        }
        const uintptr_t storage_addr = outer_base + recorded_graph.required_heap;
        if (storage_addr % alignof(ChipTaskStorage) != 0) {
            LOG_ERROR("host-orch: Graph runtime storage address is misaligned");
            return false;
        }
        const TaskId shell_id = upload->outer_slot->to_descriptor().task_id;
        if (!shell_id.is_global() || shell_id.local_id() < 0 || shell_id.local_id() >= total_tasks ||
            invocation_templates[static_cast<size_t>(shell_id.local_id())] != SCHEDULER_NATIVE_NO_INSTANCE) {
            LOG_ERROR("host-orch: invalid or duplicate Graph shell identity");
            return false;
        }
        invocation_templates[static_cast<size_t>(shell_id.local_id())] = object->second;
    }
    std::string error;
    if (!native_graph_plan_nodes(invocation_templates, native_plan, &error)) {
        LOG_ERROR("host-orch: invalid native Graph node map: %s", error.c_str());
        return false;
    }
    return true;
}

struct GraphHostStateBinding {
    explicit GraphHostStateBinding(OrchestratorState &orchestrator, GraphHostState *state) :
        orchestrator(orchestrator) {
        orchestrator.graph_host_state = state;
    }
    ~GraphHostStateBinding() { orchestrator.graph_host_state = nullptr; }

    OrchestratorState &orchestrator;
};

// A slot is reusable only after every task using its current declaration
// has completed. Calendar ticks alone do not order independent Cores.
bool groups_ordered(
    const std::vector<wse::CalendarTask> &tasks, const std::vector<uint32_t> &before, const std::vector<uint32_t> &after
) {
    if (before.back() >= after.front()) return false;
    for (auto user : after) {
        auto pending = tasks[user].waits;
        std::vector<bool> visited(user);
        while (!pending.empty()) {
            auto ref = pending.back();
            pending.pop_back();
            if (ref < before.front() || visited[ref]) continue;
            visited[ref] = true;
            const auto &waits = tasks[ref].waits;
            pending.insert(pending.end(), waits.begin(), waits.end());
        }
        for (auto prior : before)
            if (!visited[prior]) return false;
    }
    return true;
}

// Match GroupRun::bind_tasks: the nth placement of each local member belongs
// to the nth use of this declaration. A later use can have different Tasks.
void collect_group_uses(
    uint32_t device, const WseGroupDefinition &group, const std::vector<uint32_t> &users,
    const std::vector<const WseKernelLaunch *> &launches, wse::CalendarGroupUses &uses
) {
    std::map<std::pair<uint32_t, uint32_t>, size_t> next_use;
    for (const auto &member : group.members)
        if (member.device_id == device) next_use.emplace(std::make_pair(member.core_id, member.pe_id), 0);
    wse::CalendarGroupUses rounds;
    for (auto task : users) {
        for (const auto &block : launches[task]->blocks) {
            const auto &plan = block.plan;
            for (uint32_t i = 0; i < plan.thread_num; ++i) {
                const auto member = next_use.find({plan.core_id, plan.thread_pes[i]});
                if (member == next_use.end()) continue;
                const auto use = member->second++;
                if (use == rounds.size()) rounds.emplace_back();
                auto &round = rounds[use];
                if (round.empty() || round.back() != task) round.push_back(task);
            }
        }
    }
    for (auto &round : rounds)
        if (round.size() > 1) uses.push_back(std::move(round));
}

bool allocate_group_slots(
    const std::vector<wse::CalendarTask> &tasks, const std::vector<const WseKernelLaunch *> &launches,
    const WseLaunchRecords &records, std::vector<WseGroupPlan> &plans, wse::CalendarGroupUses &uses
) {
    const auto &definitions = records.groups;
    std::vector<std::vector<uint32_t>> users(plans.size());
    std::vector<uint32_t> order;
    for (uint32_t task = 0; task < tasks.size(); ++task) {
        if (!launches[task]) continue;
        for (auto index : launches[task]->groups) {
            if (users[index].empty()) order.push_back(index);
            users[index].push_back(task);
        }
    }

    // A Device may skip an exchange in which it has no endpoints. Allocate
    // the shared-domain protocol's IDs 0..7 consistently even when the
    // participants see different first-use orders. Each lease spans the Run.
    std::array<bool, WSE_GROUP_COUNT> reserved{};
    std::vector<bool> shared(plans.size());
    for (auto index : order) {
        if (users[index].size() > 1 && (!records.tensor_waits.empty() || !records.local_order.empty()))
            collect_group_uses(records.device_id, definitions[index], users[index], launches, uses);
        const auto &members = definitions[index].members;
        shared[index] = std::any_of(members.begin(), members.end(), [&](const auto &member) {
            return member.device_id != members.front().device_id;
        });
        if (shared[index] && plans[index].id < wse::CROSS_GROUP_COUNT)
            reserved[wse::LOCAL_GROUP_COUNT + plans[index].id] = true;
    }

    // Each physical slot is a chain of non-overlapping declarations. Matching
    // successors to predecessors lets a later task reclaim its only legal
    // predecessor even if a less constrained task picked it first.
    struct Pool {
        std::vector<uint32_t> declarations;
        uint32_t used{};
    };
    std::map<uint32_t, Pool> pools;
    std::array<uint32_t, WSE_GROUP_COUNT> last;
    last.fill(UINT32_MAX);
    std::vector<uint32_t> next(plans.size(), UINT32_MAX), seen(plans.size(), UINT32_MAX);
    for (auto index : order) {
        auto &prior = last[plans[index].id];
        if (prior != UINT32_MAX && !groups_ordered(tasks, users[prior], users[index])) {
            std::fprintf(stderr, "WSE Group %u redefined without ordering all prior users\n", plans[index].id);
            return false;
        }
        prior = index;
        const auto &members = definitions[index].members;
        const auto range = wse::group_pool(members.data(), members.size());
        auto &pool = pools[range.begin];
        if (shared[index] && plans[index].id < wse::CROSS_GROUP_COUNT) {
            plans[index].resource = wse::LOCAL_GROUP_COUNT + plans[index].id;
            continue;
        }
        auto match = [&](auto &&self, uint32_t current) -> bool {
            for (auto it = pool.declarations.rbegin(); it != pool.declarations.rend(); ++it) {
                const auto previous = *it;
                if (seen[previous] == index || !groups_ordered(tasks, users[previous], users[current])) continue;
                seen[previous] = index;
                if (next[previous] == UINT32_MAX || self(self, next[previous])) {
                    next[previous] = current;
                    return true;
                }
            }
            return false;
        };
        if (shared[index] || !match(match, index)) {
            while (pool.used < range.count && reserved[range.begin + pool.used])
                ++pool.used;
            if (pool.used == range.count) {
                std::fprintf(
                    stderr, "WSE %s Group capacity exceeded: task=%u group=%u core=%u capacity=%u\n",
                    range.begin == wse::LOCAL_GROUP_COUNT ? "cross" : "local", users[index].front(), plans[index].id,
                    members.front().core_id, range.count
                );
                return false;
            }
            plans[index].resource = range.begin + pool.used++;
        }
        if (!shared[index]) pool.declarations.push_back(index);
    }
    for (auto index : order)
        if (next[index] != UINT32_MAX) plans[next[index]].resource = plans[index].resource;
    return true;
}

// Walk backwards from a new writer to prove that every old reader has
// finished. Ready only proves the publishing Block has started. A subsequent
// row on the same Core proves its completion, except for asynchronous sends.
bool tensor_rounds_closed(
    const std::vector<wse::CalendarTask> &tasks, const wse::CoreCalendar &calendar, const WseLaunchRecords &records
) {
    if (records.round_checks.empty()) return true;
    const auto &rows = calendar.rows;
    std::vector<std::vector<size_t>> by_block(tasks.size());
    for (size_t task = 0; task < tasks.size(); ++task)
        by_block[task].resize(tasks[task].block_cores.size());
    for (size_t i = 0; i < rows.size(); ++i)
        by_block[rows[i].task][rows[i].block] = i;

    // One start and finish per row, then one completion per Task. Rowless
    // control nodes carry their predecessors through to the next launch.
    const auto start = [](size_t row) {
        return 2 * row;
    };
    const auto finish = [](size_t row) {
        return 2 * row + 1;
    };
    const size_t task_base = start(rows.size());
    std::vector<std::vector<size_t>> before(task_base + tasks.size());
    for (size_t t = 0; t < tasks.size(); ++t) {
        auto &done = before[task_base + t];
        if (by_block[t].empty()) {
            for (auto pred : tasks[t].waits)
                done.push_back(task_base + pred);
        }
        for (auto i : by_block[t]) {
            auto &inputs = before[start(i)];
            for (auto pred : tasks[t].waits)
                inputs.push_back(task_base + pred);
            WseTensorWait::for_row(records.tensor_waits.data(), records.tensor_waits.size(), rows[i], [&](uint32_t id) {
                const auto &n = records.notifications[id];
                inputs.push_back(start(by_block[n.producer][n.block]));
            });
            before[finish(i)].push_back(start(i));
            done.push_back(finish(i));
        }
    }
    for (size_t core = 1; core < calendar.indices.size(); ++core) {
        const size_t first = calendar.indices[core - 1];
        for (size_t i = first + 1; i < calendar.indices[core]; ++i) {
            const auto kind = records.ordinary.at(rows[i - 1].task).comm.kind;
            before[start(i)].push_back(kind == WseCommKind::WRITE_WITH_NOTIFY ? start(i - 1) : finish(i - 1));
        }
    }

    std::vector<size_t> seen(before.size());
    size_t epoch = 0;
    for (const auto &check : records.round_checks) {
        std::vector<size_t> readers;
        for (auto [task, block] : check.readers) {
            const auto &ids = by_block[task];
            if (block == WseTensorWait::ALL_BLOCKS) readers.insert(readers.end(), ids.begin(), ids.end());
            else readers.push_back(ids[block]);
        }
        uint32_t earliest = UINT32_MAX;
        for (auto reader : readers)
            earliest = std::min(earliest, rows[reader].tick);
        // A Core starts its other writers after the first one in calendar order.
        std::map<uint32_t, size_t> first_writer;
        for (auto index : check.writers) {
            const auto &n = records.notifications[index];
            const auto row = by_block[n.producer][n.block];
            const auto core = tasks[n.producer].block_cores[n.block];
            auto [it, added] = first_writer.emplace(core, row);
            if (!added) it->second = std::min(it->second, row);
        }
        for (auto [core, writer] : first_writer) {
            ++epoch;
            std::vector<size_t> pending{start(writer)};
            while (!pending.empty()) {
                const auto node = pending.back();
                pending.pop_back();
                // Ticks bound the search only. They cannot order different Cores.
                if (node < task_base && rows[node / 2].tick < earliest) continue;
                for (auto pred : before[node]) {
                    if (seen[pred] == epoch) continue;
                    seen[pred] = epoch;
                    pending.push_back(pred);
                }
            }
            for (auto reader : readers) {
                if (seen[finish(reader)] == epoch) continue;
                std::fprintf(
                    stderr, "open WSE Tensor round: reader task=%u block=%u may overlap writer task=%u block=%u\n",
                    rows[reader].task, rows[reader].block, rows[writer].task, rows[writer].block
                );
                return false;
            }
        }
    }
    return true;
}

// The planner still sees each Block's own dependencies. Share a list
// only after placement, so compression cannot change the calendar.
std::vector<WseTensorWait>
pack_tensor_waits(const std::vector<WseTensorWait> &waits, const std::vector<wse::CalendarTask> &tasks) {
    std::vector<WseTensorWait> packed;
    for (auto first = waits.begin(); first != waits.end();) {
        auto end = first;
        while (end != waits.end() && end->consumer == first->consumer)
            ++end;
        const auto blocks = tasks[first->consumer].block_cores.size();
        const size_t entries = end - first;
        bool common = blocks > 1 && entries % blocks == 0;
        const size_t width = common ? entries / blocks : entries;
        for (size_t i = 0; common && i < entries; ++i) {
            const auto &a = first[i], &b = first[i % width];
            common = a.block == i / width && a.notify_index == b.notify_index && a.count == b.count;
        }
        if (common) {
            for (size_t i = 0; i < width; ++i)
                packed.push_back({first->consumer, WseTensorWait::ALL_BLOCKS, first[i].notify_index, first[i].count});
        } else packed.insert(packed.end(), first, end);
        first = end;
    }
    return packed;
}

bool create_scheduler_state(
    Runtime *runtime, const HostApi *api, SharedMemoryHandle &host_sm_handle, int32_t total_tasks,
    uint64_t task_window_size, const sm_layout::SegmentOffsets &device_segments, NativeGraphHostPlan &native_plan,
    const WseLaunchRecords &launch_records
) {
    runtime->publish_scheduler_bootstrap(0, 0);
    if (total_tasks < 0 || task_window_size == 0 || static_cast<uint64_t>(total_tasks) > task_window_size) return false;
    const bool native = !native_plan.instances.empty();
    const uint64_t count = native ? native_plan.bindings.size() : static_cast<uint64_t>(total_tasks);
    NativeGraphReadonlyImage image;
    if (native) {
        auto &slots = host_sm_handle.header->tasks;
        for (auto &binding : native_plan.bindings) {
            if (binding.instance_index != SCHEDULER_NATIVE_NO_INSTANCE) continue;
            if (slots.is_completed(binding.source_index)) binding.kind = SchedulerNodeKind::HOST_DONE;
            else if (slots.get_slot_state_by_task_id(binding.source_index).active_mask.is_empty())
                binding.kind = SchedulerNodeKind::CONTROL_DUMMY;
        }
        std::string error;
        if (!native_graph_plan_readonly_image(native_plan, &image, &error)) {
            LOG_ERROR("WSE graph image: %s", error.c_str());
            return false;
        }
    }
    const size_t graph_bytes = image.size;
    const size_t descriptor_offset = graph_bytes;
    const size_t nodes_offset = descriptor_offset + sizeof(WseGraphDescriptor);
    if (count > (SIZE_MAX - nodes_offset) / sizeof(WseNodePlan)) return false;
    size_t bytes = nodes_offset + count * sizeof(WseNodePlan);
    if (!native && !launch_records.graphs.empty()) {
        LOG_ERROR("WSE per-Block Graph arguments require native Graph execution");
        return false;
    }
    std::vector<const WseKernelLaunch *> launches(count);
    auto reserve = [&](size_t size, size_t alignment) {
        if (bytes > SIZE_MAX - alignment || size > SIZE_MAX - bytes - alignment)
            throw std::overflow_error("WSE launch image overflow");
        bytes = (bytes + alignment - 1) & ~(alignment - 1);
        const auto offset = bytes - descriptor_offset;
        bytes += size;
        return offset;
    };
    const auto &notifications = launch_records.notifications;
    const auto &tensor_waits = launch_records.tensor_waits;
    const auto notify_offset = reserve(notifications.size() * sizeof(WseTensorNotify), alignof(WseTensorNotify));
    const auto pool_offset = reserve(launch_records.pools.size() * sizeof(WsePoolPlan), alignof(WsePoolPlan));
    const auto storage_offset =
        reserve(launch_records.storage.size() * sizeof(WseStoragePlan), alignof(WseStoragePlan));
    std::vector<WseGroupPlan> group_plans;
    group_plans.reserve(launch_records.groups.size());
    for (const auto &[id, members] : launch_records.groups) {
        group_plans.push_back(
            {id, static_cast<uint32_t>(members.size()),
             reserve(members.size() * sizeof(wse::GroupEndpoint), alignof(wse::GroupEndpoint)), UINT32_MAX}
        );
    }
    const auto groups_offset = reserve(group_plans.size() * sizeof(WseGroupPlan), alignof(WseGroupPlan));
    std::vector<uint64_t> block_offsets(count);
    std::vector<std::vector<WseBlockPlan>> block_plans(count);
    for (uint64_t ref = 0; ref < count; ++ref) {
        const std::unordered_map<uint32_t, WseKernelLaunch> *records = &launch_records.ordinary;
        uint32_t index = ref;
        if (native) {
            const auto &binding = native_plan.bindings[ref];
            index = binding.source_index;
            if (binding.kind == SchedulerNodeKind::CHILD_KERNEL) {
                const auto &instance = native_plan.instances[binding.instance_index];
                const auto key = native_plan.templates[instance.template_index].graph.graph_key;
                const auto found = launch_records.graphs.find(key);
                if (found == launch_records.graphs.end()) continue;
                records = &found->second;
            } else if (binding.instance_index != SCHEDULER_NATIVE_NO_INSTANCE) {
                continue;
            }
        }
        const auto found = records->find(index);
        if (found == records->end()) continue;
        launches[ref] = &found->second;
        const auto &blocks = found->second.blocks;
        block_offsets[ref] = reserve(blocks.size() * sizeof(WseBlockPlan), alignof(WseBlockPlan));
        for (const auto &block : blocks) {
            auto plan = block.plan;
            if (found->second.shared_arguments && !block_plans[ref].empty()) {
                plan.tensors_offset = block_plans[ref].front().tensors_offset;
                plan.scalars_offset = block_plans[ref].front().scalars_offset;
                block_plans[ref].push_back(plan);
                continue;
            }
            plan.tensors_offset =
                reserve(block.tensors.size() * sizeof(simpler::hbg::Tensor), alignof(simpler::hbg::Tensor));
            // Scalar values and boundary indices are adjacent within this WSE-only image.
            plan.scalars_offset = reserve(block.scalars.size() * sizeof(uint64_t), alignof(uint64_t));
            reserve(block.scalar_parameters.size() * sizeof(int32_t), alignof(int32_t));
            block_plans[ref].push_back(plan);
        }
    }
    if (native) {
        auto *header = reinterpret_cast<SchedulerNativeGraphHeader *>(image.bytes.get() + image.header_offset);
        header->image_bytes = graph_bytes;
        header->control_inboxes_offset = graph_bytes;
        header->control_inbox_count = 0;
    }
    SchedulerGraphView view = scheduler_ordinary_graph_view(
        reinterpret_cast<uint64_t>(host_sm_handle.header->tasks.task_storage), total_tasks, task_window_size - 1
    );
    view.task_count = count;
    view.native_header_offset = image.header_offset;
    view.scheduler_state_address = reinterpret_cast<uint64_t>(image.bytes.get());
    view.scheduler_state_bytes = graph_bytes;
    const int worker_count = runtime->get_worker_count();
    if (worker_count <= 0 || worker_count % WSE_PE_PER_CORE != 0) return false;
    const uint32_t core_count = worker_count / WSE_PE_PER_CORE;
    std::vector<WseNodePlan> plans(count);
    std::vector<WseCommPlan> communications;
    // Application SRAM windows are shared by every task in this run.
    std::set<std::pair<uint32_t, uint32_t>> peer_keys;
    std::vector<wse::CollectiveMember> collective_peers;
    std::vector<wse::CalendarTask> tasks(count);
    const SchedulerGraphAccess access(view);
    uint64_t expected = 0;
    for (uint64_t ref = 0; ref < count; ++ref) {
        auto &plan = plans[ref];
        uint32_t original = ref;
        const SchedulerTaskMetadata *child = nullptr;
        bool control = false;
        if (native) {
            const auto &binding = native_plan.bindings[ref];
            original = binding.source_index;
            plan.host_done = binding.kind == SchedulerNodeKind::HOST_DONE;
            control = scheduler_node_is_control(binding.kind);
            if (binding.kind == SchedulerNodeKind::CHILD_KERNEL) {
                const auto &instance = native_plan.instances[binding.instance_index];
                child = &native_plan.templates[instance.template_index].children[binding.source_index].metadata;
            }
        } else {
            plan.host_done = host_sm_handle.header->tasks.is_completed(original);
            control = host_sm_handle.header->tasks.get_slot_state_by_task_id(original).active_mask.is_empty();
        }
        const bool scheduled = !plan.host_done && !control;
        if (!scheduled && launches[ref]) return false;
        plan.blocks = 1;
        if (launches[ref] && launches[ref]->comm.kind != WseCommKind::NONE) {
            if (communications.size() == UINT32_MAX) return false;
            communications.push_back(launches[ref]->comm);
            plan.comm_index = static_cast<uint32_t>(communications.size());
        } else if (scheduled) {
            SchedulerTaskShape shape{};
            if (scheduler_classify_task_shape(access, ref, &shape) != SchedulerGraphResult::OK ||
                shape.active_mask.count() != 1) {
                LOG_ERROR("WSE requires one SS kernel entry per logical Block");
                return false;
            }
            int kernel = -1;
            for (int entry : shape.kernel_ids)
                if (entry >= 0) kernel = entry;
            if (kernel < 0 || static_cast<uint64_t>(kernel) >= runtime->callable_table_len() ||
                runtime->callable_entry_table_addr() == 0)
                return false;
            const auto *entries = reinterpret_cast<const uint64_t *>(runtime->callable_entry_table_addr());
            plan.entry = entries[kernel];
            plan.blocks = child ? child->logical_block_num :
                                  host_sm_handle.header->tasks.get_slot_state_by_task_id(original).logical_block_num;
            plan.sync_start =
                child ?
                    scheduler_task_requires_sync_start(child->flags) :
                    host_sm_handle.header->tasks.get_slot_state_by_task_id(original).task_attrs.requires_sync_start();
            plan.has_predicate =
                child ? scheduler_task_has_predicate(child->flags) :
                        host_sm_handle.header->tasks.get_slot_state_by_task_id(original).task_attrs.has_predicate();
            if (plan.has_predicate && plan.blocks != 1) return false;
            if (!plan.entry || !plan.blocks || plan.blocks > INT16_MAX) {
                LOG_ERROR("WSE requires a registered entry and 1 to INT16_MAX Blocks");
                return false;
            }
            if (plan.sync_start && (child || plan.blocks < 2)) {
                LOG_ERROR("WSE sync_start requires a directly submitted SPMD task with at least two Blocks");
                return false;
            }
            if (!launches[ref]) {
                LOG_ERROR("WSE kernel task is missing its launch record");
                return false;
            }
            plan.mode = launches[ref]->mode;
            const auto *modes = wse::kernel_modes(entries, runtime->callable_table_len());
            if (const auto *error =
                    wse::launch_mode_error(plan.mode, modes[kernel], plan.sync_start, !launches[ref]->groups.empty())) {
                LOG_ERROR("%s: kernel=%d mode=%s", error, kernel, wse_kernel_mode_name(plan.mode));
                return false;
            }
        }
        if (scheduled) {
            tasks[ref].sync_start = plan.sync_start;
            tasks[ref].mode = plan.mode;
            const auto &blocks = block_plans[ref];
            if (blocks.size() != plan.blocks) {
                LOG_ERROR("WSE requires an explicit Core ID for every kernel Block");
                return false;
            }
            plan.block_plan_count = plan.blocks;
            plan.block_plans_offset = block_offsets[ref];
            auto &cores = tasks[ref].block_cores;
            cores.reserve(plan.blocks);
            for (uint32_t block = 0; block < blocks.size(); ++block) {
                if (!wse::valid_block_placement(blocks[block], plan.mode)) {
                    LOG_ERROR(
                        "WSE invalid Block placement: task=%llu block=%u core=%u mode=%s thread_num=%u",
                        (unsigned long long)ref, block, blocks[block].core_id, wse_kernel_mode_name(plan.mode),
                        blocks[block].thread_num
                    );
                    return false;
                }
                cores.push_back(blocks[block].core_id);
            }
        }
        auto &task = tasks[ref];
        uint32_t fanins = 0;
        if (scheduler_node_fanin_count(access, ref, &fanins) != SchedulerGraphResult::OK) return false;
        for (uint32_t i = 0; i < fanins; ++i) {
            int64_t producer = -1;
            const auto status = scheduler_node_fanin_ref(access, ref, i, &producer);
            if (status != SchedulerGraphResult::OK || producer < 0 || static_cast<uint64_t>(producer) >= ref) {
                std::fprintf(
                    stderr, "WSE host dependency error: ref=%llu index=%u count=%u producer=%lld status=%llu\n",
                    (unsigned long long)ref, i, fanins, (long long)producer, (unsigned long long)status
                );
                return false;
            }
            if (!plan.host_done && !plans[producer].host_done) task.waits.push_back(producer);
        }
        if (launches[ref] && !launches[ref]->groups.empty()) {
            task.uses_group = true;
            plan.group_count = launches[ref]->groups.size();
            plan.groups_offset = reserve(plan.group_count * sizeof(uint32_t), alignof(uint32_t));
        }
        if (launches[ref]) {
            for (const auto &peer : launches[ref]->collective_peers)
                if (peer_keys.emplace(peer.device_id, peer.core_id).second) collective_peers.push_back(peer);
        }
        plan.wait_count = task.waits.size();
        plan.waits_offset = task.waits.empty() ? 0 : reserve(task.waits.size() * sizeof(uint32_t), alignof(uint32_t));
        expected += !plan.host_done;
    }
    wse::CalendarGroupUses uses;
    if (!group_plans.empty() && !allocate_group_slots(tasks, launches, launch_records, group_plans, uses)) return false;
    wse::CoreCalendar calendar;
    if (!wse::build_core_calendar(
            tasks, core_count, calendar, notifications, tensor_waits, uses, launch_records.local_order
        ) ||
        !wse::validate_core_calendar(calendar, tasks, block_plans, core_count)) {
        LOG_ERROR("WSE failed to plan the Core calendar");
        return false;
    }
    if (!tensor_rounds_closed(tasks, calendar, launch_records)) return false;
    const auto packed_waits = pack_tensor_waits(tensor_waits, tasks);
    const auto tensor_waits_offset = reserve(packed_waits.size() * sizeof(WseTensorWait), alignof(WseTensorWait));
    const auto peers_offset =
        reserve(collective_peers.size() * sizeof(wse::CollectiveMember), alignof(wse::CollectiveMember));
    const auto comm_offset = reserve(communications.size() * sizeof(WseCommPlan), alignof(WseCommPlan));
    const uint64_t indices_offset = reserve(calendar.indices.size() * sizeof(uint32_t), alignof(uint32_t));
    const uint64_t rows_offset =
        calendar.rows.empty() ? 0 : reserve(calendar.rows.size() * sizeof(wse::CalendarRow), alignof(wse::CalendarRow));
    void *device = nullptr;
    void *host = nullptr;
    if (api->acquire_scheduler_state_storage(bytes, SCHEDULER_STATE_ALIGNMENT, &device, &host) != 0 || !device || !host)
        return false;
    std::memset(host, 0, bytes);
    if (native) std::memcpy(host, image.bytes.get(), image.size);
    auto *descriptor_bytes = static_cast<std::byte *>(host) + descriptor_offset;
    if (count) std::memcpy(static_cast<std::byte *>(host) + nodes_offset, plans.data(), count * sizeof(WseNodePlan));
    auto copy_table = [descriptor_bytes](uint64_t offset, const auto &table) {
        if (!table.empty()) std::memcpy(descriptor_bytes + offset, table.data(), table.size() * sizeof(table[0]));
    };
    copy_table(indices_offset, calendar.indices);
    copy_table(rows_offset, calendar.rows);
    for (uint64_t ref = 0; ref < count; ++ref) {
        const auto &plan = plans[ref];
        copy_table(plan.waits_offset, tasks[ref].waits);
        if (!launches[ref]) continue;
        copy_table(plan.groups_offset, launches[ref]->groups);
        copy_table(plan.block_plans_offset, block_plans[ref]);
        const auto &blocks = launches[ref]->blocks;
        for (size_t b = 0; b < blocks.size(); ++b) {
            if (b && launches[ref]->shared_arguments) break;
            const auto &block = blocks[b];
            const auto &wire = block_plans[ref][b];
            const uint64_t limit = bytes - descriptor_offset;
            if (wire.tensors_offset > limit ||
                block.tensors.size() * sizeof(simpler::hbg::Tensor) > limit - wire.tensors_offset ||
                wire.scalars_offset > limit || block.scalar_parameters.size() != block.scalars.size() ||
                block.scalars.size() * (sizeof(uint64_t) + sizeof(int32_t)) > limit - wire.scalars_offset) {
                LOG_ERROR(
                    "Invalid WSE Block parameter region: task=%llu block=%zu core=%u",
                    static_cast<unsigned long long>(ref), b, wire.core_id
                );
                return false;
            }
            copy_table(wire.tensors_offset, block.tensors);
            copy_table(wire.scalars_offset, block.scalars);
            copy_table(wire.scalars_offset + block.scalars.size() * sizeof(uint64_t), block.scalar_parameters);
        }
    }
    auto *descriptor = reinterpret_cast<WseGraphDescriptor *>(descriptor_bytes);
    descriptor->collective_peers_offset = peers_offset;
    descriptor->collective_peer_count = collective_peers.size();
    copy_table(peers_offset, collective_peers);
    descriptor->comm_offset = comm_offset;
    descriptor->comm_count = communications.size();
    copy_table(comm_offset, communications);
    descriptor->notify_offset = notify_offset;
    descriptor->notify_count = notifications.size();
    copy_table(notify_offset, notifications);
    descriptor->tensor_waits_offset = tensor_waits_offset;
    descriptor->tensor_wait_count = packed_waits.size();
    copy_table(tensor_waits_offset, packed_waits);
    descriptor->pool_offset = pool_offset;
    descriptor->pool_count = launch_records.pools.size();
    copy_table(pool_offset, launch_records.pools);
    descriptor->storage_offset = storage_offset;
    descriptor->storage_count = launch_records.storage.size();
    copy_table(storage_offset, launch_records.storage);
    descriptor->graph = view;
    descriptor->graph.storage_address = reinterpret_cast<uint64_t>(runtime->get_gm_sm_ptr()) + device_segments.storage;
    descriptor->graph.scheduler_state_address = reinterpret_cast<uint64_t>(device);
    descriptor->nodes_address = reinterpret_cast<uint64_t>(device) + nodes_offset;
    descriptor->expected_tasks = expected;
    descriptor->descriptor_bytes = bytes - descriptor_offset;
    descriptor->calendar_core_count = core_count;
    descriptor->calendar_row_count = calendar.rows.size();
    descriptor->calendar_indices_offset = indices_offset;
    descriptor->calendar_rows_offset = rows_offset;
    descriptor->group_count = group_plans.size();
    descriptor->groups_offset = groups_offset;
    copy_table(groups_offset, group_plans);
    for (size_t i = 0; i < group_plans.size(); ++i)
        copy_table(group_plans[i].members_offset, launch_records.groups[i].members);
    runtime->publish_scheduler_bootstrap(
        SCHEDULER_RUNTIME_MODE_RESIDENT_PENDING, reinterpret_cast<uint64_t>(device) + descriptor_offset
    );
    api->record_scheduler_runtime_mode(SCHEDULER_RUNTIME_MODE_RESIDENT_PENDING);
    runtime->add_pending_metadata(device, host, bytes, HostPhaseKind::Count, {});
    return true;
}

struct HostPreparePlan : RetainedHostPreparePlan<RuntimeArenaLayout> {
    NativeGraphHostPlan native_graph;
    WseLaunchRecords launches;
};

int32_t commit_host_plan(Runtime *runtime, const HostApi *api, HostPreparePlan &plan) {
    const auto &layout = plan.layout;
    auto &host_arena = plan.host_arena;
    void *host_sm = plan.host_sm;
    const uint64_t task_capacity = plan.task_capacity;
    const uint64_t heap_bytes = plan.heap_bytes;
    const uint64_t image_bytes = plan.image_bytes;
    const int32_t total_tasks = plan.total_tasks;
    const auto &bind_usage = plan.bind_usage;
    const uint64_t device_arena_bytes = layout.off_copied_end + image_bytes;
    const BindPhaseMark static_arena_phase = bind_phase_begin();
    runtime->dev.sm_image_bytes = image_bytes;
    SharedMemoryHandle host_sm_handle;
    if (!host_sm_handle.init(host_sm, plan.sm_size, task_capacity)) return PTO_RUNTIME_ERR_INTERNAL;
    if (const int rc = api->setup_static_arena(heap_bytes, /*gm_sm_size=*/0, device_arena_bytes); rc != 0) {
        return rc;
    }
    {
        char attrs[kBindAttrsCapacity];
        snprintf(attrs, sizeof(attrs), "heap=%" PRIu64 " arena=%" PRIu64, heap_bytes, device_arena_bytes);
        record_bind_phase(HostPhaseKind::BindStaticArena, static_arena_phase, attrs);
    }

    const BindPhaseMark sm_phase = bind_phase_begin();
    void *device_arena = api->acquire_pooled_runtime_arena();
    if (device_arena == nullptr) {
        LOG_ERROR("%s", "host-orch: failed to acquire the pooled runtime arena");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    char *arena_dev = static_cast<char *>(device_arena);
    void *device_sm = arena_dev + layout.off_copied_end;
    runtime->set_gm_sm_ptr(device_sm);
    {
        char attrs[kBindAttrsCapacity];
        snprintf(attrs, sizeof(attrs), "bytes=%" PRIu64, image_bytes);
        record_bind_phase(HostPhaseKind::BindSharedMem, sm_phase, attrs, image_bytes);
    }

    const BindPhaseMark heap_phase = bind_phase_begin();
    void *gm_heap = api->acquire_pooled_gm_heap();
    record_bind_phase(HostPhaseKind::BindGmHeap, heap_phase);
    if (gm_heap == nullptr) {
        LOG_ERROR("host-orch: failed to acquire the pooled GM heap");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // The virtual heap window sits above every device address, which is what keeps
    // a real address from being mistaken for one the rebase has to move. Device
    // memory is the only source of addresses this pass cannot inspect one by one,
    // so its base is checked here.
    always_assert(
        reinterpret_cast<uint64_t>(gm_heap) < HEAP_VIRTUAL_BASE && "device memory reaches into the virtual heap window"
    );
    // The alignment bind_recorded_graphs checked on the virtual base — a Graph
    // task's runtime storage must land on alignof(ChipTaskStorage) — carries to
    // the real base only while the two are congruent: both are aligned to
    // kDefaultBaseAlign, and that covers the storage's own requirement.
    static_assert(
        HEAP_VIRTUAL_BASE % DeviceArena::kDefaultBaseAlign == 0,
        "the virtual heap base must share the committed region's alignment"
    );
    static_assert(
        alignof(ChipTaskStorage) <= DeviceArena::kDefaultBaseAlign,
        "a sub-task's storage alignment must be covered by the heap region's base alignment"
    );
    always_assert(reinterpret_cast<uint64_t>(gm_heap) % DeviceArena::kDefaultBaseAlign == 0);
    const sm_layout::HeapRebase heap_rebase{reinterpret_cast<uint64_t>(gm_heap), heap_bytes};

    // The copied zone and shared-memory segments share one CHIP_ALIGN_SIZE-aligned image.
    const uint64_t copied_bytes = layout.off_copied_end - layout.off_copied_begin;
    const uint64_t upload_bytes = copied_bytes + image_bytes;
    // Per-slot staging outlives bind because publication is separate.
    // Only live segments are initialized and copied; no consumer reads alignment gaps.
    void *staging_addr = nullptr;
    if (api->acquire_run_image_staging(static_cast<size_t>(upload_bytes), CHIP_ALIGN_SIZE, &staging_addr) != 0 ||
        staging_addr == nullptr) {
        LOG_ERROR("host-orch: staging for a %" PRIu64 "-byte runtime image is unavailable", upload_bytes);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    char *upload_base = static_cast<char *>(staging_addr);

    // The copied zone carries no host address by construction: the orchestrator and
    // the ops table live on the host-side OrchContext, which never enters this image.
    std::memcpy(upload_base, static_cast<const char *>(host_arena.base()) + layout.off_copied_begin, copied_bytes);
    const uint64_t compacted = sm_layout::compact_live_image(
        static_cast<const char *>(host_sm), task_capacity, bind_usage, heap_rebase, upload_base + copied_bytes
    );
    always_assert(compacted == image_bytes);

    const sm_layout::SegmentOffsets device_segments = sm_layout::segment_offsets(sm_layout::image_extents(bind_usage));
    for (auto &instance : plan.native_graph.instances) {
        const auto *storage =
            reinterpret_cast<const ChipTaskStorage *>(upload_base + copied_bytes + device_segments.storage) +
            instance.original_shell_id;
        const auto &payload = storage->payload;
        const auto &recorded_graph = plan.native_graph.templates[instance.template_index].graph;
        instance.boundary_tensor_count = static_cast<uint32_t>(payload.tensor_count);
        instance.boundary_scalar_count = static_cast<uint32_t>(payload.scalar_count);
        const auto image_address = [&](const void *address) {
            return reinterpret_cast<uint64_t>(device_sm) +
                   (static_cast<const char *>(address) - (upload_base + copied_bytes));
        };
        instance.boundary_tensors_address = payload.tensor_count == 0 ? 0 : image_address(payload.tensors.get());
        instance.boundary_scalars_address = payload.scalar_count == 0 ? 0 : image_address(payload.scalars.get());
        instance.heap_base = reinterpret_cast<uint64_t>(storage->task.packed_buffer_base);
        if (recorded_graph.required_heap > UINT64_MAX - instance.heap_base) return PTO_RUNTIME_ERR_INTERNAL;
        instance.args_base = instance.heap_base + recorded_graph.required_heap;
    }
    if (!create_scheduler_state(
            runtime, api, host_sm_handle, total_tasks, task_capacity, device_segments, plan.native_graph, plan.launches
        )) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Prepared, not published: `publish_run_image_impl` performs this write, and
    // records the BindArenaH2d segment that measures it. The pool counters travel
    // with the record because only this bind knows them; the rest of that
    // segment's attributes the publication rebuilds from `dev` and the length.
    runtime->set_pending_publication(
        arena_dev + layout.off_copied_begin, upload_base, upload_bytes, bind_usage.fanin_elems, bind_usage.tensor_elems,
        bind_usage.scalar_elems
    );
    return total_tasks;
}

int32_t run_host_orchestration(
    Runtime *runtime, const HostApi *api, HostTensorAccessor &tensor_access, RuntimeContext *rt,
    DeviceArena &host_arena, const RuntimeArenaLayout &layout, uint64_t sm_size, uint64_t task_capacity,
    void *host_orch_func_ptr, const ChipTaskArgs &orch_l2, HostPreparePlan &plan,
    const std::vector<wse::GlobalMemoryWindow> &global_windows, const std::vector<wse::KernelSyncWindow> &sync_windows,
    const std::vector<wse::SramAllocation> &sram, uint32_t device_id, const PlatformChipArgs &accepted
) {
    // The dep_gen graph belongs to the orchestration that is about to run.
    dep_gen_host_graph_begin_capture();

    // Init-on-write: descriptors, payloads, slot_states and task_states are
    // each written per task at submit and read only for [0, total_tasks). Zero
    // only the fixed-size header here; the per-slot segments are initialized in
    // orch::prepare_task and shipped bounded to total_tasks below.
    const sm_layout::SegmentOffsets sm_segs = sm_layout::segment_offsets(task_capacity);
    // Per-slot retained Host mirror, aligned to CHIP_ALIGN_SIZE. Each bind clears the header
    // and initializes every live segment prefix it publishes; earlier bytes do not carry over.
    void *host_sm = nullptr;
    if (api->acquire_sm_mirror(static_cast<size_t>(sm_size), CHIP_ALIGN_SIZE, &host_sm) != 0 || host_sm == nullptr) {
        LOG_ERROR("host-orch: host SM mirror of %" PRIu64 " bytes unavailable", sm_size);
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    std::memset(host_sm, 0, sm_segs.storage);

    // Re-point the orchestrator half at the host SM (scheduler keeps device SM).
    // Storage is retained per slot; the orchestrator and its context belong to this bind.
    auto scratch = api->get_orchestration_scratch();
    if (!scratch) {
        try {
            scratch = std::make_shared<OrchestrationScratch>();
        } catch (const std::bad_alloc &) {
            LOG_ERROR("host-orch: failed to allocate retained orchestration storage");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        api->set_orchestration_scratch(scratch);
    }
    auto &storage = *static_cast<OrchestrationScratch *>(scratch.get());
    OrchestratorState orchestrator{};
    const auto *entry_points = static_cast<const HostOrchEntryPoints *>(host_orch_func_ptr);
    WseLaunchState launch_state(
        global_windows, sync_windows, sram, device_id, orch_l2, accepted, entry_points->pool_count
    );
    storage.swap_storage(orchestrator);
    OrchContext orch_ctx{};
    orch_ctx.orchestrator = &orchestrator;
    RAIIScopeGuard retained_storage_return([&storage, &orchestrator]() {
        storage.swap_storage(orchestrator);
    });
    // The graph heap is allocated out of the HEAP_VIRTUAL_BASE window: its device
    // region is committed below, once this pass has revealed how many bytes it
    // actually needs, and compact_live_image moves every address the orchestrator
    // wrote onto the real base before the image travels.
    if (!orchestrator.init(host_sm, reinterpret_cast<void *>(HEAP_VIRTUAL_BASE), MAX_HEAP_CAPACITY, task_capacity)) {
        LOG_ERROR("host-orch: orchestrator init against host SM failed");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    // Initialize the host SM header (ring flow control) so submit_task can run.
    SharedMemoryHandle host_sm_handle;
    if (!host_sm_handle.init(host_sm, sm_size, task_capacity)) {
        LOG_ERROR("host-orch: host SM init failed");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    GraphImageArena graph_image_arena{};
    graph_image_arena.object_align = GRAPH_IMAGE_OBJECT_ALIGN;
    {
        void *staging = nullptr;
        size_t staging_bytes = 0;
        api->get_graph_staging(&staging, &staging_bytes);
        if (staging != nullptr && reinterpret_cast<uintptr_t>(staging) % graph_image_arena.object_align == 0) {
            graph_image_arena.base = static_cast<std::byte *>(staging);
            graph_image_arena.capacity = staging_bytes;
        }
    }

    GraphHostStatePtr graph_state = make_graph_host_state(graph_image_arena);
    if (!graph_state) {
        LOG_ERROR("host-orch: failed to allocate Graph host state");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    GraphHostStateBinding graph_binding(orchestrator, graph_state.get());

    // Install the ops table (host s_runtime_ops) and latch this run's cluster
    // counts. worker_count is published by DeviceRunner::prepare_launch_shape
    // before this bind, so the host orchestrator sees the same geometry the
    // AICPU re-derives from the handshake at boot.
    const int32_t block_dim = runtime->get_worker_count() / PLATFORM_CORES_PER_BLOCKDIM;
    if (block_dim < 1) {
        LOG_ERROR("host-orch: worker_count %d yields no clusters", runtime->get_worker_count());
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    orch_bind_ops(&orch_ctx);
    WseOrchOps orch_ops{};
    wse::bind_ops(&orch_ctx, orch_ops, launch_state);
    orch_ops.sram = &sram;
    if (runtime->callable_table_len() && runtime->callable_entry_table_addr()) {
        const auto *entries = reinterpret_cast<const uint64_t *>(runtime->callable_entry_table_addr());
        launch_state.registered_modes = wse::kernel_modes(entries, runtime->callable_table_len());
        launch_state.kernel_count = runtime->callable_table_len();
    }
    orchestrator.total_cluster_count = block_dim * PLATFORM_AIC_CORES_PER_BLOCKDIM;
    orchestrator.total_aiv_count = block_dim * PLATFORM_AIV_CORES_PER_BLOCKDIM;
    // Host get/set operates only on explicit HOST/NONE arguments. Uploaded
    // arguments and runtime outputs are DEVICE tensors and cannot be read here.
    if (entry_points->bind == nullptr) {
        LOG_ERROR("host-orch: orch .so framework_bind_orch_context was not resolved");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    orch_ctx.tensor_access = &tensor_access;
    // Bind the orchestration DSO's context used by inline rt_submit_* calls.
    entry_points->bind(&orch_ctx);

    // Finish the DSO's per-bind state on every exit, then unbind the stack-owned context.
    // The context remains reachable until finish returns.
    RAIIScopeGuard orch_finish([entry_points]() {
        entry_points->finish();
        entry_points->bind(nullptr);
    });

    const BindPhaseMark orch_phase = bind_phase_begin();
    {
        // Recorder jobs borrow this build's state and execute code from its SO.
        // Drain before commit can retire their entries, and before unwinding can
        // release graph_state, orchestrator, or the tensor-access views.
        RAIIScopeGuard recorder_completion([&orch_ctx]() {
            orch_ctx.ops->graph_record_wait(&orch_ctx);
        });
        rt_scope_begin(&orch_ctx);
        entry_points->entry(orch_l2);
        rt_scope_end(&orch_ctx);
    }
    rt_orchestration_done(&orch_ctx);
    rt->inline_completed_tasks = orchestrator.inline_completed_tasks;
#if SIMPLER_ORCH_PROFILING
    // Profiling reads reset these per-bind accumulators. Spans represent summed cost shares,
    // not overlapping time intervals, and remain visible when INFO logs are disabled.
    {
        const OrchProfilingData prof = orchestrator_get_profiling();
        const std::pair<const char *, uint64_t> steps[] = {
            {"alloc", prof.alloc_ns},   {"args", prof.args_ns},   {"lookup", prof.lookup_ns},
            {"insert", prof.insert_ns}, {"fanin", prof.fanin_ns},
        };
        for (const auto &step : steps) {
            if (step.second == 0) continue;
            LOG_TIMING("host-orch step=%s ns=%" PRIu64 " submits=%" PRId64, step.first, step.second, prof.submit_count);
        }
    }
#endif

    // A latched fatal means the graph in the mirror is not the graph the orchestration
    // described — a heap or tensormap exhaustion drops tasks, a fanin overflow drops
    // edges. Uploading it would launch the device on an incomplete graph and surface
    // the cause as whatever the device notices second, usually a scheduler timeout.
    if (orchestrator.is_fatal()) {
        // The latched code is the diagnosis, so it is what the caller sees — through the
        // same mapping the run path uses, since a caller cannot tell which of the two
        // noticed.
        const int32_t orch_error = orchestrator.fatal_code.load(std::memory_order_acquire);
        const int32_t status = runtime_status_from_error_code(orch_error);
        LOG_RUNTIME_FAILURE(orch_error, SIMPLER_ERROR_NONE, status);
        LOG_ERROR(
            "host-orch: refusing to upload an incomplete graph after %" PRIu64 " heap bytes",
            orchestrator.task_allocator.heap_used_bytes()
        );
        return status;
    }

    const int32_t total_tasks = orchestrator.task_allocator.active_count();
    {
        char attrs[kBindAttrsCapacity];
        snprintf(
            attrs, sizeof(attrs), "tasks=%" PRId32 " heap_used=%" PRIu64 " sm_mirror=%" PRIu64, total_tasks,
            orchestrator.task_allocator.heap_used_bytes(), sm_size
        );
        record_bind_phase(HostPhaseKind::BindHostOrch, orch_phase, attrs);
    }
    // After the span closes: the reduction walks a few hundred records and emits
    // five markers, which must not be charged to the bind it measures.

    // total_tasks sizes the bounded per-segment H2D copies below; a value outside
    // [0, task_capacity] would make those copies read/write out of bounds.
    if (total_tasks < 0 || static_cast<uint64_t>(total_tasks) > task_capacity) {
        LOG_ERROR("host-orch: total_tasks %d out of range [0, %" PRIu64 "]", total_tasks, task_capacity);
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    if (entry_points->pool_count && !launch_state.sram.active()) {
        LOG_ERROR("WSE orchestration did not bind its registered SRAM pools");
        return runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS);
    }
    if (launch_state.sram.active()) {
        try {
            launch_state.sram.finalize(orchestrator, launch_state.launches, total_tasks);
        } catch (const std::exception &e) {
            std::fprintf(stderr, "WSE SRAM binding failed: %s\n", e.what());
            return runtime_status_from_error_code(SIMPLER_ERROR_INVALID_ARGS);
        }
    }
    if (!bind_recorded_graphs(api, *graph_state, &plan.native_graph, total_tasks)) {
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    host_phase_trace_note_submitted(static_cast<uint64_t>(total_tasks));

    // The count travels inside the header the restack copies wholesale, which is
    // what lets the device bound its slot walks without a second
    // carrier. Written after the range check above, so the value the device reads
    // is one the segments are actually pitched to.
    reinterpret_cast<SharedMemoryHeader *>(host_sm)->tasks.total_tasks = total_tasks;

    // Only live task prefixes are compacted, pitched to total_tasks and copied together.
    // Every task ref directly indexes that same pitch and is below total_tasks.
    const uint64_t nt = static_cast<uint64_t>(total_tasks);
    // What this bind actually put in the pools. The orchestrator's cursors are the
    // exact populated extent of each one — no scan of the mirror is needed, and the
    // image ships that much rather than the worst case the mirror is dimensioned for.
    const OrchestratorState &orch_state = orchestrator;
    const sm_layout::BindUsage bind_usage{
        nt,
        static_cast<uint64_t>(orch_state.fanin_pool_cursor),
        static_cast<uint64_t>(orch_state.tensor_pool_cursor),
        static_cast<uint64_t>(orch_state.scalar_pool_cursor),
    };
    const uint64_t image_bytes = sm_layout::segment_offsets(sm_layout::image_extents(bind_usage)).end;
    runtime->dev.sm_image_bytes = image_bytes;

    // Commit grow-only arenas after orchestration determines image and heap sizes.
    // Even caller-owned outputs need a nonzero heap base for zero-length packed views.
    // Round capacity to base alignment so tail accesses remain within the committed span.
    const uint64_t heap_bytes = CHIP_ALIGN_UP(
        std::max<uint64_t>(orchestrator.task_allocator.heap_used_bytes(), CHIP_ALIGN_SIZE),
        DeviceArena::kDefaultBaseAlign
    );
    plan.host_sm = host_sm;
    plan.sm_size = sm_size;
    plan.task_capacity = task_capacity;
    plan.heap_bytes = heap_bytes;
    plan.image_bytes = image_bytes;
    plan.total_tasks = total_tasks;
    plan.bind_usage = bind_usage;
    plan.launches = std::move(launch_state.launches);
    return total_tasks;
}

// Re-enter only the resource commit. The callback and HOST copies have already
// completed, and their outputs stay owned by the slot while it waits.
int resume_host_plan(Runtime *runtime, const HostApi *api, const std::shared_ptr<HostPreparePlan> &plan) {
    if (plan->committed) return PTO_RUNTIME_ERR_INTERNAL;
    api->set_prepare_plan(plan);
    plan->resume(*runtime, *api);
    host_phase_trace_note_submitted(static_cast<uint64_t>(plan->total_tasks));
    if (plan->staging_bytes != 0) {
        void *staging = nullptr;
        size_t capacity = 0;
        api->get_retained_temp_buffer(&staging, &capacity);
        // The saved graph embeds device addresses, so its staging must stay in place across retries.
        if (staging != plan->staging_backing || capacity < plan->staging_bytes) return PTO_RUNTIME_ERR_INTERNAL;
        const int rc = api->acquire_retained_temp(plan->staging_bytes, &staging, &capacity);
        if (rc != 0) {
            if (rc == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) {
                if (api->get_prepare_plan() != plan) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
                plan->park(*runtime, *api);
            }
            return rc;
        }
        if (staging != plan->staging_backing || capacity < plan->staging_bytes) return PTO_RUNTIME_ERR_INTERNAL;
    }
    const int32_t result = commit_host_plan(runtime, api, *plan);
    if (result == SIMPLER_RUNTIME_ERR_RESOURCE_WAIT) {
        // A backend without retained-plan support must fail rather than invoke
        // an already completed callback again on the caller's retry.
        if (api->get_prepare_plan() != plan) return SIMPLER_RUNTIME_ERR_RESOURCE_UNAVAILABLE;
        plan->park(*runtime, *api);
        return result;
    }
    if (result < 0) return result;
    runtime->dev.host_total_tasks = result;
    void *device_arena = api->acquire_pooled_runtime_arena();
    if (device_arena == nullptr) return PTO_RUNTIME_ERR_INTERNAL;
    runtime->set_prebuilt_arena(device_arena, plan->layout.off_runtime);
    plan->committed = true;
    if (api->get_prepare_plan() != plan) {
        dep_gen_host_graph_restore_for_export(&plan->diagnostic_graph, plan->diagnostic_outcome);
    }
    return 0;
}

}  // namespace

// Registration retains kernel binaries and the Host orchestration DSO across runs.
// No per-run arguments are consumed; returns zero on success.
extern "C" int register_callable_impl(const ChipCallable *callable, const HostApi *api, CallableArtifacts *out) {
    if (callable == nullptr) {
        LOG_ERROR("Callable pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (api == nullptr || out == nullptr) {
        LOG_ERROR("HostApi or out is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    *out = CallableArtifacts{};
    try {
        EntryArgLimits::validate_signature(callable->sig_count(), callable->scalar_count());
    } catch (const std::invalid_argument &e) {
        LOG_ERROR("%s", e.what());
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    out->signature.assign(callable->signature(), callable->signature() + callable->sig_count());

    const auto *orch_so_binary = static_cast<const uint8_t *>(callable->binary_data());
    size_t orch_so_size = callable->binary_size();
    if (orch_so_binary == nullptr || orch_so_size == 0) {
        LOG_ERROR("Orchestration SO binary is required for host orchestration");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // build_hbg_callable prefixes a managed DSO with a versioned tag and
    // little-endian u16 pool count. Ordinary programs supply a bare DSO.
    int32_t pool_count = 0;
    constexpr char pool_tag[] = "WSEPOOL1";
    constexpr size_t tag_bytes = sizeof(pool_tag) - 1;
    constexpr size_t header_bytes = tag_bytes + sizeof(uint16_t);
    if (orch_so_size >= tag_bytes && std::memcmp(orch_so_binary, pool_tag, tag_bytes) == 0) {
        if (orch_so_size <= header_bytes) {
            LOG_ERROR("Missing WSE pool count or orchestration DSO");
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        pool_count = orch_so_binary[tag_bytes] | (int32_t{orch_so_binary[tag_bytes + 1]} << 8);
        const auto tensor_end = out->signature.end() - callable->scalar_count();
        if (!pool_count || pool_count > tensor_end - out->signature.begin() ||
            std::count(tensor_end - pool_count, tensor_end, ArgDirection::INOUT) != pool_count) {
            LOG_ERROR("WSE pool count %d disagrees with the registered signature", pool_count);
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
        orch_so_binary += header_bytes;
        orch_so_size -= header_bytes;
    }

    LOG_INFO("Registering %d kernel(s) in register_callable_impl", callable->child_count());
    if (upload_and_collect_child_addrs(
            callable, api, &out->kernel_addrs, &out->chip_buffer_dev, &out->chip_buffer_hash, &out->aicore_image_hash
        ) != 0) {
        LOG_ERROR("Failed to upload ChipCallable buffer");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (const ChildKernelAddr &c : out->kernel_addrs) {
        if (c.func_id < 0 || c.func_id >= CHIP_MAX_FUNC_ID) {
            LOG_ERROR("func_id=%d is out of range [0, %d)", c.func_id, CHIP_MAX_FUNC_ID);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
    }

    // Registration loads Host orchestration once; bind invokes its resolved entry per run.
    // The handle lives until callable unregistration or Worker finalization.
    {
        const char *orch_func_name = callable->func_name();
        if (orch_func_name == nullptr || orch_func_name[0] == '\0') {
            LOG_ERROR("host-orch: orchestration function name is empty");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        std::string so_path;
        if (!simpler::common::sim_host::create_temp_so_file(
                "/tmp/orch_so_XXXXXX", orch_so_binary, orch_so_size, &so_path
            )) {
            LOG_ERROR("host-orch: failed to materialize orchestration .so");
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        void *handle = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle == nullptr) {
            LOG_ERROR("host-orch: dlopen failed: %s", dlerror());
            unlink(so_path.c_str());
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        // Unlinked as soon as it is mapped: the handle keeps the image alive regardless of
        // path, and every failure return below then leaves nothing behind in /tmp.
        unlink(so_path.c_str());
        const char *bind_log_error = nullptr;
        if (simpler::log::bind_loaded_host_log_state(handle, HostLogger::get_instance().state(), &bind_log_error) !=
            0) {
            LOG_ERROR(
                "host-orch: failed to bind host-log state: %s",
                bind_log_error != nullptr ? bind_log_error : "unknown error"
            );
            dlclose(handle);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        void *entry = dlsym(handle, orch_func_name);
        if (entry == nullptr) {
            LOG_ERROR("host-orch: dlsym('%s') failed: %s", orch_func_name, dlerror());
            dlclose(handle);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        // The orch .so has its own framework_bind_orch_context and the context
        // pointer it sets (orchestration/common.cpp is compiled into it); resolve it
        // now so the per-run bind can set it before the .so's inline rt_submit_* run.
        void *bind_sym = dlsym(handle, "framework_bind_orch_context");
        if (bind_sym == nullptr) {
            LOG_ERROR("host-orch: orch .so does not export framework_bind_orch_context: %s", dlerror());
            dlclose(handle);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        auto finish = reinterpret_cast<OrchestrationFinishFunc>(dlsym(handle, "framework_finish_orch"));
        if (!finish) {
            LOG_ERROR("host-orch: orch .so does not export framework_finish_orch: %s", dlerror());
            dlclose(handle);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        // Prewarm the process-wide recorder pool during registration; failure refuses the callable
        // before any bind starts recording a Graph.
        if (!graph_recorder_prewarm()) {
            LOG_ERROR("host-orch: could not park the graph recorder pool");
            dlclose(handle);
            return PTO_RUNTIME_ERR_INTERNAL;
        }
        auto *eps = new HostOrchEntryPoints{};
        eps->pool_count = pool_count;
        eps->entry = reinterpret_cast<OrchestrationEntryFunc>(entry);
        eps->bind = reinterpret_cast<OrchestrationBindFunc>(bind_sym);
        eps->finish = finish;
        out->host_dlopen_handle = handle;
        out->host_orch_func_ptr = eps;
        LOG_INFO("host-orch: loaded orchestration entry '%s' on host", orch_func_name);
    }
    LOG_INFO("Orchestration SO: %zu bytes uploaded", orch_so_size);
    return 0;
}

// WSE PE dispatch uses registration-owned resolved kernel entry addresses.
extern "C" bool runtime_uses_callable_entry_table_impl() { return true; }

// Bind arguments and prepare graph storage against registration-owned callable entries.
// Returns zero on success; publication and output delivery are separate operations.
extern "C" int bind_callable_to_runtime_impl(
    Runtime *runtime, const HostApi *api, const PlatformChipArgs *orch_args, void *host_orch_func_ptr,
    const WorkerLayout *worker_layout, const std::vector<wse::GlobalMemoryWindow> &global_windows,
    const std::vector<wse::KernelSyncWindow> &sync_windows, const std::vector<wse::SramAllocation> &sram,
    uint32_t device_id
) {
    if (worker_layout == nullptr) return PTO_RUNTIME_ERR_INVALID_STATE;
    if (runtime == nullptr) {
        LOG_ERROR("Runtime pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (api == nullptr) {
        LOG_ERROR("HostApi pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (orch_args == nullptr) {
        LOG_ERROR("orch_args pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (orch_args->scalar_count() < 0 || orch_args->scalar_count() > EntryArgLimits::kMaxScalarArgs) {
        LOG_ERROR("Invalid WSE scalar count=%d", orch_args->scalar_count());
        return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
    }
    const int transfer_status = validate_program_tensor_transfers(orch_args, true);
    if (transfer_status != 0) return transfer_status;
    // host_build_graph host-orch: register_callable_impl resolved the
    // orchestration entry on the host and passed it here as host_orch_func_ptr;
    // it is run below (after the arena is built) against a host SM mirror.
    int tensor_count = orch_args->tensor_count();
    int scalar_count = orch_args->scalar_count();
    LOG_INFO("RT2 bind: %d tensors + %d scalars, host orchestration mode", tensor_count, scalar_count);

    // Only the successful attempt borrows the accepted descriptors. The graph
    // keeps its bound addresses even if the caller relocates the argument container.
    const auto commit = [&](const std::shared_ptr<HostPreparePlan> &plan) {
        const int rc = resume_host_plan(runtime, api, plan);
        if (rc == 0 && plan->staging_bytes != 0) runtime->bind_host_args(*orch_args);
        return rc;
    };

    if (auto saved = api->get_prepare_plan()) {
        const auto plan = std::static_pointer_cast<HostPreparePlan>(saved);
        if (plan->committed) return PTO_RUNTIME_ERR_INTERNAL;
        host_phase_trace_begin(api);
        const int rc = commit(plan);
        if (rc != 0) host_phase_trace_end(api);
        return rc;
    }

    // Rebinding an unpublished run must not replace its source or device owners.
    if (runtime->pending_publication().bytes != 0 || !runtime->pending_publication().prerequisites.empty()) {
        LOG_ERROR("bind_callable_to_runtime_impl: unpublished metadata still belongs to this run");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    host_phase_trace_begin(api);
    bool prepared = false;
    auto host_phase_guard = RAIIScopeGuard([runtime, api, &prepared]() {
        if (!prepared) {
            runtime->clear_pending_publication();
            runtime->clear_prepared_publication();
            host_phase_trace_end(api);
        }
    });

    const uint64_t task_capacity = worker_layout->task_capacity;

    // Build device args: copy from input, replace host tensor pointers with device pointers
    PlatformChipArgs device_args;

    // Explicit HOST/NONE views are validated before any tensor copy and remain
    // bound until all host recording threads have finished.
    HostTensorAccessor tensor_access;
    for (int i = 0; i < tensor_count; ++i) {
        const ChipTensor &t = orch_args->tensor(i);
        if (t.address_space == AddressSpace::HOST && t.transfer == TensorTransfer::NONE &&
            !tensor_access.add(t, t.direction())) {
            LOG_ERROR("host-orch: invalid or overlapping HOST argument %d", i);
            return PTO_RUNTIME_ERR_INVALID_ARGUMENT;
        }
    }

    runtime->clear_host_args();

    // Clear scheduler bootstrap before bind can fail or free a predecessor's allocation.
    runtime->publish_scheduler_bootstrap(0, 0);

    // Retained input backing is grow-only and owned by the pipeline slot.
    // The run holds the slot through result validation; other reservations use distinct slots.
    const BindPhaseMark args_phase = bind_phase_begin();
    RetainedTempBump bump;
    const size_t required_temp_bytes = packed_temp_bytes(orch_args);
    if (const int rc = bump.begin_status(api, required_temp_bytes); rc != 0) {
        return rc;
    }
    uint64_t h2d_bytes = 0;
    int h2d_tensors = 0;
    ProgramInputCopies copies(*api);
    for (int i = 0; i < tensor_count; i++) {
        ChipTensor t = orch_args->tensor(i);

        // Caller tensors are the one class of address orchestration sees that this
        // pass did not mint, so this is where they are checked against the virtual
        // heap window they must stay below — an address inside it would be rebased
        // as if it were a graph-heap allocation.
        if (t.is_device_memory()) {
            always_assert(t.buffer.addr < HEAP_VIRTUAL_BASE && "caller tensor reaches into the virtual heap window");
            LOG_DEBUG("  ChipTensor %d: child memory, pass-through (0x%" PRIx64 ")", i, t.buffer.addr);
            device_args.add_tensor(t);
            continue;
        }

        if (t.transfer == TensorTransfer::NONE) {
            device_args.add_tensor(t);
            continue;
        }

        void *host_ptr = reinterpret_cast<void *>(static_cast<uintptr_t>(t.buffer.addr));
        size_t size = static_cast<size_t>(t.nbytes());
        // An empty tensor addresses nothing, so it takes no slice and carries a
        // null address rather than one aliasing the next tensor's.
        if (size == 0) {
            t.address_space = AddressSpace::DEVICE;
            t.transfer = TensorTransfer::NONE;
            t.buffer.addr = 0;
            device_args.add_tensor(t);
            continue;
        }

        void *dev_ptr = bump.acquire(size);
        if (dev_ptr == nullptr) {
            LOG_ERROR(
                "Retained temp buffer slice miss for tensor %d: bytes=%zu offset=%zu capacity=%zu", i, size,
                bump.next_offset(), bump.capacity()
            );
            return PTO_RUNTIME_ERR_INTERNAL;
        }

        const bool needs_copy_in = t.direction() != ArgDirection::OUT;
        if (needs_copy_in) {
            const int rc = copies.add(i, dev_ptr, host_ptr, size, &bump);
            if (rc != 0) {
                LOG_ERROR("Failed to copy tensor %d in to the device", i);
                return PTO_RUNTIME_ERR_INTERNAL;
            }
            h2d_bytes += static_cast<uint64_t>(size);
            ++h2d_tensors;
        }
        LOG_DEBUG("  ChipTensor %d: %zu bytes at %p", i, size, dev_ptr);

        t.address_space = AddressSpace::DEVICE;
        t.transfer = TensorTransfer::NONE;
        t.buffer.addr = reinterpret_cast<uint64_t>(dev_ptr);
        always_assert(t.buffer.addr < HEAP_VIRTUAL_BASE && "an argument slice reaches into the virtual heap window");
        device_args.add_tensor(t);
    }
    if (copies.flush() != 0) {
        LOG_ERROR("Failed to copy packed Program inputs to the device");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    for (int i = 0; i < scalar_count; i++) {
        device_args.add_scalar(orch_args->scalar(i));
    }
    {
        char attrs[kBindAttrsCapacity];
        snprintf(attrs, sizeof(attrs), "ntensor=%d h2d=%d bytes=%" PRIu64, tensor_count, h2d_tensors, h2d_bytes);
        record_bind_phase(HostPhaseKind::BindArgs, args_phase, attrs);
    }

    // The runner owns pooled heap and runtime arenas across binds; finalization releases them.
    // Orchestration measures their sizes before setup_static_arena commits them.
    uint64_t sm_size = SharedMemoryHandle::calculate_size(task_capacity);

    const BindPhaseMark arena_build_phase = bind_phase_begin();
    auto plan = std::make_shared<HostPreparePlan>();
    plan->staging_bytes = RetainedTempBump::allocation_bytes(required_temp_bytes);
    plan->staging_backing = bump.backing();
    DeviceArena &host_arena = plan->host_arena;
    RuntimeArenaLayout &layout = plan->layout;
    // Calendar rows live in Core SRAM; shared Host arena headers require no ready-queue slots.
    layout = runtime_reserve_layout(host_arena, task_capacity, ReadyQueueCapacities{});
    if (host_arena.commit(DeviceArena::kDefaultBaseAlign) == nullptr) {
        LOG_ERROR("Failed to commit host arena for prebuilt runtime image");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    {
        char attrs[kBindAttrsCapacity];
        snprintf(attrs, sizeof(attrs), "bytes=%" PRIu64, static_cast<uint64_t>(layout.arena_size));
        record_bind_phase(HostPhaseKind::BindArenaBuild, arena_build_phase, attrs);
    }

    // Set up orchestration state (consumed by the host orchestrator below)
    runtime->set_orch_args(device_args);

    // -------------------------------------------------------------------------
    // Build the prebuilt runtime-arena image on host.
    //
    // We pre-compute every byte the AICPU's runtime arena would otherwise have
    // to write at boot: layout offsets, sub-structure init data, and pointers
    // back to the SM / GM heap. Then we rtMemcpy the image into the pooled
    // runtime-arena region that DeviceRunner keeps alive across runs. AICPU
    // boot becomes attach + wire (cheap pointer fixup) + sm_handle->init (SM
    // reset) + a handful of device-only field fixups.
    // -------------------------------------------------------------------------
    const BindPhaseMark runtime_init_phase = bind_phase_begin();
    RuntimeContext *rt = runtime_init_data_from_layout(host_arena, layout);
    runtime_wire_arena_pointers(host_arena, layout, rt);
    record_bind_phase(HostPhaseKind::BindRuntimeInit, runtime_init_phase);

    // Run Host orchestration against its mirror and build the PE execution image.
    // Registration guarantees a nonnull Host entry; absence is an error, not a fallback.
    if (host_orch_func_ptr == nullptr) {
        LOG_ERROR("host-orch: orchestration entry points were not resolved");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    {
        ChipTaskArgs orch_l2;
        orch_l2.create_from_entry_storage(runtime->get_orch_args());
        int32_t total_tasks = run_host_orchestration(
            runtime, api, tensor_access, rt, host_arena, layout, sm_size, task_capacity, host_orch_func_ptr, orch_l2,
            *plan, global_windows, sync_windows, sram, device_id, *orch_args
        );
        const BindPhaseMark view_close_phase = bind_phase_begin();
        tensor_access.close();
        record_bind_phase(HostPhaseKind::BindHostViewClose, view_close_phase, "");
        if (total_tasks < 0) {
            LOG_ERROR("host-orch: orchestration run failed");
            return total_tasks;
        }
        runtime->dev.host_total_tasks = total_tasks;
        LOG_INFO("host-orch: submitted %d tasks on host", total_tasks);
    }

    plan->diagnostic_outcome = dep_gen_host_graph_take(&plan->diagnostic_graph);
    plan->park(*runtime, *api);
    const int commit_rc = commit(plan);
    if (commit_rc != 0) return commit_rc;

    LOG_INFO("Device orchestration ready: %d tensors + %d scalars", tensor_count, scalar_count);

    prepared = true;
    return 0;
}

// Publish metadata in dependency order. Failure consumes remaining sources;
// destination ownership ends only during failed-prepare cleanup.
extern "C" int publish_run_image_impl(Runtime *runtime, const HostApi *api) {
    if (runtime == nullptr || api == nullptr) {
        LOG_ERROR("publish_run_image_impl: null runtime or HostApi");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    auto host_phase_guard = RAIIScopeGuard([api]() {
        host_phase_trace_end(api);
    });
    auto publication = runtime->take_pending_publication();
    if (publication.bytes == 0 || publication.device_target == nullptr || publication.source == nullptr) {
        LOG_ERROR("publish_run_image_impl: no prepared runtime image to publish");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // Host templates remain valid through SRAM execution-image construction.
    for (const auto &region : publication.prerequisites)
        std::memcpy(region.device_target, region.source, region.bytes);
    const BindPhaseMark h2d_phase = bind_phase_begin();
    // This is the Host preparation template; the PE executor builds its SRAM image before GO.
    std::memcpy(publication.device_target, publication.source, publication.bytes);
    {
        // The image size and the task count are on the descriptor this bind
        // filled, and the copied zone is what the length has left over, so only
        // the pool counters had to travel.
        const uint64_t image_bytes = runtime->dev.sm_image_bytes;
        const uint64_t copied_bytes = publication.bytes - image_bytes;
        // Put dest before the eight counters so truncation cannot hide the publication address.
        char attrs[kBindAttrsCapacity];
        snprintf(
            attrs, sizeof(attrs),
            "dest=%p nt=%" PRIu64 " bytes=%" PRIu64 " copied=%" PRIu64 " sm=%" PRIu64 " args=%" PRIu64 "/%" PRIu64
            "/%" PRIu64,
            publication.device_target, static_cast<uint64_t>(runtime->dev.host_total_tasks), publication.bytes,
            copied_bytes, image_bytes, publication.fanin_elems, publication.tensor_elems, publication.scalar_elems
        );
        record_bind_phase(HostPhaseKind::BindArenaH2d, h2d_phase, attrs, publication.bytes);
    }
    if (auto saved = api->get_prepare_plan()) {
        // Keep diagnostics owned by the plan until publication succeeds. An
        // unpublished abort or failed copy must not strand its graph in TLS.
        const auto plan = std::static_pointer_cast<HostPreparePlan>(saved);
        dep_gen_host_graph_restore_for_export(&plan->diagnostic_graph, plan->diagnostic_outcome);
    }
    runtime->retain_prepared_publication(std::move(publication));
    return 0;
}

// Inputs are already staged before Host orchestration during bind.
// This bind and its graph belong to one run, so no separate copy-in is required.
extern "C" int copy_in_run_inputs_impl(const Runtime * /*runtime*/, const HostApi * /*api*/) { return 0; }

// Release run-owned tensor bindings and scheduler bootstrap independently of output delivery.
extern "C" int release_run_bindings_impl(Runtime *runtime, const HostApi *api) {
    if (runtime == nullptr || api == nullptr) {
        LOG_ERROR("release_run_bindings_impl: null runtime or HostApi");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    // Close only this run's trace; another run may already own the recorder.
    host_phase_trace_end(api);
    runtime->clear_pending_publication();
    runtime->clear_prepared_publication();
    runtime->clear_host_args();
    runtime->publish_scheduler_bootstrap(0, 0);
    // Each bind clears and repopulates the dispatch table from retained callable entries.
    // Registration backing stays pooled until unregistration or finalization.
    return 0;
}

// The PE drain supplies the execution status. The scheduler header may belong to a successor.
// This function releases nothing; release_run_bindings_impl retires its storage.
extern "C" int copy_back_run_outputs_impl(const Runtime *runtime, const HostApi *api, int execution_rc, int launched) {
    if (runtime == nullptr && execution_rc == 0) {
        LOG_ERROR("Runtime pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }
    if (api == nullptr) {
        LOG_ERROR("HostApi pointer is null");
        return PTO_RUNTIME_ERR_INTERNAL;
    }

    int rc = 0;

    LOG_INFO("=== Copying Results Back to Host ===");

    if (launched == 0 || execution_rc != 0) {
        LOG_WARN("Skipping tensor copy-back because execution failed");
    } else {
        rc = copy_back_host_outputs(*runtime, *api);
    }

    LOG_INFO("=== Result Copy-Back Complete ===");

    return rc;
}

// host_build_graph resolves orchestration on the host, but the A5 platform
// exports the topology query entry used before the first normal launch.
extern "C" const char *const *runtime_extra_aicpu_symbols(size_t *count) {
    static const char *const kExtra[] = {"simpler_aicpu_query_topology"};
    if (count != nullptr) {
        *count = sizeof(kExtra) / sizeof(kExtra[0]);
    }
    return kExtra;
}
