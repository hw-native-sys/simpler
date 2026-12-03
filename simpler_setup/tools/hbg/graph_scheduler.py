# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Graph lifecycle detail nested in its recorded AICPU scheduler thread."""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from itertools import accumulate
from typing import Any

from .phases import MARKER_PHASES
from .task_id import Space, TaskId

INITIALIZATION_PHASES = frozenset({"graph_shell_init", "graph_topology_init"})
PHASES = MARKER_PHASES | INITIALIZATION_PHASES | {"graph_prepare"}
COLORS = (
    "rail_animation",
    "good",
    "terrible",
    "thread_state_running",
    "cq_build_running",
    "cq_build_passed",
    "rail_response",
    "cq_build_attempt_runnable",
    "thread_state_runnable",
    "cq_build_failed",
)


def collect_instances(tasks, scheduler_phases):
    instances: dict[tuple[int, int], dict[str, Any]] = defaultdict(
        lambda: dict(rows=[], phases=defaultdict(list), prepare_actors=set(), completion_actors=set())
    )
    for thread, records in enumerate(scheduler_phases or []):
        for record in records:
            if record.get("phase") not in PHASES:
                continue
            outer = TaskId.parse(record.get("task_id"))
            if outer is None or outer.space() != Space.GLOBAL or outer.raw >> TaskId.PARENT_SHIFT:
                continue
            group = instances[(record["run_epoch"], outer.local_id())]
            group["phases"][record["phase"]].append(dict(record, scheduler_thread=thread))
            if record["phase"] in INITIALIZATION_PHASES | {"graph_localize", "graph_prepare", "graph_publish"}:
                group["prepare_actors"].add(thread)
            if record["phase"] in {"graph_complete", "graph_external_ready"}:
                group["completion_actors"].add(thread)
    for task in tasks:
        parsed = TaskId.parse(task.get("task_id"))
        if parsed is not None and parsed.space() == Space.SUB_TASK:
            instances[(task["run_epoch"], parsed.parent_id())]["rows"].append(task)
    for (epoch, outer), group in instances.items():
        group.update(epoch=epoch, outer=outer)
        for records in group["phases"].values():
            records.sort(key=lambda r: r["start_time_us"])
        if group["rows"]:
            group["execution"] = (
                min(r["start_time_us"] for r in group["rows"]),
                max(r["end_time_us"] for r in group["rows"]),
            )
        prepare = group["phases"]["graph_prepare"]
        if prepare:
            group["preparation"] = (prepare[0]["start_time_us"], max(r["end_time_us"] for r in prepare))
    by_run = defaultdict(list)
    for group in instances.values():
        by_run[group["epoch"]].append(group)
    for groups in by_run.values():
        groups.sort(
            key=lambda g: (0, g["execution"][0], g["outer"]) if "execution" in g else (1, g["outer"], g["outer"])
        )
        for index, group in enumerate(groups):
            group["index"] = index
    return sorted(instances.values(), key=lambda g: (str(g["epoch"]), g["index"]))


def _group_args(group):
    p = group["phases"]
    localize = p["graph_localize"]
    publish = p["graph_publish"]
    ready = p["graph_external_ready"]
    execution = group.get("execution")
    prepared = group.get("preparation")
    initialization = localize + [r for kind in INITIALIZATION_PHASES for r in p[kind]]
    initialization_start = min((r["start_time_us"] for r in initialization), default=None)
    initialization_end = max((r["end_time_us"] for r in initialization), default=None)
    preparation_starts = [r["start_time_us"] for r in initialization] + ([prepared[0]] if prepared else [])
    preparation_start = min(preparation_starts, default=None)
    finish = p["graph_complete"]
    return dict(
        dependencies_ready_us=ready[0]["start_time_us"] if ready else None,
        dependencies_ready_semantics="post-open observation; sampled after the external readiness gate opens",
        ready_to_start_delta_semantics="observation-to-start delta; may be negative under concurrent scheduling",
        first_runnable_us=None,
        first_runnable_evidence="not independently recorded; external readiness does not imply runnable task",
        first_start_us=execution[0] if execution else None,
        last_end_us=execution[1] if execution else None,
        graph_finish_start_us=finish[0]["start_time_us"] if finish else None,
        graph_finish_end_us=finish[-1]["end_time_us"] if finish else None,
        ready_to_first_start_us=execution[0] - ready[0]["start_time_us"] if execution and ready else None,
        last_end_to_finish_us=finish[0]["start_time_us"] - execution[1] if finish and execution else None,
        finish_meaning="Graph completion and consumer-release processing interval; logical completion occurs within it",
        completion_handoff_us=(
            p["graph_complete"][0]["start_time_us"] - execution[1] if p["graph_complete"] and execution else None
        ),
        first_prepare_us=prepared[0] if prepared else None,
        first_preparation_us=preparation_start,
        initialization_start_us=initialization_start,
        initialization_end_us=initialization_end,
        run_epoch=group["epoch"],
        outer_task_id=group["outer"],
        graph_index=group["index"],
        graph_index_basis=(
            "observed first-physical-start order"
            if execution
            else "outer-task-id order after physically observed Graphs"
        ),
        hardware_preparation="AICPU",
        hardware_execution="AIC/AIV",
        hardware_completion="AICPU",
        preparation_threads=sorted(group["prepare_actors"]),
        completion_threads=sorted(group["completion_actors"]),
        physical_record_count=len(group["rows"]),
        visible_compute_tasks=len(
            {parsed.local_id() for t in group["rows"] if (parsed := TaskId.parse(t["task_id"])) is not None}
        ),
        logical_task_count=localize[0]["tasks_processed"] if localize else None,
        first_publish_us=publish[0]["start_time_us"] if publish else None,
        first_publish_end_us=publish[0]["end_time_us"] if publish else None,
        prepared_end_us=prepared[1] if prepared else None,
        external_ready_us=ready[0]["start_time_us"] if ready else None,
        release_to_first_execution_us=execution[0] - ready[0]["start_time_us"] if execution and ready else None,
        preparation_to_execution_us=execution[0] - prepared[1] if execution and prepared else None,
        missing_evidence=[
            name
            for name, present in [
                ("preparation", prepared),
                ("physical_execution", execution),
                ("external_ready", ready),
                ("completion", p["graph_complete"]),
            ]
            if not present
        ],
    )


def _preparation_bursts(groups):
    # A context ends when another Graph takes over the same preparation thread.
    preparation_order = defaultdict(list)
    for group in groups:
        for record in group["phases"]["graph_prepare"]:
            preparation_order[record["scheduler_thread"]].append(
                (record["start_time_us"], record["end_time_us"], group["epoch"], group["outer"])
            )
    context_ids = {}
    for thread, records in preparation_order.items():
        previous = None
        burst = -1
        for start, end, epoch, outer in sorted(records):
            identity = epoch, outer
            if identity != previous:
                burst += 1
                previous = identity
            context_ids[thread, epoch, outer, start, end] = burst
    return context_ids


def _publication_indices(records):
    by_thread = defaultdict(list)
    for record in records:
        by_thread[record["scheduler_thread"]].append(record)
    return {
        thread: (
            [record["start_time_us"] for record in publications],
            list(accumulate((record["end_time_us"] - record["start_time_us"] for record in publications), initial=0)),
        )
        for thread, publications in by_thread.items()
    }


def integrate_graph_scheduler(
    trace, scheduler_phases, tasks, *, tid_for_thread, scheduler_streams=None, worker_tid_for_task=None
):
    """Render Graph preparation contexts and lifecycle operations on their owner thread."""
    groups = collect_instances(tasks, scheduler_phases)
    existing = trace["traceEvents"]
    streams = scheduler_streams or []
    existing = [
        e
        for e in existing
        if not (
            e.get("pid") == 2
            and e.get("ph") == "X"
            and e.get("args", {}).get("phase") in INITIALIZATION_PHASES | {"graph_prepare", "graph_publish"}
        )
    ]
    context_ids = _preparation_bursts(groups)
    additions = []
    summaries = []
    labels = {
        "graph_localize": ("localize", "Graph Init", "cq_build_running"),
        "graph_shell_init": ("shell_init", "Shell Init", "cq_build_running"),
        "graph_topology_init": ("topology_init", "Topology Init", "cq_build_attempt_runnable"),
        "graph_complete": ("completion", "Graph Finish", "good"),
        "graph_external_ready": ("release", "Dependencies Ready", "rail_response"),
    }
    for group in groups:
        common = _group_args(group)
        group["summary"] = common
        summaries.append(common)
        prepared_by_thread = defaultdict(list)
        color = COLORS[group["index"] % len(COLORS)]
        for record in group["phases"]["graph_prepare"]:
            thread = record["scheduler_thread"]
            if thread < len(streams) and streams[thread].get("producer") == "aicore":
                continue
            start, end = record["start_time_us"], record["end_time_us"]
            burst = context_ids[thread, group["epoch"], group["outer"], start, end]
            prepared_by_thread[thread, burst].append(record)
        for phase, (stage, label, override) in labels.items():
            for record in group["phases"][phase]:
                thread = record["scheduler_thread"]
                if thread < len(streams) and streams[thread].get("producer") == "aicore":
                    continue
                start, end = record["start_time_us"], record["end_time_us"]
                count = record.get("tasks_processed", 0)
                args = dict(
                    common,
                    stage=stage,
                    phase=phase,
                    scheduler_thread=thread,
                    tasks_processed=count,
                    evidence="recorded runtime interval",
                )
                if stage == "release":
                    args["interval_meaning"] = "marker recording interval; gate processing duration unavailable"
                if stage == "localize":
                    children = [
                        r
                        for kind in INITIALIZATION_PHASES
                        for r in group["phases"][kind]
                        if r["scheduler_thread"] == thread
                    ]
                    args["recorded_localize_duration_us"] = end - start
                    args["interval_meaning"] = "initialization envelope; Shell Init and Topology Init are not additive"
                    start = min([start] + [r["start_time_us"] for r in children])
                    end = max([end] + [r["end_time_us"] for r in children])
                if end < start or (end == start and stage != "release"):
                    continue
                tid = tid_for_thread(thread)
                name = f"G{group['index']} / t{group['outer']} {label}"
                additions.append(
                    dict(
                        ph="X",
                        cat="graph_scheduler",
                        pid=2,
                        tid=tid,
                        ts=start,
                        dur=end - start,
                        name=name,
                        cname=override or color,
                        args=args,
                    )
                )
        publication_indices = _publication_indices(group["phases"]["graph_publish"])
        for (thread, burst), records in prepared_by_thread.items():
            start = min(r["start_time_us"] for r in records)
            end = max(r["end_time_us"] for r in records)
            if end <= start:
                continue
            starts, prefix_sums = publication_indices.get(thread, ((), (0,)))
            first = bisect_left(starts, start)
            last = bisect_left(starts, end)
            additions.append(
                dict(
                    ph="X",
                    cat="graph_scheduler",
                    pid=2,
                    tid=tid_for_thread(thread),
                    ts=start,
                    dur=end - start,
                    name=f"G{group['index']} / t{group['outer']} Prepare & Publish",
                    cname=color,
                    args=dict(
                        common,
                        stage="prepare_context",
                        scheduler_thread=thread,
                        preparation_burst=burst,
                        preparation_slice_count=len(records),
                        publication_slice_count=last - first,
                        recorded_publish_phase_sum_us=prefix_sums[last] - prefix_sums[first],
                        recorded_prepare_phase_sum_us=sum(r["end_time_us"] - r["start_time_us"] for r in records),
                        interval_meaning="elapsed preparation context; includes gaps; not continuous CPU utilization",
                    ),
                )
            )
    # Stable start/end ordering establishes parent-before-child containment in Chrome trace importers.
    scheduler = [e for e in existing if e.get("pid") == 2 and e.get("ph") == "X"] + additions
    scheduler.sort(key=lambda e: (e["ts"], -e["dur"], e.get("args", {}).get("stage") != "prepare_context"))
    trace["traceEvents"] = [e for e in existing if not (e.get("pid") == 2 and e.get("ph") == "X")] + scheduler
    trace.setdefault("metadata", {})["graph_scheduler"] = dict(
        identity="run_epoch, outer_task_id",
        instances=summaries,
        layout="Graph Init and Prepare & Publish on the recorded scheduler thread",
        interval_accounting="inclusive nesting; parent and child durations are not additive",
    )
    if worker_tid_for_task is not None:
        trace["traceEvents"] += graph_execution_milestones(groups, worker_tid_for_task)
    preparation_threads = {t for group in groups for t in group["prepare_actors"]}
    aicpu_threads = [
        t for t in range(len(scheduler_phases or [])) if t >= len(streams) or streams[t].get("producer") != "aicore"
    ]
    owner = max(preparation_threads or set(aicpu_threads), default=None)
    if owner is not None:
        parent_tid = tid_for_thread(owner)
        occupied = {e.get("tid") for e in trace["traceEvents"] if e.get("pid") == 2}
        base = parent_tid + 1
        while base in occupied or base + 1 in occupied:
            base += 1
        place_graph_lifecycle_summary(trace, tid_base=base, parent_tid=parent_tid, thread=owner)
    return trace


def graph_execution_milestones(groups, worker_tid_for_task):
    """Mark physical Graph boundaries on the actual first/last executing core."""
    events = []
    for group in groups:
        if not group["rows"]:
            continue
        first = min(group["rows"], key=lambda r: (r["start_time_us"], r["core_id"], r["task_id"]))
        last = max(group["rows"], key=lambda r: (r["end_time_us"], -r["core_id"], -r["task_id"]))
        for key, label, row, field in [
            ("first_start", "First Start", first, "start_time_us"),
            ("last_end", "Last End", last, "end_time_us"),
        ]:
            events.append(
                dict(
                    ph="i",
                    s="t",
                    cat="graph_milestone",
                    pid=4,
                    tid=worker_tid_for_task(row),
                    ts=row[field],
                    name=f"G{group['index']} / t{group['outer']} {label}",
                    cname="rail_response",
                    args=dict(
                        group["summary"],
                        milestone=key,
                        physical_task_id=row["task_id"],
                        core_id=row["core_id"],
                        core_type=row.get("core_type"),
                        evidence="physical kernel boundary",
                        time_kind="timestamp",
                    ),
                )
            )
    return events


def place_graph_lifecycle_summary(trace, *, tid_base, parent_tid, thread):
    """Group lifecycle observations without claiming an additional hardware actor."""
    labels = ("Dependencies Ready / First Start / Last End", "Graph Finish")
    moved = 0
    for event in trace["traceEvents"]:
        args = event.get("args", {})
        stage = args.get("stage")
        if event.get("cat") == "graph_milestone":
            row = 0
        elif event.get("pid") == 2 and stage in {"release", "completion"}:
            row = 0 if stage == "release" else 1
        else:
            continue
        args.update(
            source_view=event["pid"],
            source_track=event["tid"],
            display_resource=f"Sched_{thread} Graph lifecycle summary; actual execution actors retained separately",
        )
        event.update(pid=2, tid=tid_base + row)
        if stage == "release":
            args.update(
                recorded_marker_duration_us=event.pop("dur", 0),
                time_kind="timestamp",
                interval_meaning="post-open readiness observation; may follow a concurrently dispatched kernel",
            )
            event.update(ph="i", s="t")
        moved += 1
    if moved:
        for row, label in enumerate(labels):
            trace["traceEvents"].extend(
                [
                    dict(
                        ph="M",
                        pid=2,
                        tid=tid_base + row,
                        name="thread_name",
                        args=dict(name=f"Sched_{thread} / {label} [logical summary]"),
                    ),
                    dict(
                        ph="M",
                        pid=2,
                        tid=tid_base + row,
                        name="thread_sort_index",
                        args=dict(sort_index=tid_base + row),
                    ),
                ]
            )
        trace["metadata"]["graph_scheduler"]["lifecycle_display"] = dict(
            pid=2,
            tracks=[tid_base + i for i in range(2)],
            parent_track=parent_tid,
            kind="logical summary",
            actual_actors="retained in event details",
        )
    return trace
