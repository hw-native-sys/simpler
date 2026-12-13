# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host thread operations and invocation metadata."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from simpler_setup.tools.containment import _HOST_IDENTITY_FIELDS
from simpler_setup.tools.strace_timing import (
    _PIPELINE_IDENTITY_FIELDS,
    _parsed_attrs,
    load_host_phase_records,
    parse_spans,
)

HOST_METADATA_PHASES = frozenset({"chip.run", "chip.run.runner_run"})
HOST_TAIL_PHASES = frozenset({"node.complete", "node.post_fence_retirement"})


def capture_context(directory):
    directory = Path(directory)
    records = directory / "host_phase_records.jsonl"
    if not records.is_file():
        return None
    passes = load_host_phase_records([records])
    for one in passes:
        if any(type(one.get(field)) is not int or one[field] <= 0 for field in ("pid", "inv")):
            raise ValueError(f"invalid Host phase identity in {records}")
    spans = []

    for log in directory.glob("host_clock_alignment.*.log"):
        with log.open() as stream:
            spans.extend(parse_spans(stream))
    passes_by_invocation = defaultdict(list)
    for one in passes:
        passes_by_invocation[one["pid"], one["inv"]].append(one)
    spans_by_invocation = defaultdict(list)
    runs = []
    points = []
    roots = defaultdict(list)
    launches = defaultdict(list)
    for span in spans:
        if span.is_device:
            continue
        spans_by_invocation[span.pid, span.inv].append(span)
        if span.name == "chip.run":
            roots[span.pid, span.inv].append(span)
        if span.name == "chip.run.runner_run.aicpu_launch":
            launches[span.pid, span.inv].append(span)
    fields = _HOST_IDENTITY_FIELDS
    for key, candidates in roots.items():
        if len(candidates) != 1 or len(launches[key]) != 1:
            continue
        attrs = _parsed_attrs(candidates[0])
        if not all(type(attrs.get(k)) is int for k in fields):
            continue
        identity = dict(os_pid=key[0], host_invocation=key[1], **{k: attrs[k] for k in fields})
        stamp = launches[key][0].ts
        runs.append(dict(identity, start_ns=stamp))
        points.append(dict(name="dispatch", ts_ns=stamp, args=identity))
        for one in passes_by_invocation[key]:
            one["identity"] = identity
    for one in passes:
        one["records"].extend(
            dict(
                phase=span.name,
                start_ns=span.ts,
                end_ns=span.ts + span.dur,
                tid=span.tid,
                detail=0,
            )
            for span in spans_by_invocation[one["pid"], one["inv"]]
        )
    return {"passes": passes, "native_invocations": dict(runs=runs, point_timestamps=points, detail_pid=1)}


def _metadata(pid, tid, label, order):
    return [
        dict(ph="M", name="thread_name", pid=pid, tid=tid, args={"name": label}),
        dict(
            ph="M",
            name="thread_sort_index",
            pid=pid,
            tid=tid,
            args={"sort_index": order},
        ),
    ]


def _thread_role(phases, name):
    if name == "hbg-recorder" or phases & {"record_sub_task", "build_graph_image"}:
        return "Graph recorder"
    if "host_orch" in phases:
        return "HBG bind / orchestration"
    if phases & {"node.dispatch", "node.frame_submit", "node.complete"}:
        return "Host scheduler / endpoint"
    if phases & {"node.submit", "node.graph_build", "program.l3_dispatch", "worker.execute_step"}:
        return "Host facade / execution"
    if any(p.startswith("engine.") for p in phases):
        return "Serving engine"
    if phases & {"qwen.metadata", "worker.prepare_step", "qwen.prepare"}:
        return "Serving input preparation"
    return name


def host_orch_events(passes, origin_ns):
    events = []
    inventory = {}
    for one in passes:
        for thread in one.get("threads", []):
            inventory[(one["pid"], thread["tid"])] = thread["name"]
        for record in one["records"]:
            key = one["pid"], record.get("tid", one["pid"])
            inventory.setdefault(key, "host")
    activity = defaultdict(set)
    for one in passes:
        for record in one["records"]:
            activity[(one["pid"], record.get("tid", one["pid"]))].add(record["phase"])
    roles = {key: _thread_role(activity[key], name) for key, name in inventory.items()}
    hidden_threads = {key for key, phases in activity.items() if phases and phases <= HOST_TAIL_PHASES}
    lanes = {key: 100000 + i for i, key in enumerate(sorted(inventory)) if key not in hidden_threads}
    for key, tid in lanes.items():
        pid, os_tid = key
        events += _metadata(1, tid, f"Host PID {pid} / TID {os_tid} / {roles[key]} / {inventory[key]}", tid)
    for one in passes:
        begins = [r for r in one["records"] if r["phase"] == "graph_begin"]
        submits = [r for r in one["records"] if r["phase"] == "graph_submit"]
        for record in one["records"]:
            if record["phase"] in HOST_METADATA_PHASES | HOST_TAIL_PHASES:
                continue
            os_tid = record.get("tid", one["pid"])
            graph_key = record.get("detail") if record["phase"] in {"graph_begin", "record_handoff"} else None
            if record["phase"] == "graph_submit":
                enclosing = [
                    r
                    for r in begins
                    if r.get("tid") == record.get("tid")
                    and r["start_ns"] <= record["start_ns"] <= record["end_ns"] <= r["end_ns"]
                ]
                if len(enclosing) == 1:
                    graph_key = enclosing[0]["detail"]
            if record["phase"] == "build_graph_image" and record.get("submit_index") is not None:
                origins = [r for r in submits if r.get("submit_index") == record["submit_index"]]
                if len(origins) == 1:
                    enclosing = [
                        r
                        for r in begins
                        if r.get("tid") == origins[0].get("tid")
                        and r["start_ns"] <= origins[0]["start_ns"] <= origins[0]["end_ns"] <= r["end_ns"]
                    ]
                    if len(enclosing) == 1:
                        graph_key = enclosing[0]["detail"]
            if record["phase"] == "chip.run.runner_run.aicpu_launch" or record["end_ns"] <= record["start_ns"]:
                continue
            events.append(
                dict(
                    ph="X",
                    dur=(record["end_ns"] - record["start_ns"]) / 1000,
                    pid=1,
                    tid=lanes[(one["pid"], os_tid)],
                    name=record["phase"],
                    cat="host_operation",
                    ts=(record["start_ns"] - origin_ns) / 1000,
                    args=dict(
                        **{k: one["identity"][k] for k in _PIPELINE_IDENTITY_FIELDS if k in one.get("identity", {})},
                        os_pid=one["pid"],
                        os_tid=os_tid,
                        host_invocation=one["inv"],
                        phase=record["phase"],
                        detail=record.get("detail"),
                        graph_key=graph_key,
                        submit_index=record.get("submit_index"),
                        thread_name=inventory[(one["pid"], os_tid)],
                        thread_role=roles[(one["pid"], os_tid)],
                        evidence=record.get("evidence", "host_phase_records"),
                        context_attributes=record.get("attributes"),
                        time_kind=record.get("time_kind", "operation wall interval"),
                        breakdown=record.get("breakdown"),
                        step_id=record.get("step_id"),
                        buffer_slot=record.get("buffer_slot"),
                    ),
                )
            )
    return events, inventory
