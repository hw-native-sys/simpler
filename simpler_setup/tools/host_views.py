# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host operations on OS threads and elapsed invocation stacks in each process."""

import copy
import json
from collections import defaultdict
from typing import Any

from .host_correlation import step_run_label
from .strace_timing import HOST_ORCH_LABELS, external_producer, node_span_leaf

PHASE_LABELS = {
    "args": "Arguments",
    "arena_build": "Arena Build",
    "runtime_init": "Runtime Setup",
    "host_orch": "Graph Build",
    "alloc_tensors": "Allocate Tensors",
    "submit_task": "Submit Task",
    "submit_admit": "Admit Graph",
    "graph_begin": "Graph Construction",
    "graph_submit": "Submit Graph",
    "generated_args": "Generate Arguments",
    "record_handoff": "Recorder Handoff",
    "record_sub_task": "Record Subtask",
    "build_graph_image": "Build Graph Image",
    "graph_commit": "Commit Graph",
    "recording_wait": "Wait Recorder",
    "graph_pack": "Graph Pack",
    "host_view_close": "Close Host View",
    "static_arena": "Static Arena",
    "shared_mem": "Shared Memory",
    "gm_heap": "Device Heap",
    "arena_h2d": "Image H2D",
    "image_stage": "Image Stage",
}
LOG_LABELS = {
    "engine.command_build": "Build Command",
    "engine.dispatch": "Dispatch Command",
    "engine.await_apply": "Wait Result",
    "worker.prepare_step": "Prepare Step",
    "worker.input_resolve": "Resolve Inputs",
    "qwen.prepare": "Prepare Model Inputs",
    "qwen.metadata": "Prepare Metadata",
    "qwen.ticket_snapshot": "Snapshot Inputs",
    "node.graph_build": "L3 Build",
    "node.submit": "Submit",
    "node.dispatch": "Dispatch",
    "node.frame_submit": "Publish Frame",
    "node.activate": "Activate",
    **HOST_ORCH_LABELS,
    "chip.run": "Host call",
    "chip.run.runner_run": "Host runner",
    "chip.run.bind": "Native Prepare",
    "chip.run.stage_inputs": "Stage Inputs",
    "chip.run.prepare_execution": "Prepare Execution",
    "chip.run.publish_image": "Publish Image",
}
STREAM_CATEGORIES = {"host_device_execution", "host_device_phase", "host_aicore_execution"}


def _source_name(event):
    return event.get("args", {}).get("source_event_name", event["name"])


def _buffer(event):
    return _source_name(event).startswith("chip.run.host_phase.") or any(
        event.get("args", {}).get(key) == "host_phase_records" for key in ("source", "evidence", "src")
    )


def _actor(event):
    args = event.get("args", {})
    pid = args.get("os_pid")
    tid = args.get("os_tid")
    if (
        type(pid) is not int
        or pid <= 0
        or (event.get("cat") not in STREAM_CATEGORIES and (type(tid) is not int or tid <= 0))
    ):
        raise ValueError("Host event requires a real OS PID/TID")
    return pid, tid


def _event_key(event, origin):
    pid, tid = _actor(event)
    return pid, tid, _source_name(event), origin + round(event["ts"] * 1000), round(event.get("dur", 0) * 1000)


def _supply_events(events: list[dict[str, Any]], records, metadata):
    origin = metadata["timeline_origin_ns"]
    window = metadata.get("host_async", {})
    source_origin = metadata.get("split_view", {}).get("source_timeline_origin_ns")
    lower = window.get("window_start_ns", origin if source_origin is None else source_origin)
    upper = window.get("window_end_ns")
    if upper is None:
        upper = origin + round(max((e["ts"] + e.get("dur", 0) for e in events), default=0) * 1000)
    metadata.setdefault("host_async", {}).update(window_start_ns=lower, window_end_ns=upper)
    indexed = None
    seen = {}
    points = []
    for record in records:
        start, end = record["start_ns"], record["end_ns"]
        if end < start:
            raise ValueError("supply record ends before it starts")
        if start >= upper or end < lower:
            continue
        key = record["pid"], record["tid"], record["name"], start, end - start
        if key in seen:
            if seen[key] != record:
                raise ValueError("conflicting supply records share an interval")
            continue
        seen[key] = record
        attrs = {
            k: copy.deepcopy(v) for k, v in record.items() if k not in {"name", "pid", "tid", "start_ns", "end_ns"}
        }
        attrs.update(
            os_pid=record["pid"], os_tid=record["tid"], source_event_name=record["name"], source="host_supply_records"
        )
        if start == end:
            points.append(dict(name=record["name"], ts_ns=start, args=attrs))
            continue
        if indexed is None:
            indexed = defaultdict(list)
            for candidate in events:
                indexed[_event_key(candidate, origin)].append(candidate)
        matches = indexed.get(key, [])
        if not matches:
            event = dict[str, Any](
                ph="X",
                pid=record["pid"],
                tid=record["tid"],
                name=record["name"],
                ts=(start - origin) / 1000,
                dur=(end - start) / 1000,
                cat="host_operation",
                args={},
            )
            events.append(event)
            matches = [event]
        for event in matches:
            for field, value in attrs.items():
                if field == "source":
                    event["args"].setdefault("source", value)
                    event["args"]["supply_evidence"] = value
                    continue
                existing = event["args"].get(field)
                if existing is not None and existing != value:
                    raise ValueError(f"supply field contradicts Host event: {field}")
                event["args"][field] = value
    return dict(matched_intervals=len(seen) - len(points), point_timestamps=points)


def _present(event, role, resident_runs):
    args = event["args"]
    name = _source_name(event)
    args.update(source_event_name=name, thread_role=role)
    args.pop("display_group", None)
    args.pop("detail_group", None)
    category = event.get("cat")
    if category in STREAM_CATEGORIES or (category == "host_lifetime" and name in LOG_LABELS):
        prefix = (
            f"inv{args['host_invocation']}"
            if "host_invocation" in args and not args.get("run_id")
            else f"run{args['run_id']}"
        )
        if category == "host_device_execution":
            label = args.get("dl", "AICPU_RunWall").replace("_", " ")
            args["measurement"] = (
                "Onboard RunWall spans the first AICPU callback entry to the last pre-return timestamp, "
                "including filtered callbacks."
            )
        elif category == "host_device_phase":
            label = args["dl"].replace("_", " ")
        elif category == "host_aicore_execution":
            label = "AICore Compute"
            args["measurement"] = "First kernel start to last output fence across AICores, including scheduling gaps"
        else:
            label = LOG_LABELS[name]
        event["name"] = f"{prefix} {label}"
    else:
        label = PHASE_LABELS.get(args.get("phase"), LOG_LABELS.get(name, name))
        if category == "host_async_span":
            label = name if external_producer(name) else str(args["hi"])
        if node_span_leaf(name) == "register_dependencies" and "state" in args:
            label = f"Register Dependencies {args['state']}"
        prefix = f"run{args['run_id']} " if args.get("run_id") is not None else ""
        if args.get("run_id") == 0 and args.get("host_invocation") and name.startswith("chip.run."):
            prefix = f"inv{args['host_invocation']} "
        if not prefix:
            step = args.get("step_id") if args.get("step_id") is not None else args.get("step")
            prefix = f"step{step} " if step is not None else ""
        event["name"] = prefix + label
    run = args.get("run_id")
    dispatch = args.get("dispatch_id")
    if dispatch and run in resident_runs:
        event["name"] = f"run{run} / dispatch{dispatch} {label}"
    member = args.get("group_index")
    if isinstance(member, int) and member >= 0 and name in {"node.dispatch", "node.complete"}:
        event["name"] += f" [member {member}]"
    if "correlation_original_name" in args:
        args["correlation_original_name"] = event["name"]
    event["name"] = step_run_label(event["name"], args)
    if category in STREAM_CATEGORIES:
        event["cname"] = "good" if category == "host_aicore_execution" else "rail_animation"
    elif category in {"host_lifetime", "host_async_span"}:
        event["cname"] = "cq_build_running" if "hp" in args else "rail_response"
    return event


def _input_intervals(source, metadata):
    """Pair scoped anchors by token and leave the emitting thread's scope intact."""
    previous = metadata.get("host_views", {})
    points = copy.deepcopy(previous.get("source_points", []))
    flows = copy.deepcopy(previous.get("source_flows", []))
    omitted = copy.deepcopy(previous.get("omitted_intervals", []))
    events = []
    pairs = defaultdict(lambda: ([], []))
    for record in source["traceEvents"]:
        phase = record.get("ph")
        if phase == "M":
            continue
        if phase in {"s", "t", "f"}:
            flows.append(
                dict(source_event=copy.deepcopy(record), timeline_origin_ns=metadata.get("timeline_origin_ns"))
            )
            continue
        if phase not in {"X", "i", "I"}:
            raise ValueError("Host process layout requires Host intervals or points")
        event = copy.deepcopy(record)
        pid, _ = _actor(event)
        args = event["args"]
        for side, field in enumerate(("hb", "he")):
            if field not in args:
                continue
            track, _, token = str(args.pop(field)).rpartition(":")
            if not track or ":" in track or not token:
                raise ValueError("invalid async anchor")
            pairs[pid, track, token][side].append(event)
        if event.get("dur", 0) < 0:
            raise ValueError("Host interval duration is negative")
        if args.get("hk") == "m":
            continue
        if args.get("hk") == "i" or phase in {"i", "I"} or (event["dur"] == 0 and ("hf" in args or "ho" in args)):
            event.update(ph="i", s="t")
            event.pop("dur", None)
        elif event["dur"] == 0:
            points.append(dict(source_event=event, ts_ns=metadata["timeline_origin_ns"] + round(event["ts"] * 1000)))
            continue
        events.append(event)
    for (pid, track, token), (starts, ends) in pairs.items():
        if len(starts) != 1 or len(ends) != 1 or starts[0]["ts"] >= ends[0]["ts"]:
            omitted.append(dict(pid=pid, track=track, token=token, begins=len(starts), ends=len(ends)))
            continue
        begin, end = starts[0], ends[0]
        args = {k: v for k, v in begin["args"].items() if k not in {"hk", "hf", "ho", "hi"}}
        args.update(ht=track, hi=token, end_tid=end["args"]["os_tid"])
        duration = round(end["ts"] * 1000) - round(begin["ts"] * 1000)
        events.append(
            dict(
                ph="X",
                pid=pid,
                tid=0,
                name=token,
                cat="host_async_span",
                ts=begin["ts"],
                dur=duration / 1000,
                args=args,
            )
        )
    return events, points, flows, omitted


def _start(event):
    return round(event["ts"] * 1000)


def _end(event):
    return _start(event) + round(event.get("dur", 0) * 1000)


def _interval_order(event):
    args = event["args"]
    return _start(event), -_end(event), args.get("depth", 0), str(args.get("hi", "")), _source_name(event)


def _validate_stack(events):
    """A crossing on a real TID is a capture error, never a new thread."""
    stack = []
    for event in events:
        while stack and _end(stack[-1]) <= _start(event):
            stack.pop()
        if stack and _end(event) > _end(stack[-1]):
            raise ValueError(
                f"crossing scopes on PID {event['pid']} TID {event['tid']}: "
                f"{_source_name(stack[-1])} and {_source_name(event)}"
            )
        stack.append(event)


def _logical_rows(name, events):
    """Partition independent roots and place explicitly nested spans with their parent."""
    by_id = {}
    serial = {event["args"].get("hs", 0) for event in events}
    if len(serial) != 1 or not serial.issubset({0, 1}):
        raise ValueError(f"inconsistent layout for {name}")
    for event in events:
        args = event["args"]
        if "hi" in args:
            key = str(args["hi"])
            if key in by_id:
                raise ValueError(f"duplicate interval ID on {name}: {key}")
            by_id[key] = event
    roots = []
    children = defaultdict(list)
    for event in events:
        args = event["args"]
        parent = by_id.get(str(args["hp"])) if "hp" in args else None
        if parent is None:
            if "hp" in args:
                args["missing_parent"] = True
            roots.append(event)
        else:
            if _start(event) < _start(parent) or _end(event) > _end(parent):
                raise ValueError(f"logical child lies outside its parent on {name}")
            children[id(parent)].append(event)

    # Siblings on a call stack must not have overlapping lifetimes. A root
    # without an explicit parent owns its own row even when fully contained.
    rows = []
    ends = []
    for root in sorted(roots, key=_interval_order):
        lane = next((i for i, t in enumerate(ends) if t <= _start(root)), len(rows))
        if lane == len(rows):
            if rows and 1 in serial:
                raise ValueError(f"overlap on serial track {name}")
            rows.append([])
            ends.append(0)
        ends[lane] = _end(root)
        pending = [root]
        while pending:
            event = pending.pop()
            rows[lane].append(event)
            nested = sorted(children.pop(id(event), []), key=_interval_order)
            if any(_end(a) > _start(b) for a, b in zip(nested, nested[1:])):
                raise ValueError(f"overlapping child intervals on {name}")
            pending.extend(reversed(nested))
    if children:
        raise ValueError(f"cyclic parent references on {name}")
    return rows


def _label(items, field, default):
    names = {str(e["args"][field]).replace("_", " ") for e in items if field in e["args"]}
    # A process or thread may perform more than one role during its lifetime.
    if names:
        return " / ".join(sorted(names))
    producers = {external_producer(_source_name(e)) for e in items}
    if len(producers) == 1 and None not in producers:
        return f"External {producers.pop()}"
    return default


def _process_tracks(members):
    threads = defaultdict(list)
    tracks = defaultdict(list)
    for event in members:
        args = event["args"]
        if "ht" in args:
            track = str(args["ht"])
            if not track:
                raise ValueError("empty logical track")
            args["track_kind"] = (
                "device observation" if event.get("cat") in STREAM_CATEGORIES else "logical observation"
            )
            tracks[track].append(event)
        else:
            args["track_kind"] = "OS thread"
            event["tid"] = args["os_tid"]
            threads[event["tid"]].append(event)
    for tid, items in sorted(threads.items()):
        role = _label(items, "hn", "Main Thread" if tid == items[0]["pid"] else "Host Thread")
        items.sort(key=_interval_order)
        _validate_stack(items)
        yield tid, role, items
    for name, items in sorted(tracks.items(), key=lambda item: (item[1][0]["args"].get("hs", 0), item[0])):
        for index, row in enumerate(_logical_rows(name, items)):
            label = name.replace("_", " ")
            if index:
                label += f" / lane {index + 1}"
            yield None, label, row


def _multi_dispatch_runs(events):
    """A resident L3 may issue many dispatches with the same run ID."""
    dispatches = defaultdict(set)
    for event in events:
        args = event["args"]
        if args.get("run_id") and args.get("dispatch_id"):
            dispatches[args["run_id"]].add(args["dispatch_id"])
    return {run for run, ids in dispatches.items() if len(ids) > 1}


def organize_host_trace(source, *, buffer_detail=True, supply_records=()) -> dict[str, Any]:
    """Preserve interval boundaries while grouping measured actors by OS PID/TID."""
    metadata = copy.deepcopy(source.get("metadata", {}))
    events, points, flows, omitted = _input_intervals(source, metadata)
    supply = copy.deepcopy(metadata.get("host_views", {}).get("supply_records"))
    if supply_records:
        current = _supply_events(events, supply_records, metadata)
        supply_points = (supply or {}).get("point_timestamps", []) + current["point_timestamps"]
        current["point_timestamps"] = list(
            {json.dumps(point, sort_keys=True): point for point in supply_points}.values()
        )
        supply = current
    if not buffer_detail:
        events = [e for e in events if not _buffer(e)]
    processes = defaultdict(list)
    for event in events:
        event["pid"], _ = _actor(event)
        processes[event["pid"]].append(event)
    output = []
    descriptions = []
    next_tid = max([*processes, *(e["args"].get("os_tid") or 0 for e in events)], default=0) + 1
    for index, (pid, members) in enumerate(sorted(processes.items())):
        role = _label(members, "hz", "Host Process")
        if pid in metadata.get("chip_processes", ()) and not any("hz" in e["args"] for e in members):
            role = "L2 Worker"
        output += [
            dict(ph="M", pid=pid, name="process_name", args=dict(name=f"{role} / PID {pid}")),
            dict(ph="M", pid=pid, name="process_sort_index", args=dict(sort_index=index)),
        ]
        resident_runs = _multi_dispatch_runs(members)
        description = dict(os_pid=pid, role=role, physical_threads=[], logical_state_tracks=[])
        for rank, (tid, label, items) in enumerate(_process_tracks(members)):
            thread_role = label
            if tid is None:
                tid = next_tid
                next_tid += 1
                description["logical_state_tracks"].append(tid)
                for event in items:
                    event["tid"] = tid
            else:
                description["physical_threads"].append(tid)
                label += f" / TID {tid}"
            output += [
                dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=label)),
                dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=rank)),
            ]
            output.extend(_present(e, thread_role, resident_runs) for e in items)
        descriptions.append(description)
    metadata["host_views"] = dict(
        layout="os_process_threads",
        buffer_detail=buffer_detail,
        processes=descriptions,
        omitted_intervals=omitted,
        timestamp_semantics="Host CLOCK_MONOTONIC with device envelopes placed on the Host clock",
        interval_accounting="nested spans are inclusive",
    )
    if supply is not None:
        metadata["host_views"]["supply_records"] = supply
    if points:
        metadata["host_views"]["source_points"] = points
    if flows:
        metadata["host_views"]["source_flows"] = flows
    return dict(source, traceEvents=output, metadata=metadata)
