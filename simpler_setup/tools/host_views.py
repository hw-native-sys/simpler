# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Host operations grouped by real OS process and thread."""

import argparse
import copy
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .host_correlation import step_run_label

PHASE_LABELS = {
    "args": "Arguments",
    "arena_build": "Arena Build",
    "runtime_init": "Runtime Setup",
    "host_orch": "Host Orch",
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
    "chip.run.bind": "Native Prepare",
    "chip.run.stage_inputs": "Stage Inputs",
    "chip.run.prepare_execution": "Prepare Execution",
    "chip.run.publish_image": "Publish Image",
}


def _source_name(event):
    return event.get("args", {}).get("source_event_name", event["name"])


def _buffer(event):
    return _source_name(event).startswith("chip.run.host_phase.") or any(
        event.get("args", {}).get(key) == "host_phase_records" for key in ("source", "evidence", "src")
    )


def _role(events, runtime=None):
    names = {_source_name(e) for e in events}
    if any(e.get("args", {}).get("host_phase_thread") == "graph_record_worker" for e in events):
        return "Graph Recorder"
    if any(n.startswith("engine.") for n in names):
        return "Engine Main"
    if names & {"worker.prepare_step", "worker.input_resolve", "qwen.prepare", "qwen.metadata"}:
        return "Serving Input Prepare"
    if names & {"node.graph_build", "node.submit"}:
        return "L3 Facade"
    if any(n.startswith("node.") for n in names):
        return "L3 Scheduler"
    if any(n.startswith("chip.run") for n in names) or any(e.get("cat") == "host_prepare_summary" for e in events):
        return "L2 Host Main" if runtime == "tensormap_and_ringbuffer" else "L2 Orch Main"
    return "Host Thread"


def _process_role(events):
    names = {_source_name(e) for e in events}
    if any(n.startswith("engine.") for n in names):
        return "Engine", 0
    if any(n.startswith("node.") for n in names):
        return "L3 Worker", 1
    if any(n.startswith("chip.run") for n in names) or any(
        e.get("cat") in {"host_inflight", "host_prepare_summary"} for e in events
    ):
        return "L2 Chip Worker / Host", 2
    return "Host Process", 3


def _actor(event):
    args = event.get("args", {})
    pid = args.get("os_pid")
    tid = args.get("os_tid")
    if (
        type(pid) is not int
        or pid <= 0
        or (event.get("cat") not in {"host_inflight", "host_device_execution"} and (type(tid) is not int or tid <= 0))
    ):
        raise ValueError("Host event requires a real OS PID/TID")
    return pid, tid


def _event_key(event, origin):
    pid, tid = _actor(event)
    return pid, tid, _source_name(event), origin + round(event["ts"] * 1000), round(event["dur"] * 1000)


def _supply_events(events: list[dict[str, Any]], records, metadata):
    origin = metadata["timeline_origin_ns"]
    window = metadata.get("host_async", {})
    source_origin = metadata.get("split_view", {}).get("source_timeline_origin_ns")
    lower = window.get("window_start_ns", origin if source_origin is None else source_origin)
    upper = window.get("window_end_ns")
    if upper is None:
        upper = origin + round(max((e["ts"] + e["dur"] for e in events), default=0) * 1000)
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
                if candidate.get("cat") != "host_inflight":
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


def _present(event, role):
    args = event["args"]
    name = _source_name(event)
    args.update(source_event_name=name, thread_role=role)
    args.pop("display_group", None)
    args.pop("detail_group", None)
    if event.get("cat") == "host_device_execution":
        event["name"] = f"run{args['run_id']} Chip Execution"
    elif event.get("cat") == "host_inflight":
        event["name"] = f"run{args['run_id']} Call Outstanding"
        args["time_kind"] = "Host launch to L3 completion observation"
        args["observation_scope"] = "includes launch, device work, runtime completion and notification"
    else:
        label = PHASE_LABELS.get(args.get("phase"), LOG_LABELS.get(name, name))
        if event.get("cat") == "host_prepare_summary":
            label = "Native Prepare"
        prefix = f"run{args['run_id']} " if args.get("run_id") is not None else ""
        if not prefix:
            step = args.get("step_id") if args.get("step_id") is not None else args.get("step")
            prefix = f"step{step} " if step is not None else ""
        event["name"] = prefix + label
    if "correlation_original_name" in args:
        args["correlation_original_name"] = event["name"]
    event["name"] = step_run_label(event["name"], args)
    if "await" in name or args.get("phase") == "recording_wait":
        args["time_kind"] = "elapsed wait and result application"
        args["cpu_utilization_available"] = False
        event["cname"] = "cq_build_abandoned"
    elif event.get("cat") == "host_inflight":
        event["cname"] = "cq_build_abandoned"
    elif event.get("cat") == "host_device_execution":
        event["cname"] = "good"
    else:
        event["cname"] = {
            "Graph Recorder": "rail_animation",
            "L2 Orch Main": "cq_build_running",
            "L2 Host Main": "cq_build_running",
            "L3 Facade": "rail_response",
            "Serving Input Prepare": "good",
        }.get(role, "generic_work")
        event["cname"] = {
            "graph_begin": "cq_build_running",
            "graph_submit": "rail_response",
            "submit_task": "rail_response",
            "build_graph_image": "cq_build_passed",
            "graph_pack": "cq_build_attempt_runnable",
            "arena_h2d": "good",
        }.get(args.get("phase"), event["cname"])
    return event


def _input_intervals(source, metadata):
    previous = metadata.get("host_views", {})
    points = copy.deepcopy(previous.get("source_points", []))
    flows = copy.deepcopy(previous.get("source_flows", []))
    events = []
    for event in source["traceEvents"]:
        phase = event.get("ph")
        if phase == "M":
            continue
        if phase in {"s", "t", "f"}:
            flows.append(dict(source_event=copy.deepcopy(event), timeline_origin_ns=metadata.get("timeline_origin_ns")))
            continue
        if phase not in {"X", "i", "I"}:
            raise ValueError("Host process layout requires Host intervals or points")
        if phase in {"i", "I"} or event["dur"] == 0:
            points.append(
                dict(
                    source_event=copy.deepcopy(event), ts_ns=metadata["timeline_origin_ns"] + round(event["ts"] * 1000)
                )
            )
            continue
        if event["dur"] < 0:
            raise ValueError("Host interval duration is negative")
        _actor(event)
        events.append(copy.deepcopy(event))
    return events, points, flows


def _assign_actor(event):
    pid, tid = _actor(event)
    event["pid"] = pid
    if event.get("cat") == "host_inflight":
        slot = event["args"].get("slot_id")
        if type(slot) is not int or slot < 0:
            raise ValueError("Host call state requires a slot identity")
        event["tid"] = -2 - 2 * slot
        event["args"]["track_kind"] = "logical state"
    elif event.get("cat") == "host_device_execution":
        device = event["args"].get("device_id")
        if type(device) is not int or device < 0:
            raise ValueError("chip execution requires a device identity")
        event["tid"] = -1 - 2 * device
        event["args"]["track_kind"] = "device observation"
    else:
        event["tid"] = tid
        event["args"]["track_kind"] = "OS thread"
    return pid


def organize_host_trace(source, *, buffer_detail=True, supply_records=()) -> dict[str, Any]:
    """Preserve interval boundaries while grouping measured actors by OS PID/TID."""
    metadata = copy.deepcopy(source.get("metadata", {}))
    events, points, flows = _input_intervals(source, metadata)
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
        processes[_assign_actor(event)].append(event)
    output = []
    descriptions = []
    order = {
        "Engine Main": 0,
        "Serving Input Prepare": 0,
        "L3 Facade": 1,
        "L3 Scheduler": 2,
        "L2 Orch Main": 0,
        "L2 Host Main": 0,
        "Graph Recorder": 1,
        "Host Thread": 3,
        "Call State": 9,
        "Chip Execution": 8,
    }
    process_roles = {pid: _process_role(members) for pid, members in processes.items()}
    sorted_pids = sorted(processes, key=lambda pid: (process_roles[pid][1], pid))
    for index, pid in enumerate(sorted_pids):
        members = processes[pid]
        process_role, _ = process_roles[pid]
        label = f"{process_role} / PID {pid}"
        output += [
            dict(ph="M", pid=pid, name="process_name", args=dict(name=label)),
            dict(ph="M", pid=pid, name="process_sort_index", args=dict(sort_index=index)),
        ]
        threads = defaultdict(list)
        for event in members:
            threads[event["tid"]].append(event)
        roles = {
            tid: ("Chip Execution" if items[0].get("cat") == "host_device_execution" else "Call State")
            if tid < 0
            else _role(items, metadata.get("runtime"))
            for tid, items in threads.items()
        }
        for rank, tid in enumerate(sorted(threads, key=lambda t: (order[roles[t]], (-2 - t) // 2 if t < 0 else t))):
            if roles[tid] == "Chip Execution":
                label = f"Chip Execution / device {(-1 - tid) // 2} [device observation]"
            elif tid < 0:
                label = f"Slot {(-2 - tid) // 2} / Call Outstanding [state]"
            else:
                label = f"{roles[tid]} / TID {tid}"
            output += [
                dict(ph="M", pid=pid, tid=tid, name="thread_name", args=dict(name=label)),
                dict(ph="M", pid=pid, tid=tid, name="thread_sort_index", args=dict(sort_index=rank)),
            ]
            output.extend(_present(e, roles[tid]) for e in sorted(threads[tid], key=lambda e: (e["ts"], -e["dur"])))
        descriptions.append(
            dict(
                os_pid=pid,
                role=process_role,
                physical_threads=sorted(t for t in threads if t > 0),
                logical_state_tracks=sorted(t for t in threads if t < 0),
            )
        )
    # Perfetto interprets negative TIDs as the process's main thread.
    logical = sorted({(e["pid"], e["tid"]) for e in output if e.get("tid", 0) < 0})
    next_tid = max([*processes, *(t for p in descriptions for t in p["physical_threads"])], default=0) + 1
    display_ids = {key: next_tid + index for index, key in enumerate(logical)}
    for event in output:
        key = event.get("pid"), event.get("tid")
        if key in display_ids:
            event.setdefault("args", {})["source_logical_track"] = event["tid"]
            event["tid"] = display_ids[key]
    for process in descriptions:
        process["logical_state_tracks"] = [
            display_ids[process["os_pid"], tid] for tid in process["logical_state_tracks"]
        ]
    metadata["host_views"] = dict(
        layout="os_process_threads",
        buffer_detail=buffer_detail,
        processes=descriptions,
        timestamp_semantics="original Host CLOCK_MONOTONIC intervals",
        interval_accounting="nested spans are inclusive; call states are elapsed observations",
    )
    if supply is not None:
        metadata["host_views"]["supply_records"] = supply
    if points:
        metadata["host_views"]["source_points"] = points
    if flows:
        metadata["host_views"]["source_flows"] = flows
    return dict(source, traceEvents=output, metadata=metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--buffer-detail", choices=["include", "omit"], default="include")
    parser.add_argument("--supply-records", type=Path, action="append", default=[])
    args = parser.parse_args()

    def records():
        for path in args.supply_records:
            with path.open() as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)

    document = organize_host_trace(
        json.loads(args.input.read_text()),
        buffer_detail=args.buffer_detail == "include",
        supply_records=records() if args.supply_records else (),
    )
    stream = args.output.open("x")
    try:
        with stream:
            json.dump(document, stream, separators=(",", ":"))
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
