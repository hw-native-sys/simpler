# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Render dispatch-bound startup, Block and Device Group barrier evidence."""

import argparse
import json
import re
from pathlib import Path

from .barrier_records import IDENTITY, associate, endpoint, kernel_key, read_records
from .memory_capture import RUN, dispatch_files


def _events(rows, kernels, rounds, lanes, origin, *, include_kernels, bound_only=False):
    result, flow = [], 0

    def span(row, end, name, category, **extra):
        pid, tid = lanes[endpoint(row)]
        return {
            "ph": "X",
            "cat": category,
            "name": name,
            "pid": pid,
            "tid": tid,
            "ts": (row["monotonic_ns"] - origin) / 1000,
            "dur": max(0, end - row["monotonic_ns"]) / 1000,
            "args": {**row, **extra},
        }

    if include_kernels:
        for start, end in kernels.values():
            if endpoint(start) not in lanes:
                continue
            result.append(
                span(start, end["monotonic_ns"], f"Kernel T{start['task_id']}", "wse.kernel", task=start["task_id"])
            )
    observed_end = max((r["monotonic_ns"] for r in rows), default=origin)
    for barrier in rounds:
        for rank, arrival in barrier["arrivals"].items():
            if endpoint(arrival) not in lanes or (bound_only and kernel_key(arrival) not in kernels):
                continue
            release = barrier["releases"].get(rank)
            last = barrier["last"]
            phase = arrival["kind"]
            name = {"startup": "Startup wait", "block": "Block barrier", "group": "Group barrier"}[phase]
            status = "complete" if barrier["complete"] else "incomplete or mismatched"
            result.append(
                span(
                    arrival,
                    release["monotonic_ns"] if release else observed_end,
                    f"{name} · round {arrival['epoch']}" + ("" if barrier["complete"] else " · incomplete"),
                    "wse.sync.barrier",
                    status=status,
                    last_arrival=arrival is last,
                    phase="startup" if phase == "startup" else "kernel",
                )
            )
            if not barrier["complete"] or endpoint(last) not in lanes:
                continue
            flow += 1
            for ph, row in (("s", last), ("f", release)):
                pid, tid = lanes[endpoint(row)]
                result.append(
                    {
                        "ph": ph,
                        "cat": "flow",
                        "name": f"{name} release",
                        "id": flow,
                        "pid": pid,
                        "tid": tid,
                        "ts": (row["monotonic_ns"] - origin) / 1000,
                        **({"bp": "e"} if ph == "f" else {}),
                        "args": {k: row[k] for k in (*IDENTITY, "group_id", "scope", "region", "slot") if k in row},
                    }
                )
    return result


def _metadata(headers, kernels, rounds, issues):
    resources = next(iter(headers.values()), {}).get("group_resources")
    return {
        "status": "mismatched"
        if any(i["status"] == "mismatched" for i in issues)
        else "incomplete"
        if issues
        else "complete",
        "diagnostics": issues,
        "dispatches": len(headers),
        "kernel_intervals": len(kernels),
        "barrier_rounds": sum(r["key"][1] == "group" for r in rounds),
        "block_rounds": sum(r["key"][1] == "block" for r in rounds),
        "startup_rounds": sum(r["key"][1] == "startup" for r in rounds),
        "member_waits": sum(len(r["arrivals"]) for r in rounds if r["key"][1] == "group"),
        **({"group_resources": resources} if resources is not None else {}),
        "kernel_bindings": [
            {"dispatch": key[0], "task_id": key[1], "block_idx": key[2], "endpoint": key[3]} for key in kernels
        ],
    }


def generate_group_trace(directory: Path) -> dict:
    directory = Path(directory)
    folders = [f.parent for f in dispatch_files(directory, "dispatch_identity.json")]
    if folders and any(directory.glob("wse_barriers.*.jsonl")):
        folders.append(directory)
    receipt = directory / RUN
    capture_id = json.loads(receipt.read_bytes())["capture_id"] if receipt.is_file() else None
    rows, headers, issues = read_records(directory, capture_id=capture_id, folders=folders or None)
    kernels, rounds = associate(rows, issues)
    if not headers and not issues:
        raise ValueError("no recorded WSE barrier or kernel events")
    origin = min((r["monotonic_ns"] for r in rows), default=0)
    endpoints = sorted({endpoint(r) for r in rows})
    lanes = {lane: (lane[0] + 1, i + 1) for i, lane in enumerate(endpoints)}
    events = []
    for lane, (pid, tid) in lanes.items():
        device, core, pe = lane
        events.extend(
            [
                {"ph": "M", "name": "process_name", "pid": pid, "args": {"name": f"Device {device}"}},
                {"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": f"Core {core} / PE {pe}"}},
            ]
        )
    events.extend(_events(rows, kernels, rounds, lanes, origin, include_kernels=True))
    return {
        "traceEvents": events,
        "displayTimeUnit": "ns",
        "metadata": {
            "timeline_origin_ns": origin,
            "clock": "CLOCK_MONOTONIC",
            **_metadata(headers, kernels, rounds, issues),
            "timing": "functional simulator Host elapsed time",
        },
    }


def _observed_kernels(trace, capture):
    if trace["metadata"]["chip_swimlane_level"]:
        origin = trace["metadata"]["timeline_origin_ns"]
        return [
            (
                (*(e["args"][k] for k in ("task", "block_idx", "core_id", "pe_id")), e["args"].get("barrier_file")),
                origin + round(e["ts"] * 1000),
                origin + round((e["ts"] + e["dur"]) * 1000),
            )
            for e in trace["traceEvents"]
            if e.get("cat") == "wse.kernel" and e["ph"] == "X"
        ]
    if "activity" in capture:
        return [
            (tuple(r[k] for k in ("task", "block", "core", "pe")), r["begin"], r["end"])
            for r in capture["activity"]
            if r["actor"] == "pe"
        ]
    return [
        (tuple(r[k] for k in ("task_id", "block_idx", "core_id", "pe_id")), r["begin_ns"], r["end_ns"])
        for r in capture["kernel_scopes"]
    ]


def append_barrier_events(trace, directory, capture, *, folders=None):
    metadata = trace["metadata"]
    chip = bool(metadata["chip_swimlane_level"])
    rows, headers, issues = read_records(
        Path(directory),
        device=capture.get("device_id"),
        capture_id=capture["capture_id"],
        barrier_files=set(metadata.get("barrier_files", ())) if chip else None,
        folders=folders,
    )
    observed = _observed_kernels(trace, capture)
    selection = set(capture.get("projected_tasks") or capture.get("selected_tasks") or ())
    if selection:
        rows = [r for r in rows if r["task_id"] in selection]
        observed = [o for o in observed if o[0][0] in selection]
    kernels, rounds = associate(rows, issues, observed=observed, chip=chip, include_domain=False)
    rows = [row for row in rows if kernel_key(row) in kernels]
    origin = min([metadata["timeline_origin_ns"], *(r["monotonic_ns"] for r in rows)])
    delta = metadata["timeline_origin_ns"] - origin
    for event in trace["traceEvents"]:
        if "ts" in event:
            event["ts"] += delta / 1000
            for key in ("first_observation_ns", "last_observation_ns"):
                if key in event.get("args", {}):
                    event["args"][key] += delta
    metadata["timeline_origin_ns"] = origin
    named = {}
    for e in trace["traceEvents"]:
        if e.get("name") == "thread_name" and e["ph"] == "M":
            match = re.fullmatch(r"Core (\d+) / PE (\d+)", e["args"]["name"])
            if match:
                named.setdefault(tuple(map(int, match.groups())), (e["pid"], e["tid"]))
    lanes = {}
    for lane in {endpoint(row) for row in rows}:
        if lane[1:] in named:
            lanes[lane] = named[lane[1:]]
        else:
            issues.append({"status": "mismatched", "message": f"barrier endpoint has no physical PE track: {lane}"})
    events = _events(
        rows,
        kernels,
        rounds,
        lanes,
        origin,
        include_kernels=not any(e.get("cat") == "wse.kernel" for e in trace["traceEvents"]),
        bound_only=True,
    )
    next_flow = max((e["id"] for e in trace["traceEvents"] if isinstance(e.get("id"), int)), default=0)
    for e in events:
        if "id" in e:
            e["id"] += next_flow
    trace["traceEvents"].extend(events)
    metadata["barrier_evidence"] = _metadata(headers, kernels, rounds, issues)
    return trace


def append_domain_barriers(trace, directory):
    """Join shared Group rounds after each Device's kernel evidence has been validated."""
    rows, headers, issues = read_records(directory, capture_id=trace["metadata"]["memory_capture_id"])
    bindings = {
        (tuple(binding["dispatch"]), binding["task_id"], binding["block_idx"], tuple(binding["endpoint"]))
        for evidence in trace["metadata"]["barrier_evidence"]
        for binding in evidence["kernel_bindings"]
    }
    rows = [
        r
        for r in rows
        if (r["kind"] == "group" and r["group_device_count"] > 1)
        or (r["kind"] == "kernel" and kernel_key(r) in bindings)
    ]
    kernels, rounds = associate(rows, issues)
    rounds = [r for r in rounds if r["key"][1] == "group"]
    if not rounds:
        return trace
    lanes = {}
    for event in trace["traceEvents"]:
        if event.get("cat") == "wse.kernel" and event["ph"] == "X":
            args = event["args"]
            lane = tuple(args.get(k) for k in ("device_id", "core_id", "pe_id"))
            if None not in lane:
                lanes[lane] = event["pid"], event["tid"]
    for row in rows:
        if row["kind"] == "group" and endpoint(row) not in lanes:
            issues.append(
                {"status": "mismatched", "message": f"Group endpoint has no physical PE track: {endpoint(row)}"}
            )
    origin = trace["metadata"]["timeline_origin_ns"]
    events = _events(rows, kernels, rounds, lanes, origin, include_kernels=False, bound_only=True)
    offset = max((e["id"] for e in trace["traceEvents"] if isinstance(e.get("id"), int)), default=0)
    for event in events:
        if "id" in event:
            event["id"] += offset
    trace["traceEvents"].extend(events)
    trace["metadata"]["domain_barrier_evidence"] = _metadata(headers, kernels, rounds, issues)
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(generate_group_trace(args.directory)), encoding="utf-8")


if __name__ == "__main__":
    main()
