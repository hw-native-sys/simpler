# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export the requested WSE evidence from one workload launch."""

import json
from itertools import chain, zip_longest
from pathlib import Path

from . import memory_capture, memory_report, whole_run
from .calendar_recording import read_recording
from .group_trace import append_barrier_events
from .memory_events import append_memory_events
from .swimlane import _physical_tracks, generate_wse_trace, load_task_names


def _read(path):
    return json.loads(path.read_bytes())


def _native_trace(capture):
    """Use the collector clock and physical actors when the calendar recorder was disabled."""
    scopes = capture["kernel_scopes"]
    dma = {}
    for row in capture["accesses"]:
        if row["actor"] == "dma":
            operands = dma.setdefault((row["issuer_core_id"], row["request_id"]), {})
            if row["op"] in operands:
                raise ValueError("repeated DMA transfer operand")
            operands[row["op"]] = row
    # WSE has four PEs per Core. Window registrations describe the simulated topology.
    cores = max((w["core_id"] + 1 for w in capture["windows"] if w["memory"] == "local"), default=0)
    pes = 4
    lanes = {core: 5 + cores * pes + core for core, _ in dma}
    executor_cores = {s["core_id"] for s in scopes if s["pe_id"] is None}
    events = _physical_tracks({1}, cores, pes, lanes, {1: executor_cores})
    events[0]["args"]["name"] = "WSE observations"
    earliest = [s["begin_ns"] for s in scopes]
    earliest.extend(s["begin_ns"] for s in capture.get("local_copies", ()))
    earliest.extend(r["monotonic_ns"] for r in capture["accesses"] if r["actor"] != "pe")
    if capture.get("runtime_accesses"):
        earliest.append(capture["runtime_accesses"][0]["monotonic_ns"])
    origin = min(earliest, default=0)
    for (core, req), operands in dma.items():
        payload = next(iter(operands.values()))
        keys = ("pe_id", "rows", "row_bytes", "monotonic_ns", "measured_bytes")
        target = {}
        for op, operand in operands.items():
            if any(payload[k] != operand[k] for k in keys):
                raise ValueError("DMA transfer operands have inconsistent completion identity or geometry")
            side = "src" if op == "read" else "dst"
            if operand["memory"] == "local":
                target[side + "_core"] = operand["core_id"]
            else:
                target["src_gm_domain_id"] = operand["gm_domain_id"]
            if "source_device_id" in operand:
                target[side + "_device_id"] = operand["source_device_id"]
            target[side + "_offset"] = operand["offset"]
            target[side + "_stride_bytes"] = operand["stride_bytes"]
        if "read" not in operands and capture.get("mode") == "remote":
            target["src_core"] = core
        events.append(
            {
                "ph": "i",
                "s": "t",
                "pid": 1,
                "tid": lanes[core],
                "cat": "wse.memory.dma",
                "name": f"DMA complete · #{req} · {payload['measured_bytes']} B",
                "ts": (payload["monotonic_ns"] - origin) / 1000,
                "args": {
                    "phase": "complete",
                    "core_id": core,
                    "request_id": req,
                    "bytes": payload["measured_bytes"],
                    "pe_id": payload["pe_id"],
                    "rows": payload["rows"],
                    "row_bytes": payload["row_bytes"],
                    **target,
                },
            }
        )
    return {
        "displayTimeUnit": "ns",
        "traceEvents": events,
        "metadata": {
            "platform": "wsesim",
            "runtime": "host_build_graph",
            "device_clock_domain": "host_monotonic_ns",
            "timeline_origin_ns": origin,
            "chip_swimlane_level": 0,
            "memory_capture_id": capture["capture_id"],
            "core_count": cores,
            "pes_per_core": pes,
        },
    }


def build_trace(directory, capture, chip_level, *, barriers=True, folders=None):
    """Build a trace for one Device. A nonzero level requires same-launch scheduler records."""
    if chip_level:
        maps = list(directory.glob("name_map*.json"))
        names = load_task_names(maps[0]) if len(maps) == 1 else {}
        records = memory_capture.local_chip_records(directory, capture["capture_id"]) if capture is not None else []
        paths = records or [directory / "chip_swimlane_records.json"]
        traces = (generate_wse_trace(read_recording(p), chip_level, task_names=names) for p in paths)
        trace = next(traces)
        if len(paths) > 1:
            trace = _join_local_chip_traces(paths, trace, traces)
        elif capture is not None and not records:
            scopes = capture.get("kernel_scope_count", len(capture.get("kernel_scopes", ())))
            kernels = sum(e.get("cat") == "wse.kernel" and e["ph"] == "X" for e in trace["traceEvents"])
            if kernels < scopes:
                raise ValueError(
                    f"Only {kernels} chip kernel intervals remain for {scopes} captured invocations. "
                    "Rerun the workload to retain the missing dispatch recordings."
                )
    elif "activity" in capture:
        trace = whole_run.observation_trace(capture)
    else:
        trace = _native_trace(capture)
    if capture is None:
        return trace
    memory = capture.get("memory_capture", True)
    sync = capture.get("sync_capture", False)
    if "activity" in capture:
        whole_run.add_to_trace(trace, capture, memory=memory, sync=sync)
    else:
        labels = directory / "memory_annotations.json"
        append_memory_events(
            trace, capture, capture.get("mode") if memory else "none", _read(labels) if labels.is_file() else None
        )
    if barriers and sync:
        append_barrier_events(trace, directory, capture, folders=folders)
    return trace


def _join_local_chip_traces(paths, first, remaining):
    """Place successive L2 dispatches on their physical tracks using the common Host clock."""
    meta = first["metadata"].copy()
    meta.pop("pe_start_ns")
    meta["barrier_files"] = []
    origins, recordings, metadata_events, events = [], {}, set(), []
    last_flow = 0
    for path, trace in zip_longest(paths, chain([first], remaining)):
        if path is None or trace is None:
            raise ValueError("L2 dispatch recordings and traces differ in count")
        current = trace["metadata"]
        if any(
            current.get(k) != meta.get(k)
            for k in ("memory_capture_id", "device_clock_domain", "core_count", "pes_per_core", "chip_swimlane_level")
        ):
            raise ValueError("L2 dispatches have different capture IDs, clocks or topology")
        if path.name in recordings:
            raise ValueError(f"duplicate L2 chip recording {path.name}")
        recordings[path.name] = current["pe_start_ns"]
        meta["barrier_files"].extend(current.get("barrier_files", ()))
        start = current["timeline_origin_ns"]
        if start:
            origins.append(start)
        flow_offset = last_flow
        for event in trace["traceEvents"]:
            if event["ph"] == "M":
                key = event["pid"], event.get("tid"), event["name"]
                if key in metadata_events:
                    continue
                metadata_events.add(key)
            else:
                event["ts"] = start + round(event["ts"] * 1000)
                event.setdefault("args", {})["recording_file"] = path.name
                if "id" in event:
                    event["id"] += flow_offset
                    last_flow = max(last_flow, event["id"])
            events.append(event)
    origin = min(origins, default=0)
    for event in events:
        if "ts" in event:
            event["ts"] = (event["ts"] - origin) / 1000
    meta.update(timeline_origin_ns=origin, recordings=recordings)
    return {"metadata": meta, "traceEvents": events, "displayTimeUnit": "ns"}


def export_capture(directory, *, memory, sync, chip_level):
    directory = Path(directory)
    if not (memory or sync or chip_level):
        return
    if (memory or sync) and whole_run.is_large_capture(directory):
        with whole_run.summary_for_export(directory, chip_level=chip_level) as capture:
            return _export(directory, capture, memory, sync, chip_level)
    capture = _read(memory_capture.convert(directory)) if memory or sync else None
    return _export(directory, capture, memory, sync, chip_level)


def _export(directory, capture, memory, sync, chip_level):
    if capture is not None:
        if (capture.get("memory_capture", True), capture.get("sync_capture", False)) != (memory, sync):
            raise ValueError("requested DFX switches differ from the recorded workload")
        if "devices" in capture:
            from .device_export import export_devices  # noqa: PLC0415

            return export_devices(directory, capture, memory=memory, sync=sync, chip_level=chip_level)
    if (
        capture is None
        and not (directory / "chip_swimlane_records.json").is_file()
        and any(memory_capture.dispatch_files(directory, "chip_swimlane_records.json"))
    ):
        from .device_export import export_chip_devices  # noqa: PLC0415

        return export_chip_devices(directory, chip_level)
    trace = build_trace(directory, capture, chip_level)
    trace["metadata"]["dfx"] = {"chip_swimlane_level": chip_level, "memory": memory, "sync": sync}
    # A native PE recording can reference dispatch-owned barriers without an instruction capture.
    metadata = trace["metadata"]
    if capture is None and metadata.get("barrier_files") and metadata.get("memory_capture_id"):
        append_barrier_events(trace, directory, {"capture_id": metadata["memory_capture_id"]})
        metadata["dfx"]["native_barriers"] = True
    output = memory_capture._write_json(directory / "merged_swimlane.json", trace)
    if memory:
        if "activity" in capture:
            whole_run.write_report(directory, capture, trace)
        else:
            memory_report.write_report(directory)
    return output
