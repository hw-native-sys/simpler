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
from pathlib import Path

from . import memory_capture, memory_report, whole_run
from .calendar_recording import read_recording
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
    events = _physical_tracks({1}, cores, pes, lanes)
    events[0]["args"]["name"] = "WSE observations"
    earliest = [s["begin_ns"] for s in scopes]
    earliest.extend(r["monotonic_ns"] for r in capture["accesses"] if r["actor"] != "pe")
    origin = min(earliest, default=0)
    for (core, req), operands in dma.items():
        source = operands["read"]
        dest = operands.get("write") if capture.get("mode") == "remote" else operands["write"]
        keys = ("pe_id", "rows", "row_bytes", "monotonic_ns", "measured_bytes")
        if dest and any(source[k] != dest[k] for k in keys):
            raise ValueError("DMA transfer operands have inconsistent completion identity or geometry")
        target = (
            {"src_core": source["core_id"]}
            if source["memory"] == "local"
            else {"src_gm_domain_id": source["gm_domain_id"]}
        )
        events.append(
            {
                "ph": "i",
                "s": "t",
                "pid": 1,
                "tid": lanes[core],
                "cat": "wse.memory.dma",
                "name": f"DMA complete · #{req} · {source['measured_bytes']} B",
                "ts": (source["monotonic_ns"] - origin) / 1000,
                "args": {
                    "phase": "complete",
                    "core_id": core,
                    "request_id": req,
                    "bytes": source["measured_bytes"],
                    "pe_id": source["pe_id"],
                    "rows": source["rows"],
                    "row_bytes": source["row_bytes"],
                    "src_offset": source["offset"],
                    "src_stride_bytes": source["stride_bytes"],
                    **({"dst_offset": dest["offset"], "dst_stride_bytes": dest["stride_bytes"]} if dest else {}),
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


def build_trace(directory, capture, chip_level):
    """Build a trace for one Device. A nonzero level requires same-launch scheduler records."""
    if chip_level:
        maps = list(directory.glob("name_map*.json"))
        names = load_task_names(maps[0]) if len(maps) == 1 else {}
        trace = generate_wse_trace(
            read_recording(directory / "chip_swimlane_records.json"), chip_level, task_names=names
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
    return trace


def export_capture(directory, *, memory, sync, chip_level):
    directory = Path(directory)
    if not (memory or sync or chip_level):
        return
    capture = None
    if memory or sync:
        capture = (
            whole_run.ensure_summary(directory)
            if whole_run.is_large_capture(directory)
            else _read(memory_capture.convert(directory))
        )
        if (capture.get("memory_capture", True), capture.get("sync_capture", False)) != (memory, sync):
            raise ValueError("requested DFX switches differ from the recorded workload")
        if "devices" in capture:
            from .device_export import export_devices  # noqa: PLC0415

            return export_devices(directory, capture, memory=memory, sync=sync, chip_level=chip_level)
    if (
        capture is None
        and not (directory / "chip_swimlane_records.json").is_file()
        and any(directory.glob("rank*/d*/chip_swimlane_records.json"))
    ):
        from .device_export import export_chip_devices  # noqa: PLC0415

        return export_chip_devices(directory, chip_level)
    trace = build_trace(directory, capture, chip_level)
    trace["metadata"]["dfx"] = {"chip_swimlane_level": chip_level, "memory": memory, "sync": sync}
    output = memory_capture._write_json(directory / "merged_swimlane.json", trace)
    if memory:
        if "activity" in capture:
            whole_run.write_report(directory, capture, trace)
        else:
            memory_report.write_report(directory)
    return output
