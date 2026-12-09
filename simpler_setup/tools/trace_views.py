# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Separate a single-chip merged trace into HostTrace and ChipSwimlane documents."""

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from ._runtime_dispatch import HBG_RUNTIMES
from .hbg.resource_view import host_orch_events
from .strace_timing import _PIPELINE_IDENTITY_FIELDS
from .trace_clock import shift_timestamp_details

HOST_META = frozenset({"host_async", "host_orch", "host_threads", "host_run_lifetimes", "host_graph_entry"})
DEVICE_META = frozenset(
    {
        "graph_scheduler",
        "clock_alignment",
        "placement",
        "host_capture",
        "host_records_complete",
        "relation",
        "cross_domain_latency_available",
        "trace_status",
    }
)


def _flow_key(event):
    return (
        event.get("cat"),
        event.get("name"),
        event.get("scope"),
        json.dumps(event.get("id2", event.get("id")), sort_keys=True),
    )


def _view_events(events, pids):
    flows = {}
    for event in events:
        if event.get("ph") in ["s", "t", "f"]:
            flows.setdefault(_flow_key(event), []).append(event)
    allowed = {
        key
        for key, group in flows.items()
        if all(e.get("pid") in pids for e in group)
        and any(e["ph"] == "s" for e in group)
        and any(e["ph"] == "f" for e in group)
    }
    return [
        copy.deepcopy(e)
        for e in events
        if e.get("pid") in pids and (e.get("ph") not in ["s", "t", "f"] or _flow_key(e) in allowed)
    ]


def _document(source, events, kind, pair_id) -> dict[str, Any]:
    metadata = copy.deepcopy(source.get("metadata", {}))
    offset = round(min((e["ts"] for e in events if "ts" in e), default=0) * 1000) / 1000
    for event in events:
        if "ts" in event:
            event["ts"] -= offset
        if "args" in event:
            event["args"] = shift_timestamp_details(event["args"], offset)
    for key in DEVICE_META if kind == "HostTrace" else HOST_META:
        metadata.pop(key, None)
    metadata = shift_timestamp_details(metadata, offset)
    original_origin = source.get("metadata", {}).get("timeline_origin_ns")
    if original_origin is not None:
        metadata["timeline_origin_ns"] = original_origin + round(offset * 1000)
    metadata["split_view"] = dict(
        pair_id=pair_id,
        kind=kind,
        source_time_offset_us=offset,
        source_timeline_origin_ns=original_origin,
        time_axis="Host CLOCK_MONOTONIC relative" if kind == "HostTrace" else "single-chip device-relative",
        mapping="source_ts_us = displayed_ts_us + source_time_offset_us",
        source_clock_alignment=copy.deepcopy(source.get("metadata", {}).get("clock_alignment")),
    )
    metadata["layout"] = "host_trace" if kind == "HostTrace" else "device_chip_swimlane"
    return dict(displayTimeUnit=source.get("displayTimeUnit", "ns"), traceEvents=events, metadata=metadata)


def _merge_host_detail(events, detail):
    by_interval = defaultdict(list)
    identities = ("os_pid", "os_tid", "host_invocation", *_PIPELINE_IDENTITY_FIELDS)
    for index, event in enumerate(detail):
        if event.get("ph") == "X":
            key = round(event["ts"] * 1000), round(event["dur"] * 1000)
            by_interval[key].append(index)

    single_matches = {}
    source_counts = Counter()
    for source_index, event in enumerate(events):
        if event.get("ph") != "X":
            continue
        args = event.get("args", {})
        phase = args.get("phase") or args.get("source_event_name") or event.get("name", "")
        phase = phase.removeprefix("chip.run.host_phase.")
        key = round(event["ts"] * 1000), round(event["dur"] * 1000)
        candidates = []
        for index in by_interval.get(key, ()):
            recorded = detail[index]["args"]
            same_phase = phase == recorded["phase"]
            if phase == "orch_submit":
                same_phase = (
                    recorded["phase"] in {"submit_task", "alloc_tensors", "graph_submit"}
                    and args.get("task_id") is not None
                    and args["task_id"] == recorded.get("detail")
                )
            if same_phase and all(
                args[k] == recorded[k] for k in identities if args.get(k) is not None and recorded.get(k) is not None
            ):
                candidates.append(index)
        source_counts.update(candidates)
        if len(candidates) == 1:
            single_matches[source_index] = candidates[0]

    used = set()
    result = list(events)
    for source_index, index in single_matches.items():
        if source_counts[index] == 1:
            event = result[source_index]
            recorded = detail[index]
            args = event.get("args", {})
            event.update(
                name=recorded["name"],
                args=args | {k: v for k, v in recorded["args"].items() if v is not None or k not in args},
            )
            used.add(index)
    # Detail uses synthetic tracks too; allocate distinct display IDs on collision.
    occupied = {e["tid"] for e in events if "tid" in e}
    remaining_tracks = {e["tid"] for i, e in enumerate(detail) if i not in used and e.get("ph") == "X"}
    mapping = {}
    for tid in sorted(remaining_tracks):
        target = tid
        while target in occupied:
            target += 1
        mapping[tid] = target
        occupied.add(target)
    for index, event in enumerate(detail):
        if index not in used and event["tid"] in remaining_tracks:
            event["tid"] = mapping[event["tid"]]
            result.append(event)
    return result


def _add_slot_launches(events, points, origin):
    # A launch timestamp identifies slot activity even when completion was not captured.
    launches = []
    for point in points:
        if point["name"] != "dispatch":
            continue
        args = point["args"]
        pid, slot = args.get("os_pid"), args.get("slot_id")
        if type(pid) is int and pid > 0 and type(slot) is int and slot >= 0:
            launches.append(((pid, slot), point))

    if not launches:
        return
    first_tid = 1 + max((event.get("tid", 0) for event in events), default=0)
    lanes = {key: first_tid + i for i, key in enumerate(sorted({key for key, _ in launches}))}
    for (pid, slot), tid in lanes.items():
        events.append(dict(ph="M", name="thread_name", pid=1, tid=tid, args=dict(name=f"Host PID {pid} / Slot {slot}")))
    for key, point in launches:
        events.append(
            dict(
                ph="i",
                s="t",
                pid=1,
                tid=lanes[key],
                name="AICPU launch",
                cat="host_slot",
                ts=(point["ts_ns"] - origin) / 1000,
                args=dict(point["args"], track_kind="logical slot"),
            )
        )


def split_trace_views(source):
    """Return standalone views with common pair identity and independent zero origins.

    This input contract is one chip: Host pid1 and device pids2/3/4 (optional 6/7).
    Cross-view flows are omitted; original timing and mapping remain recoverable.
    """
    metadata = source.get("metadata", {})
    if metadata.get("recorded_window") or metadata.get("layout") in {"host_trace", "device_chip_swimlane"}:
        raise ValueError("unsupported layout for single-chip Host/device splitting")
    if metadata.get("runtime") not in HBG_RUNTIMES or metadata.get("scheduler_model") == "calendar":
        raise ValueError("trace view split requires a single-chip A3 HBG AICPU trace")
    unknown = {e.get("pid") for e in source["traceEvents"]} - {1, 2, 3, 4, 6, 7}
    if unknown:
        raise ValueError(f"trace view split requires a single-chip trace; unexpected processes {unknown}")
    digest = hashlib.sha256()
    for chunk in json.JSONEncoder(sort_keys=True, separators=(",", ":")).iterencode(source):
        digest.update(chunk.encode())
    pair_id = digest.hexdigest()[:24]
    host_events = _view_events(source["traceEvents"], {1})
    host_orch = metadata.get("host_orch", {})
    passes = host_orch.get("passes", [])
    origin = metadata.get("timeline_origin_ns")
    if type(origin) is int and origin >= 0:
        if passes:
            detail, _ = host_orch_events(passes, origin)
            host_events = _merge_host_detail(host_events, detail)
        _add_slot_launches(host_events, host_orch.get("point_timestamps", []), origin)
    host = _document(source, host_events, "HostTrace", pair_id)
    device = _document(source, _view_events(source["traceEvents"], {2, 3, 4, 6, 7}), "ChipSwimlane", pair_id)
    return host, device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--chip-host-orch", action="store_true", help="add paired current-invocation Host Orch to ChipSwimlane"
    )
    args = parser.parse_args()
    host, device = split_trace_views(json.loads(args.input.read_text()))
    if args.chip_host_orch:
        from .chip_host_context import attach_host_orch  # noqa: PLC0415

        device = attach_host_orch(host, device)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, document in [("HostTrace.json", host), ("ChipSwimlane.json", device)]:
            path = args.output_dir / name
            with path.open("x") as stream:
                created.append(path)
                json.dump(document, stream, separators=(",", ":"))
            print(path)
    except BaseException:
        for path in created:
            path.unlink()
        raise


if __name__ == "__main__":
    main()
