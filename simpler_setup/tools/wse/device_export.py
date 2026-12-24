# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export the Device and dispatch timelines of one local L3 Worker."""

import json
from bisect import bisect_right
from collections import defaultdict
from html import escape

from . import gm_report, memory_capture, whole_run
from .capture_export import build_trace
from .group_trace import append_barrier_events, append_domain_barriers
from .memory_events import RUNTIME_PROCESS, _dispatch_capture, append_memory_events
from .sync_events import protocol_writes, sync_write_words


def _local_pids(directory, capture):
    # Each suffix is the PID of the child of the instrumented local Worker. Separate
    # machines' CLOCK_MONOTONIC values cannot be aligned by their capture ID alone.
    pids = {}
    for raw in memory_capture._raw_streams(directory):
        with raw.open("rb") as f:
            header = json.loads(f.readline())
        device = header["device_id"]
        if (
            header["capture_id"] != capture["capture_id"]
            or raw.name != f"{memory_capture.RAW}.{header['pid']}"
            or device in pids
        ):
            raise ValueError("multi-Device alignment requires one local chip-process recording per Device")
        pids[device] = header["pid"]
    if pids.keys() != {d["device_id"] for d in capture["devices"]}:
        raise ValueError("Device streams differ from the local Worker recording")
    return pids


def _dispatches(directory, pids=None):
    dispatches = defaultdict(list)
    for sidecar in sorted(memory_capture.dispatch_files(directory, "dispatch_identity.json")):
        folder = sidecar.parent
        identity = json.loads(sidecar.read_bytes())
        device = memory_capture._uint(json.loads((folder / "wse_sram.json").read_bytes()), "device_id")
        for field in ("chip_rank", "local_capture_index", "host_pid", "run_id"):
            memory_capture._uint(identity, field)
        if (
            (pids is not None and pids.get(device) != identity["host_pid"])
            or folder.name != f"d{identity['local_capture_index']}"
            or folder.parent.name != f"rank{identity['chip_rank']}"
        ):
            raise ValueError(f"dispatch identity disagrees with its local Device process: {folder}")
        dispatches[device].append((folder, identity))
    return dispatches


def _merged(parts, capture_id, settings):
    origin = min(
        (
            t["metadata"]["timeline_origin_ns"] + round(e["ts"] * 1000)
            for _, _, t in parts
            for e in t["traceEvents"]
            if "ts" in e
        ),
        default=0,
    )
    events, ids, seen, barriers = [], {}, set(), []
    protocols = []
    for device, identity, trace in parts:
        meta = trace["metadata"]
        # Edge indices are local to the Device record array.
        protocols.extend(
            {"device_id": device, **identity, **{k: check[k] for k in ("name", "status", "message")}}
            for check in meta.get("wse_sync", {}).get("protocols", ())
        )
        if "barrier_evidence" in meta:
            barriers.append({"device_id": device, **identity, **meta["barrier_evidence"]})
        if meta.get("device_clock_domain") != "host_monotonic_ns" or meta.get("memory_capture_id") != capture_id:
            raise ValueError("Device timeline has a different launch or clock")
        source = trace["traceEvents"]
        procs = {e["pid"]: e["args"]["name"] for e in source if e["name"] == "process_name" and e["ph"] == "M"}
        lanes = {
            (e["pid"], e["tid"]): e["args"]["name"] for e in source if e["name"] == "thread_name" and e["ph"] == "M"
        }
        delta = meta["timeline_origin_ns"] - origin
        flows = {}
        for old in source:
            event = old.copy()
            proc = device, procs[old["pid"]]
            event["pid"] = ids.setdefault(proc, len(ids) + 1)
            if "tid" in old:
                if old["ph"] == "M" and old["name"].startswith("process_"):
                    event.pop("tid")
                else:
                    name = lanes[old["pid"], old["tid"]]
                    event["tid"] = ids.setdefault((*proc, name), len(ids) + 1)
            if old["ph"] == "M":
                key = event["pid"], event.get("tid"), event["name"]
                if key in seen:
                    continue
                seen.add(key)
                if event["name"] == "process_name":
                    event["args"] = {"name": f"Device {device} · {proc[1]}"}
                elif event["name"] == "process_sort_index":
                    event["args"] = {"sort_index": event["pid"]}
            else:
                event["ts"] = (round(old["ts"] * 1000) + delta) / 1000
                args = {**old.get("args", {}), "device_id": device, **identity}
                for key in ("first_observation_ns", "last_observation_ns"):
                    if key in args:
                        args[key] += delta
                event["args"] = args
            if "id" in old:
                event["id"] = flows.setdefault(old["id"], len(events) + 1)
            events.append(event)
    return {
        "displayTimeUnit": "ns",
        "traceEvents": events,
        "metadata": {
            "platform": "wsesim",
            "runtime": "host_build_graph",
            "device_clock_domain": "host_monotonic_ns",
            "timeline_origin_ns": origin,
            "memory_capture_id": capture_id,
            "dfx": settings,
            "barrier_evidence": barriers,
            "sync_protocols": protocols,
        },
    }


def _process_wide_tracks(trace):
    events = trace["traceEvents"]
    processes = {
        e["pid"] for e in events if e["name"] == "process_name" and e["args"]["name"] in ("WSE Host", RUNTIME_PROCESS)
    }
    return {**trace, "traceEvents": [e for e in events if e["pid"] in processes]}


def _report_path(directory, name):
    path = directory / name
    if path.is_symlink() or (path.exists() and (not path.is_file() or path.stat().st_nlink > 1)):
        raise ValueError(f"refusing to overwrite a linked or non-regular report: {path}")
    return path


def _compact_dispatch(stream, invocations, trace, copies, receipts):
    activity = []
    origin = trace["metadata"]["timeline_origin_ns"]
    for event in trace["traceEvents"]:
        if event.get("cat") != "wse.kernel" or event["ph"] != "X":
            continue
        args = event["args"]
        key = tuple(args[k] for k in ("task", "block_idx", "core_id", "pe_id"))
        start = origin + round(event["ts"] * 1000)
        end = start + round(event["dur"] * 1000)
        choices = invocations[key]
        hits = [index for index, row in enumerate(choices) if start <= row["begin"] <= row["end"] <= end]
        if len(hits) != 1:
            raise ValueError("scheduler interval did not match exactly one captured PE invocation")
        activity.append(choices.pop(hits[0]))
    view = {**stream, "activity": activity, "kernel_scope_count": len(activity), "managed_dispatches": receipts}
    for row in receipts:
        activity.extend(copies.pop(row["pe_start_ns"], ()))
    # Host, DMA and Runtime aggregates can span dispatches. The complete Device view owns them.
    enriched = {**trace, "metadata": trace["metadata"].copy(), "traceEvents": [e.copy() for e in trace["traceEvents"]]}
    return whole_run.add_to_trace(enriched, view, memory=stream["memory_capture"], sync=stream["sync_capture"])


def _chip_parts(stream, dispatches, capture, chip_level, labels):
    device = stream["device_id"]
    compact = "activity" in stream
    receipts = {r["pe_start_ns"]: r for r in stream.get("managed_dispatches", ())}
    starts = sorted(receipts)
    invocations, copies = defaultdict(list), defaultdict(list)
    for row in stream.get("activity", []):
        if row.get("local_copy"):
            index = bisect_right(starts, row["begin"]) - 1
            if index < 0 or row["end"] > receipts[starts[index]]["end_ns"]:
                raise ValueError("local copy outside a managed dispatch")
            copies[starts[index]].append(row)
        elif "task" in row:
            invocations[tuple(row[k] for k in ("task", "block", "core", "pe"))].append(row)
    pending = {i for i, row in enumerate(stream.get("accesses", [])) if row["actor"] != "host"}
    seen_scopes = set()
    seen_starts = set()
    for folder, identity in dispatches:
        trace = build_trace(folder, None, chip_level)
        trace["metadata"].update(device_id=device, dispatch_identity=identity)
        if stream["sync_capture"]:
            append_barrier_events(trace, folder, stream, folders=[folder])
        start = trace["metadata"]["pe_start_ns"]
        if start in seen_starts:
            raise ValueError("duplicate chip dispatch")
        seen_starts.add(start)
        if compact:
            enriched = _compact_dispatch(
                stream, invocations, trace, copies, [receipts[start]] if start in receipts else []
            )
        else:
            view = _dispatch_capture(capture, trace, device, competing_words=stream["sync_write_words"])
            for row in view["accesses"]:
                if row["source_index"] not in pending:
                    raise ValueError("Device access matched multiple dispatches")
                pending.remove(row["source_index"])
            for row in (*view["kernel_scopes"], *view["local_copies"]):
                key = row["core_id"], row["pe_id"], row["begin_ns"]
                if key in seen_scopes:
                    raise ValueError("PE invocation matched multiple dispatches")
                seen_scopes.add(key)
            append_memory_events(trace, view, view["mode"] or "none", labels)
            enriched = trace
        memory_capture._write_json(folder / "merged_swimlane.json", enriched)
        keys = {k: identity[k] for k in ("chip_rank", "local_capture_index", "run_id")}
        yield device, keys, trace
    expected = len(stream.get("kernel_scopes", ())) + len(stream.get("local_copies", ()))
    if receipts.keys() - seen_starts or copies or pending or any(invocations.values()) or len(seen_scopes) != expected:
        raise ValueError(f"Device {device}: observations without a matching chip dispatch")


def export_chip_devices(directory, chip_level):
    """Export chip-only dispatches independently when their host clocks cannot be paired."""
    dispatches = _dispatches(directory)
    if not dispatches:
        raise ValueError("no WSE chip dispatch identities were found")
    links = []
    for device in sorted(dispatches):
        for folder, identity in dispatches[device]:
            trace = build_trace(folder, None, chip_level)
            trace["metadata"].update(device_id=device, dispatch_identity=identity)
            output = memory_capture._write_json(folder / "merged_swimlane.json", trace)
            href = escape(output.relative_to(directory).as_posix(), quote=True)
            links.append(
                f'<li><a href="{href}">Device {device} · Rank {identity["chip_rank"]}'
                f" · Dispatch {identity['local_capture_index']}</a></li>"
            )
    dest = _report_path(directory, "wse_swimlanes.html")
    dest.write_text(
        '<!doctype html><meta charset="utf-8"><title>WSE chip swimlanes</title><h1>Chip swimlanes</h1>'
        "<p>Each dispatch uses its host monotonic clock. This recording has no common clock reference "
        "across Device processes.</p><ul>" + "".join(links) + "</ul>",
        encoding="utf-8",
    )
    return dest


def export_devices(directory, capture, *, memory, sync, chip_level):
    """Retain process-wide Host and Runtime traffic and pair kernels with their actual dispatch."""
    dispatches = _dispatches(directory, _local_pids(directory, capture))
    annotations = directory / "memory_annotations.json"
    labels = json.loads(annotations.read_bytes()) if annotations.is_file() else None
    parts, reports = [], []
    settings = {"chip_swimlane_level": chip_level, "memory": memory, "sync": sync}
    compact = "activity" in capture["devices"][0]
    check_data = not compact and sync and memory and (labels or {}).get("sync_protocols")
    writes = protocol_writes(capture["devices"]) if check_data else None
    for stream in capture["devices"]:
        device = stream["device_id"]
        if stream["clock"] != "CLOCK_MONOTONIC" or stream["capture_id"] != capture["capture_id"]:
            raise ValueError("Device observations have a different launch or clock")
        if not compact:
            stream = {
                **stream,
                "sync_write_words": sync_write_words(capture["devices"], device),
                "protocol_writes": writes,
            }
        scopes = stream["kernel_scope_count"] if compact else len(stream["kernel_scopes"])
        host_copies = any(r["actor"] == "host" for r in stream.get("accesses", ()))
        observed = (
            compact
            or host_copies
            or bool(stream.get("runtime_accesses"))
            or (not chip_level and (scopes or sync or stream.get("managed_dispatches")))
        )
        native = (
            build_trace(
                directory, stream, 0, barriers=not chip_level, folders=[folder for folder, _ in dispatches[device]]
            )
            if observed
            else None
        )
        if native is not None:
            parts.append((device, {}, native if not chip_level or compact else _process_wide_tracks(native)))
        if chip_level:
            parts.extend(_chip_parts(stream, dispatches[device], capture, chip_level, labels))
        if compact and memory:
            dest = directory / f"device-{device}"
            dest.mkdir(exist_ok=True)
            memory_capture._write_json(dest / "merged_swimlane.json", native)
            whole_run.write_report(
                dest, stream, native, annotations=annotations if labels is not None else None, whole_workload=False
            )
            reports.append(f'<li><a href="{dest.name}/wse_memory_report.html">Device {device}</a></li>')
    trace = _merged(parts, capture["capture_id"], settings)
    if sync:
        append_domain_barriers(trace, directory)
    trace["metadata"]["device_ids"] = [stream["device_id"] for stream in capture["devices"]]
    output = memory_capture._write_json(directory / "merged_swimlane.json", trace)
    if memory:
        destination = _report_path(directory, "wse_memory_report.html")
        if compact:
            destination.write_text(
                '<!doctype html><meta charset="utf-8"><title>Device memory reports</title>'
                "<h1>Device memory reports</h1>"
                "<p>Per-invocation summaries retain traffic totals and offset bounds. Export detailed events "
                "from the raw recording for disjoint GM address ranges.</p><ul>" + "".join(reports) + "</ul>"
            )
        else:
            _report_path(directory, "wse_gm_layout.json")
            gm_report.write(gm_report.summarize(capture, labels), directory, destination)
    return output
