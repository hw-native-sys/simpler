# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validated per-invocation memory and synchronization totals for large WSE recordings."""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote

from . import memory_capture, memory_events


def _target(row):
    prefix = f"Device {row['source_device_id']} / " if "source_device_id" in row else ""
    if row["memory"] == "local":
        return prefix + f"Core {row['core_id']}"
    if row["memory"] == "global":
        return f"GM {row['gm_domain_id']}" if "gm_domain_id" in row else "GM"
    return prefix + "Sync SRAM"


class _Activity:
    """Stream observations into one group per operation, direction and target of an invocation."""

    def __init__(self):
        self.lanes = {}
        self.other = {}
        self.completed = []

    def begin(self, lane, scope, *, local_copy=False):
        self.lanes[lane] = {
            "actor": "pe",
            "task": scope["task_id"],
            "block": scope["block_idx"],
            "core": lane[0],
            "pe": lane[1],
            "begin": scope["begin_ns"],
            **({"local_copy": True, "move": scope["move"]} if local_copy else {}),
            "groups": {},
        }

    def end(self, lane, stamp):
        record = self.lanes.pop(lane)
        record["end"] = stamp
        self.completed.append(record)

    def memory(self, row, path, size):
        actor = row["actor"]
        lane = (row.get("issuer_core_id"), row.get("pe_id"))
        if actor == "pe":
            groups = self.lanes[lane]["groups"]
        else:
            key = (actor, *lane)
            if key not in self.other:
                self.other[key] = {"actor": actor, "core": lane[0], "pe": lane[1], "groups": {}}
            groups = self.other[key]["groups"]
        operation = row.get("instruction", actor)
        key = (path, row["op"], _target(row), operation)
        if "footprint_source" in row:
            key += (row["footprint_source"],)
        self._update(groups, key, row, size)

    def sync(self, row):
        lane = row["issuer_core_id"], row["pe_id"]
        self._update(self.lanes[lane]["groups"], ("sync", row["op"], _target(row), row["order"]), row, row["bytes"])

    def runtime(self, row, *, bucket=None):
        actor = row["actor"]
        core, pe = row.get("issuer_core_id"), row.get("pe_id")
        key = ("runtime", actor, core, pe, bucket)
        if key not in self.other:
            self.other[key] = {"runtime": True, "actor": actor, "core": core, "pe": pe, "groups": {}}
        path = "runtime_remote" if actor == "pe" and core != row["core_id"] else "runtime"
        section = row.get("section", "Unknown section")
        self._update(self.other[key]["groups"], (path, row["op"], _target(row), section), row, row["bytes"])

    @staticmethod
    def _update(groups, key, row, size):
        ranges = row.get("ranges")
        low = ranges[0][0] if ranges else row["offset"]
        high = sum(ranges[-1]) if ranges else low + row["bytes"]
        first = row["monotonic_ns"]
        last = row.get("end_ns", first)
        group = groups.get(key)
        if group is None:
            groups[key] = [1, size, first, last, low, high]
            return
        group[0] += 1
        if size is not None:
            group[1] += size
        group[2] = min(group[2], first)
        group[3] = max(group[3], last)
        group[4] = min(group[4], low)
        group[5] = max(group[5], high)

    def finish(self):
        for record in (*self.other.values(), *self.completed):
            record["groups"] = [
                dict(zip(("path", "direction", "target", "operation", "footprint_source"), key))
                | dict(zip(("count", "bytes", "first", "last", "low", "high"), values))
                for key, values in record["groups"].items()
            ]
        return [*self.other.values(), *self.completed]


def is_large_capture(directory):
    """Choose bounded decoding before loading or creating a full event document."""
    return sum(path.stat().st_size for path in memory_capture._raw_streams(Path(directory))) >= 256 * 1024**2


def ensure_summary(directory):
    """Validate the raw streams and cache their complete per-invocation totals."""
    with summary_for_export(directory) as data:
        return data


@contextmanager
def summary_for_export(directory, *, chip_level=0):
    """Publish newly decoded totals only after the requested timeline checks succeed."""
    directory = Path(directory)
    if (directory / memory_capture.PENDING).exists() or memory_capture._launch_marker(directory).exists():
        raise ValueError("the workload capture did not finish successfully")
    raw = memory_capture._raw_streams(directory)
    path = directory / memory_capture.SUMMARY
    receipt = directory / memory_capture.RUN
    run = json.loads(receipt.read_bytes()) if receipt.exists() else {}
    capture_id = run.get("capture_id")
    if path.is_file() and path.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in raw):
        data = json.loads(path.read_bytes())
        if (capture_id is None or data.get("capture_id") == capture_id) and all(
            "activity" in d
            and all("move" in row for row in d["activity"] if row.get("local_copy"))
            and (not chip_level or not d.get("managed_dispatches") or d.get("dispatches_verified"))
            and (not d.get("memory_capture") or all("dma_digest" in row for row in d.get("managed_dispatches", ())))
            for d in data.get("devices", [data])
        ):
            memory_capture._check_envelopes(raw, run or {"capture_id": data["capture_id"]})
            yield data
            return
    data, _ = memory_capture._decode_files(
        directory, raw, run or None, summary=True, projected=frozenset(), activity_factory=_Activity
    )
    yield data
    if chip_level:
        for stream in data.get("devices", [data]):
            if "dispatches_verified" in stream:
                stream["dispatches_verified"] = True
    memory_capture._publish_summary(path, data, raw)


def _single(summary):
    if "devices" in summary:
        raise ValueError("select the Device and dispatch before rendering its physical PE lanes")
    if summary.get("selected_tasks") or summary.get("projected_tasks"):
        raise ValueError("whole-run rendering requires complete task coverage")
    return summary["activity"]


def _first_observation(activity):
    return min(
        (
            stamp
            for row in activity
            for stamp in ([row["begin"]] if "begin" in row else []) + [g["first"] for g in row["groups"]]
        ),
        default=0,
    )


def observation_trace(summary):
    """Describe the observed PE topology when chip scheduling was disabled."""
    activity = _single(summary)
    meta = {
        "platform": "wsesim",
        "runtime": "host_build_graph",
        "device_clock_domain": "host_monotonic_ns",
        "chip_swimlane_level": 0,
        "memory_capture_id": summary["capture_id"],
        "timeline_origin_ns": _first_observation(activity),
    }
    events = []
    _observed_tracks(events, activity)
    return {"traceEvents": events, "displayTimeUnit": "ns", "metadata": meta}


def _match_scopes(trace, summary, activity):
    meta = trace["metadata"]
    if meta.get("memory_capture_id") != summary["capture_id"] or meta.get("device_clock_domain") != "host_monotonic_ns":
        raise ValueError("memory and execution records have different capture identities or clocks")
    if not meta["chip_swimlane_level"]:
        return {}
    if summary.get("managed_dispatches"):
        # The raw collector observes DMA completions before selecting remote operands.
        ends = memory_events._dma_intervals(trace["traceEvents"], "all") if summary["memory_capture"] else {}
        memory_events._managed_coverage(summary, trace, ends)
    origin = meta["timeline_origin_ns"]
    kernels = {}
    for e in trace["traceEvents"]:
        if e.get("cat") == "wse.kernel" and e["ph"] == "X":
            a = e["args"]
            key = a["task"], a["block_idx"], a["core_id"], a["pe_id"]
            start = origin + round(e["ts"] * 1000)
            end = start + round(e["dur"] * 1000)
            kernels.setdefault(key, []).append((start, end, e))
    names = {}
    for row in activity:
        if "task" not in row or row.get("local_copy"):
            continue
        key = row["task"], row["block"], row["core"], row["pe"]
        candidates = kernels.get(key, [])
        matching = [i for i, (start, end, _) in enumerate(candidates) if start <= row["begin"] <= row["end"] <= end]
        if len(matching) != 1:
            raise ValueError(f"observed PE invocation {key} does not match one executed kernel")
        names[row["task"]] = candidates.pop(matching[0])[2]["name"]
    if any(kernels.values()):
        raise ValueError("kernel execution has no matching memory or synchronization observation scope")
    return names


def _observed_tracks(events, activity):
    identities = {(r["actor"], r.get("core"), r.get("pe")) for r in activity if not r.get("runtime")}
    name = "WSE · Accesses"
    pid = next((e["pid"] for e in events if e.get("name") == "process_name" and e["args"]["name"] == name), None)
    initialized = pid is not None
    if not initialized:
        pid = max((max(e.get("pid", 0), e.get("tid", 0)) for e in events), default=0) + 1
        events.append({"ph": "M", "name": "process_name", "pid": pid, "tid": 0, "args": {"name": name}})
    tracks = {}
    for index, identity in enumerate(
        sorted(
            identities, key=lambda i: (i[1] if i[1] is not None else -1, i[0] == "dma", -1 if i[2] is None else i[2])
        )
    ):
        actor, core, pe = identity
        tid = pid + index + 1
        tracks[identity] = tid
        if initialized:
            continue
        if actor == "host":
            name = "Host"
        elif actor == "dma":
            name = f"Core {core} / DMA · PE {pe}"
        elif pe is None:
            name = f"Core {core} / Executor"
        else:
            name = f"Core {core} / PE {pe}"
        events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}})
        events.append({"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": tid, "args": {"sort_index": index}})
    return pid, tracks


def add_to_trace(trace, summary, *, memory: bool | str = True, sync: bool = True):
    """Add one instant at the first observation of each aggregate; never imply continuous bus activity."""
    activity = _single(summary)
    _match_scopes(trace, summary, activity)
    meta = trace["metadata"]
    captured = summary.get("memory_capture", True)
    selection = memory
    if isinstance(memory, bool):
        selection = summary["mode"] if memory and captured else "none"
    if (
        selection not in ("none", "remote", "all")
        or (not captured and selection != "none")
        or (selection == "all" and summary["mode"] != "all")
    ):
        raise ValueError("requested traffic is outside the captured memory mode")
    remote = {"read": 0, "write": 0} if captured and summary["tile_detail"] != "tile_only" else None
    sync_count = 0
    old_origin = meta["timeline_origin_ns"]
    events = trace["traceEvents"]
    first = _first_observation(activity) if activity else old_origin
    origin = min(old_origin, first) if any("ts" in event for event in events) else first
    if origin != old_origin:
        for event in events:
            if "ts" in event:
                event["ts"] += (old_origin - origin) / 1000
        meta["timeline_origin_ns"] = origin
    pid, tracks = _observed_tracks(events, activity)
    runtime = []
    for row in activity:
        if row.get("runtime"):
            runtime.append(row)
            continue
        identity = row["actor"], row.get("core"), row.get("pe")
        for group in row["groups"]:
            is_sync = group["path"] == "sync"
            if is_sync:
                sync_count += group["count"]
                if not sync:
                    continue
            else:
                if remote is not None and group["path"] == "remote":
                    remote[group["direction"]] += group["bytes"]
                if selection == "none" or (selection == "remote" and group["path"] != "remote"):
                    continue
            first = group["first"] - origin
            args = {
                "actor": row["actor"],
                "path": group["path"],
                "direction": group["direction"],
                "operation": group["operation"],
                "target_window": group["target"],
                "observations": group["count"],
                "lowest_offset": group["low"],
                "highest_exclusive_offset": group["high"],
                "first_observation_ns": first,
                "last_observation_ns": group["last"] - origin,
                **{k: row[k] for k in ("task", "block", "move", "core", "pe") if row.get(k) is not None},
            }
            args.update(_traffic_args(group))
            events.append(
                {
                    "ph": "i",
                    "s": "t",
                    "pid": pid,
                    "tid": tracks[identity],
                    "ts": first / 1000,
                    "cat": "wse.sync.aggregate" if is_sync else "wse.memory.aggregate",
                    "name": f"{group['path'].title()} {group['direction']} · {group['count']} records",
                    "args": args,
                }
            )
    grouping = "PE invocation, access path, operation, direction, target window and Tile footprint source"
    meta["wse_memory"] = {
        "capture_id": summary["capture_id"],
        "memory_capture": captured,
        "sync_capture": summary["sync_capture"],
        "captured": summary["mode"],
        "displayed": selection,
        "remote_bytes": remote,
        "tile_detail": summary["tile_detail"],
        "measured_pe_scopes": summary["kernel_scope_count"],
        "aggregation": grouping,
    }
    if runtime:
        memory_events.append_runtime_tracks(trace, runtime, selection)
        meta["wse_memory"]["runtime_aggregation"] = "issuer, section, direction and target Core across the recording"
    meta["wse_sync"] = {
        "sync_capture": summary["sync_capture"],
        "record_count": sync_count if summary["sync_capture"] else None,
        "aggregation": grouping,
    }
    return trace


def _traffic_args(group):
    args = {}
    if "footprint_source" in group:
        args["footprint_source"] = group["footprint_source"]
    if group["bytes"] is not None:
        field = "logical_bytes" if group.get("footprint_source") == "semantic" else "measured_bytes"
        args[field] = group["bytes"]
    return args


def _annotation_groups(directory, summary, annotations):
    path = Path(annotations) if annotations is not None else directory / "memory_annotations.json"
    labels = json.loads(path.read_bytes()) if annotations is not None or path.is_file() else {}
    issues = []
    windows = memory_events._window_sizes(summary["windows"])
    indexes, objects = memory_events._regions(
        {**labels, "regions": labels.get("regions", [])},
        windows,
        issues,
        summary.get("gm_domain_id") if "global" not in windows else None,
    )
    return labels, indexes, objects, issues


def _annotate_bounds(group, indexes):
    target = group["target"]
    window = target.replace("Core ", "core-").replace("Sync SRAM", "sync")
    if window == "GM":
        window = "global"
    if window not in indexes:
        return None
    matches, missing = indexes[window].annotate([(group["low"], group["high"])])
    if len(matches) == 1 and missing == 0:
        return matches[0]
    return -1 if matches else None


def _declared_checks(labels, summary, whole_workload):
    comparisons = []
    remote = summary["remote_bytes"]
    for op in ("read", "write"):
        key = f"expected_remote_{op}_bytes"
        if key not in labels:
            continue
        expected = memory_events._integer(labels, key)
        actual = remote[op] if remote is not None else None
        if not whole_workload:
            status = "Unverified: expectation covers the whole workload"
        elif actual is None:
            status = "Unverified: traffic totals unavailable"
        else:
            status = "OK" if actual == expected else "Warning: traffic differs from expected bytes"
        comparisons.append({"direction": op, "actual": actual, "expected": expected, "status": status})
    protocols = labels.get("sync_protocols", [])
    if not isinstance(protocols, list):
        raise ValueError("expected a list of synchronization protocols")
    return comparisons, [p["name"] for p in protocols]


def write_report(directory, summary, trace, *, output=None, annotations=None, whole_workload=True):
    """Write a standalone full-capture report with filterable per-invocation traffic."""
    directory = Path(directory)
    dest = Path(output) if output else directory / "wse_memory_report.html"
    if dest.suffix != ".html":
        raise ValueError("whole-run memory report output must be an HTML file")
    activity = _single(summary)
    task_names = _match_scopes(trace, summary, activity)
    origin = trace["metadata"]["timeline_origin_ns"]
    labels, indexes, objects, issues = _annotation_groups(directory, summary, annotations)
    comparisons, protocols = _declared_checks(labels, summary, whole_workload)
    # Relative nanoseconds remain exactly representable in the browser across a run.
    rows = []
    for record in activity:
        row = {k: v for k, v in record.items() if k != "groups"}
        if "begin" in row:
            row["begin"] -= origin
            row["end"] -= origin
        row["groups"] = []
        for group in record["groups"]:
            row["groups"].append(
                {
                    **group,
                    "first": group["first"] - origin,
                    "last": group["last"] - origin,
                    "object": None if record.get("runtime") else _annotate_bounds(group, indexes),
                }
            )
        rows.append(row)
    info = {
        "capture": summary["capture_id"],
        "device": summary.get("device_id", 0),
        "tasks": task_names,
        "memory": summary.get("memory_capture", True),
        "memory_mode": summary["mode"],
        "sync": summary["sync_capture"],
        "detail": summary["tile_detail"],
        "chip": trace["metadata"]["chip_swimlane_level"],
        "title": labels.get("title"),
        "objects": [{"name": a["name"], "kind": a["kind"]} for a in objects],
        "issues": issues,
        "expected_remote": comparisons,
        "protocols": protocols,
        "raw_here": (directory / memory_capture.RAW).is_file(),
        "has_dma": bool(summary["raw_record_counts"].get("dma", 0)),
        "runtime": "runtime_bytes" in summary,
        "rows": rows,
    }
    payload = json.dumps(info, separators=(",", ":"), ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    trace_rel = quote(os.path.relpath(directory / "merged_swimlane.json", dest.parent))
    html = Path(__file__).with_suffix(".html").read_text().replace("{{TRACE}}", trace_rel).replace("{{DATA}}", payload)
    with NamedTemporaryFile(dir=dest.parent, mode="w", encoding="utf-8", delete=False) as f:
        tmp = Path(f.name)
        try:
            f.write(html)
            f.close()
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
    return dest
