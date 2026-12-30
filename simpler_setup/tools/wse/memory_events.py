# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Correlate WSE memory transfers with physical execution and optional caller annotations."""

import json
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import accumulate

from . import PTO_MEMORY_INSTRUCTIONS, event_tasks, traffic_bytes
from .memory_capture import RUN, SUMMARY, _check_dispatches, _copy_move, _tile_counts, _with_dispatch_counts, issuer_pe
from .sync_events import append_kernel_sync, kernel_sync_evidence, sync_write_words

KINDS = {"weight", "kv_cache", "activation", "runtime_sync"}
RUNTIME_PROCESS = "WSE Runtime · Core SRAM"
_RUNTIME_BUCKET_NS = 50_000_000


def _integer(row, key, minimum=0):
    value = row[key]
    if type(value) is not int or value < minimum:
        raise ValueError(f"{key} must be an integer >= {minimum}: {value!r}")
    return value


def _window(row, home_domain=None):
    prefix = f"Device {_integer(row, 'source_device_id')} / " if "source_device_id" in row else ""
    if row["memory"] == "global" and row.get("core_id") is None:
        domain = _integer(row, "gm_domain_id") if "gm_domain_id" in row else home_domain
        return f"GM {domain}" if domain is not None else "global"
    if row["memory"] == "sync" and row.get("core_id") is None:
        return prefix + row["memory"]
    if row["memory"] == "local":
        return prefix + f"core-{_integer(row, 'core_id')}"
    raise ValueError(f"invalid memory window: {row}")


def _span(row):
    start = _integer(row, "offset")
    return start, start + _integer(row, "bytes", minimum=1)


def _swimlane_slices(swimlane, kernel_scopes=()):
    metadata = swimlane["metadata"]
    if (metadata.get("platform"), metadata.get("runtime")) != ("wsesim", "host_build_graph"):
        raise ValueError("expected a wsesim host_build_graph swimlane")
    if metadata["device_clock_domain"] != "host_monotonic_ns":
        raise ValueError("WSE access timestamps require a host_monotonic_ns swimlane")
    origin = _integer(metadata, "timeline_origin_ns")
    indexed = defaultdict(list)
    slices = []
    if metadata["chip_swimlane_level"] == 0:
        tids = {
            e["args"]["name"]: e["tid"] for e in swimlane["traceEvents"] if e["name"] == "thread_name" and e["pid"] == 1
        }
        for scope in kernel_scopes:
            task, block, core, pe = (scope[k] for k in ("task_id", "block_idx", "core_id", "pe_id"))
            indexed[task, block, core, pe].append(len(slices))
            slices.append(
                {
                    "label": f"T{task}",
                    "task": task,
                    "core": core,
                    "pe": pe,
                    "pid": 1,
                    "tid": tids[f"Core {core} / Executor" if pe is None else f"Core {core} / PE {pe}"],
                    "start": scope["begin_ns"] - origin,
                    "end": scope["end_ns"] - origin,
                }
            )
        return origin, indexed, slices
    for event_index, event in enumerate(swimlane["traceEvents"]):
        if event.get("ph") != "X" or event.get("cat") != "wse.kernel":
            continue
        args = event["args"]
        key = (args["task"], args["block_idx"], args["core_id"], args["pe_id"])
        indexed[key].append(len(slices))
        slices.append(
            {
                "label": event["name"],
                "task": key[0],
                "core": args["core_id"],
                "pe": args["pe_id"],
                "start": round(event["ts"] * 1000),
                "end": round((event["ts"] + event["dur"]) * 1000),
                "event_index": event_index,
                "pid": event["pid"],
                "tid": event["tid"],
            }
        )
    return origin, indexed, slices


def _scope_coverage(capture, origin, indexed, slices, issues):
    tasks = event_tasks(capture)
    expected = sum(not tasks or s["task"] in tasks for s in slices)
    matched = {}
    for row in capture["kernel_scopes"]:
        start = _integer(row, "begin_ns") - origin
        end = _integer(row, "end_ns") - origin
        if end < start:
            raise ValueError("kernel capture scope ends before it begins")
        key = (*(_integer(row, k) for k in ("task_id", "block_idx", "core_id")), issuer_pe(row))
        if tasks and key[0] not in tasks:
            raise ValueError(f"unexpected kernel capture for unselected task {key[0]}")
        hits = [i for i in indexed[key] if slices[i]["start"] <= start and end <= slices[i]["end"]]
        if len(hits) != 1 or hits[0] in matched:
            issues.append(
                _diagnostic("error", f"Capture scope {key} does not match exactly one PE execution interval.")
            )
            continue
        matched[hits[0]] = start, end
    missing = expected - len(matched)
    if missing:
        issues.append(_diagnostic("error", f"Missing memory capture scopes for {missing} PE execution intervals."))
    return matched, expected


def _recording_starts(trace):
    meta = trace["metadata"]
    return set(meta.get("recordings", {}).values()) or {meta.get("pe_start_ns")}


def _managed_coverage(capture, swimlane, dma_ends):
    """Only a drained dispatch with independent calendar evidence can certify zero kernels."""
    dispatches = [_with_dispatch_counts(row) for row in capture.get("managed_dispatches", ())]
    if not dispatches or event_tasks(capture):
        return False
    meta = swimlane["metadata"]
    level = meta["chip_swimlane_level"]
    starts = _recording_starts(swimlane)
    events = swimlane["traceEvents"]
    origin = meta["timeline_origin_ns"]
    if "activity" in capture:
        kernels = [r["begin"] for r in capture["activity"] if "task" in r and not r.get("local_copy")]
        copies = [(r["begin"], r["end"]) for r in capture["activity"] if r.get("local_copy")]
    else:
        kernels = [s["begin_ns"] for s in capture["kernel_scopes"]]
        copies = [(s["begin_ns"], s["end_ns"]) for s in capture.get("local_copies", ())]
    completions = []
    for (core, request), (_, index) in dma_ends.items():
        event = events[index]
        args = event["args"]
        completions.append((origin + round(event["ts"] * 1000), core, args["pe_id"], request, args["bytes"]))
    arrivals = sorted(origin + round(e["ts"] * 1000) for e in events if e.get("cat") == "wse.receiver")
    for row in dispatches:
        start, end = row["pe_start_ns"], row["end_ns"]
        if level and start not in starts:
            raise ValueError("managed dispatch missing from the recorded timeline")
        starts.discard(start)
        if level >= 2 and bisect_right(arrivals, end) - bisect_left(arrivals, start) != row["arrivals"]:
            raise ValueError("incomplete receiver evidence for managed dispatch")
    _check_dispatches(dispatches, kernels, copies, completions, memory=capture.get("memory_capture", True))
    return not kernels and (not level or not starts)


def _copy_slices(capture, swimlane, slices, origin):
    """Use measured PE copy intervals without inventing kernel invocations."""
    copies = capture.get("local_copies", ())
    if not copies:
        return {}
    tids = {
        e["args"]["name"]: e["tid"] for e in swimlane["traceEvents"] if e.get("name") == "thread_name" and e["pid"] == 1
    }
    expected = {}
    for copy in copies:
        task, block, core, pe, start, end = (
            _integer(copy, k) for k in ("task_id", "block_idx", "core_id", "pe_id", "begin_ns", "end_ns")
        )
        if end < start:
            raise ValueError("invalid local copy scope")
        move = _copy_move(copy)
        for op in ("read", "write"):
            key = task, block, move, core, pe, start, end, op
            if key in expected:
                raise ValueError("duplicate local copy scope")
            expected[key] = len(slices)
        slices.append(
            dict(
                label=f"Local copy · T{task}",
                task=task,
                core=core,
                pe=pe,
                start=start - origin,
                end=end - origin,
                pid=1,
                tid=tids[f"Core {core} / PE {pe}"],
            )
        )
    return expected


def _diagnostic(severity, message):
    return {"severity": severity, "message": message}


class _WindowRegions:
    def __init__(self, regions, ids):
        self.intervals = sorted((regions[i]["start"], regions[i]["end"], i) for i in ids)
        self.starts = [start for start, _, _ in self.intervals]
        # A long annotation can extend past several shorter ones that start later.
        self.max_ends = list(accumulate((end for _, end, _ in self.intervals), max))

    def annotate(self, spans):
        lo, hi = spans[0][0], spans[-1][1]
        first = bisect_right(self.max_ends, lo)
        stop = bisect_left(self.starts, hi, first)
        if stop == first + 1:
            start, end, region_id = self.intervals[first]
            if start <= lo and hi <= end:
                return [region_id], 0

        matched = set()
        missing = 0
        for lo, hi in spans:
            first = bisect_right(self.max_ends, lo, first, stop)
            cursor = lo
            for i in range(first, bisect_left(self.starts, hi, first, stop)):
                start, end, region_id = self.intervals[i]
                if end <= lo:
                    continue
                matched.add(region_id)
                missing += max(0, start - cursor)
                cursor = max(cursor, min(hi, end))
            missing += hi - cursor
        return sorted(matched), missing


def _regions(annotations, windows, issues, home_domain):
    groups = defaultdict(list)
    regions = []
    for row in annotations["regions"]:
        address = _window(row, home_domain)
        start, end = _span(row)
        name = row["name"]
        if not isinstance(name, str) or not name or row["kind"] not in KINDS:
            raise ValueError(f"invalid application annotation: {row}")
        if address not in windows or end > windows[address]:
            issues.append(_diagnostic("error", f"The declared range for {name} exceeds the captured window {address}."))
        for i in groups[address]:
            other = regions[i]
            if start < other["end"] and other["start"] < end:
                issues.append(
                    _diagnostic("warning", f"{name} overlaps {other['name']} in {address}. Check their lifetimes.")
                )
        groups[address].append(len(regions))
        regions.append(
            {
                "name": name,
                "kind": row["kind"],
                "window": address,
                "start": start,
                "end": end,
                "host": row.get("host_origin") is True,
            }
        )
    return {window: _WindowRegions(regions, ids) for window, ids in groups.items()}, regions


def _footprint(row):
    if "ranges" not in row:
        return [_span(row)]
    parts = row["ranges"]
    if not isinstance(parts, list) or not parts:
        raise ValueError("expected nonempty Tile ranges")
    spans = []
    for offset, length in parts:
        if type(offset) is not int or type(length) is not int or offset < 0 or length <= 0:
            raise ValueError("invalid Tile byte range")
        if spans and offset < spans[-1][1]:
            raise ValueError("overlapping or unordered Tile ranges")
        spans.append((offset, offset + length))
    if spans[0][0] != _integer(row, "offset") or sum(hi - lo for lo, hi in spans) != _integer(row, "bytes"):
        raise ValueError("Tile base or byte count differs from its footprint")
    return spans


def _local_copy_operation(row, spans):
    rows, width, stride = (_integer(row, k) for k in ("rows", "row_bytes", "stride_bytes"))
    size = _integer(row, "measured_bytes", 1)
    if (
        row["actor"] != "pe"
        or row["locality"] != "local"
        or row["core_id"] != row["issuer_core_id"]
        or size != rows * width
        or row["bytes"] != size
        or (rows > 1 and stride < width)
    ):
        raise ValueError("invalid local copy operand")
    start = row["offset"]
    if rows > 1 and stride > width:
        if len(spans) != rows or any(lo != start + i * stride or hi - lo != width for i, (lo, hi) in enumerate(spans)):
            raise ValueError("invalid pitched local copy ranges")
    elif spans != [(start, start + size)]:
        raise ValueError("invalid contiguous local copy ranges")
    return dict(
        instruction="LOCAL_COPY",
        measured_bytes=size,
        footprint_bytes=size,
        ranges=spans,
        rows=rows,
        row_bytes=width,
        stride_bytes=stride,
        duration_ns=row["end_ns"] - row["monotonic_ns"],
    )


def _operation(row, detail, spans):
    instruction = row.get("instruction")
    if instruction == "LOCAL_COPY":
        return _local_copy_operation(row, spans)
    if row["actor"] == "dma":
        if instruction != "DMA" or row["op"] not in ("read", "write"):
            raise ValueError("invalid DMA transfer operand")
        return {
            "instruction": "DMA",
            "request_id": _integer(row, "request_id"),
            "ranges": spans,
            "footprint_bytes": _integer(row, "bytes"),
            "measured_bytes": _integer(row, "measured_bytes"),
            "rows": _integer(row, "rows", 1),
            "row_bytes": _integer(row, "row_bytes", 1),
            "stride_bytes": _integer(row, "stride_bytes"),
        }
    if instruction not in PTO_MEMORY_INSTRUCTIONS:
        if len(spans) != 1:
            raise ValueError("discontiguous footprint requires a Tile operation")
        if row["actor"] == "pe":
            if instruction not in ("scalar", "operand") or detail == "tile_only":
                raise ValueError("unsupported or unexpected machine operand")
            return {"instruction": instruction, "measured_bytes": _integer(row, "bytes")}
        return {}

    if row["actor"] != "pe" or row["op"] not in {"read", "write"}:
        raise ValueError("PTO operation has inconsistent issuer or direction")
    end = _integer(row, "end_ns", minimum=row["monotonic_ns"])
    operation = {
        "instruction": instruction,
        "footprint_bytes": _integer(row, "bytes"),
        "duration_ns": end - row["monotonic_ns"],
    }
    if "pto_call" in row:
        operation["pto_call"] = _integer(row, "pto_call")
        operation["footprint_source"] = row["footprint_source"]
        if "logical_bytes" in row:
            operation["logical_bytes"] = _integer(row, "logical_bytes")
    else:
        operation["logical_bytes"] = operation["footprint_bytes"]
    if len(spans) > 1:
        operation["ranges"] = spans
    _set_operand_detail(row, operation, detail, spans, end)
    return operation


def _set_operand_detail(row, operation, detail, spans, end):
    counts = _tile_counts(row, detail)
    if counts is None:
        return
    measured, count = counts
    operation.update(measured_bytes=measured, operand_count=count)
    if detail == "operands":
        operands = row["operands"]
        if len(operands) != count or sum(_integer(o, "bytes", minimum=1) for o in operands) != measured:
            raise ValueError("detailed Tile operand count or size is inconsistent")
        for operand in operands:
            lo, hi = _span(operand)
            if not any(start <= lo <= hi <= stop for start, stop in spans) or not (
                row["monotonic_ns"] <= _integer(operand, "monotonic_ns") <= end
            ):
                raise ValueError("operand outside Tile footprint or time")
            _integer(operand, "pc")
        operation["operands"] = operands


def _dma_intervals(events, mode):
    begins, completions = {}, {}
    for index, event in enumerate(events):
        if event.get("cat") not in ("wse.dma", "wse.memory.dma"):
            continue
        args = event["args"]
        if mode == "remote" and "src_core" not in args:
            continue
        key = args["core_id"], args["request_id"]
        if args["phase"] == "begin":
            if key in begins:
                raise ValueError("duplicate DMA engine begin")
            begins[key] = round(event["ts"] * 1000)
        elif args["phase"] == "complete":
            if key in completions:
                raise ValueError("duplicate DMA engine completion")
            completions[key] = index
            if event["cat"] == "wse.memory.dma":
                begins[key] = None
    if begins.keys() != completions.keys():
        raise ValueError("unmatched DMA engine interval")
    return {key: (begins[key], index) for key, index in completions.items()}


def _join_dma_completion(row, access, dma_ends, swimlane):
    core, pe = _integer(row, "issuer_core_id"), _integer(row, "pe_id")
    interval = dma_ends.get((core, access["request_id"]))
    if interval is None:
        raise ValueError("DMA access missing its completion event in the captured swimlane")
    begin_ns, event_index = interval
    event = swimlane["traceEvents"][event_index]
    args = event["args"]
    side = "src" if access["op"] == "read" else "dst"
    if "src_gm_domain_id" in args:
        source = f"GM {_integer(args, 'src_gm_domain_id')}"
    else:
        access["src_core"] = _integer(args, "src_core")
        source = f"core-{access['src_core']}"
    endpoint = source if side == "src" else f"core-{args.get('dst_core', core)}"
    if "source_device_id" in row:
        device = _integer(row, "source_device_id")
        if args.get(side + "_device_id") != device:
            raise ValueError("DMA endpoint Device differs from its measured completion")
        access[side + "_device_id"] = device
        endpoint = f"Device {device} / {endpoint}"
    if (
        (begin_ns is not None and begin_ns > access["stamp"])
        or round(event["ts"] * 1000) != access["stamp"]
        or args["pe_id"] != pe
        or access["window"] != endpoint
        or (access["start"], access["rows"], access["row_bytes"], access["stride_bytes"], access["measured_bytes"])
        != (
            args[side + "_offset"],
            args["rows"],
            args["row_bytes"],
            args[side + "_stride_bytes"],
            args["bytes"],
        )
    ):
        raise ValueError("DMA memory record differs from its measured engine completion")
    access.update(core=core, pe=pe, dma_event_index=event_index)
    if side == "dst" and "dst_counter_offset" in args:
        access["dst_counter_offset"] = _integer(args, "dst_counter_offset")
    if begin_ns is not None:
        access["dma_begin_ns"] = begin_ns


def _verify_dma_coverage(accesses, completions, mode):
    directions = ("read", "write") if mode == "all" else ("remote",)
    expected = {(core, req, op) for core, req in completions for op in directions}
    for row in accesses:
        if row["actor"] == "dma":
            key = row["core"], row["request_id"], row["op"] if mode == "all" else row["path"]
            if key not in expected:
                raise ValueError("DMA capture repeats a completed transfer operand")
            expected.remove(key)
    if expected:
        raise ValueError("DMA access capture is missing a completed transfer operand")


def _empty_calls(capture, origin, indexed, scopes, issues):
    complete = True
    empty_calls = []
    for call in capture.get("empty_pto_calls", []):
        key = (*(_integer(call, k) for k in ("task_id", "block_idx", "issuer_core_id")), issuer_pe(call))
        begin, end = _integer(call, "monotonic_ns") - origin, _integer(call, "end_ns") - origin
        matched = [i for i in indexed[key] if i in scopes and scopes[i][0] <= begin <= end <= scopes[i][1]]
        if len(matched) != 1 or call["instruction"] not in PTO_MEMORY_INSTRUCTIONS:
            complete = False
            issues.append(_diagnostic("error", "Unmatched PTO invocation with no window access."))
        else:
            empty_calls.append({**call, "stamp": begin, "duration_ns": end - begin, "slice": matched[0]})
    return empty_calls, complete


def _window_sizes(records):
    windows = {}
    fixed = set()
    for window in records:
        key = _window(window)
        granted = bool(window.get("mapping_id"))
        capacity = _integer(window, "source_capacity" if granted else "bytes")
        if key in windows and (windows[key] != capacity or (not granted and key in fixed)):
            raise ValueError(f"duplicate memory window: {key}")
        windows[key] = capacity
        if not granted:
            fixed.add(key)
    return windows


def _capture_settings(capture):
    if capture.get("sync_capture", "sync_accesses" in capture) is not ("sync_accesses" in capture):
        raise ValueError("kernel synchronization setting disagrees with recorded stream")
    detail = capture.get("tile_detail")
    if not (
        capture.get("clock") == "CLOCK_MONOTONIC"
        and _integer(capture, "version") == 2
        and (detail in ("semantic", "operands", "tile_only") if capture.get("memory_capture", True) else detail is None)
    ):
        raise ValueError("expected a version 2 CLOCK_MONOTONIC WSE capture with Tile coverage")
    if capture.get("complete") is not True:
        raise ValueError("incomplete capture: traffic totals are unavailable")
    mode = capture.get("mode", "all")
    allowed_modes = ("remote", "all") if capture.get("memory_capture", True) else (None,)
    if mode not in allowed_modes:
        raise ValueError("unknown WSE memory capture mode")
    return detail, mode


def _runtime_activity(capture, windows):
    from .whole_run import _Activity  # noqa: PLC0415

    if capture.get("dispatch_only"):
        return {}
    records = capture.get("runtime_accesses", [])
    count = capture.get("raw_record_counts", {}).get("runtime")
    if count is not None and count != len(records):
        raise ValueError("Runtime access count differs from the capture footer")
    if not records:
        return {}
    reserves = {
        _window(w): _integer(w, "runtime_bytes")
        for w in capture["windows"]
        if w["memory"] == "local" and w.get("runtime_bytes")
    }
    activity = _Activity()
    for index, row in enumerate(records):
        key = _window(row)
        start, end = _span(row)
        if key not in reserves or start < windows[key] or end > windows[key] + reserves[key]:
            raise ValueError(f"Runtime access outside the reserve of {key} at [{start}, {end})")
        if row["actor"] == "pe":
            _integer(row, "issuer_core_id")
            issuer_pe(row)
            if row["op"] not in ("read", "write"):
                raise ValueError("invalid Runtime PE operation")
        elif row["actor"] != "host" or row["op"] != "write":
            raise ValueError("expected a Runtime PE access or Host deployment")
        # Each published section is a distinct Host write, even at equal timestamps.
        stamp = _integer(row, "monotonic_ns")
        activity.runtime(row, bucket=index if row["actor"] == "host" else stamp // _RUNTIME_BUCKET_NS)
    return {"runtime_windows": reserves, "runtime_activity": activity.finish(), "runtime_bucket_ns": _RUNTIME_BUCKET_NS}


def _execution_coverage(capture, swimlane, mode, origin, indexed, slices, issues):
    scopes, required = _scope_coverage(capture, origin, indexed, slices, issues)
    dma_ends = _dma_intervals(swimlane["traceEvents"], mode) if mode else {}
    transfer_only = _managed_coverage(capture, swimlane, dma_ends)
    copies = _copy_slices(capture, swimlane, slices, origin)
    selected = bool(event_tasks(capture))
    outside = selected and not required and not copies
    complete = required == len(scopes) == len(capture["kernel_scopes"])
    if complete and not required and not selected and not transfer_only:
        # An idle Device can report Host copies alone with the calendar recorder disabled.
        complete = (
            swimlane["metadata"]["chip_swimlane_level"] == 0
            and not capture.get("sync_accesses")
            and all(r["actor"] == "host" for r in capture["accesses"])
        )
        if not complete:
            issues.append(
                _diagnostic(
                    "error", "No PE execution interval establishes coverage. Remote traffic totals are unknown."
                )
            )
    return scopes, dma_ends, copies, outside, complete


def _pe_access_slice(access, row, copies, indexed, slices, scopes):
    task, core, pe = access["task"], access["core"], access["pe"]
    if access["instruction"] == "LOCAL_COPY":
        access["move"] = _copy_move(row)
        key = task, access["block"], access["move"], core, pe, row["monotonic_ns"], row["end_ns"], row["op"]
        if key not in copies:
            raise ValueError("local copy operand has no unique execution interval")
        return copies.pop(key)
    stamp = access["stamp"]
    key = task, access["block"], core, pe
    hits = [i for i in indexed[key] if slices[i]["start"] <= stamp <= slices[i]["end"]]
    finish = stamp + access.get("duration_ns", 0)
    if len(hits) == 1 and hits[0] in scopes and scopes[hits[0]][0] <= stamp <= finish <= scopes[hits[0]][1]:
        return hits[0]
    return None


def correlate_accesses(capture, swimlane, annotations=None):  # noqa: PLR0912
    """Join byte ranges, caller descriptions, and timestamped physical PE intervals."""
    detail, mode = _capture_settings(capture)
    run_id = swimlane["metadata"].get("memory_capture_id")
    if not run_id or run_id != capture.get("capture_id"):
        raise ValueError("memory records and swimlane belong to different captures")
    annotated = annotations is not None
    if annotations is None:
        annotations = {"regions": []}
    windows = _window_sizes(capture["windows"])
    issues = []
    home_domain = capture.get("gm_domain_id") if "global" not in windows else None
    groups, regions = _regions(annotations, windows, issues, home_domain)
    origin, indexed, slices = _swimlane_slices(swimlane, capture["kernel_scopes"])
    tasks = event_tasks(capture)
    scopes, dma_ends, copies, outside_selection, complete = _execution_coverage(
        capture, swimlane, mode, origin, indexed, slices, issues
    )
    counts = dict.fromkeys(
        ("pe", "host", "dma") if dma_ends or "dma" in (capture.get("record_counts") or {}) else ("pe", "host"), 0
    )
    accesses = []
    totals = {"read": 0, "write": 0}
    measured = defaultdict(lambda: defaultdict(lambda: {"read": 0, "write": 0}))
    logical = defaultdict(measured.default_factory)
    used = set(groups)
    empty_regions = _WindowRegions([], [])
    for sequence, row in enumerate(capture["accesses"]):
        address = _window(row)
        spans = _footprint(row)
        start, end = spans[0][0], spans[-1][1]
        operation = _operation(row, detail, spans)
        actor, op = row["actor"], row["op"]
        if actor not in counts or op not in totals:
            raise ValueError(f"unknown actor or operation: {row}")
        path = row["locality"]
        if (actor == "host" and path != "host") or (
            actor in ("pe", "dma") and path not in {"local", "remote", "global"}
        ):
            raise ValueError(f"unknown access locality for {actor}: {path}")
        counts[actor] += 1
        if address not in windows or end > windows[address]:
            complete = False
            issues.append(_diagnostic("error", f"Record #{sequence + 1} exceeds window {address} at [{start}, {end})."))
        used.add(address)
        stamp = _integer(row, "monotonic_ns") - origin
        region_ids, unannotated = groups.get(address, empty_regions).annotate(spans)
        if annotated and unannotated:
            issues.append(
                _diagnostic("warning", f"Record #{sequence + 1} has {unannotated} B outside the annotated ranges.")
            )
        access = {
            **operation,
            "unannotated": unannotated,
            "op": op,
            "window": address,
            "start": start,
            "end": end,
            "stamp": stamp,
            "regions": region_ids,
            "source_index": row.get("source_index", sequence),
            "actor": actor,
            "path": path,
            "slice": None,
        }
        if "device_id" in capture:
            access["device_id"] = capture["device_id"]
        access.update(
            {key: row[key] for key in ("gm_domain_id", "mapping_id", "mapping_offset", "read_only") if key in row}
        )
        if actor == "dma" or (actor == "pe" and detail != "tile_only"):
            source = operation["instruction"]
            if source in ("scalar", "operand"):
                source = "C++"
            traffic = logical if operation.get("footprint_source") == "semantic" else measured
            size = traffic_bytes(operation)
            traffic[source][path][op] += size
            if path == "remote":
                totals[op] += size
        if actor == "pe":
            core, pe = _integer(row, "issuer_core_id"), issuer_pe(row)
            if "pc" in row:
                access["pc"] = hex(_integer(row, "pc"))
            access.update(core=core, pe=pe, task=_integer(row, "task_id"), block=_integer(row, "block_idx"))
            used.add(f"core-{core}")
            if (
                "logical_bytes" in operation
                and "measured_bytes" in operation
                and operation["logical_bytes"] != operation["measured_bytes"]
            ):
                issues.append(
                    _diagnostic(
                        "warning",
                        f"Record #{sequence + 1} {operation['instruction']}: {operation['logical_bytes']} B logical, "
                        f"{operation['measured_bytes']} measured bytes.",
                    )
                )
            access["slice"] = _pe_access_slice(access, row, copies, indexed, slices, scopes)
            if access["slice"] is None:
                complete = False
                issues.append(
                    _diagnostic(
                        "warning", f"Record #{sequence + 1} has no unique captured PE interval. Check the swimlane."
                    )
                )
        elif actor == "dma":
            _join_dma_completion(row, access, dma_ends, swimlane)
            used.add(f"core-{access['core']}")
        if mode == "remote" and access["path"] != "remote":
            raise ValueError("remote-only capture contains a non-remote access")
        accesses.append(access)
    if copies and mode == "all":
        raise ValueError("missing local copy operand")
    _verify_dma_coverage(accesses, dma_ends, mode)
    empty_calls, calls_complete = _empty_calls(capture, origin, indexed, scopes, issues)
    complete = complete and calls_complete
    if capture["remote_bytes"] != (totals if mode and detail != "tile_only" else None):
        complete = False
        issues.append(_diagnostic("error", "Remote traffic does not match the capture summary."))
    footer = capture.get("record_counts")
    if mode and (footer is None or any(counts[k] != _integer(footer, k) for k in counts)):
        complete = False
        issues.append(
            _diagnostic(
                "error",
                "Cannot verify memory access counts against the capture footer. Remote totals are unknown.",
            )
        )
    accesses.sort(key=lambda a: a["stamp"])
    # Application expectations describe the complete workload.
    expected = {
        op: _integer(annotations, f"expected_remote_{op}_bytes")
        for op in totals
        if not tasks and not capture.get("dispatch_only") and f"expected_remote_{op}_bytes" in annotations
    }
    for op, count in expected.items():
        if mode and complete and detail != "tile_only" and count != totals[op]:
            issues.append(
                _diagnostic(
                    "warning", f"Remote {op} traffic totals {totals[op]} B. The source expectation is {count} B."
                )
            )
    sync, protocols = kernel_sync_evidence(
        capture,
        annotations,
        accesses,
        origin,
        indexed,
        scopes,
        lambda r: _window(r, home_domain),
        complete and not tasks and not capture.get("dispatch_only"),
    )
    issues.extend(_diagnostic(p["status"], p["name"] + ": " + p["message"]) for p in protocols if p["status"] != "ok")
    known = mode and complete and not outside_selection and detail != "tile_only"
    return {
        "backend": capture.get("backend"),
        "capture_id": run_id,
        "sync_capture": capture.get("sync_capture", "sync_accesses" in capture),
        **{k: capture[k] for k in ("selected_tasks", "projected_tasks") if k in capture},
        "sync_accesses": sync,
        "sync_protocols": protocols,
        "tile_detail": detail,
        "scope_count": len(scopes),
        "measured_by_instruction": dict(measured) if known else None,
        **({"logical_by_instruction": dict(logical)} if known and logical else {}),
        "empty_pto_calls": empty_calls,
        "complete": complete,
        "title": annotations.get("title", "WSE memory access report"),
        "windows": windows,
        **_runtime_activity(capture, windows),
        "mapping_events": capture.get("mapping_events", []),
        "used": sorted(
            used, key=lambda key: int(key[5:]) if key.startswith("core-") else -1 if key == "global" else -2
        ),
        "regions": regions,
        "accesses": accesses,
        "slices": slices,
        "issues": issues,
        "observed": totals,
        "actual": totals if known else None,
        "expected": expected,
    }


def _trace_access_arguments(row):
    args = {
        "record_index": row["source_index"],
        "target": row["window"],
        "offset": row["start"],
        "bytes": row["end"] - row["start"],
        "operation": row["op"],
        "access_path": row["path"],
    }
    for key in ("device_id", "gm_domain_id", "mapping_id", "mapping_offset", "read_only"):
        if key in row:
            args[key] = row[key]
    if "instruction" in row:
        args.update(
            {
                k: row[k]
                for k in (
                    "instruction",
                    "pto_call",
                    "logical_bytes",
                    "footprint_bytes",
                    "footprint_source",
                    "measured_bytes",
                    "operand_count",
                    "rows",
                    "row_bytes",
                    "stride_bytes",
                )
                if k in row
            }
        )
        args["bytes"] = row.get("footprint_bytes", row["end"] - row["start"])
        if "ranges" in row:
            args["ranges"] = ", ".join(f"[{lo},{hi})" for lo, hi in row["ranges"])
        if "operands" in row:
            # Chrome trace importers accept scalar string args consistently.
            args["operands"] = json.dumps(row["operands"], separators=(",", ":"))
    return args


def _trace_call_arguments(parts):
    """Describe a single invocation that accesses multiple directions or windows."""
    first = parts[0]
    groups = [_trace_access_arguments(part) for part in parts]
    identity = ("instruction", "slice", "stamp", "duration_ns", "footprint_source")
    if any(any(part[k] != first[k] for k in identity) for part in parts):
        raise ValueError("PTO call ID belongs to different invocations")
    args = {
        "instruction": first["instruction"],
        "pto_call": first["pto_call"],
        "footprint_source": first["footprint_source"],
        "target": ", ".join(dict.fromkeys(part["window"] for part in parts)),
        "operation": " + ".join(dict.fromkeys(part["op"] for part in parts)),
        "access_path": " + ".join(dict.fromkeys(part["path"] for part in parts)),
        "bytes": sum(part["footprint_bytes"] for part in parts),
        "groups": json.dumps(groups, separators=(",", ":")),
    }
    semantic = first["footprint_source"] == "semantic"
    if semantic or "measured_bytes" in first:
        field = "logical_bytes" if semantic else "measured_bytes"
        for op in ("read", "write"):
            args[op + "_bytes"] = sum(part[field] for part in parts if part["op"] == op)
        args[field] = args["read_bytes"] + args["write_bytes"]
    if "measured_bytes" in first:
        args["operand_count"] = sum(part["operand_count"] for part in parts)
    return args


def _append_access_slices(events, selected, joined, host, shift):
    grouped = {}
    for row in selected:
        if row["actor"] == "dma":
            # Both operands describe the transfer already shown on the engine lane.
            endpoint = "source" if row["op"] == "read" else "destination"
            events[row["dma_event_index"]]["args"][endpoint + "_ranges"] = _trace_access_arguments(row)["ranges"]
            continue
        # Detailed ranges remain per physical window and direction in the replay.
        key = ("call", row["pto_call"]) if "pto_call" in row else ("access", row["source_index"])
        grouped.setdefault(key, []).append(row)
    for parts in grouped.values():
        row = parts[0]
        args = _trace_access_arguments(row)
        if len(parts) > 1:
            args = _trace_call_arguments(parts)
        names = list(dict.fromkeys(joined["regions"][i]["name"] for part in parts for i in part["regions"]))
        if names:
            args["objects"] = ", ".join(names)
        if row["actor"] == "pe":
            kernel = joined["slices"][row["slice"]]
            pid, tid = kernel["pid"], kernel["tid"]
            if "device_id" in row:
                args["device_id"] = row["device_id"]
            args.update(core_id=row["core"], pe_id=row["pe"], task=row["task"], block_idx=row["block"])
            if "move" in row:
                args["move"] = row["move"]
            if "pc" in row:
                args["pc"] = row["pc"]
        else:
            pid = tid = host
        name = f"{row['path'].title()} {row['op']}"
        if "instruction" in row:
            label = row["instruction"]
            if label == "LOCAL_COPY":
                label = f"Copy {row['op']}"
            if label in ("scalar", "operand"):
                label = f"{'Scalar' if label == 'scalar' else 'CPU'} {row['op']}"
            target = args["target"].replace("core-", "Core ")
            size = f"{traffic_bytes(args)} B"
            if args.get("footprint_source") == "semantic":
                size += " logical"
            name = " · ".join([f"{args['access_path'].title()} {label}", *names, target, size])
        shape = {"ph": "i", "s": "t"}
        if "duration_ns" in row:
            shape = {"ph": "X", "dur": row["duration_ns"] / 1000}
        events.append(
            {
                **shape,
                "cat": "wse.memory",
                "name": name,
                "pid": pid,
                "tid": tid,
                "ts": (row["stamp"] + shift) / 1000,
                "args": args,
            }
        )


def _append_empty_calls(events, joined, shift):
    for call in joined["empty_pto_calls"]:
        kernel = joined["slices"][call["slice"]]
        args = {
            "instruction": call["instruction"],
            "pto_call": call["pto_call"],
            "core_id": call["issuer_core_id"],
            "pe_id": call["pe_id"],
            "task": call["task_id"],
            "block_idx": call["block_idx"],
        }
        if joined["tile_detail"] == "operands":
            args["measured_bytes"] = 0
        events.append(
            {
                "ph": "X",
                "cat": "wse.memory",
                "name": call["instruction"] + " · no data window access",
                "pid": kernel["pid"],
                "tid": kernel["tid"],
                "ts": (call["stamp"] + shift) / 1000,
                "dur": call["duration_ns"] / 1000,
                "args": args,
            }
        )


def _runtime_groups(activity, selection):
    for row in activity:
        for group in row["groups"]:
            if selection == "all" or (selection == "remote" and group["path"] == "runtime_remote"):
                yield row, group


def append_runtime_tracks(trace, activity, selection):
    """Mark the first observation of each group on its own Runtime issuer track."""
    if selection == "none":
        return
    events = trace["traceEvents"]
    for e in events:
        if e["name"] == "process_name" and e["pid"] == 1:
            e["args"] = {"name": e["args"]["name"] + " · Application"}
            break
    lanes = {(row["core"], row["pe"]) for row, _ in _runtime_groups(activity, selection)}
    if not lanes:
        return
    origin = trace["metadata"]["timeline_origin_ns"]
    pid = max(max(e["pid"], e.get("tid", 0)) for e in events) + 1
    events.append({"ph": "M", "name": "process_name", "pid": pid, "args": {"name": RUNTIME_PROCESS}})
    tracks = {}
    ordered = sorted(lanes, key=lambda lane: tuple(-1 if v is None else v for v in lane))
    for i, (core, pe) in enumerate(ordered):
        tracks[core, pe] = tid = pid + 1 + i
        issuer = "Executor" if pe is None else f"PE {pe}"
        name = "Host deployment" if core is None else f"Runtime · Core {core} / {issuer}"
        events.append({"ph": "M", "name": "thread_name", "pid": pid, "tid": tid, "args": {"name": name}})
        events.append({"ph": "M", "name": "thread_sort_index", "pid": pid, "tid": tid, "args": {"sort_index": i}})
    for row, group in _runtime_groups(activity, selection):
        first = group["first"] - origin
        args = {
            "actor": row["actor"],
            "path": group["path"],
            "direction": group["direction"],
            "target_window": group["target"],
            "section": group["operation"],
            "observations": group["count"],
            "measured_bytes": group["bytes"],
            "lowest_offset": group["low"],
            "highest_exclusive_offset": group["high"],
            "first_observation_ns": first,
            "last_observation_ns": group["last"] - origin,
        }
        core, pe = row["core"], row["pe"]
        if core is not None:
            args.update(core_id=core, pe_id=pe)
        label = "Deploy" if core is None else group["direction"].title()
        events.append(
            {
                "ph": "i",
                "s": "t",
                "pid": pid,
                "tid": tracks[core, pe],
                "ts": first / 1000,
                "cat": "wse.runtime",
                "name": f"Runtime {label} · {group['operation']} · {group['target']} · {group['bytes']} B",
                "args": args,
            }
        )


def append_memory_events(trace, capture, selection, annotations=None):
    """Display Tile operations and uncovered machine operands on their issuing PE."""
    captured = capture.get("mode", "all")
    if selection == "all" and captured == "remote":
        raise ValueError("all-access rendering requires an all-access capture")
    joined = correlate_accesses(capture, trace, annotations)
    if not joined["complete"]:
        errors = "; ".join(issue["message"] for issue in joined["issues"][:3])
        raise ValueError(f"cannot establish memory capture coverage: {errors}")

    events = trace["traceEvents"]
    metadata = trace["metadata"]
    selected = [
        row for row in joined["accesses"] if selection == "all" or (selection == "remote" and row["path"] == "remote")
    ]
    # An upload can predate the first kernel. Shift all tracks to keep its timestamp representable in Perfetto.
    earliest = min((row["stamp"] for row in selected), default=0)
    runtime = joined.get("runtime_activity", ())
    for _, group in _runtime_groups(runtime, selection):
        earliest = min(earliest, group["first"] - metadata["timeline_origin_ns"])
    shift = max(0, -earliest)
    if shift:
        metadata["timeline_origin_ns"] -= shift
        for event in events:
            if "ts" in event:
                event["ts"] += shift / 1000
    # Perfetto resolves thread IDs globally, even across the separate L1/L2/L3 processes.
    host = max((max(e["pid"], e.get("tid", 0)) for e in events), default=0) + 1
    if any(row["actor"] == "host" for row in selected):
        events.append({"ph": "M", "name": "process_name", "pid": host, "args": {"name": "WSE Host"}})
        events.append({"ph": "M", "name": "thread_name", "pid": host, "tid": host, "args": {"name": "Host copies"}})
    _append_access_slices(events, selected, joined, host, shift)
    if selection == "all":
        _append_empty_calls(events, joined, shift)
    if runtime or capture.get("raw_record_counts", {}).get("runtime"):
        append_runtime_tracks(trace, runtime, selection)
    append_kernel_sync(trace, joined)
    metadata["wse_memory"] = {
        "memory_capture": capture.get("memory_capture", True),
        "captured": captured,
        "displayed": selection,
        "remote_bytes": joined["actual"],
    }
    metadata["wse_sync"] = {
        "sync_capture": joined["sync_capture"],
        "record_count": len(joined["sync_accesses"]) if joined["sync_capture"] else None,
        "protocols": joined["sync_protocols"],
    }
    metadata["wse_memory"].update(
        capture_id=joined["capture_id"], sync_capture=joined["sync_capture"], tile_detail=joined["tile_detail"]
    )
    if runtime:
        metadata["wse_memory"]["runtime_bucket_ns"] = joined["runtime_bucket_ns"]
    if "selected_tasks" in joined or "projected_tasks" in joined:
        metadata["wse_memory"]["measured_pe_scopes"] = joined["scope_count"]
        metadata["wse_memory"].update({k: joined[k] for k in ("selected_tasks", "projected_tasks") if k in joined})


def _dispatch_receipts(stream, trace):
    starts = _recording_starts(trace)
    return [r for r in stream.get("managed_dispatches", ()) if r["pe_start_ns"] in starts]


def _in_dispatch(dispatches, begin, end):
    return any(r["pe_start_ns"] <= begin <= end <= r["end_ns"] for r in dispatches)


def _dispatch_capture(capture, trace, device_id, *, competing_words=None):
    """Select PE intervals and DMA completions from this Device's process-wide capture."""
    streams = [s for s in capture["devices"] if s["device_id"] == device_id]
    if len(streams) != 1:
        raise ValueError(f"expected one memory capture for Device {device_id}")
    stream = streams[0]
    origin, indexed, slices = _swimlane_slices(trace)
    dispatches = _dispatch_receipts(stream, trace)
    copies = [s for s in stream.get("local_copies", ()) if _in_dispatch(dispatches, s["begin_ns"], s["end_ns"])]

    def on_pe(row, core_key="issuer_core_id", clock_key="monotonic_ns"):
        key = row["task_id"], row["block_idx"], row[core_key], row["pe_id"]
        stamp = row[clock_key] - origin
        return any(slices[i]["start"] <= stamp <= slices[i]["end"] for i in indexed[key])

    completions = {
        (e["args"]["core_id"], e["args"]["request_id"], origin + round(e["ts"] * 1000))
        for e in trace["traceEvents"]
        if e.get("cat") == "wse.dma" and e["args"].get("phase") == "complete"
    }
    windows = [
        {**w, "gm_domain_id": stream["gm_domain_id"]} if w["memory"] == "global" and "gm_domain_id" not in w else w
        for w in stream["windows"]
    ]
    accesses = []
    counts = None if stream["record_counts"] is None else stream["record_counts"].copy()
    remote = None if stream["remote_bytes"] is None else stream["remote_bytes"].copy()
    for index, row in enumerate(stream["accesses"]):
        # Host copies have no dispatch identity. Keep them in the process-wide report.
        if row.get("instruction") == "LOCAL_COPY":
            include = _in_dispatch(dispatches, row["monotonic_ns"], row["end_ns"])
        elif row["actor"] == "dma":
            include = (row["issuer_core_id"], row["request_id"], row["monotonic_ns"]) in completions
        else:
            include = row["actor"] == "pe" and on_pe(row)
        if include:
            entry = {**row, "source_index": index}
            if entry["memory"] == "global":
                entry.setdefault("gm_domain_id", stream["gm_domain_id"])
            accesses.append(entry)
        else:
            # Subtract other submissions from the independently verified process totals.
            if counts is None:
                raise ValueError("disabled memory stream contains access records")
            counts[row["actor"]] -= 1
            if row["locality"] == "remote" and remote is not None:
                remote[row["op"]] -= traffic_bytes(row)
    return {
        **stream,
        "dispatch_only": True,
        "managed_dispatches": dispatches,
        "local_copies": copies,
        # Runtime observations have no dispatch identity. The Device timeline owns them.
        "runtime_accesses": [],
        "sync_write_words": (
            sync_write_words(capture["devices"], device_id) if competing_words is None else competing_words
        ),
        "windows": windows,
        "accesses": accesses,
        "record_counts": counts,
        "remote_bytes": remote,
        "kernel_scopes": [s for s in stream["kernel_scopes"] if on_pe(s, "core_id", "begin_ns")],
        **{k: [r for r in stream[k] if on_pe(r)] for k in ("sync_accesses", "empty_pto_calls") if k in stream},
    }


def add_recorded_memory(trace, directory, selection, output):
    root = directory
    layout = directory / "wse_sram.json"
    if (
        not (directory / "memory_accesses.json").is_file()
        and layout.is_file()
        and (directory / "dispatch_identity.json").is_file()
    ):
        # L3 records rankN/dN swimlanes beside the dispatch identity and captures
        # memory once per chip process at the L3 root.
        parent = directory.parent.parent
        if (parent / "memory_accesses.json").is_file() or any(parent.glob("memory_access_records.jsonl.*")):
            root = parent
    memory = root / "memory_accesses.json"
    annotations = root / "memory_annotations.json"
    receipt = root / RUN
    for path in (memory, annotations, receipt, root / SUMMARY, *root.glob("memory_access_records.jsonl*")):
        if path.exists() and (output.resolve() == path.resolve() or (output.exists() and output.samefile(path))):
            raise ValueError(f"swimlane output would overwrite {path.name}")
    run = json.loads(receipt.read_bytes()) if receipt.is_file() else {}
    if run and run.get("capture_id") != trace["metadata"].get("memory_capture_id"):
        raise ValueError("receipt and swimlane belong to different workload launches")
    if selection == "none" and (
        not run.get("sync_capture") or (not memory.exists() and not (root / SUMMARY).is_file())
    ):
        if run:
            trace["metadata"]["wse_memory"] = {**run, "displayed": "none"}
        return
    if not memory.exists() and (root / SUMMARY).is_file() and root == directory:
        from . import whole_run  # noqa: PLC0415

        if whole_run.is_large_capture(root):
            summary = whole_run.ensure_summary(root)
            if selection == "all" and summary.get("mode") == "remote":
                raise ValueError("all-access rendering requires an all-access capture")
            whole_run.add_to_trace(
                trace, summary, memory=selection or summary["mode"] or False, sync=summary["sync_capture"]
            )
            return
    if not memory.exists() and any(root.glob("memory_access_records.jsonl*")):
        raise ValueError("raw memory records exist: run wse_memory_capture on the directory to verify and resolve them")
    if not memory.exists() and selection is None:
        return
    capture = json.loads(memory.read_text(encoding="utf-8"))
    if root != directory:
        if trace["metadata"].get("memory_capture_id") != capture["capture_id"]:
            raise ValueError("memory records and swimlane belong to different captures")
        device_id = _integer(json.loads(layout.read_text()), "device_id")
        capture = _dispatch_capture(capture, trace, device_id)
    labels = json.loads(annotations.read_text(encoding="utf-8")) if annotations.is_file() else None
    append_memory_events(trace, capture, selection or capture.get("mode") or "none", labels)
