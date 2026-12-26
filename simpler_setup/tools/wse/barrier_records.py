# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Validate dispatch-owned barrier records and their actual kernel boundaries."""

import json
from bisect import bisect_right
from collections import defaultdict

from .memory_capture import capture_files

IDENTITY = (
    "owner_instance_id",
    "host_pid",
    "run_id",
    "barrier_file",
    "endpoint_dispatch_id",
    "pipeline_generation",
    "pipeline_slot",
    "chip_rank",
    "local_capture_index",
    "task_slot",
    "group_index",
    "group_size",
    "device_id",
)


def dispatch(row):
    return tuple(row[k] for k in IDENTITY)


def endpoint(row):
    return row["device_id"], row["core_id"], row["pe_id"]


def kernel_key(row):
    return dispatch(row), row["task_id"], row["block_idx"], endpoint(row)


def _read_source(path, issue):
    source = []
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
            if isinstance(record, dict):
                source.append(record)
            else:
                issue("incomplete", path, "invalid barrier record")
        except json.JSONDecodeError:
            issue("incomplete", path, "truncated or invalid record")
    return source


def _valid_resource(row, limits):
    if limits is None:
        return "scope" not in row
    if not isinstance(limits, dict) or not {"scope", "region", "slot"} <= row.keys():
        return False
    for name in ("cores_per_region", "local_slots_per_region", "local_slots", "cross_slots"):
        if type(limits.get(name)) is not int or limits[name] <= 0:
            return False
    slot = row["slot"]
    if type(slot) is not int or slot < 0:
        return False
    if row["scope"] == "cross":
        return row["region"] is None and slot < limits["cross_slots"]
    count = limits["local_slots_per_region"]
    return (
        row["scope"] == "local"
        and type(row["region"]) is int
        and type(row["core_id"]) is int
        and row["region"] == row["core_id"] // limits["cores_per_region"]
        and slot < count
        and 0 <= row["region"] * count + slot < limits["local_slots"]
    )


def _dispatch_rows(source, header, path, issue):
    events = [row for row in source[1:] if row.get("record") == "event"]
    if source[-1].get("record") != "footer" or source[-1].get("events") != len(events):
        issue("incomplete", path, "missing footer or event count mismatch")
    if [row.get("seq") for row in events] != list(range(len(events))):
        issue("incomplete", path, "missing or duplicate stream sequence")
    key = dispatch(header)
    for row in events:
        if not set(IDENTITY) <= row.keys() or dispatch(row) != key:
            issue("mismatched", path, "event belongs to another dispatch or run")
        elif row.get("phase") == "abort":
            issue("incomplete", path, row.get("error", "invocation aborted"))
        elif row.get("kind") not in {"startup", "kernel", "group", "block"} or not (
            {
                "task_id",
                "block_idx",
                "core_id",
                "pe_id",
                "monotonic_ns",
                "rank",
                "member_count",
                "group_id",
                "group_generation",
                "group_root_device",
                "group_device_count",
                "epoch",
                "phase",
            }
            <= row.keys()
        ):
            issue("incomplete", path, "invalid barrier event")
        elif row["kind"] == "group" and not _valid_resource(row, header.get("group_resources")):
            issue("mismatched", path, "Group resource differs from the recorded topology")
        else:
            yield row


def read_records(directory, *, device=None, capture_id=None, barrier_files=None, folders=None):
    rows, issues, headers = [], [], {}

    def issue(status, path, message):
        issues.append({"status": status, "file": str(path), "message": message})

    if folders is None:
        paths = sorted(capture_files(directory, "wse_barriers.*.jsonl"))
    else:
        paths = [p for folder in folders for p in sorted(folder.glob("wse_barriers.*.jsonl"))]
    paths = [path for path in paths if barrier_files is None or path.name in barrier_files]
    seen_folders = set()
    for path in paths:
        source = _read_source(path, issue)
        if not source or source[0].get("record") != "header":
            issue("incomplete", path, "missing dispatch header")
            continue
        header = source[0]
        if not set(IDENTITY) <= header.keys():
            issue("mismatched", path, "dispatch header has no complete identity")
            continue
        if device is not None and header["device_id"] != device:
            continue
        if header.get("version") != 2 or header.get("clock") != "CLOCK_MONOTONIC":
            issue("mismatched", path, "expected barrier v2 and CLOCK_MONOTONIC; recapture with the current runtime")
            continue
        if capture_id is not None and header.get("capture_id") != capture_id:
            issue("mismatched", path, "barrier belongs to another capture")
            continue
        if header["barrier_file"] != path.name:
            issue("mismatched", path, "barrier header names a different recording")
            continue
        key = dispatch(header)
        if key in headers:
            issue("mismatched", path, "duplicate dispatch recording")
            continue
        sidecar = path.parent / "dispatch_identity.json"
        if sidecar.is_file():
            expected = json.loads(sidecar.read_bytes())
            if any(header[k] != expected[k] for k in IDENTITY if k in expected):
                issue("mismatched", path, "barrier identity differs from dispatch sidecar")
                continue
        headers[key] = header
        seen_folders.add(path.parent)
        rows.extend(_dispatch_rows(source, header, path, issue))
    for missing in set(barrier_files or ()) - {header["barrier_file"] for header in headers.values()}:
        issue("incomplete", missing, "missing barrier recording for this PE trace")
    for folder in folders or ():
        if folder not in seen_folders:
            issue("incomplete", folder, "missing barrier recording for this dispatch")
    return rows, headers, issues


def _member_errors(arrival, release, kernel, last):
    errors = []
    if release and (kernel_key(release) != kernel_key(arrival)):
        errors.append("barrier endpoint or Block changed")
    if release and last and release["monotonic_ns"] < last["monotonic_ns"]:
        errors.append("release precedes last arrival")
    if kernel is None:
        errors.append(f"barrier has no matching dispatch/kernel: {kernel_key(arrival)}")
    elif release:
        begin, end = (r["monotonic_ns"] for r in kernel)
        matched = (
            arrival["monotonic_ns"] <= release["monotonic_ns"] <= begin
            if arrival["kind"] == "startup"
            else begin <= arrival["monotonic_ns"] <= release["monotonic_ns"] <= end
        )
        if not matched:
            errors.append("barrier is outside its bound kernel phase")
    return errors


def _match_kernels(kernels, observed, chip, issues):
    observed_by_pe = defaultdict(list)
    for key, begin, end in observed:
        # Core executor intervals have no physical PE and emit no barrier boundaries.
        if key[3] is not None:
            observed_by_pe[key].append((begin, end))
    for intervals in observed_by_pe.values():
        intervals.sort()
    seen = set()
    for key, (begin, end) in list(kernels.items()):
        pe = tuple(begin[k] for k in ("task_id", "block_idx", "core_id", "pe_id"))
        if chip:
            pe = (*pe, begin["barrier_file"])
        intervals = observed_by_pe.get(pe, [])
        first, last = begin["monotonic_ns"], end["monotonic_ns"]
        # The chip interval encloses the barrier recorder; both enclose the instrumented invocation.
        stamp = first if chip else last
        index = bisect_right(intervals, (stamp, float("inf"))) - 1
        if index >= 0:
            low, high = intervals[index]
            fits = low <= first <= last <= high if chip else first <= low <= high <= last
            if fits and (pe, index) not in seen:
                seen.add((pe, index))
                continue
        issues.append({"status": "mismatched", "message": f"barrier kernel does not match observed execution: {key}"})
        del kernels[key]
    missing = sum(len(intervals) for intervals in observed_by_pe.values()) - len(seen)
    if missing:
        issues.append({"status": "incomplete", "message": f"missing barrier evidence for {missing} observed kernels"})


def _group_membership_errors(events, arrivals, membership, key):
    if events[0]["kind"] != "group":
        return []
    errors = []
    devices = {r["device_id"] for r in arrivals}
    expected = events[0]["group_device_count"], events[0]["group_root_device"]
    consistent = all((r["group_device_count"], r["group_root_device"]) == expected for r in events)
    if not consistent or expected[0] != len(devices) or len(set(membership)) != len(membership):
        errors.append({"status": "incomplete", "message": f"incomplete physical Device membership: {key}"})
    if devices and expected[1] != min(devices):
        errors.append({"status": "mismatched", "message": f"wrong Group root Device: {key}"})
    return errors


def _binding(row):
    if row["kind"] == "block":
        return row["block_idx"]
    if row["kind"] == "group" and "scope" in row:
        # Generations are local to a physical slot. A logical ID can be rebound to another slot.
        return row["group_id"], row["scope"], row["region"], row["slot"]
    return row["group_id"]


def associate(rows, issues, *, observed=None, chip=False, include_domain=True):
    bounds, rounds = defaultdict(dict), defaultdict(list)
    for row in rows:
        if row["kind"] == "kernel":
            pair = bounds[kernel_key(row)]
            if row["phase"] in pair:
                issues.append({"status": "mismatched", "message": "duplicate kernel boundary"})
            pair[row["phase"]] = row
        elif row["phase"] in {"arrive", "release", "ready"}:
            binding = _binding(row)
            if row["kind"] == "group" and row["group_device_count"] > 1:
                if not include_domain:
                    continue
                parent = tuple(row[k] for k in ("owner_instance_id", "run_id", "task_slot", "group_size"))
                key = parent, "group", row["group_root_device"], binding, row["group_generation"], row["epoch"]
            else:
                # Only explicit Groups can rendezvous across tasks. Kernel matching still uses the task ID.
                task = None if row["kind"] == "group" else row["task_id"]
                key = dispatch(row), row["kind"], task, binding, row["group_generation"], row["epoch"]
            rounds[key].append(row)
    kernels = {}
    for key, pair in bounds.items():
        if set(pair) != {"begin", "end"} or pair["end"]["monotonic_ns"] < pair["begin"]["monotonic_ns"]:
            issues.append({"status": "incomplete", "message": f"unfinished kernel: {key}"})
        else:
            kernels[key] = pair["begin"], pair["end"]
    if observed is not None:
        _match_kernels(kernels, observed, chip, issues)
    result, memberships = [], {}
    for key, events in rounds.items():
        arrivals = [r for r in events if r["phase"] == "arrive"]
        releases = [r for r in events if r["phase"] == "release"]
        count = events[0]["member_count"]
        by_rank = {r["rank"]: r for r in arrivals}
        ends = {r["rank"]: r for r in releases}
        valid = (
            count > 0
            and len(by_rank) == len(arrivals) == count
            and len(ends) == len(releases) == count
            and set(by_rank) == set(ends) == set(range(count))
            and all(r["member_count"] == count for r in events)
        )
        if not valid:
            issues.append({"status": "incomplete", "message": f"missing or duplicate barrier member: {key}"})
        membership = tuple(endpoint(by_rank[r]) for r in sorted(by_rank))
        group_errors = _group_membership_errors(events, arrivals, membership, key)
        valid &= not group_errors
        issues.extend(group_errors)
        binding = key[:-1]
        if binding in memberships and memberships[binding] != membership:
            valid = False
            issues.append({"status": "mismatched", "message": f"ordered membership changed: {binding}"})
        memberships[binding] = membership
        last = max(arrivals, key=lambda r: r["monotonic_ns"], default=None)
        for rank, arrival in by_rank.items():
            release = ends.get(rank)
            kernel = kernels.get(kernel_key(arrival))
            errors = _member_errors(arrival, release, kernel, last)
            valid &= not errors
            issues.extend({"status": "mismatched", "message": error} for error in errors)
        result.append({"key": key, "arrivals": by_rank, "releases": ends, "last": last, "complete": valid})
    return kernels, result
