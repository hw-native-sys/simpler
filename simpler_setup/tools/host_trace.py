# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export one Perfetto Host Swimlane from STRACE logs and optional JSONL records."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .containment import _HOST_IDENTITY_FIELDS as DISPATCH_FIELDS
from .host_correlation import correlate_host_steps
from .host_execution import CHIP_CLOCK_FIELDS, CLOCK_SAMPLE, CORE_WALL, chip_execution_events
from .host_flows import add_host_flows
from .host_views import organize_host_trace
from .strace_timing import (
    _PIPELINE_IDENTITY_FIELDS,
    Span,
    _parsed_attrs,
    host_record_spans,
    load_host_phase_records,
    read_log_spans,
)

_LIFETIMES = {"chip.run", "chip.run.runner_run"}
_TIMING = _LIFETIMES | {"chip.run.runner_run.device_wall", "chip.run.runner_run.aicpu_launch"}


def parent_task_key(pid, attrs):
    """Match records emitted by the same parent worker for one task dispatch."""
    fields = ("run_id", "dispatch_id", "worker_id", "task_slot", "group_index")
    if not all(type(attrs.get(field)) is int for field in fields):
        return None
    return (pid, *(attrs[field] for field in fields))


def _one(items):
    return items[0] if len(items) == 1 else None


def match_dispatches(spans: list[Span]) -> dict[tuple[int, int, int], Span]:
    """Use the member's request read to disambiguate equal dispatch IDs on sibling chips."""
    reads = defaultdict(list)
    parents = defaultdict(list)
    for span in spans:
        if span.is_device or span.name not in {"chip.read_request", "node.dispatch"}:
            continue
        attrs = _parsed_attrs(span)
        member = tuple(attrs.get(k) for k in ("run_id", "dispatch_id", "task_slot", "group_index"))
        if not all(type(field) is int for field in member):
            continue
        if span.name == "chip.read_request":
            reads[span.pid, member[0], member[1]].append(member)
        else:
            parents[member].append(span)

    # Do not use log order or a time window to associate missing or repeated identities.
    users = Counter(member for candidates in reads.values() for member in candidates)
    matches = {}
    for key, candidates in reads.items():
        member = _one(candidates)
        if member and users[member] == 1 and (dispatch := _one(parents[member])):
            matches[key] = dispatch
    return matches


def _select_invocations(spans, run_ids, native_pid):
    roots = {}
    for span in spans:
        if span.name != "chip.run" or span.is_device:
            continue
        attrs = _parsed_attrs(span)
        if not all(type(attrs.get(field)) is int for field in _PIPELINE_IDENTITY_FIELDS):
            continue
        key = span.pid, span.inv
        if key in roots:
            raise ValueError("duplicate native invocation root")
        roots[key] = dict(os_pid=span.pid, host_invocation=span.inv, **{k: attrs[k] for k in _PIPELINE_IDENTITY_FIELDS})
    selected = {
        key: value
        for key, value in roots.items()
        if (not run_ids or value["run_id"] in run_ids) and (native_pid is None or key[0] == native_pid)
    }
    if run_ids and set(run_ids) - {r["run_id"] for r in selected.values()}:
        raise ValueError("selected native run ID is missing from the logs")
    if native_pid is not None and not selected:
        raise ValueError("selected native process is missing from the logs")
    require_one_parent = bool(run_ids) and native_pid is None and len({pid for pid, _ in selected}) > 1
    pairs, context = _parent_dispatches(spans, roots, selected, require_one_parent)
    return selected, pairs, context


def _parent_dispatches(spans, roots, selected, require_one_parent):
    identities = {key: tuple(r[field] for field in DISPATCH_FIELDS) for key, r in roots.items()}
    selected_ids = {identities[key] for key in selected}
    dispatches = defaultdict(list)
    for span in spans:
        if span.name != "node.dispatch" or span.is_device:
            continue
        attrs = _parsed_attrs(span)
        identity = tuple(attrs.get(field) for field in DISPATCH_FIELDS)
        if identity in selected_ids:
            dispatches[identity].append(span)

    # A SubTask can add a dispatch and a Prepare retry can add a chip.run.
    # Only the parent PID must be unique for selection.
    context = []
    for candidates in dispatches.values():
        if len({s.pid for s in candidates}) == 1:
            context.extend(candidates)
    if require_one_parent:
        pids = {s.pid for candidates in dispatches.values() for s in candidates}
        if dispatches.keys() != selected_ids or len(pids) != 1:
            raise ValueError("run ID selection has no unique parent process; specify --native-pid")

    # Count all invocations before PID filtering so a shared identity stays ambiguous.
    counts = Counter(identities.values())
    members = match_dispatches(spans)
    pairs = {}
    for key in selected:
        identity = identities[key]
        candidates = dispatches.get(identity, ())
        if counts[identity] == 1 and len(candidates) == 1:
            pairs[key] = candidates[0]
        else:
            root = roots[key]
            member = members.get((key[0], root["run_id"], root["dispatch_id"]))
            if member is not None and member in candidates:
                pairs[key] = member
    return pairs, context


def _observed_runs(spans, selected, parents):
    completions, launches = defaultdict(list), defaultdict(list)
    for span in spans:
        if span.name == "node.complete" and not span.is_device:
            task = parent_task_key(span.pid, _parsed_attrs(span))
            if task is not None:
                completions[task].append(span)
        elif span.name == "chip.run.runner_run.aicpu_launch" and not span.is_device and span.dur == 0:
            launches[span.pid, span.inv].append(span)
    runs = []
    for key, dispatch in parents.items():
        identity = selected[key]
        finished = completions.get(parent_task_key(dispatch.pid, _parsed_attrs(dispatch)), ())
        if len(finished) != 1 or len(launches[key]) != 1:
            continue
        completion, launch = finished[0], launches[key][0]
        if launch.ts > completion.ts:
            raise ValueError("native launch follows its recorded completion")
        runs.append(
            dict(
                identity,
                **{k: v for k, v in _parsed_attrs(dispatch).items() if k in {"worker_id", "task_slot", "group_index"}},
                start_ns=launch.ts,
                end_ns=completion.ts,
                completion_pid=completion.pid,
                completion_tid=completion.tid,
            )
        )
    return runs


def _selected_parent_span(span, parents):
    attrs = _parsed_attrs(span)
    if "run_id" not in attrs:
        return any(pid == span.pid for pid, _run in parents)
    for parent in parents.get((span.pid, attrs.get("run_id")), ()):
        identity = _parsed_attrs(parent)
        if all(field not in attrs or attrs[field] == identity[field] for field in DISPATCH_FIELDS):
            return True
    return False


def _timed_invocations(spans, selected):
    """Keep partial observations unplaced and validate complete clocks together."""
    timing = defaultdict(set)
    for span in spans:
        key = span.pid, span.inv
        if key not in selected or span.name not in _TIMING:
            continue
        if span.name == "chip.run.runner_run.device_wall" and not CHIP_CLOCK_FIELDS.issubset(_parsed_attrs(span)):
            continue
        timing[key].add(span.name)
    return {key for key, names in timing.items() if names == _TIMING}


def build_host_trace(
    spans,
    *,
    runtime=None,
    run_ids=(),
    native_pid=None,
    phase_records=(),
    supply_records=(),
    step_records=(),
    buffer_detail=True,
) -> dict[str, Any]:
    """Compose recorded actors, native lifetimes, bounded chip timing and identity links."""
    spans = list({(s.pid, s.tid, s.inv, s.name, s.ts, s.dur, s.attrs): s for s in spans}.values())
    supply_records = list(supply_records)
    selected, parent_dispatches, parent_context = _select_invocations(spans, run_ids, native_pid)
    runs = _observed_runs(spans, selected, parent_dispatches)
    parents_by_run = defaultdict(list)
    for parent in parent_context:
        parents_by_run[parent.pid, _parsed_attrs(parent)["run_id"]].append(parent)
    filtered = bool(run_ids) or native_pid is not None
    host = [
        s
        for s in spans
        if not s.is_device
        and s.name != CLOCK_SAMPLE
        and (
            not filtered
            or (s.pid, s.inv) in selected
            or (
                not s.name.startswith("chip.run")
                and (not s.name.startswith("node.") or _selected_parent_span(s, parents_by_run))
            )
        )
    ]
    if not host and not supply_records:
        raise ValueError("no Host intervals in the selected input")
    parents = {parent.pid for parent in parent_context}
    anchors = (
        [
            s
            for s in host
            if (s.pid, s.inv) in selected
            or (s.pid in parents and s.name.startswith("node.") and _parsed_attrs(s).get("run_id") is not None)
        ]
        if filtered
        else host
    )
    lower = min((s.ts for s in anchors), default=min((r["start_ns"] for r in supply_records), default=0))
    upper = max((s.ts + s.dur for s in anchors), default=max((r["end_ns"] for r in supply_records), default=lower))
    if filtered:
        host = [s for s in host if s.ts < upper and s.ts + s.dur >= lower]
    origin = min(
        [
            lower,
            *(s.ts for s in host),
            *(r["start_ns"] for r in supply_records if r["start_ns"] < upper and r["end_ns"] >= lower),
        ]
    )
    passes = [p for p in phase_records if not filtered or (p["pid"], p["inv"]) in selected]
    if any(p.get("dropped", 0) for p in passes):
        raise ValueError("selected Host phase records are incomplete")
    extra, orphaned, skipped = host_record_spans(spans, passes)
    if orphaned:
        raise ValueError("selected Host phase records have no matching bind interval")
    events = []
    for span in host + extra:
        attrs = _parsed_attrs(span)
        args = dict(
            attrs,
            attrs=span.attrs,
            os_pid=span.pid,
            os_tid=span.tid,
            host_invocation=span.inv,
            source_event_name=span.name,
            hid=span.hid,
            depth=span.depth,
        )
        if (span.pid, span.inv) in selected and span.name.startswith("chip.run"):
            args.update(selected[span.pid, span.inv])
        if attrs.get("src") == "host_phase_records" or span.name.startswith("chip.run.bind."):
            args["phase"] = span.name.rsplit(".", 1)[-1]
        if span.name in _LIFETIMES:
            args.update(time_kind="Host monotonic elapsed time", cpu_utilization_available=False)
        events.append(
            dict(
                ph="X",
                pid=span.pid,
                tid=span.tid,
                name=span.name,
                cat="host_lifetime" if span.name in _LIFETIMES else "host_operation",
                ts=(span.ts - origin) / 1000,
                dur=span.dur / 1000,
                args=args,
            )
        )
    timed = _timed_invocations(spans, selected)
    metadata = dict(
        timeline_origin_ns=origin,
        chip_processes=sorted(
            {s.pid for s in host if s.name.startswith("chip.")}
            | {s.pid for s in spans if s.is_device and (not filtered or (s.pid, s.inv) in selected)}
        ),
        host_async=dict(runs=runs, window_start_ns=lower, window_end_ns=upper),
        host_phase_records=dict(passes=len(passes), added_records=len(extra), skipped_duplicate_segments=skipped),
    )
    if runtime is not None:
        metadata["runtime"] = runtime
    aligned_cores = set()
    if timed:
        chip_events, chip = chip_execution_events(spans, timed, origin_ns=origin)
        aligned_cores = {(e["pid"], e["args"]["host_invocation"]) for e in chip_events if e["name"] == CORE_WALL}
        events.extend(chip_events)
        metadata["chip_execution"] = chip
    trace = organize_host_trace(
        dict(displayTimeUnit="ns", traceEvents=events, metadata=metadata),
        buffer_detail=buffer_detail,
        supply_records=supply_records,
    )
    if step_records:
        trace = correlate_host_steps(trace, step_records)
    trace["unalignedDeviceSpans"] = [
        dict(
            name=s.name,
            ts_ns=s.ts,
            dur_ns=s.dur,
            pid=s.pid,
            tid=s.tid,
            inv=s.inv,
            hid=s.hid,
            depth=s.depth,
            attrs={"raw": s.attrs, **_parsed_attrs(s)},
        )
        for s in spans
        if s.is_device
        and (not filtered or (s.pid, s.inv) in selected)
        and not ((s.pid, s.inv) in timed and s.name in _TIMING)
        and not ((s.pid, s.inv) in aligned_cores and s.name == CORE_WALL)
    ]
    return add_host_flows(trace)


def _json_lines(paths):
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="+", help="STRACE log files, per-process log directories or - for stdin")
    parser.add_argument("-o", "--output", type=Path, required=True, help="new Perfetto JSON file")
    parser.add_argument(
        "--runtime",
        choices=["host_build_graph", "tensormap_and_ringbuffer"],
        help="record the runtime name in trace metadata",
    )
    parser.add_argument("--run-id", type=int, action="append", default=[], help="native run to include, repeatable")
    parser.add_argument("--native-pid", type=int, help="select one chip worker when run IDs overlap")
    parser.add_argument(
        "--host-phase-records", type=Path, action="append", default=[], help="Host phase events in JSONL, repeatable"
    )
    parser.add_argument(
        "--supply-records",
        type=Path,
        action="append",
        default=[],
        help="additional Host intervals in JSONL, repeatable",
    )
    parser.add_argument(
        "--step-run-records",
        type=Path,
        action="append",
        default=[],
        help="Serving step and run mappings in JSONL, repeatable",
    )
    parser.add_argument(
        "--buffer-detail", choices=["include", "omit"], default="include", help="show or hide buffered phase events"
    )
    args = parser.parse_args(argv)
    spans = read_log_spans(args.log)
    trace = build_host_trace(
        spans,
        runtime=args.runtime,
        run_ids=args.run_id,
        native_pid=args.native_pid,
        phase_records=load_host_phase_records(args.host_phase_records),
        supply_records=_json_lines(args.supply_records),
        step_records=list(_json_lines(args.step_run_records)),
        buffer_detail=args.buffer_detail == "include",
    )
    stream = args.output.open("x")
    try:
        with stream:
            json.dump(trace, stream, separators=(",", ":"))
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise


if __name__ == "__main__":
    main()
