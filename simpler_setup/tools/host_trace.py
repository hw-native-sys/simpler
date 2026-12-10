# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Export a process-organized HostTrace from captured Host logs."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .host_correlation import correlate_host_steps
from .host_execution import chip_execution_events
from .host_flows import DISPATCH_FIELDS, add_host_flows
from .host_views import organize_host_trace
from .strace_timing import (
    _PIPELINE_IDENTITY_FIELDS,
    _parsed_attrs,
    expand_log_source,
    host_record_spans,
    load_host_phase_records,
    parse_spans,
    warn_about_lost_records,
)

_HIDDEN = {"chip.run", "chip.run.runner_run", "chip.run.runner_run.device_boundaries", "node.post_fence_retirement"}
_TIMING = {"chip.run", "chip.run.runner_run", "chip.run.runner_run.device_wall", "chip.run.runner_run.aicpu_launch"}


def _native_roots(spans, run_ids, native_pid):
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
    if run_ids and native_pid is None and len({key[0] for key in selected}) > 1:
        raise ValueError("run ID selection spans multiple native processes; specify --native-pid")
    return roots, selected


def _parent_dispatches(spans, all_roots, selected):
    counts = Counter(tuple(r[field] for field in DISPATCH_FIELDS) for r in all_roots.values())
    dispatches = defaultdict(list)
    for span in spans:
        attrs = _parsed_attrs(span)
        if span.name == "node.dispatch" and all(type(attrs.get(k)) is int for k in DISPATCH_FIELDS):
            dispatches[tuple(attrs[k] for k in DISPATCH_FIELDS)].append(span)
    parents = {}
    for key, identity in selected.items():
        dispatch_key = tuple(identity[k] for k in DISPATCH_FIELDS)
        candidates = dispatches[dispatch_key]
        if counts[dispatch_key] == 1 and len(candidates) == 1:
            parents[key] = candidates[0]
    return parents


def _observed_runs(spans, selected, parents):
    completions, launches = defaultdict(list), defaultdict(list)
    for span in spans:
        attrs = _parsed_attrs(span)
        if span.name == "node.complete":
            completions[span.pid, attrs.get("run_id"), attrs.get("dispatch_id")].append(span)
        elif span.name == "chip.run.runner_run.aicpu_launch" and not span.is_device and span.dur == 0:
            launches[span.pid, span.inv].append(span)
    runs = []
    for key, dispatch in parents.items():
        identity = selected[key]
        finished = completions[dispatch.pid, identity["run_id"], identity["dispatch_id"]]
        if len(finished) != 1 or len(launches[key]) != 1:
            continue
        completion, launch = finished[0], launches[key][0]
        if launch.ts > completion.ts:
            raise ValueError("native launch follows its recorded completion")
        runs.append(
            dict(
                identity,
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
    all_roots, selected = _native_roots(spans, run_ids, native_pid)
    parent_dispatches = _parent_dispatches(spans, all_roots, selected)
    runs = _observed_runs(spans, selected, parent_dispatches)
    parents_by_run = defaultdict(list)
    for parent in parent_dispatches.values():
        parents_by_run[parent.pid, _parsed_attrs(parent)["run_id"]].append(parent)
    host = [
        s
        for s in spans
        if not s.is_device
        and (
            not selected
            or (s.pid, s.inv) in selected
            or (
                not s.name.startswith("chip.run")
                and (not s.name.startswith("node.") or _selected_parent_span(s, parents_by_run))
            )
        )
    ]
    if not host and not supply_records:
        raise ValueError("no Host intervals in the selected input")
    parents = {parent.pid for parent in parent_dispatches.values()}
    anchors = (
        [
            s
            for s in host
            if (s.pid, s.inv) in selected
            or (s.pid in parents and s.name.startswith("node.") and _parsed_attrs(s).get("run_id") is not None)
        ]
        if selected
        else host
    )
    lower = min((s.ts for s in anchors), default=min((r["start_ns"] for r in supply_records), default=0))
    upper = max((s.ts + s.dur for s in anchors), default=max((r["end_ns"] for r in supply_records), default=lower))
    host = [s for s in host if s.ts < upper and s.ts + s.dur >= lower]
    origin = min(
        [
            lower,
            *(s.ts for s in host),
            *(r["start_ns"] for r in supply_records if r["start_ns"] < upper and r["end_ns"] >= lower),
        ]
    )
    passes = [p for p in phase_records if (p["pid"], p["inv"]) in selected]
    if any(p.get("dropped", 0) for p in passes):
        raise ValueError("selected Host phase records are incomplete")
    extra, orphaned, skipped = host_record_spans(spans, passes)
    if orphaned:
        raise ValueError("selected Host phase records have no matching bind interval")
    events = []
    for span in host + extra:
        if span.name in _HIDDEN:
            continue
        attrs = _parsed_attrs(span)
        args = dict(attrs, os_pid=span.pid, os_tid=span.tid, host_invocation=span.inv, source_event_name=span.name)
        if (span.pid, span.inv) in selected and span.name.startswith("chip.run"):
            args.update(selected[span.pid, span.inv])
        if attrs.get("src") == "host_phase_records" or span.name.startswith("chip.run.bind."):
            args["phase"] = span.name.rsplit(".", 1)[-1]
        events.append(
            dict(
                ph="X",
                pid=span.pid,
                tid=span.tid,
                name=span.name,
                cat="host_operation",
                ts=(span.ts - origin) / 1000,
                dur=span.dur / 1000,
                args=args,
            )
        )
    for run in runs:
        events.append(
            dict(
                ph="X",
                pid=run["os_pid"],
                tid=0,
                name="call outstanding",
                cat="host_inflight",
                ts=(run["start_ns"] - origin) / 1000,
                dur=(run["end_ns"] - run["start_ns"]) / 1000,
                args=run,
            )
        )
    timing = defaultdict(set)
    for span in spans:
        if (span.pid, span.inv) in selected and span.name in _TIMING:
            timing[span.pid, span.inv].add(span.name)
    timed = {key for key, names in timing.items() if names == _TIMING}
    metadata = dict(
        timeline_origin_ns=origin,
        host_async=dict(runs=runs, window_start_ns=lower, window_end_ns=upper),
        host_phase_records=dict(passes=len(passes), added_records=len(extra), skipped_duplicate_segments=skipped),
    )
    if runtime is not None:
        metadata["runtime"] = runtime
    if timed:
        chip_events, chip = chip_execution_events(spans, timed, origin_ns=origin)
        events.extend(chip_events)
        metadata["chip_execution"] = chip
    trace = organize_host_trace(
        dict(displayTimeUnit="ns", traceEvents=events, metadata=metadata),
        buffer_detail=buffer_detail,
        supply_records=supply_records,
    )
    if step_records:
        trace = correlate_host_steps(trace, step_records)
    return add_host_flows(trace)


def _json_lines(paths):
    for path in paths:
        with path.open() as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="+")
    parser.add_argument("-o", "--output", type=Path, required=True)
    parser.add_argument("--runtime", choices=["host_build_graph", "host_build_graph_aicpu", "tensormap_and_ringbuffer"])
    parser.add_argument("--run-id", type=int, action="append", default=[])
    parser.add_argument("--native-pid", type=int)
    parser.add_argument("--host-phase-records", type=Path, action="append", default=[])
    parser.add_argument("--supply-records", type=Path, action="append", default=[])
    parser.add_argument("--step-run-records", type=Path, action="append", default=[])
    parser.add_argument("--buffer-detail", choices=["include", "omit"], default="include")
    args = parser.parse_args(argv)
    lines = []
    for source in args.log:
        for path in expand_log_source(source):
            with open(path, encoding="utf-8", errors="replace") as stream:
                lines.extend(stream)
    spans = list(parse_spans(lines))
    warn_about_lost_records(lines, spans)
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
