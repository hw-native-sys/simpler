# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Recorded Host control relationships for selectable Perfetto flow navigation."""

import argparse
import copy
import json
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path
from typing import Any

from .containment import _HOST_IDENTITY_FIELDS as DISPATCH_FIELDS
from .host_views import _source_name as _name
from .strace_timing import _PIPELINE_IDENTITY_FIELDS

NATIVE_FIELDS = (*_PIPELINE_IDENTITY_FIELDS, "host_invocation")


def _native_key(event):
    if _name(event).startswith("ext."):
        return None
    args = event.get("args", {})
    if type(args.get("os_pid")) is not int or not all(type(args.get(field)) is int for field in NATIVE_FIELDS):
        return None
    return (args.get("os_pid"),) + tuple(args[field] for field in NATIVE_FIELDS)


def _reference(event):
    return dict(
        event_id=event["id"], name=event["name"], pid=event["pid"], tid=event["tid"], run_id=event["args"].get("run_id")
    )


def add_host_flows(source) -> dict[str, Any]:
    """Attach explicit cross-thread handoffs and separately named control-order links."""
    trace = copy.deepcopy(source)
    trace["traceEvents"] = [
        e for e in trace["traceEvents"] if e.get("cat") not in {"host_flow", "host_result_observation"}
    ]
    trace["traceEvents"] += _result_observations(trace["traceEvents"])
    bars = [e for e in trace["traceEvents"] if e.get("ph") == "X"]
    for index, event in enumerate(bars):
        event["id"] = f"host_block_{index}"
        args = event.setdefault("args", {})
        args["host_block_id"] = event["id"]
        args["incoming_dependencies"] = []
        args["outgoing_dependencies"] = []
    links = []
    seen = set()

    def link(before, after, relation, evidence):
        if before is None or after is None or before is after:
            return
        pair = before["id"], after["id"], relation
        source_ts = before["ts"]
        target_ts = after["ts"]
        if pair in seen or source_ts > target_ts:
            return
        seen.add(pair)
        index = len(links) + 1
        links.append(
            dict(
                id=index,
                source=before["id"],
                target=after["id"],
                relation=relation,
                evidence=evidence,
            )
        )

    _thread_links(bars, link)
    _native_links(bars, link)
    _step_links(bars, link)
    ordered_bars, links, ambiguous, omitted = _flow_order(bars, links)
    flows = _flow_events(bars, links)
    endpoints = defaultdict(list)
    for flow in flows:
        endpoints[flow["bind_id"]].append(flow)
    metadata = [e for e in trace["traceEvents"] if e.get("ph") == "M"]
    ordered = []
    for event in ordered_bars:
        ordered.append(event)
        ordered.extend(endpoints[event["id"]])
    trace["traceEvents"] = metadata + sorted(ordered, key=lambda e: round(e["ts"] * 1000))
    by_id = {event["id"]: event for event in bars}
    for edge in links:
        before, after = by_id[edge["source"]], by_id[edge["target"]]
        detail = dict(relation=edge["relation"], evidence=edge["evidence"])
        before["args"]["outgoing_dependencies"].append(dict(_reference(after), **detail))
        after["args"]["incoming_dependencies"].append(dict(_reference(before), **detail))
    trace.setdefault("metadata", {})["host_flows"] = dict(
        edges=links,
        rendered_edges=len(flows) // 2,
        ambiguous_tracks=[list(track) for track in sorted(ambiguous)],
        omitted_edges=omitted,
        semantics="explicit handoffs, recorded thread order, and separately labelled call context",
    )
    return trace


def _crossing_tracks(tracks):
    ambiguous = set()
    for track, events in tracks.items():
        ends = []
        for event in events:
            start, end = round(event["ts"] * 1000), round((event["ts"] + event["dur"]) * 1000)
            while ends and ends[-1] <= start:
                ends.pop()
            if ends and end > ends[-1]:
                ambiguous.add(track)
            ends.append(end)
    return ambiguous


def _flow_order(bars, links):
    """Bind legacy JSON flows to laminar slices and order equal-time handoffs."""
    ordered = sorted(bars, key=lambda e: (round(e["ts"] * 1000), -round(e["dur"] * 1000), e["id"]))
    tracks = defaultdict(list)
    groups = defaultdict(list)
    by_id = {event["id"]: event for event in bars}
    for event in ordered:
        tracks[event["pid"], event["tid"]].append(event)
        groups[round(event["ts"] * 1000)].append(event)
    ambiguous = _crossing_tracks(tracks)
    safe, omitted = [], []
    equal_time = defaultdict(list)
    for edge in links:
        before, after = by_id[edge["source"]], by_id[edge["target"]]
        if any((event["pid"], event["tid"]) in ambiguous for event in (before, after)):
            omitted.append(dict(edge, reason="crossing intervals on an endpoint track"))
            continue
        safe.append(edge)
        if round(before["ts"] * 1000) == round(after["ts"] * 1000):
            equal_time[round(before["ts"] * 1000)].append(edge)
    output = []
    rejected = set()
    for timestamp, group in groups.items():
        dependencies = {event["id"]: set() for event in group}
        previous = {}
        for event in group:
            track = event["pid"], event["tid"]
            if track in previous:
                dependencies[event["id"]].add(previous[track])
            previous[track] = event["id"]
        for edge in equal_time[timestamp]:
            dependencies[edge["target"]].add(edge["source"])
        try:
            output.extend(by_id[key] for key in TopologicalSorter(dependencies).static_order())
        except CycleError:
            rejected.update(edge["id"] for edge in equal_time[timestamp])
            output.extend(group)
    retained = []
    for edge in safe:
        if edge["id"] in rejected:
            omitted.append(dict(edge, reason="equal-time dependency conflicts with slice nesting"))
        else:
            retained.append(edge)
    return output, retained, ambiguous, omitted


def _thread_links(bars, link):
    # Invocation identity bounds every same-thread ordering/containment relation.
    tracks = defaultdict(list)
    for event in bars:
        args = event["args"]
        if args.get("track_kind") != "OS thread" or _name(event).startswith("ext."):
            continue
        native = _native_key(event)
        identity = (
            ("native", native)
            if native is not None
            else (
                ("run", args["run_id"])
                if args.get("run_id") is not None
                else ("step", args.get("step_id") if args.get("step_id") is not None else args.get("step"))
            )
        )
        if identity[1] is not None:
            tracks[event["pid"], event["tid"], identity].append(event)
    for events in tracks.values():
        stack = []
        siblings = defaultdict(list)
        for event in sorted(events, key=lambda e: (e["ts"], -e["dur"], e["id"])):
            end = event["ts"] + event["dur"]
            while stack and event["ts"] >= stack[-1]["ts"] + stack[-1]["dur"] - 1e-7:
                stack.pop()
            parent = stack[-1] if stack and end <= stack[-1]["ts"] + stack[-1]["dur"] + 1e-7 else None
            if parent is not None and (event["ts"] > parent["ts"] or end < parent["ts"] + parent["dur"]):
                link(parent, event, "call context", "recorded same-thread enclosing interval; not a data dependency")
            siblings[parent["id"] if parent else None].append(event)
            stack.append(event)
        for children in siblings.values():
            for before, after in zip(children, children[1:]):
                if before["ts"] + before["dur"] <= after["ts"] + 1e-7:
                    link(before, after, "thread order", "recorded non-overlapping operations on the same OS thread")


def _native_links(bars, link):
    native = defaultdict(list)
    parent_runs = defaultdict(list)
    for event in bars:
        parent_runs[event["pid"], event["args"].get("run_id")].append(event)
        key = _native_key(event)
        if key is not None:
            native[key].append(event)
    dispatches = defaultdict(list)
    native_dispatches = defaultdict(set)
    for key, events in native.items():
        native_dispatches[tuple(events[0]["args"][field] for field in DISPATCH_FIELDS)].add(key)
    for event in bars:
        if _name(event) != "node.dispatch":
            continue
        args = event["args"]
        if all(type(args.get(field)) is int for field in DISPATCH_FIELDS):
            dispatches[tuple(args[field] for field in DISPATCH_FIELDS)].append(event)

    def unique(events, name):
        choices = [e for e in events if _name(e) == name or e["args"].get("phase") == name]
        return choices[0] if len(choices) == 1 else None

    for key, events in native.items():
        args = events[0]["args"]
        bind = unique(events, "chip.run.bind")
        publish = unique(events, "chip.run.publish_image")
        prepare = unique(events, "chip.run.prepare_execution")
        chip = unique(events, "chip.run.runner_run.device_wall")
        link(bind, publish, "prepare to publish", "same full native invocation identity")
        link(
            prepare or publish or bind,
            chip,
            "launch to chip",
            "same full native identity; bounded Host/device placement",
        )
        dispatch_key = tuple(args[field] for field in DISPATCH_FIELDS)
        candidates = dispatches.get(dispatch_key, [])
        if len(candidates) == 1 and len(native_dispatches[dispatch_key]) == 1:
            dispatch = candidates[0]
            parent_events = parent_runs[dispatch["pid"], args["run_id"]]
            activate = unique(
                [
                    e
                    for e in parent_events
                    if all(
                        e["args"].get(field) == dispatch["args"].get(field)
                        for field in ("dispatch_id", "task_slot", "group_index", "worker_id")
                    )
                ],
                "node.activate",
            )
            if (
                activate is not None
                and all(activate["args"].get(field) == args[field] for field in ("run_id", "dispatch_id"))
                and all(
                    activate["args"].get(field) == dispatch["args"].get(field)
                    for field in ("task_slot", "group_index", "worker_id")
                )
            ):
                link(dispatch, activate, "dispatch to activation", "full parent dispatch identity")
                link(
                    activate,
                    bind,
                    "activation to native prepare",
                    "unique parent dispatch matched to full native identity",
                )
            submit = unique(
                [
                    e
                    for e in parent_events
                    if all(
                        e["args"].get(field) == dispatch["args"].get(field) for field in ("task_slot", "group_index")
                    )
                ],
                "node.submit",
            )
            if submit is not None and all(
                submit["args"].get(k) == dispatch["args"].get(k) for k in ["task_slot", "group_index"]
            ):
                link(submit, dispatch, "submit to dispatch", "unique parent process/run and matching task slot")
            complete = unique(parent_events, "node.complete")
            if complete is not None and complete["args"].get("dispatch_id") == args["dispatch_id"]:
                link(
                    chip,
                    complete,
                    "chip to completion observation",
                    "matched parent dispatch; observation follows device wall",
                )
        observations = [event for event in events if event.get("cat") == "host_inflight"]
        if len(observations) == 1:
            observer = observations[0]["args"].get("completion_pid")
            complete = unique(
                [
                    event
                    for event in parent_runs[observer, args["run_id"]]
                    if event["args"].get("dispatch_id") == args["dispatch_id"]
                ],
                "node.complete",
            )
            link(
                chip,
                complete,
                "chip to completion observation",
                "full native identity and recorded completion observer",
            )
        handoff = unique(events, "record_handoff")
        recorder = [e for e in events if e["args"].get("phase") in {"record_sub_task", "build_definition"}]
        if handoff is not None and recorder and len({e["tid"] for e in recorder}) == 1:
            link(
                handoff,
                min(recorder, key=lambda e: e["ts"]),
                "recorder handoff",
                "single recorded handoff and active recorder in this native invocation",
            )
        definition = unique(events, "build_definition")
        wait = unique(events, "recording_wait")
        if definition is not None and wait is not None and definition["ts"] + definition["dur"] <= wait["ts"]:
            link(definition, wait, "recorder join", "single definition completion before recorded recorder wait")


def _flow_events(bars, links):
    by_id = {e["id"]: e for e in bars}
    flows = []
    for edge in links:
        before, after = by_id[edge["source"]], by_id[edge["target"]]
        for phase, event in [("s", before), ("f", after)]:
            endpoint = dict(
                ph=phase,
                pid=event["pid"],
                tid=event["tid"],
                ts=event["ts"],
                id=edge["id"],
                bind_id=event["id"],
                cat="host_flow",
                name=edge["relation"],
                args=dict(evidence=edge["evidence"]),
            )
            if phase == "f":
                endpoint["bp"] = "e"
            flows.append(endpoint)
    return flows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("-o", "--output", type=Path, required=True)
    args = parser.parse_args()
    trace = add_host_flows(json.loads(args.input.read_text()))
    stream = args.output.open("x")
    try:
        with stream:
            json.dump(trace, stream, separators=(",", ":"))
    except BaseException:
        args.output.unlink(missing_ok=True)
        raise


def _correlated_groups(events):
    groups = defaultdict(list)
    for event in events:
        args = event.get("args", {})
        if (
            event.get("ph") == "X"
            and args.get("correlation_session_id") is not None
            and args.get("correlated_run_id") is not None
        ):
            groups[args["correlation_session_id"], args["step_id"], args["correlated_run_id"]].append(event)
    return groups.values()


def _step_links(bars, link):
    for events in _correlated_groups(bars):

        def one(name):
            choices = [e for e in events if _name(e) == name]
            return choices[0] if len(choices) == 1 else None

        dispatch = one("engine.dispatch")
        graph = one("node.graph_build")
        prepare = one("worker.prepare_step")
        complete = one("node.complete")
        wait = one("engine.await_apply")
        observation = one("engine.result_observation")
        link(dispatch, graph, "Serving step to runtime submit", "recorded step/native handle association")
        link(prepare, graph, "Serving inputs to runtime submit", "same explicitly recorded step and native run")
        link(
            wait,
            observation,
            "result observation context",
            "elapsed observation inside the recorded wait/apply interval",
        )
        link(
            complete,
            observation,
            "runtime completion to Engine result",
            "explicit step/run identity and recorded completion/wait boundaries",
        )


def _result_observations(events):
    observations = []
    for group in _correlated_groups(events):
        waits = [event for event in group if _name(event) == "engine.await_apply"]
        completions = [event for event in group if _name(event) == "node.complete"]
        if len(waits) != 1 or len(completions) != 1:
            continue
        wait, complete = waits[0], completions[0]
        start = round((complete["ts"] + complete["dur"]) * 1000) / 1000
        end = round((wait["ts"] + wait["dur"]) * 1000) / 1000
        if not wait["ts"] <= start < end:
            continue
        args = wait["args"]
        identity = {
            key: args[key] for key in ("step_id", "correlated_run_id", "correlation_session_id", "os_pid", "os_tid")
        }
        observations.append(
            dict(
                ph="X",
                pid=wait["pid"],
                tid=wait["tid"],
                ts=start,
                dur=end - start,
                name=f"step{args['step_id']} / run{args['correlated_run_id']} Result Observation",
                cat="host_result_observation",
                cname="rail_response",
                args=dict(
                    identity,
                    source_event_name="engine.result_observation",
                    track_kind="elapsed observation",
                    time_kind="derived elapsed interval; not CPU busy time",
                    evidence="matched native completion end to Engine wait/apply end",
                    native_completion_name=complete["name"],
                    parent_wait_name=wait["name"],
                ),
            )
        )
    return observations


if __name__ == "__main__":
    main()
