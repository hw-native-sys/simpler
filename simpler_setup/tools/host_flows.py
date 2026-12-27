# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Recorded Host control relationships for selectable Perfetto flow navigation."""

import copy
from collections import defaultdict
from graphlib import CycleError, TopologicalSorter
from typing import Any


def _reference(event):
    return dict(
        event_id=event["id"], name=event["name"], pid=event["pid"], tid=event["tid"], run_id=event["args"].get("run_id")
    )


def add_host_flows(source) -> dict[str, Any]:
    """Connect explicit, globally unique flow tokens after final lane assignment."""
    trace = copy.deepcopy(source)
    bars = [e for e in trace["traceEvents"] if e.get("ph") in {"X", "i"}]
    pairs = defaultdict(lambda: ([], []))
    for index, event in enumerate(bars):
        event["id"] = f"host_block_{index}"
        args = event.setdefault("args", {})
        args.update(host_block_id=event["id"], incoming_dependencies=[], outgoing_dependencies=[])
        for side, field in enumerate(("ho", "hf")):
            if field in args:
                for token in str(args[field]).split(","):
                    pairs[token][side].append(event)

    links, invalid = [], []
    for token, (sources, targets) in sorted(pairs.items()):
        if not token or len(sources) != 1 or len(targets) != 1:
            invalid.append(dict(token=token, reason="missing or ambiguous flow endpoint"))
            continue
        before, after = sources[0], targets[0]
        if before is after or before["ts"] > after["ts"]:
            invalid.append(dict(token=token, reason="invalid flow direction"))
            continue
        links.append(
            dict(id=len(links) + 1, source=before["id"], target=after["id"], relation="handoff", evidence=token)
        )

    ordered_bars, links, omitted = _flow_order(bars, links)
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
        omitted_edges=omitted + invalid,
        semantics="explicit handoff tokens, start to start",
    )
    return trace


def _flow_order(bars, links):
    """Serialize equal-time handoffs with the source before the destination."""
    ordered = sorted(bars, key=lambda e: (round(e["ts"] * 1000), -round(e.get("dur", 0) * 1000)))
    groups = defaultdict(list)
    by_id = {event["id"]: event for event in bars}
    for event in ordered:
        groups[round(event["ts"] * 1000)].append(event)
    equal_time = defaultdict(list)
    for edge in links:
        before, after = by_id[edge["source"]], by_id[edge["target"]]
        if round(before["ts"] * 1000) == round(after["ts"] * 1000):
            equal_time[round(before["ts"] * 1000)].append(edge)
    output = []
    rejected = set()
    for timestamp, group in groups.items():
        if timestamp not in equal_time:
            output.extend(group)
            continue
        # An equal-time flow must not move a nested slice ahead of its parent.
        dependencies = {event["id"]: set() for event in group}
        previous = {}
        for event in group:
            lane = event["pid"], event["tid"]
            if lane in previous:
                dependencies[event["id"]].add(previous[lane])
            previous[lane] = event["id"]
        for edge in equal_time[timestamp]:
            dependencies[edge["target"]].add(edge["source"])
        try:
            output.extend(by_id[key] for key in TopologicalSorter(dependencies).static_order())
        except CycleError:
            rejected.update(edge["id"] for edge in equal_time[timestamp])
            output.extend(group)
    retained, omitted = [], []
    for edge in links:
        if edge["id"] in rejected:
            omitted.append(dict(edge, reason="cyclic dependency at equal timestamps"))
        else:
            retained.append(edge)
    return output, retained, omitted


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
