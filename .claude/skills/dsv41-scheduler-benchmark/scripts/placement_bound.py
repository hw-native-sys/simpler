#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Zero-cost scheduling with the observed Percounter cluster/lane placement."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from simpler_setup.tools.hbg.calendar.scheduler_view import parse_capture


def fixed_order(nodes, edges, positions, *, common_starts=True):
    """Compress the observed per-lane order without changing any owner."""

    def start_group(task, block, role):
        if not common_starts:
            return task, block, role
        return task, -1 if nodes[task]["sync"] else block, -1

    incoming = defaultdict(dict)
    last = defaultdict(dict)
    lanes = defaultdict(list)
    for task, node in nodes.items():
        for block, role, owner, duration in node["units"]:
            group = start_group(task, block, role)
            incoming[group]
            last[task][group] = max(last[task].get(group, 0), duration)
            lanes[owner].append((positions[task, block, role], group, duration))
        if not node["units"]:
            group = start_group(task, -1, -1)
            incoming[group]
            last[task][group] = 0
    for pred, succ in edges:
        for group in last[succ]:
            incoming[group].update(last[pred])
    for items in lanes.values():
        items.sort()
        for (begin, prev, duration), (next_begin, nxt, _) in zip(items, items[1:]):
            if begin + duration > next_begin:
                raise ValueError("Overlapping kernel intervals on a physical lane")
            incoming[nxt][prev] = max(incoming[nxt].get(prev, 0), duration)
    starts = {}
    try:
        for group in TopologicalSorter(incoming).static_order():
            starts[group] = max((starts[pred] + ticks for pred, ticks in incoming[group].items()), default=0)
    except CycleError as exc:
        raise ValueError("Recorded lane order conflicts with dependency or common-start constraints") from exc
    schedule = []
    for task, node in nodes.items():
        for block, role, owner, duration in node["units"]:
            start = starts[start_group(task, block, role)]
            schedule.append(
                dict(
                    task=task, block=block, role=role, owner=owner, start=start, end=start + duration, duration=duration
                )
            )
    return max((unit["end"] for unit in schedule), default=0), schedule


def task_shapes(tasks):
    nodes, edges, roles = {}, [], {}
    expected = set()
    for task_id, task in enumerate(tasks):
        mask, blocks, sync, preds = (task[key] for key in ("mask", "blocks", "sync_start", "fanin"))
        if (
            type(mask) is not int
            or not 0 <= mask < 8
            or type(sync) is not bool
            or type(blocks) is not int
            or blocks < 1
        ):
            raise ValueError("Invalid bound task shape")
        if not isinstance(preds, list) or any(type(p) is not int or not 0 <= p < task_id for p in preds):
            raise ValueError("Invalid bound predecessor")
        nodes[task_id] = {"sync": sync, "units": []}
        edges.extend((p, task_id) for p in preds)
        roles[task_id] = [r for r in range(3) if mask & (1 << r)]
        expected.update((task_id, b, r) for b in range(blocks) for r in roles[task_id])
    return nodes, edges, roles, expected


def physical_lanes(ends, kinds, tasks, nodes, roles, expected):
    workers, owners, clusters, positions = {}, {}, {}, {}
    for e in ends:
        task, block, worker, cluster, lane = (
            e[k] for k in ("task_id", "block_index", "worker_id", "cluster_index", "cluster_lane")
        )
        if task not in nodes or e["block_count"] != tasks[task]["blocks"]:
            raise ValueError("Kernel event shape disagrees with the bound task")
        if worker >= len(kinds) or kinds[worker] != ("aic" if lane == 0 else "aiv"):
            raise ValueError("Worker type disagrees with its lane")
        role = roles[task][0] if len(roles[task]) == 1 else lane
        if (role == 0) != (lane == 0):
            raise ValueError("Kernel role disagrees with its lane")
        if len(roles[task]) > 1 and clusters.setdefault((task, block), cluster) != cluster:
            raise ValueError("MIX roles span multiple clusters")
        owner = f"cluster{cluster}/lane{lane}"
        if workers.setdefault(owner, worker) != worker or owners.setdefault(worker, owner) != owner:
            raise ValueError("Inconsistent physical lane mapping")
        key = task, block, role
        begin, end = e["kernel_start_cycles"], e["cycles"]
        if key not in expected or key in positions or end <= begin:
            raise ValueError("Invalid kernel execution identity or duration")
        positions[key] = begin
        nodes[task]["units"].append((block, role, owner, end - begin))
    if positions.keys() != expected:
        raise ValueError("Incomplete kernel execution coverage")
    return workers, positions


def analyze(trace):
    meta = trace["metadata"]
    if trace["chip_swimlane_level"] != 2 or meta["runtime"] != "percounter" or meta["scheduler_model"] != "calendar":
        raise ValueError("Expected a PerCounter L2 Calendar capture")
    collection = meta.get("collection", {})
    if collection and (
        collection["verdict"] != "published"
        or not collection["processing_complete"]
        or not collection["metadata_complete"]
        or collection.get("execution_end", {}).get("status", 0)
        or collection.get("execution_end", {}).get("dropped_records", 0)
    ):
        raise ValueError("Incomplete collection")
    capture = parse_capture(trace["calendar_task_events"])
    if capture["dropped"] or capture["unmatched_deferred_updates"]:
        raise ValueError("Incomplete Calendar task events")
    if any(e["kind"] in ("defer_registered", "deferred_completion_issue") for e in capture["records"]):
        raise ValueError("Deferred completion needs a separate model")
    tasks = capture.get("placement_tasks")
    if not isinstance(tasks, list) or not tasks:
        raise ValueError("Missing flat placement tasks from this L2 bind")
    hz = meta["clock_freq_hz"]
    if type(hz) is not int or hz <= 0:
        raise ValueError("Invalid clock frequency")

    nodes, edges, roles, expected = task_shapes(tasks)

    ends = [e for e in capture["records"] if e["kind"] == "kernel_end"]
    intervals = Counter(
        (e["worker_id"], e["task_id"], e["kernel_start_cycles"], e["cycles"], e["block_index"], e["block_count"])
        for e in ends
    )
    if not intervals or intervals != Counter(
        (w, t, start, end, block, count) for w, t, _, start, end, _, block, count in trace["aicore_tasks"]
    ):
        raise ValueError("Kernel events disagree with the worker-view intervals")

    workers, positions = physical_lanes(ends, meta["core_types"], tasks, nodes, roles, expected)

    # Empty tasks propagate the last observed producer completion through control-only chains.
    completion = {}
    for task, node in nodes.items():
        ready = max((completion[p] for p in tasks[task]["fanin"]), default=0)
        finish = ready
        for block, role, _, duration in node["units"]:
            begin = positions[task, block, role]
            if begin < ready:
                raise ValueError("Kernel starts before its predecessor completes")
            finish = max(finish, begin + duration)
        completion[task] = finish
    observed = max(e["cycles"] for e in ends) - min(positions.values())
    lower, _ = fixed_order(nodes, edges, positions, common_starts=False)
    modeled, schedule = fixed_order(nodes, edges, positions)
    return {
        "collection": collection,
        "status": "EXACT_COMMON_START_MODEL" if modeled <= observed else "MODEL_EXCEEDS_OBSERVED_SPAN",
        "clock_freq_hz": hz,
        "observed_kernel_span_ticks": observed,
        "lower_ticks": lower,
        "model_ticks": modeled,
        "model_schedule": schedule,
        "workers": workers,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="chip_swimlane_records.json for one validated flat execution")
    parser.add_argument("validation", type=Path, help="bound-validation.json from capture-bound")
    parser.add_argument("output", type=Path, help="New result JSON file")
    args = parser.parse_args()
    capture = args.capture.read_bytes()
    digest = hashlib.sha256(capture).hexdigest()
    receipt = json.loads(args.validation.read_text())
    if (
        receipt["passed"] is not True
        or receipt["device_count"] != 1
        or digest not in receipt["captures"].values()
        or {item["runtime"] for item in receipt["chip_callables"].values()} != {"percounter"}
    ):
        raise ValueError("Capture lacks matching single-rank PerCounter golden validation")
    result = analyze(json.loads(capture))
    result.update(capture_sha256=digest, case=receipt["case"], chip_callables=receipt["chip_callables"])
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
