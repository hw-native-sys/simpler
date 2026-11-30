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
import json
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from pathlib import Path

from ideal_bound import check_observed_completion, complete_flat_dag
from sync_bound import plan_sync


def fixed_order(nodes, edges, positions):
    """Compress the observed per-lane order without changing any owner."""
    incoming = defaultdict(dict)
    last = defaultdict(dict)
    lanes = defaultdict(list)
    for task, node in nodes.items():
        for block, role, owner, duration in node["units"]:
            group = (task, -1 if node["sync"] else block)
            incoming[group]
            last[task][group] = max(last[task].get(group, 0), duration)
            lanes[owner].append((positions[task, block, role], group, duration))
        if not node["units"]:
            incoming[task, -1]
            last[task][task, -1] = 0
    for pred, succ in edges:
        for _, block in last[succ]:
            incoming[succ, block].update(last[pred])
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
            start = starts[task, -1 if node["sync"] else block]
            schedule.append(
                dict(
                    task=task, block=block, role=role, owner=owner, start=start, end=start + duration, duration=duration
                )
            )
    return max((unit["end"] for unit in schedule), default=0), schedule


def read_kernel_events(run):
    trace = json.loads((run / "chip_swimlane_records.json").read_text())
    if trace["chip_swimlane_level"] != 2 or trace["metadata"]["runtime"] != "percounter":
        raise ValueError("Expected an unmodified Percounter L2 capture")
    capture = trace["percounter_task_events"]
    if capture["dropped"] or capture["unmatched_deferred_updates"]:
        raise ValueError("Incomplete or unmatched trace")
    if any(e["kind"] in ("defer_registered", "deferred_completion_issue") for e in capture["records"]):
        raise ValueError("Deferred completion needs a separate model")
    ends = [e for e in capture["records"] if e["kind"] == "kernel_end"]
    intervals = Counter((e["worker_id"], e["task_id"], e["kernel_start_cycles"], e["cycles"]) for e in ends)
    if intervals != Counter((worker, task, start, end) for worker, task, _, start, end, *_ in trace["aicore_tasks"]):
        raise ValueError("Kernel events disagree with the worker-view intervals")
    if not intervals:
        raise ValueError("No kernel executions in the capture")
    hz = trace["metadata"]["clock_freq_hz"]
    if type(hz) is not int or hz <= 0:
        raise ValueError("Expected a positive integer clock frequency")
    return trace, ends, hz


def read_round(run, flags, original_ids):
    trace, ends, hz = read_kernel_events(run)
    deps = complete_flat_dag(json.loads((run / "deps.json").read_text()), run / "source-task-map.txt", original_ids, 1)
    mapping = {
        target: source
        for source, target in (
            map(int, line.split()) for line in (run / "source-task-map.txt").read_text().splitlines()
        )
    }
    roles = {int(t["task_id"]): {i for i, k in enumerate(t["kernel_ids"]) if k >= 0} for t in deps["tasks"]}
    expected = {
        (int(t["task_id"]), b, role)
        for t in deps["tasks"]
        for b in range(t["block_num"])
        for role in roles[int(t["task_id"])]
    }
    if any(mapping[task] not in flags for task, task_roles in roles.items() if task_roles):
        raise ValueError("Missing START flags for a captured compute task")
    nodes = {task: {"sync": flags.get(mapping[task], False), "units": []} for task in roles}
    workers, owners, positions = {}, {}, {}
    clusters = {}
    check_observed_completion(deps, trace["aicore_tasks"])
    kinds = trace["metadata"]["core_types"]
    for event in ends:
        task, block, worker = (event[k] for k in ("task_id", "block_index", "worker_id"))
        cluster, lane = (event[k] for k in ("cluster_index", "cluster_lane"))
        if not (0 <= worker < len(kinds) and cluster >= 0 and lane in (0, 1, 2)):
            raise ValueError("Invalid physical lane coordinates")
        if len(roles[task]) == 1 and ((0 in roles[task]) != (lane == 0)):
            raise ValueError("Kernel role disagrees with its physical lane")
        owner = f"cluster{cluster}/lane{lane}"
        if workers.setdefault(owner, worker) != worker or owners.setdefault(worker, owner) != owner:
            raise ValueError("Inconsistent physical lane mapping")
        if kinds[worker] != ("aic" if lane == 0 else "aiv"):
            raise ValueError("Worker type disagrees with its lane")
        if len(roles[task]) > 1 and clusters.setdefault((task, block), cluster) != cluster:
            raise ValueError("MIX roles span multiple clusters")
        role = next(iter(roles[task])) if len(roles[task]) == 1 else lane
        identity = task, block, role
        if identity in positions:
            raise ValueError("Duplicate execution identity")
        positions[identity] = event["kernel_start_cycles"]
        duration = event["cycles"] - event["kernel_start_cycles"]
        if duration <= 0:
            raise ValueError("Expected a positive kernel duration")
        nodes[task]["units"].append((block, role, owner, duration))
    if positions.keys() != expected:
        raise ValueError("Execution coverage does not match the dependency graph")
    edges = sorted({(int(e["pred"]), int(e["succ"])) for e in deps["edges"]})
    observed_span = max(e["cycles"] for e in ends) - min(e["kernel_start_cycles"] for e in ends)
    return nodes, edges, positions, workers, hz, observed_span


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("capture", type=Path, help="Validated single-rank Percounter L2 rank directory")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    bundle = json.loads((args.bundle / "case.json").read_text())
    result = json.loads((args.capture / "result.json").read_text())
    if (
        bundle["device_count"] != 1
        or result["ranks"] != 1
        or result["runtime"] != "percounter"
        or not result["passed"]
        or not result["snapshot_inputs"]
        or not result["validated_against_fused_prefix"]
    ):
        raise ValueError("A validated isolated single-rank capture is required")
    workload = Path(__file__).resolve().parents[1] / "workloads" / bundle["flavor"] / bundle["case"] / "tasks.tsv"
    original_ids = {
        int(line.split()[0]) for line in workload.read_text().splitlines() if line and not line.startswith("#")
    }
    flags = plan_sync(args.bundle)
    args.output.mkdir(parents=True, exist_ok=True)
    for i in range(result["warmup"], result["warmup"] + result["rounds"]):
        nodes, edges, positions, workers, hz, observed_span = read_round(args.capture / f"run{i}", flags, original_ids)
        ticks, schedule = fixed_order(nodes, edges, positions)
        solved = {
            "status": "EXACT_FIXED_ORDER",
            "clock_freq_hz": hz,
            "observed_kernel_span_ticks": observed_span,
            "lower_ticks": ticks,
            "workers": workers,
            "schedule": schedule,
        }
        (args.output / f"run{i}.json").write_text(json.dumps(solved, indent=2) + "\n")
        print(f"run{i}: observed {observed_span * 1_000_000 / hz:.3f} us, bound {ticks * 1_000_000 / hz:.3f} us")


if __name__ == "__main__":
    main()
