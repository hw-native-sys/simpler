# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Read a single WSE dispatch, retaining rank-local task and block identities."""

import json
from collections import Counter, defaultdict
from graphlib import TopologicalSorter


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def topology(tasks, edges):
    """Drop a direct edge only if another path still connects its endpoints."""
    parents = {task: set() for task in tasks}
    for start, end in edges:
        require(start in parents and end in parents, f"Unknown task in {start} -> {end}")
        parents[end].add(start)
    ancestors = {}
    reduced = []
    for task in TopologicalSorter(parents).static_order():
        indirect = set().union(*(ancestors[p] for p in parents[task]))
        reduced.extend((p, task) for p in sorted(parents[task] - indirect))
        ancestors[task] = indirect | parents[task]
    return reduced, {(a, b) for b, row in ancestors.items() for a in row}


def reduce_edges(tasks, edges):
    return topology(tasks, edges)[0]


def read_rank(folder):
    graph = read(folder / "deps.json")
    trace = read(folder / "chip_swimlane_records.json")
    meta = trace["metadata"]
    starts = defaultdict(list)
    for event in trace["pe_records"]:
        if event["kind"] == "KERNEL_BEGIN":
            key = int(event["task_id"]), event["block_idx"]
            starts[key].append((event["core_id"], event["pe_id"]))

    tasks = {}
    for task in graph["tasks"]:
        tid = int(task["task_id"])
        require(tid not in tasks, f"{folder}: duplicate Task {tid}")
        owners = []
        for block in range(task["block_num"]):
            entries = starts.pop((tid, block), [])
            cores = {core for core, _ in entries}
            pes = sorted(pe for _, pe in entries)
            where = f"{folder}: Task {tid}, Block {block}"
            require(len(cores) == 1 and pes == list(range(meta["pes_per_core"])), f"{where}: PE coverage")
            core = cores.pop()
            require(0 <= core < meta["core_count"], f"{where}: invalid Core {core}")
            owners.append(core)
        tasks[tid] = {"kernels": [k for k in task["kernel_ids"] if k >= 0], "owners": owners}
    require(not starts, f"{folder}: unexpected block launches")
    edges = [(int(e["pred"]), int(e["succ"])) for e in graph["edges"]]
    require(len(edges) == len(set(edges)), f"{folder}: repeated dependency pair")
    return {
        "tasks": tasks,
        "edges": edges,
        "reduced": reduce_edges(tasks, edges),
        "cores": meta["core_count"],
        "pes": meta["pes_per_core"],
    }


def checked_dispatch(folder):
    """Require the original checks and cross-check the capture against the run summary."""
    evidence = read(folder / "evidence.json")
    checks = evidence["checks"]
    require(checks and all(c["passed"] is True for c in checks.values()), "Missing or failed numerical checks")
    devices = evidence["device_ids"]
    require(all(type(d) is int and d >= 0 for d in devices), "Invalid Device ID")
    require(devices and len(set(devices)) == len(devices) == evidence["dispatches"], "Inconsistent Device list")
    ops = Counter(event["op"] for event in read(folder / "measurement.json")["events"])
    for op, field in (
        ("submit", "host_submissions"),
        ("submit_next_level_group", "next_level"),
        ("wait", "completion_waits"),
    ):
        require(ops[op] == evidence[field], f"Inconsistent Host event count for {op}")

    capture = folder / "capture"
    expected = {capture / f"rank{d}" / "d0" for d in range(len(devices))}
    require({p.parent for p in capture.glob("rank*/d*/deps.json")} == expected, "Expected one d0 per rank")
    directories = []
    dispatch = None
    remaining = set(range(len(devices)))
    for rank, device in enumerate(devices):
        directory = capture / f"rank{rank}" / "d0"
        identity = read(directory / "dispatch_identity.json")
        key = (identity["owner_instance_id"], identity["run_id"], identity["task_slot"])
        if dispatch is None:
            dispatch = key
        require(key == dispatch, f"Rank {rank}: mismatched owner_instance_id, run_id or task_slot")
        require(identity["chip_rank"] == rank, f"Rank {rank}: chip_rank does not match directory")
        require(identity["group_size"] == len(devices), f"Rank {rank}: inconsistent group_size")
        member = identity["group_index"]
        require(type(member) is int and member in remaining, f"Rank {rank}: duplicate or invalid group_index")
        remaining.remove(member)
        actual = read(directory / "wse_sram.json")["device_id"]
        require(type(actual) is int and actual == device, f"Rank {rank}: expected device_id {device}, got {actual}")

        directories.append((device, directory))
    return evidence, directories


def read_run(folder):
    """Read the launch graph for each Device of a verified dispatch."""
    evidence, directories = checked_dispatch(folder)
    ranks = []
    for rank, (device, directory) in enumerate(directories):
        data = read_rank(directory)
        require(len(data["tasks"]) == evidence["tasks_per_device"][str(device)], f"Rank {rank}: Task count")
        ranks.append(dict(data, device=device))
    tasks = [task for rank in ranks for task in rank["tasks"].values()]
    require(len(tasks) == evidence["tasks"], "Task count mismatch")
    require(sum(len(t["owners"]) for t in tasks) == evidence["blocks"], "Block count mismatch")
    return evidence, ranks
