# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check the captured MLA branches using depgen task identities and real edges."""

import json
import os
import struct
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    FA_GROUPS,
    LI_GROUPS,
    expert_owners,
    interleaved_owner,
    physical_core_id,
)

ROLE_KERNELS = {
    "norm": {201},
    "hidden": {229},
    "projection": {1},
    "qa": {14},
    "q": {17, 137},
    "kv": {18},
    "cache": {20},
}


def _task_id(value):
    assert type(value) in (int, str) and str(value), f"invalid actual task ID: {value!r}"
    return str(value)


def _path(graph, start, targets):
    parents = {start: None}
    pending = deque([start])
    while pending:
        current = pending.popleft()
        if current in targets:
            result = [current]
            while parents[result[-1]] is not None:
                result.append(parents[result[-1]])
            return list(reversed(result))
        for successor in sorted(graph[current]):
            if successor not in parents:
                parents[successor] = current
                pending.append(successor)
    return None


def _assert_attention_inputs(document, graph, *, separate_attention):
    tasks = document["tasks"]

    def task_id(*kernels):
        matches = [_task_id(t["task_id"]) for t in tasks if set(kernels).intersection(t["kernel_ids"])]
        assert len(matches) == 1, f"expected one native task for {kernels}"
        return matches[0]

    if separate_attention:
        assert all(134 not in t["kernel_ids"] for t in tasks)
    join = () if separate_attention else (task_id(134),)
    query, window = task_id(216), task_id(221)
    for branch in ((task_id(17, 137), query, *join), (task_id(18), task_id(20), window, *join)):
        for source, consumer in zip(branch[:-1], branch[1:], strict=True):
            assert _path(graph, source, {consumer}), f"missing attention path {source} -> {consumer}"
    edges = [e for e in document["edges"] if _task_id(e["succ"]) == window]
    assert {_task_id(e["pred"]) for e in edges} == {task_id(20)}, "K221 must wait directly and only for K20"
    # These standalone and three-layer graphs use fixed shard roots.
    assert len(edges) == 32 and all(e["source"] == "tensormap" for e in edges), "missing Window shard"
    assert len({(e["tensor_id"], e["producer_start_offset"]) for e in edges}) == 32, "duplicate Window shard"
    for edge in edges:
        assert (
            edge["consumer_dtype"] == "UINT8"
            and edge["consumer_shape"] == edge["producer_shape"] == [136]
            and edge["consumer_strides"] == edge["producer_strides"] == [1]
            and edge["consumer_start_offset"] == edge["producer_start_offset"]
        ), "incorrect Window shard"


def _independent(graph, branch, kv):
    for source, targets in ((branch, kv), (kv, branch)):
        for task_id in sorted(source):
            path = _path(graph, task_id, targets)
            assert path is None, f"independent branches have an unexpected ancestor path: {' -> '.join(path)}"


def _require_paths(graph, sources, targets, label):
    for source in sorted(sources):
        for target in sorted(targets):
            path = _path(graph, source, {target})
            assert path is not None, f"missing {label} path {source} -> {target}"


def assert_front_branch_independence(deps_path, *, separate_attention=False):
    """Validate one Device's real depgen graph and return JSON-ready evidence.

    K201 feeds both K1 and K229. K229 feeds K18. QA14 feeds Q17/137 through
    the packet and QR Views. QA/Q and K18 to K20 share no
    ancestor path after K229 releases the QA senders. They can join at Query delivery
    (K216). Task IDs remain exact strings, independent of task order and
    numeric width.
    """
    document = json.loads(Path(deps_path).read_text())
    return _front_graph(document, separate_attention=separate_attention)


def _task_graph(document):
    """Check every dependency, including implicit edges, before examining explicit producer paths."""
    assert document.get("runtime") == "host_build_graph", "expected an actual host_build_graph depgen capture"
    tasks = document["tasks"]
    identifiers = [_task_id(task["task_id"]) for task in tasks]
    assert len(set(identifiers)) == len(identifiers), "duplicate actual task IDs in depgen capture"
    graph = {task_id: set() for task_id in identifiers}
    roles = {role: set() for role in ROLE_KERNELS}
    for task, task_id in zip(tasks, identifiers, strict=True):
        kernels = task.get("kernel_ids")
        assert isinstance(kernels, list) and all(type(kernel) is int for kernel in kernels), (
            f"task {task_id} lacks real kernel_ids"
        )
        for role, selected in ROLE_KERNELS.items():
            if selected.intersection(kernels):
                roles[role].add(task_id)
    for role, task_ids in roles.items():
        assert task_ids, f"capture has no {role} task for kernel_ids {sorted(ROLE_KERNELS[role])}"
    explicit_edges = set()
    for edge in document["edges"]:
        predecessor, successor = _task_id(edge["pred"]), _task_id(edge["succ"])
        assert predecessor in graph and successor in graph, (
            f"edge references an absent actual task ID: {predecessor} -> {successor}"
        )
        graph[predecessor].add(successor)
        if edge.get("source") == "explicit":
            explicit_edges.add((predecessor, successor))
    indegrees = dict.fromkeys(graph, 0)
    for successors in graph.values():
        for successor in successors:
            indegrees[successor] += 1
    pending = deque(task_id for task_id, degree in indegrees.items() if degree == 0)
    visited = 0
    while pending:
        task_id = pending.popleft()
        visited += 1
        for successor in graph[task_id]:
            indegrees[successor] -= 1
            if indegrees[successor] == 0:
                pending.append(successor)
    assert visited == len(graph), "actual depgen task graph contains a cycle"
    return graph, roles, explicit_edges


def _front_graph(document, *, separate_attention=False):
    graph, roles, explicit_edges = _task_graph(document)
    qa_branch = roles["projection"] | roles["qa"] | roles["q"]
    kv_branch = roles["kv"] | roles["cache"]
    _independent(graph, qa_branch, kv_branch)
    _independent(graph, roles["projection"], roles["hidden"])
    _require_paths(graph, roles["norm"], roles["projection"], "K201 to K1")
    _require_paths(graph, roles["norm"], roles["hidden"], "K201 to K229")
    _require_paths(graph, roles["hidden"], roles["kv"], "K229 to K18")
    qa_to_q = {}
    for q_id in sorted(roles["q"]):
        paths = [_path(graph, qa_id, {q_id}) for qa_id in sorted(roles["qa"])]
        path = next((path for path in paths if path is not None), None)
        assert path is not None, f"Q task {q_id} has no dependency path from an actual QA14 task"
        qa_to_q[q_id] = path
    _assert_attention_inputs(document, graph, separate_attention=separate_attention)
    return {
        "task_ids": sorted(graph),
        "roles": {role: sorted(task_ids) for role, task_ids in roles.items()},
        "explicit_edges": [{"pred": pred, "succ": succ} for pred, succ in sorted(explicit_edges)],
        "qa_to_q_paths": qa_to_q,
    }


def assert_index_dependencies(ids, edges):
    """Check the actual Indexer projection and Post inputs."""
    graph = {tid: set() for tid in ids.values()}
    producers = set()
    for edge in edges:
        source, target = _task_id(edge["pred"]), _task_id(edge["succ"])
        graph[source].add(target)
        if target == ids["post"]:
            producers.add(source)
    assert {ids[131], ids["qb"]} <= producers, f"missing direct Indexer Post input in {producers}"
    _independent(graph, {ids[216]}, {ids[131], ids["qb"], ids["post"]})
    if 132 in ids:
        assert _path(graph, ids[132], {ids[131]}) is None, "Key blocks Index Weights"
        assert _path(graph, ids[131], {ids[132]}) is None, "Index Weights blocks Key"
    dense = {ids[k] for k in (60, 61, 131, 226, "qb") if k in ids}
    _independent(graph, dense, {ids[229], ids[18], ids[20]})


def resident_layer_graphs(document):
    """Split one Device's DAG by causal ancestry, not task order or numeric IDs."""

    # All three families share the C1 QA, Gate and FFN binaries. Only L20 uses compensated WO-A.
    common = {246: 14, 252: 238, 245: 244}
    document = dict(
        document,
        tasks=[dict(t, kernel_ids=[common.get(k, k) for k in t["kernel_ids"]]) for t in document["tasks"]],
    )
    graph, _, _ = _task_graph(document)
    starts = [_task_id(t["task_id"]) for t in document["tasks"] if 201 in t["kernel_ids"]]
    assert len(starts) == 3, "expected three resident HC inputs"
    suffixes = [{tid for tid in graph if _path(graph, start, {tid})} for start in starts]
    suffixes.sort(key=len, reverse=True)
    assert suffixes[0] == set(graph) and suffixes[2] < suffixes[1] < suffixes[0], "disconnected resident layers"
    layers, roles = {}, {}
    for number, suffix, following in zip((20, 24, 25), suffixes, [*suffixes[1:], set()], strict=True):
        ids = suffix - following
        tasks = [task for task in document["tasks"] if _task_id(task["task_id"]) in ids]
        compensated = 247
        wo = [k for task in tasks for k in task["kernel_ids"] if k in (101, compensated)]
        assert wo == [compensated if number == 20 else 101], f"L{number} has the wrong WO-A variant"
        for task in tasks:
            task["kernel_ids"] = [101 if k == compensated else k for k in task["kernel_ids"]]
        edges = [edge for edge in document["edges"] if _task_id(edge["pred"]) in ids and _task_id(edge["succ"]) in ids]
        layers[number] = dict(runtime=document["runtime"], tasks=tasks, edges=edges)
        _front_graph(layers[number])
        for task in tasks:
            for kernel in {60, 132, 134, 136, 138, 201}.intersection(task["kernel_ids"]):
                assert (number, kernel) not in roles
                roles[number, kernel] = _task_id(task["task_id"])
    cache = (20, 132) if (20, 132) in roles else (20, 60)
    for source, target in (
        ((20, 136), (24, 201)),
        ((24, 136), (25, 201)),
        (cache, (24, 138)),
        ((20, 138), (24, 138)),
        ((24, 138), (25, 134)),
    ):
        assert roles[target] in graph[roles[source]], f"missing resident edge {source} -> {target}"
        assert any(
            str(e["pred"]) == roles[source] and str(e["succ"]) == roles[target] and e["source"] == "tensormap"
            for e in document["edges"]
        ), f"resident dependency must be inferred from data {source} -> {target}"
    # L25 reads the GM pool indirectly. L24 Scan reads L20's split views and publishes L25's headers.
    assert _path(graph, roles[cache], {roles[25, 134]})
    return layers


def assert_scan_attention_graph(document):
    """Check one real Device graph using its own TaskIds."""
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    assert len(tasks) == 2
    by_kernel = {}
    for task in tasks:
        ids = [k for k in task["kernel_ids"] if k >= 0]
        assert len(ids) == 1 and ids[0] not in by_kernel
        kernel = ids[0]
        assert kernel in (138, 134)
        assert task["block_num"] == (120 if kernel == 138 else 80)
        by_kernel[kernel] = _task_id(task["task_id"])
    assert len(set(by_kernel.values())) == 2
    edges = document["edges"]
    assert len(edges) in (16, 64)
    views = set()
    widths = Counter()
    for edge in edges:
        assert (_task_id(edge["pred"]), _task_id(edge["succ"])) == (by_kernel[138], by_kernel[134])
        assert edge["source"] == "tensormap"
        assert edge["consumer_start_offset"] == edge["producer_start_offset"]
        (size,) = edge["consumer_shape"]
        if len(edges) == 16:
            assert size == 4 or edge["producer_shape"] == [size]
        else:
            assert edge["producer_shape"] == [2052]
        widths[size] += 1
        view = (edge["producer_start_offset"], edge["consumer_start_offset"], edge["tensor_id"])
        assert view not in views
        views.add(view)
    assert widths[4] * 2 == len(edges)
    if len(edges) == 64:
        # Eight tokens, each split into four 128-ID prefixes and four Count readers.
        assert widths == {4: 32, 516: 8, 1028: 8, 1540: 8, 2052: 8}
    return by_kernel


@dataclass(frozen=True)
class Stage:
    name: str
    kernel: int
    sites: tuple
    group: int | None = None
    rounds: int = 0


def decode(record, role, child, devices):
    assert child == 0 and len(devices) == 1, f"{role} requires single-Device L2 capture"
    scalars, tensors = record["scalars"], record["tensors"]
    if not scalars:
        assert not tensors, f"{role} has no native placement"
        return None

    def row(count, first):
        result = tuple((scalars[first + i // 8] >> (8 * (i % 8))) & 0xFF for i in range(count))
        assert len(set(result)) == count and all(site < 120 for site in result), f"{role} invalid Core placement"
        return result

    if role in ("idx_qb", "idx_post"):
        count, kernel = scalars[:2]
        assert len(scalars) == 2 + (count + 7) // 8
        stage = Stage(role, kernel, row(count, 2))
        expected = [(core, tag) for core in stage.sites for tag in (2, 0, 0, 0, 0)]
    else:
        kernel, group, width, count, sources, targets, receivers = scalars[:7]
        total = count + sources + targets + receivers
        assert len(scalars) == 7 + (total + 7) // 8
        cores = row(count, 7)
        placements = tuple((scalars[7 + i // 8] >> (8 * (i % 8))) & 255 for i in range(total))
        assert all(core in cores for core in placements)
        assert len(set(placements[-receivers:])) == receivers
        stage = Stage(role, kernel, cores, group, 2)
        expected = list(zip(placements, [2] * count + [0] * sources + [2] * targets + [0] * receivers, strict=True))
        assert all(t["shapes"] == [32768] for t in tensors[:count])
        assert all(t["shapes"][1] == 1 + 2 * width for t in tensors[-receivers:])
    assert len(tensors) == len(expected), f"{role} wrong argument count"
    for i, (view, (core, tag)) in enumerate(zip(tensors, expected, strict=True)):
        assert view["window"] == core, f"{role}[{i}] nonlocal operand or wrong execution Core"
        assert view["tag"] == tag, f"{role}[{i}] wrong input/output direction"
    return stage if stage.sites else None


def check_indexer_graph(document, calendar):
    """Match each fixed QW producer to the exact bytes consumed by Post."""
    roles = {(131, 80): "idx_weights", (130, 64): "idx_qb", (130, 120): "idx_post"}
    sites = defaultdict(dict)
    for core, jobs in enumerate(calendar["cores"]):
        for job in jobs:
            places = sites[_task_id(job["task"])]
            assert job["block"] not in places
            places[job["block"]] = core
    stages = []
    for task in document["tasks"]:
        (kernel,) = (k for k in task["kernel_ids"] if k >= 0)
        count = task["block_num"]
        row = sites[_task_id(task["task_id"])]
        assert set(row) == set(range(count)) and len(set(row.values())) == count
        stages.append(Stage(roles[kernel, count], kernel, tuple(row[i] for i in range(count))))
    by_id = check_graph(document, stages)
    assert set(sites) == set(by_id)
    shards = defaultdict(list)
    weights = []
    for edge in document["edges"]:
        assert edge["source"] == "tensormap" and edge["consumer_dtype"] == "UINT8"
        assert edge["producer_shape"] == edge["consumer_shape"]
        assert edge["producer_strides"] == edge["consumer_strides"] == [1]
        assert edge["producer_start_offset"] == edge["consumer_start_offset"]
        (size,) = edge["consumer_shape"]
        start = int(edge["consumer_start_offset"])
        if by_id[_task_id(edge["pred"])] == "idx_weights":
            weights.append(size)
        else:
            shards[edge["tensor_id"]].append((start, start + size))
    assert weights == [512] and len(shards) == 64
    for pieces in shards.values():
        # Each QB rank publishes eight 128-byte half heads, including its local slice.
        assert sum(end - start for start, end in pieces) == 8 * 128
        ordered = sorted(pieces)
        assert all(a[1] <= b[0] for a, b in zip(ordered[:-1], ordered[1:], strict=True))


def check_graph(document, stages):
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    assert len(tasks) == len(stages), "unexpected Indexer task count"
    by_id = {}
    for task, stage in zip(tasks, stages, strict=True):
        task_id = str(task["task_id"])
        assert task_id and task_id not in by_id, "duplicate Indexer task ID"
        assert [k for k in task["kernel_ids"] if k >= 0] == [stage.kernel], f"{stage.name} wrong kernel"
        assert task["block_num"] == len(stage.sites), f"{stage.name} wrong Block count"
        by_id[task_id] = stage.name
    assert len(by_id) == 3 and set(by_id.values()) == {"idx_weights", "idx_qb", "idx_post"}
    required = {("idx_weights", "idx_post"), ("idx_qb", "idx_post")}
    direct = set()
    seen = set()
    for edge in document["edges"]:
        pred, succ = str(edge["pred"]), str(edge["succ"])
        assert pred in by_id and succ in by_id, "absent Indexer endpoint"
        pair = by_id[pred], by_id[succ]
        assert pair in required, f"unexpected Indexer dependency {pair}"
        assert edge["source"] in ("explicit", "tensormap"), f"invalid Indexer source {pair}"
        key = pair, edge["source"], edge.get("arg"), edge.get("tensor_id"), edge.get("producer_start_offset")
        assert key not in seen, f"duplicate Indexer dependency {pair}"
        seen.add(key)
        direct.add(pair)
    assert direct == required, f"missing Indexer dependencies {required - direct}"
    return by_id


def _synchronization(path, folders, stages, mapping):
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == len(folders), issues
    expected = set()
    members = defaultdict(set)
    sync = {}
    for d, local in stages.items():
        for stage in local:
            for block, k in enumerate(stage.sites):
                for pe in range(4):
                    expected.add((stage.name, d, block, k, pe))
                    if stage.group is not None:
                        key = stage.name, stage.group
                        members[key].add((d, k, pe))
                        sync[key] = stage.rounds
    seen = set()
    for begin, _ in kernels.values():
        d, k, pe = endpoint(begin)
        seen.add((mapping[d, str(begin["task_id"])], d, begin["block_idx"], k, pe))
    assert len(kernels) == len(seen) and seen == expected, "wrong Indexer physical Block or PE"
    observed = Counter()
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        if sample["kind"] != "group":
            continue
        role = mapping[sample["device_id"], str(sample["task_id"])]
        key = (role, sample["group_id"])
        assert barrier["complete"] and key in members, "incomplete or unknown Indexer Group"
        actual = set()
        for rank, event in barrier["arrivals"].items():
            actual.add(endpoint(event))
            assert endpoint(barrier["releases"][rank]) == endpoint(event)
            assert mapping[event["device_id"], str(event["task_id"])] == role
        assert actual == members[key], f"{role} wrong Group membership"
        observed[key] += 1
    assert observed == sync, f"unexpected Indexer Group rounds {observed} vs {sync}"
    return [{"stage": role, "group": group, "rounds": count} for (role, group), count in observed.items()]


def check_directory(raw, records, sources, destinations):
    """Check the ordered per-receiver index rows against each original physical transfer."""
    width = 1 + 2 * len(records[0])
    row = struct.Struct(f"<{width}I")
    assert len(raw) == len(records) * row.size
    for item, record in zip(row.iter_unpack(raw), records, strict=True):
        size = item[0]
        for i, ep in enumerate(record):
            slot, offset = item[1 + 2 * i : 3 + 2 * i]
            root = (sources if not i else destinations)[slot]
            assert ep.nbytes == size and offset + size <= root.nbytes
            assert (root.device_id, root.child, root.core) == (ep.device_id, ep.child, ep.core)
            assert root.address.base + offset == ep.address.base, "wrong Indexer physical endpoint or shard order"


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _ffn_group_round_count(keep_down_shards):
    return 26 + int(keep_down_shards)


def _check_packed_down(rounds, devices, *, keep_down_shards, first_combine, cores=None):
    assert keep_down_shards, "Combine requires K244 keep_down_shards"
    expected = _ffn_group_round_count(keep_down_shards)
    assert len(rounds) == expected, f"K244 expected {expected} complete Group rounds, got {len(rounds)}"
    ordered = sorted(rounds, key=lambda barrier: barrier["last"]["epoch"])
    selected = tuple(physical_core_id(owner) for owner in range(CORES)) if cores is None else cores
    members = _members(devices, selected)
    for epoch, barrier in enumerate(ordered, start=ordered[0]["last"]["epoch"]):
        assert barrier["last"]["epoch"] == epoch, "K244 Group epochs must be consecutive"
        assert {endpoint(event) for event in barrier["arrivals"].values()} == members, "K244 Group membership"
    assert ordered[-1]["last"]["monotonic_ns"] <= first_combine, "Combine started before packed Down was ready"


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def check_index_publication(kernels, rounds, roles, key, physical_cores, *, layer_barrier):
    """Check that the delayed replica finishes before Scan can read it."""

    def role(event):
        return roles[str(event["task_id"])][0]

    device = key.device_ids[0]
    writer = device, key.cores[7]
    records = key.outputs["records"]
    assert (records.device_id, records.core) != writer
    assert len(key.targets) == 4
    for row in key.targets:
        assert len(row) == 32 and all((ep.device_id, ep.core) == writer for ep in row[-4:])
    markers, publication, releases = [], [], []
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] == "block" and role(first) == 132 and (first["device_id"], first["core_id"]) == writer:
            markers.append(first["monotonic_ns"])
        if first["kind"] == "group" and role(first) == 132:
            publication.append(barrier["last"]["monotonic_ns"])
        if first["kind"] == "group" and role(first) == 138 and first["group_id"] == 24:
            assert {endpoint(e) for e in barrier["arrivals"].values()} == _members(key.device_ids, physical_cores)
            releases.append(min(e["monotonic_ns"] for e in barrier["releases"].values()))
    # K shares the records through platform gather/broadcast after its entry Group round.
    assert len(publication) == 1
    shared = publication[0]
    latest = max(end["monotonic_ns"] for begin, end in kernels.values() if role(begin) == 132)
    assert len(markers) == 5 and sum(shared <= marker <= latest for marker in markers) == 4, (
        "missing delayed K writer rendezvous"
    )
    if layer_barrier:
        assert len(releases) == 2
        assert latest <= min(releases), "Scan passed its entry barrier before K finished publishing"
    else:
        # Direct Scan has only token groups. Every reader waits for K before entering its kernel.
        assert not releases
        readers = [begin for begin, _ in kernels.values() if role(begin) == 138]
        assert {endpoint(begin) for begin in readers} == _members(key.device_ids, physical_cores)
        assert latest <= min(begin["monotonic_ns"] for begin in readers), "Scan started before K finished publishing"


def check_attention_groups(path, devices):
    """Each standalone K134 reduces sixteen independent five-Block cohorts on one Device."""
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    path = Path(path)
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    if not folders and (path / "calendar.json").is_file():
        folders = [path]
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    _, rounds = associate(rows, issues)
    assert not issues and len(headers) == len(devices), issues
    observed = Counter()
    for barrier in rounds:
        assert barrier["complete"]
        sample = barrier["arrivals"][0]
        if sample["kind"] != "group":
            continue
        assert sample["group_device_count"] == 1, sample
        if sample["member_count"] != 20:
            continue
        device, head = sample["device_id"], sample["block_idx"] // 5
        assert {(a["device_id"], a["block_idx"], a["pe_id"]) for a in barrier["arrivals"].values()} == _members(
            (device,), range(5 * head, 5 * head + 5)
        )
        observed[device, head] += 1
    assert observed == Counter({(d, h): 20 for d in devices for h in range(16)})


def _external_senders(primary, candidates):
    seen = set(primary)
    return tuple(sorted({core for core in candidates if core is not None and core not in seen}))


def _host_orders(binding, layer, combine):
    """Reconstruct C1 block order from the independent layer placement and original stripe ranks."""
    placements = binding.stages.get("placements", {})
    dense = tuple(physical_core_id(interleaved_owner(r)) for r in range(80))
    cores = tuple(physical_core_id(o) for o in range(CORES))
    query = (0, 3, 6, 9, 12, 15, 18, 8, 1, 4, 7, 10, 13, 16, 19, 17)
    kv = (21, 22, 24, 25, 27, 28, 26, 29, 20, 23)
    pack = tuple(30 * r + c for r in range(4) for c in query)
    wo = tuple(physical_core_id(interleaved_owner(r), placements.get("wo_projection")) for r in range(80))
    gate = expert_owners(placement=placements.get("gate"))
    experts = expert_owners(placement=placements.get("ffn"))
    orders = {
        201: dense,
        229: cores,
        1: dense,
        14: dense,
        18: tuple(30 * r + c for c in kv for r in range(4)),
        20: tuple(30 * r + c for r in range(4) for c in kv[:8]),
        226: tuple(30 * r + c for r in range(4) for c in (*query, 2, 5, 11, 14)),
        17: tuple(30 * r + c for c in query for r in range(4)),
        216: cores,
        221: cores,
        134: tuple(physical_core_id(o) for group in FA_GROUPS for o in group),
        26: pack,
        101: (*wo, *_external_senders(wo, pack)),
        234: (*dense, *_external_senders(dense, wo)),
        238: (*gate, *_external_senders(gate, dense)),
        244: experts,
    }
    if layer in (20, 24):
        index = binding.stages["index"]
        orders[131] = dense
        orders["qb"] = orders[17]
        posts = index["scan_w"]
        receivers = tuple(posts[key].core for key in sorted(posts))
        senders = {*orders["qb"], index["result"][0].core}
        orders["post"] = (*receivers, *sorted(senders - set(receivers)))
        orders[138] = tuple(physical_core_id(o) for group in LI_GROUPS for o in group)
    if layer == 20:
        orders[60] = dense
        orders[132] = tuple(range(8))
    if combine:
        orders[136] = (*dense, *_external_senders(dense, (*experts, *gate[::30])))
    return orders


def _paged_graph(layer, folder, expected, doc=None):
    """Resolve real task IDs, including both K130 submissions, from each physical dispatch."""
    standalone = doc is None
    if standalone:
        doc = json.loads((folder / "deps.json").read_bytes())
        assert_front_branch_independence(folder / "deps.json")
    edges = {(str(e["pred"]), str(e["succ"])) for e in doc["edges"]}
    ids, projected = {}, []
    orders = defaultdict(dict)
    calendar = json.loads((folder / "calendar.json").read_bytes())
    for core, row in enumerate(calendar["cores"]):
        for job in row:
            task = orders[str(job["task"])]
            assert job["block"] not in task
            task[job["block"]] = core
    for task in doc["tasks"]:
        (k,) = (k for k in task["kernel_ids"] if k >= 0)
        tid = str(task["task_id"])
        if k == 130:
            projected.append(tid)
        else:
            k = 17 if k == 137 else k
            assert k not in ids
            ids[k] = tid
    required = [
        (201, 229),
        (201, 1),
        (1, 14),
        (14, 226),
        (226, 17),
        (17, 216),
        (229, 18),
        (18, 20),
        (20, 221),
        (216, 134),
        (221, 134),
        (134, 26),
        (26, 101),
        (101, 234),
        (234, 238),
        (238, 244),
    ]
    if layer in (2, 14, 20, 24):
        assert len(projected) == 2
        (ids["qb"],) = (t for t in projected if (ids[226], t) in edges)
        (ids["post"],) = (t for t in projected if (t, ids[138]) in edges)
        assert ids["qb"] != ids["post"]
        assert_index_dependencies(ids, doc["edges"])
        # Managed graphs may merge TensorMap inputs into completion waits.
        if not calendar.get("bindings"):
            for producer in (131, "qb"):
                assert any(
                    str(e["pred"]) == ids[producer] and str(e["succ"]) == ids["post"] and e["source"] == "tensormap"
                    for e in doc["edges"]
                ), f"missing fixed Indexer Post view from {producer}"
        required.extend([(201, 131), (226, "qb"), ("post", 138), (138, 134)])
    if layer == 20:
        required.extend([(201, 60), (60, 134)])
        required.extend([(60, 132), (132, 138)])
    if layer in (2, 14):
        required.extend([(201, 61), (61, 134), (61, 132), (132, 138)])
    if 104 in expected:
        required.append((104, 201))
    if 136 in expected:
        required.append((244, 136))
    assert set(ids) == expected.keys(), (set(ids), expected.keys())
    assert set(ids.values()) == set(orders) if standalone else set(ids.values()) <= set(orders)
    assert len(ids) == len(doc["tasks"])
    for a, b in required:
        assert (ids[a], ids[b]) in edges, (a, b)
    for kernel, tid in ids.items():
        row = orders[tid]
        placement = expected[kernel]
        assert row == dict(enumerate(placement)), (kernel, row, placement)
    assert {str(task["task_id"]): task["block_num"] for task in doc["tasks"]} == {
        tid: len(expected[kernel]) for kernel, tid in ids.items()
    }
    return {tid: (kernel, expected[kernel]) for kernel, tid in ids.items()}


def _check_paged_attention(rounds, devices, cores):
    (device,) = devices
    flat = tuple(chain.from_iterable(cores))
    publications = 0
    reductions = Counter()
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        members = {endpoint(a) for a in barrier["arrivals"].values()}
        group_id = sample["group_id"]
        if group_id == 2:
            assert members == _members(devices, flat)
            publications += 1
        elif 32 <= group_id < 48:
            head = group_id - 32
            assert members == _members((device,), flat[5 * head : 5 * head + 5])
            reductions[device, head] += 1
    assert publications == 1
    assert reductions == Counter({(device, head): 19 for head in range(16)})


def _check_dispatch(binding, layer, path, expected):
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    if not folders and (path / "calendar.json").is_file():
        folders = [path]
    (folder,) = folders
    (device,) = binding.device_ids
    tasks = _paged_graph(layer, folder, expected)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return None
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1 and kernels and rounds, issues
    actual = Counter()
    records = defaultdict(list)
    for begin, end in kernels.values():
        assert begin["device_id"] == device
        task, cores = tasks[str(begin["task_id"])]
        assert cores[begin["block_idx"]] == begin["core_id"]
        assert endpoint(begin) == endpoint(end)
        actual[task, begin["core_id"], begin["pe_id"]] += 1
        records[task].append((begin, end))
    assert actual == Counter((task, core, pe) for task, cores in tasks.values() for core in cores for pe in range(4))
    # L2 checks its own groups and publication delay in test_l2_c2_full._check_dispatch.
    for barrier in rounds:
        assert barrier["complete"]
        arrivals = barrier["arrivals"]
        labels = {tasks[str(event["task_id"])][0] for event in arrivals.values()}
        assert len(labels) == 1
        for rank, arrival in arrivals.items():
            release = barrier["releases"][rank]
            assert endpoint(arrival) == endpoint(release) and arrival["task_id"] == release["task_id"]
    if 136 in records:
        ffn_group = 4
        ffn_rounds = [
            barrier
            for barrier in rounds
            if barrier["arrivals"][0]["kind"] == "group"
            and barrier["arrivals"][0]["group_id"] == ffn_group
            and tasks[str(barrier["arrivals"][0]["task_id"])][0] == 244
        ]
        first_combine = min(begin["monotonic_ns"] for begin, _ in records[136])
        _check_packed_down(
            ffn_rounds,
            binding.device_ids,
            keep_down_shards=True,
            first_combine=first_combine,
            cores=expected[244],
        )
    if 138 in records:
        _ordered([(task, _bounds(records[task])) for task in (138, 134, 26)])
    return _bounds(kernels.values())


def check_chain(binding, submission=None):  # noqa: PLR0912 -- whole-chain submission audit.
    """Join the shared single-Device submission to the combined DAG and optional PE records."""
    assert len(binding.runs) == 1
    expected_dense = [(0, physical_core_id(interleaved_owner(r))) for r in range(80)]
    for layer in binding.layers.values():
        for name in ("x", "pre_mix"):
            assert [(ep.child, ep.core) for ep in layer.outputs[name]] == expected_dense
    path = Path(binding.actual_prefix)
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    if not folders and (path / "calendar.json").is_file():
        folders = [path]
    (folder,) = folders
    (device,) = binding.device_ids
    identities = {}
    identity_file = folder / "dispatch_identity.json"
    if identity_file.is_file():
        info = json.loads(identity_file.read_bytes())
        identities[device] = info
        if submission is not None:
            for key, value in submission.items():
                if value is not None and key in info:
                    assert info[key] == value, (key, info[key], value)
    doc = json.loads((folder / "deps.json").read_bytes())
    graphs = resident_layer_graphs(doc)
    tasks = {}
    expected_by_layer = {}
    for number, graph in graphs.items():
        expected = _host_orders(binding.layers[number], number, True)
        expected_by_layer[number] = expected
        for tid, (kernel, cores) in _paged_graph(number, folder, expected, doc=graph).items():
            tasks[tid] = ((number, kernel), cores)
    assert len(tasks) == len(doc["tasks"])
    report = dict(identities=identities, layer_gaps_ns=None)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return report
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 1 and kernels and rounds, issues
    actual = Counter()
    boundaries = defaultdict(list)
    for begin, end in kernels.values():
        assert begin["device_id"] == device
        role, cores = tasks[str(begin["task_id"])]
        assert cores[begin["block_idx"]] == begin["core_id"]
        assert endpoint(begin) == endpoint(end)
        actual[role, begin["core_id"], begin["pe_id"]] += 1
        if role[1] in (136, 201):
            boundaries[role].append((begin, end))
    assert actual == Counter((role, core, pe) for role, cores in tasks.values() for core in cores for pe in range(4))
    group_rounds = defaultdict(list)
    for barrier in rounds:
        assert barrier["complete"]
        participants = barrier["arrivals"].values()
        roles = {tasks[str(a["task_id"])][0] for a in participants}
        assert len(roles) == 1
        (role,) = roles
        if next(iter(participants))["kind"] == "group":
            group_rounds[role].append(barrier)
    for number, layer in binding.layers.items():
        _check_paged_attention(group_rounds[number, 134], binding.device_ids, (expected_by_layer[number][134],))
        _check_packed_down(
            group_rounds[number, 244],
            binding.device_ids,
            keep_down_shards=True,
            first_combine=_bounds(boundaries[number, 136])[0],
            cores=expected_by_layer[number][244],
        )
    gaps = {}
    for source, target in ((20, 24), (24, 25)):
        _, end = _bounds(boundaries[source, 136])
        begin, _ = _bounds(boundaries[target, 201])
        assert end <= begin, (source, target)
        gaps[f"{source}->{target}"] = begin - end
    report["layer_gaps_ns"] = {device: gaps}
    return report


def check_layer(binding, layer, *, combine=False, replay=None):
    sync = os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
    if sync:
        assert binding.capture_prefix, "sync capture requires a layer trace prefix"
    if binding.capture_prefix:
        assert len(binding.runs) == (2 if replay is not None else 1)
        expected = _host_orders(binding, layer, combine)
        path = Path(binding.capture_prefix + "-layer")
        original = _check_dispatch(binding, layer, path, expected)
        if replay is not None:
            later = _check_dispatch(binding, layer, replay, expected)
            if original is not None:
                _ordered(((path, original), (replay, later)))
    if combine:
        x, pre_mix = (binding.outputs[name] for name in ("x", "pre_mix"))
        assert len({ep.core for ep in x}) == len(x) == len(pre_mix) == 80
        assert [(ep.child, ep.core) for ep in x] == [(ep.child, ep.core) for ep in pre_mix]
    return sync


def track_transfers(**bindings):
    return {
        name: [
            dict(child=e.child, core=e.core, device=e.device_id, address=e.address.base, bytes=e.nbytes)
            for e in endpoints
        ]
        for name, endpoints in bindings.items()
    }


def trace_handoff(traces, label, endpoints, producer, consumer):
    """Record a required-written edge for each original logical owner."""
    for owner, target in endpoints.items():
        traces.append(
            dict(
                name=f"{label}-{owner}",
                owner=owner,
                address=target.address.base,
                bytes=target.nbytes,
                child=target.child,
                core=target.core,
                device_id=target.device_id,
                producer=producer,
                consumer=consumer,
                require_written=True,
            )
        )
