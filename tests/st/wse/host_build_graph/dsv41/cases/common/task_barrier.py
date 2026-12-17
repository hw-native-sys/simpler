# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Check actual DSv4.1 producer and consumer boundaries in native WSE recordings."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from .graph_dependencies import assert_front_branch_independence, assert_layer_graph, resident_layer_graphs


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _ffn_group_round_count(keep_down_shards):
    return 5 + int(keep_down_shards)


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def check_projection(path, devices, *, binding, entry):
    from .indexer_checks import inspect_projection  # noqa: PLC0415

    return inspect_projection(path, devices, binding, entry)


def check_index_publication(kernels, rounds, roles, key):
    """Check the in-place writer and the first die-wide Scan rendezvous in one Run."""

    def role(event):
        return roles[event["device_id"], str(event["task_id"])]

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
        if first["kind"] == "group" and role(first) == 138 and first["group_id"] == 4:
            assert {endpoint(e) for e in barrier["arrivals"].values()} == _members(key.device_ids, range(30))
            releases.append(min(e["monotonic_ns"] for e in barrier["releases"].values()))
    # K shares the records at its fourth Group round and retires all replica writes at its fifth.
    assert len(publication) == 5 and len(releases) == 2
    shared, retired = sorted(publication)[-2:]
    assert sum(shared <= marker <= retired for marker in markers) == 1, "missing delayed K writer rendezvous"
    latest = max(end["monotonic_ns"] for begin, end in kernels.values() if role(begin) == 132)
    assert latest <= min(releases), "Scan passed its entry barrier before K finished publishing"


def check_attention_groups(path, devices):
    """Each standalone K134 reduces four independent five-Block cohorts per Device."""
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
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
    assert observed == Counter({(d, h): 20 for d in devices for h in range(4)})


def _layer_orders(binding, child):
    stages = binding.stages
    front = stages["front"]
    dense = tuple(front["hc"]["cores"][child])
    kv = tuple(front["qkv"]["kv_cores"][child])
    query = tuple(front["qkv"]["query_cores"][child])
    full = tuple(range(30))
    post = binding.scan_producer.index.scan_inputs["scan_q"]
    orders = {
        **({104: dense} if "engram" in binding.bindings.records else {}),
        201: dense,
        229: kv,
        18: kv,
        20: kv[:8],
        61: dense,
        131: dense,
        1: dense,
        14: dense,
        226: front["qr_cores"][child],
        17: query,
        "qb": query,
        216: full,
        221: full,
        "post": [post[key].core for key in sorted(post) if post[key].child == child],
        138: binding.scan_audit["scan_rows"][child],
        134: binding.scan_audit["attention_rows"][child],
        26: stages["wo_input"]["cores"][child][:16],
        101: stages["wo_projection"]["cores"][child],
        234: stages["hc_ffn"]["cores"][child],
    }
    for k, name in ((238, "gate"), (244, "ffn")):
        orders[k] = [r % 30 for r in stages[name]["owners"] if r // 30 == child]
    if child == 0:
        orders[132] = stages["key"].cores
    return orders


def _layer_groups(binding, orders):
    devices = binding.device_ids
    expected = {}
    for child, device in enumerate(devices):
        if child == 0:
            expected[132, device, 0] = (_members((device,), orders[device][132]), 5)
        expected[26, device, 0] = (_members((device,), orders[device][26]), 1)
        for head in range(4):
            cores = orders[device][134][5 * head : 5 * head + 5]
            expected[134, device, head + 8] = (_members((device,), cores), 19)
        for index in range(2):
            token = 2 * child + index
            blocks = orders[device][138][15 * index : 15 * index + 15]
            n = binding.scan_audit["scan_rounds"][token]
            assert n >= 2
            expected[138, device, index] = (_members((device,), blocks), n)
            paired = binding.scan_audit["paired_cores"][token]
            if paired:
                expected[134, device, index] = (_members((device,), paired), 2)
    extra = 2 * bool(binding.stages["front"]["hc"]["mask"])
    exchange = 2 * bool(binding.stages["wo_projection"]["exchange"])
    ffn_rounds = _ffn_group_round_count(binding.stages["ffn"]["keep_down_shards"])
    for kernel, group, count in (
        *(((104, 3, 4),) if "engram" in binding.bindings.records else ()),
        (201, 3, 4 + extra),
        (229, 7, 2),
        (18, 7, 3),
        (61, 3, 4),
        (131, 3, 3),
        (1, 3, 3),
        (226, 3, 2),
        (216, 4, 2),
        (221, 4, 2),
        (138, 4, 2),
        (134, 2, 1),
        (101, 6, 2 + exchange),
        (234, 5, 2),
        (238, 5, 7),
        (238, 4, 5),
        (244, 4, ffn_rounds),
    ):
        members = {(d, k, pe) for d in devices for k in orders[d][kernel] for pe in range(4)}
        if kernel == 238 and group == 5:
            gate = binding.stages["gate"]
            selected = [gate["owners"][rank] for rank in gate["scores"]]
            members = {(devices[x // 30], x % 30, pe) for x in selected for pe in range(4)}
            assert members == expected[234, None, 5][0]
        expected[kernel, None, group] = members, count
    return expected


def _layer(binding, path):
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    devices = binding.device_ids
    assert len(folders) == 4
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and len(headers) == 4, issues
    assert len({(h["owner_instance_id"], h["run_id"], h["task_slot"]) for h in headers.values()}) == 1
    tasks, lookup, orders = {}, {}, {}
    for folder in folders:
        device = json.loads((folder / "wse_sram.json").read_bytes())["device_id"]
        assert device in devices and device not in tasks
        child = devices.index(device)
        orders[device] = _layer_orders(binding, child)
        assert_front_branch_independence(folder / "deps.json")
        tasks[device] = assert_layer_graph(
            json.loads((folder / "deps.json").read_bytes()), child, len(orders[device]["post"]), orders=orders[device]
        )
        assert orders[device].keys() == tasks[device].keys()
        lookup.update({(device, task): role for role, task in tasks[device].items()})
    actual = defaultdict(list)
    for begin, end in kernels.values():
        d = begin["device_id"]
        assert begin["group_size"] == 4 and begin["group_index"] == devices.index(d)
        actual[d, str(begin["task_id"])].append((begin, end))
    assert len(actual) == 85 + 4 * int("engram" in binding.bindings.records) and set(actual) == set(lookup)
    for (d, task), events in actual.items():
        role = lookup[d, task]
        order = orders[d][role]
        assert len(events) == 4 * len(order)
        assert {(r["block_idx"], endpoint(r)) for r, _ in events} == {
            (i, (d, core, pe)) for i, core in enumerate(order) for pe in range(4)
        }, (d, role)
    for d in devices:
        _ordered([(kernel, _bounds(actual[d, tasks[d][kernel]])) for kernel in (138, 134, 26)])
    if binding.stages["key"].arguments.scalar(8):
        check_index_publication(kernels, rounds, lookup, binding.stages["key"])
    expected = _layer_groups(binding, orders)
    observed = defaultdict(set)
    evidence = []
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        assert barrier["complete"]
        if sample["kind"] != "group":
            continue
        group = sample["group_id"]
        d = sample["device_id"]
        kernel = lookup[d, str(sample["task_id"])]
        key = kernel, d if sample["group_device_count"] == 1 else None, group
        assert key in expected and sample["epoch"] not in observed[key], key
        assert {endpoint(event) for event in barrier["arrivals"].values()} == expected[key][0], key
        for rank, event in barrier["arrivals"].items():
            assert str(event["task_id"]) == tasks[event["device_id"]][kernel]
            release = barrier["releases"][rank]
            assert endpoint(event) == endpoint(release) and event["task_id"] == release["task_id"]
        record = dict(
            kernel=kernel,
            group=group,
            device=key[1],
            generation=sample["group_generation"],
            epoch=sample["epoch"],
            arrivals=len(barrier["arrivals"]),
            releases=len(barrier["releases"]),
        )
        evidence.append(record)
        observed[key].add(sample["epoch"])
    assert observed.keys() == expected.keys(), set(observed) ^ set(expected)
    for key, epochs in observed.items():
        assert len(epochs) == expected[key][1] and max(epochs) - min(epochs) + 1 == len(epochs), (key, epochs)
    selection_publication = []
    for child, device in enumerate(devices):
        for index in range(2):
            token = 2 * child + index
            rounds = binding.scan_audit["scan_rounds"][token]
            records = sorted(
                (row for row in evidence if row["kernel"] == 138 and row["device"] == device and row["group"] == index),
                key=lambda row: row["epoch"],
            )
            assert rounds >= 2 and len(records) == rounds
            for record in records[-2:]:
                assert record["arrivals"] == 60 and record["releases"] == 60
                selection_publication.append(dict(record, token=token))
    report = dict(tasks=tasks, groups=evidence, dispatches=list(headers.values()))
    report["selection_publication"] = selection_publication
    (path / "checked_groups.json").write_text(json.dumps(report, indent=2) + "\n")
    return path.name, _bounds(kernels.values())


def _paged_graph(binding, layer, doc, child, combine):
    """Resolve real task IDs, including both K130 submissions, from each physical dispatch."""
    edges = {(str(e["pred"]), str(e["succ"])) for e in doc["edges"] if e["source"] == "explicit"}
    ids, projected = {}, []
    stages = binding.stages
    core = stages["front"]["hc"]["cores"][child]
    q = stages["front"]["qkv"]
    kv = q["kv_cores"][child]
    query = q["query_cores"][child]
    orders = {
        201: core,
        229: kv,
        1: core,
        14: core,
        18: kv,
        20: kv[:8],
        17: query,
        226: stages["front"]["qr_cores"][child],
        216: range(30),
        221: range(30),
        134: stages["attention"]["cores"][child],
        26: stages["wo_input"]["cores"][child][:16],
        101: stages["wo_projection"]["cores"][child],
        234: stages["hc_ffn"]["cores"][child],
    }
    for k, name in ((238, "gate"), (244, "ffn")):
        orders[k] = [r % 30 for r in stages[name]["owners"] if r // 30 == child]
    if layer in (20, 24):
        scan = binding.indexed.scan
        post = binding.indexed.index.scan_inputs["scan_q"]
        orders.update(
            {
                "qb": query,
                "post": [post[k].core for k in sorted(post) if post[k].child == child],
                131: core,
                138: [ep.core for ep in scan.arenas.values() if ep.child == child],
            }
        )
    if layer == 20:
        orders[60] = core
        if not child:
            orders[132] = stages["key"].cores
    if combine:
        orders[136] = range(20)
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
    if layer in (20, 24):
        assert len(projected) == 2
        (ids["qb"],) = (t for t in projected if (t, ids[216]) in edges)
        (ids["post"],) = (t for t in projected if (ids[216], t) in edges)
        required.extend([(201, 131), (226, "qb"), (131, 216), ("qb", 216), ("post", 138), (138, 134)])
    if layer == 20:
        required.extend([(201, 60)])
        if not child:
            required.extend([(60, 132), (132, 138)])
        else:
            required.append((60, 138))
    if combine:
        required.append((244, 136))
    assert ids.keys() == orders.keys() and len(ids) == len(doc["tasks"])
    for a, b in required:
        assert (ids[a], ids[b]) in edges, (a, b)
    for task in doc["tasks"]:
        (k,) = (r for r, tid in ids.items() if tid == str(task["task_id"]))
        assert task["block_num"] == len(orders[k]) == len(set(orders[k])), k
    return {tid: ((layer, k), orders[k]) for k, tid in ids.items()}


def _check_paged_attention(rounds, devices, cores):
    publications = 0
    reductions = Counter()
    for barrier in rounds:
        sample = barrier["arrivals"][0]
        members = {endpoint(a) for a in barrier["arrivals"].values()}
        if sample["group_device_count"] > 1:
            assert sample["group_id"] == 2
            assert members == {(d, c, pe) for child, d in enumerate(devices) for c in cores[child] for pe in range(4)}
            publications += 1
        elif sample["group_id"] >= 8:
            device = sample["device_id"]
            head = sample["group_id"] - 8
            local = cores[devices.index(device)]
            assert members == _members((device,), local[5 * head : 5 * head + 5])
            reductions[device, head] += 1
    assert publications == 1
    assert reductions == Counter({(d, h): 19 for d in devices for h in range(4)})


def _check_packed_down(rounds, devices, *, keep_down_shards, first_combine):
    assert keep_down_shards, "Combine requires K244 keep_down_shards"
    expected = _ffn_group_round_count(keep_down_shards)
    assert len(rounds) == expected, f"K244 expected {expected} complete Group rounds, got {len(rounds)}"
    ordered = sorted(rounds, key=lambda barrier: barrier["last"]["epoch"])
    members = _members(devices, range(30))
    for epoch, barrier in enumerate(ordered, start=ordered[0]["last"]["epoch"]):
        assert barrier["last"]["epoch"] == epoch, "K244 Group epochs must be consecutive"
        assert {endpoint(event) for event in barrier["arrivals"].values()} == members, "K244 Group membership"
    assert ordered[-1]["last"]["monotonic_ns"] <= first_combine, "Combine started before packed Down was ready"


def _paged_dispatches(binding, path, layers, *, combine, submission=None):
    folders = [p.parent for p in dispatch_files(path, "dispatch_identity.json")]
    assert len(folders) == 4 and len(binding.runs) == 1
    devices = binding.device_ids
    tasks = {}
    identities = {}
    calls = set()
    for folder in folders:
        dev = json.loads((folder / "wse_sram.json").read_bytes())["device_id"]
        info = json.loads((folder / "dispatch_identity.json").read_bytes())
        identities[dev] = info
        calls.add((info["owner_instance_id"], info["run_id"], info["task_slot"]))
        child = devices.index(dev)
        assert info["group_size"] == 4 and info["chip_rank"] == info["group_index"] == child
        assert dev not in tasks
        doc = json.loads((folder / "deps.json").read_bytes())
        if submission is None:
            assert_front_branch_independence(folder / "deps.json")
            (number,) = layers
            graphs = {number: doc}
        else:
            assert all(info[key] == value for key, value in submission.items())
            graphs = resident_layer_graphs(doc)
        tasks[dev] = {}
        for number, graph in graphs.items():
            tasks[dev].update(_paged_graph(layers[number], number, graph, child, combine))
        assert len(tasks[dev]) == len(doc["tasks"])
    assert len(calls) == 1 and set(tasks) == set(devices)
    report = dict(identities=identities, layer_gaps_ns=None)
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return report
    rows, _, issues = read_records(path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    kernels, rounds = associate(rows, issues)
    assert not issues and kernels and rounds
    actual = Counter()
    boundaries = defaultdict(list)
    for begin, end in kernels.values():
        d = begin["device_id"]
        k, cores = tasks[d][str(begin["task_id"])]
        assert cores[begin["block_idx"]] == begin["core_id"]
        assert endpoint(begin) == endpoint(end)
        actual[d, k, begin["core_id"], begin["pe_id"]] += 1
        if k[1] in (136, 201):
            boundaries[d, k].append((begin, end))
    assert actual == Counter(
        (d, k, c, pe) for d in tasks for k, cores in tasks[d].values() for c in cores for pe in range(4)
    )
    group_rounds = defaultdict(list)
    for barrier in rounds:
        assert barrier["complete"]
        participants = barrier["arrivals"].values()
        roles = {tasks[a["device_id"]][str(a["task_id"])][0] for a in participants}
        assert len(roles) == 1
        (role,) = roles
        if next(iter(participants))["kind"] == "group":
            group_rounds[role].append(barrier)
    for number, layer in layers.items():
        _check_paged_attention(group_rounds[number, 134], devices, layer.stages["attention"]["cores"])
        if combine:
            _check_packed_down(
                group_rounds[number, 244],
                devices,
                keep_down_shards=layer.stages["ffn"]["keep_down_shards"],
                first_combine=min(_bounds(boundaries[d, (number, 136)])[0] for d in devices),
            )
    if submission is not None:
        gaps = {}
        for device in devices:
            gaps[device] = {}
            for source, target in ((20, 24), (24, 25)):
                _, end = _bounds(boundaries[device, (source, 136)])
                begin, _ = _bounds(boundaries[device, (target, 201)])
                assert end <= begin, (device, source, target)
                gaps[device][f"{source}->{target}"] = begin - end
        report["layer_gaps_ns"] = gaps
    return report


def check_chain(binding, submission):
    """Join the shared Host submission to each Device DAG and its optional PE records."""
    for layer in binding.layers.values():
        for name in ("x", "pre_mix"):
            assert [(ep.child, ep.core) for ep in layer.outputs[name]] == [(r % 4, r // 4) for r in range(80)]
    return _paged_dispatches(binding, Path(binding.actual_prefix), binding.layers, combine=True, submission=submission)


def check_layer(binding, layer, *, replay=None):
    if layer in (2, 14):
        if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
            return False
        assert binding.capture_prefix, "sync capture requires a layer trace prefix"
        spans = [_layer(binding, Path(binding.capture_prefix + "-layer"))]
        if replay is not None:
            spans.append(_layer(binding, replay))
        _ordered(spans)
    elif binding.capture_prefix:
        _paged_dispatches(binding, Path(binding.capture_prefix + "-layer"), {layer: binding}, combine=False)
    else:
        assert os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1", "sync capture requires a layer trace prefix"
    return os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1"
