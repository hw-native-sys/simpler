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
from itertools import chain
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files

from ...common.topology import CORES, interleaved_owner, physical_core_id
from ...operators.retrieval.kernels.orchestration import layout as scan_layout
from .graph_dependencies import assert_front_branch_independence, assert_index_dependencies, resident_layer_graphs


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


def check_projection(path, devices, *, binding, entry):
    from .indexer_checks import inspect_projection  # noqa: PLC0415

    return inspect_projection(path, devices, binding, entry)


def check_index_publication(kernels, rounds, roles, key, physical_cores):
    """Check the in-place writer and the first die-wide Scan rendezvous in one Run."""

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
    assert len(publication) == 1 and len(releases) == 2
    shared = publication[0]
    latest = max(end["monotonic_ns"] for begin, end in kernels.values() if role(begin) == 132)
    assert len(markers) == 5 and sum(shared <= marker <= latest for marker in markers) == 4, (
        "missing delayed K writer rendezvous"
    )
    assert latest <= min(releases), "Scan passed its entry barrier before K finished publishing"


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


def _attention_ext_cores(stages):
    attn_ext = []
    attn_plans = stages["attention"].get("plans")
    if attn_plans is not None:
        for key, plan in attn_plans.bindings.items():
            meta = plan.get("metadata", ())
            if meta and meta[0] and plan.get("query_core") is not None:
                attn_ext.append(plan["query_core"])
            if len(meta) > 6 and (meta[6] & 64) and plan.get("window_core") is not None:
                attn_ext.append(plan["window_core"])
            if plan.get("source") is not None and len(meta) > 6 and not (meta[6] & 128):
                attn_ext.append(plan["source"].core)
            elif attn_plans.source is not None:
                ep = attn_plans.source.endpoints.get(key, {})
                if "directory" in ep and len(meta) > 6 and not (meta[6] & 128):
                    attn_ext.append(ep["selection"].core)
    return attn_ext


def _combine_ext_cores(stages):
    ffn_stage = stages["ffn"]
    gate_stage = stages["gate"]
    hc_stage = stages["hc_ffn"]
    comb_ext = []
    for slot in range(4):
        key = f"{slot}_packed"
        for plan in ffn_stage["plans"]:
            if key in plan.offsets:
                comb_ext.append(plan.endpoint(key).core)
    for rank in (0, 30, 60):
        if "selected" in gate_stage["plans"][rank].offsets:
            comb_ext.append(gate_stage["plans"][rank].endpoint("selected").core)
    for name in ("post_z", "ffn_coeff"):
        for ep in hc_stage["outputs"].get(name, ()):
            comb_ext.append(ep.core)
    return comb_ext


def _host_orders(binding, layer, combine):
    """Return the planned physical Core of every Block in submission order."""
    stages = binding.stages
    front = stages["front"]
    dense = front["hc"]["cores"]
    dense_rank_order = tuple(core for rank in zip(*dense, strict=True) for core in rank)
    kv = front["qkv"]["kv_cores"]
    cache = front["cache"]
    qa = front["qa"]
    attn_cores = tuple(chain.from_iterable(stages["attention"]["cores"]))
    attn_ext = _attention_ext_cores(stages)
    wo_in_cores = tuple(stages["wo_input"]["cores"])
    wo_in_ext = [
        *(getattr(ep, "core", None) for ep in stages["wo_input"].get("rotation", ())),
        *(getattr(ep, "core", None) for ep in stages["wo_input"].get("attention", ())),
    ]
    wo_cores = tuple(core for _, core in stages["wo_projection"]["placement"])
    wo_ext = [ep.core for pair in stages["wo_projection"].get("sources", ()) for ep in pair if hasattr(ep, "core")]
    hc_cores = tuple(core for _, core in stages["hc_ffn"]["placement"])
    hc_ext = [v.core for views in stages["hc_ffn"].get("resident", {}).values() for v in views if hasattr(v, "core")]
    gate_owners = tuple(stages["gate"]["owners"])
    gate_ext = [ep.core for ep in stages["gate"].get("sources", ()) if hasattr(ep, "core")]
    orders = {
        201: dense_rank_order,
        229: front["physical_cores"],
        18: tuple(kv),
        20: tuple(chain.from_iterable(cache["cores"])),
        1: dense_rank_order,
        14: tuple(core for _, core in qa.sites()),
        226: tuple(chain.from_iterable(front["qr_cores"])),
        17: tuple(front["qkv"]["query_cores"]),
        216: front["physical_cores"],
        221: front["physical_cores"],
        134: (*attn_cores, *_external_senders(attn_cores, attn_ext)),
        26: (*wo_in_cores, *_external_senders(wo_in_cores, wo_in_ext)),
        101: (*wo_cores, *_external_senders(wo_cores, wo_ext)),
        234: (*hc_cores, *_external_senders(hc_cores, hc_ext)),
        238: (*gate_owners, *_external_senders(gate_owners, gate_ext)),
        244: tuple(stages["ffn"]["owners"]),
    }
    if "engram" in binding.bindings.records:
        orders[104] = tuple(row[local] for local in range(20) for row in dense)
    if layer in (2, 14, 20, 24):
        producer = binding.scan_producer if layer in (2, 14) else binding.indexed
        index = producer.index
        scan = stages["retrieval"] if layer in (2, 14) else producer.scan
        orders[131] = tuple(core for _, core in index.delivery.placement)
        orders["qb"] = tuple(payload.core for payload, _ in index.projection.inputs)
        posts = index.scan_inputs["scan_q"]
        receivers = tuple(posts[key].core for key in sorted(posts))
        senders = {*orders["qb"], index.delivery.weight.core}
        orders["post"] = (*receivers, *sorted(senders - set(receivers)))
        orders[138] = tuple(scan.frames[key].site[1] for key in sorted(scan.frames))
    if layer in (2, 14, 20):
        compressor = stages["compressor"] if layer in (2, 14) else binding.indexed.cache.compressor
        key = stages["key"] if layer in (2, 14) else binding.indexed.cache.key
        orders[60 if layer == 20 else 61] = tuple(core for _, core in compressor.placement)
        orders[132] = tuple(key.cores)
    if combine:
        comb_owners = tuple(stages["combine"].participants)
        orders[136] = (*comb_owners, *_external_senders(comb_owners, _combine_ext_cores(stages)))
    return orders


def _layer_groups(binding, orders):
    """Layer 2 Group memberships and rendezvous counts from the prepared roles."""
    stages, devices = binding.stages, binding.device_ids
    front = stages["front"]
    groups = {}

    def add(kernel, group, rounds, cores=None):
        if rounds:
            cores = orders[kernel] if cores is None else cores
            groups[kernel, group] = (_members(devices, cores), rounds)

    def scalar(name, i=0):
        return binding.bindings.records[name]["scalars"][i]

    hc, die, kv = front["group_ids"]
    add(201, hc, 1)
    add(1, hc, 1)
    add(229, die, 2)
    add(18, kv, 1)
    add(61, 3, 7)
    add(132, 0, 1)
    add(131, 3, 1)
    add(226, hc, 2)
    add(216, die, 3)
    add(221, die, 7)
    add(138, 24, 2, orders[138][:120])
    scan = stages["retrieval"]
    attention = stages["attention"]
    for token in range(8):
        flags = scan.frames[token, 0].flags
        rounds = 2 + 2 * bool(flags & scan_layout.GATHER) + 2 * bool(flags & scan_layout.RETURN)
        add(138, 8 + token, rounds, orders[138][15 * token : 15 * (token + 1)])
        roles = attention["plans"].roles[token // 2]
        paired = [orders[134][token * 10 + lane] for lane in range(10) if roles & (1 << (10 * (token % 2) + lane))]
        if paired:
            add(134, 16 + token, 2, paired)
    for head in range(16):
        add(134, 32 + head, 19, orders[134][5 * head : 5 * head + 5])
    add(134, 2, 1, orders[134][:80])
    packet_group = scalar("wo_input")
    if scalar("wo_input", 2):
        for panel in range(4):
            add(26, packet_group + panel, 1, orders[26][16 * panel : 16 * (panel + 1)])
    else:
        attn_ext_hop = any(
            getattr(ep, "core", None) not in set(stages["wo_input"]["cores"])
            for ep in stages["wo_input"].get("attention", ())
        )
        add(26, packet_group, 3 if attn_ext_hop else 1, orders[26][:64])
    add(101, scalar("wo"), 2 + 2 * stages["wo_projection"]["exchange"], orders[101][:80])
    add(234, scalar("hc_ffn"), 2, orders[234][:80])
    gate = stages["gate"]
    # Score inputs, partials and reduced logits are published in three scoring rounds.
    add(238, scalar("gate") & 7, 3, tuple(gate["owners"][rank] for rank in gate["scores"]))
    add(238, scalar("gate") >> 3, 12, orders[238][:120])
    add(244, scalar("ffn"), _ffn_group_round_count(stages["ffn"]["keep_down_shards"]), orders[244][:120])
    if 104 in orders:
        add(104, scalar("engram"), 3)
    if 136 in orders:
        add(136, scalar("combine"), 3, orders[136][:80])
    return groups


def _paged_graph(layer, folder, expected, doc=None):
    """Resolve real task IDs, including both K130 submissions, from each physical dispatch."""
    standalone = doc is None
    if standalone:
        doc = json.loads((folder / "deps.json").read_bytes())
        assert_front_branch_independence(folder / "deps.json")
    edges = {(str(e["pred"]), str(e["succ"])) for e in doc["edges"] if e["source"] == "explicit"}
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
        (ids["qb"],) = (t for t in projected if (t, ids[216]) in edges)
        (ids["post"],) = (t for t in projected if (ids[216], t) in edges)
        assert_index_dependencies(ids, doc["edges"])
        required.extend([(201, 131), (226, "qb"), (131, 216), ("qb", 216), ("post", 138), (138, 134)])
    if layer == 20:
        required.extend([(201, 60)])
        required.extend([(60, 132), (132, 138)])
    if layer in (2, 14):
        required.extend([(201, 61), (61, 132), (132, 138)])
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
    if layer in (2, 14) and binding.stages["key"].arguments.scalar(8):
        check_index_publication(
            kernels, rounds, tasks, binding.stages["key"], binding.stages["front"]["physical_cores"]
        )
    groups = _layer_groups(binding, expected) if layer in (2, 14) else None
    epochs = defaultdict(set)
    for barrier in rounds:
        assert barrier["complete"]
        arrivals = barrier["arrivals"]
        labels = {tasks[str(event["task_id"])][0] for event in arrivals.values()}
        assert len(labels) == 1
        if groups is not None and arrivals[0]["kind"] == "group":
            sample = arrivals[0]
            label = labels.pop(), sample["group_id"]
            assert label in groups, label
            assert {endpoint(event) for event in arrivals.values()} == groups[label][0], label
            assert sample["epoch"] not in epochs[label]
            epochs[label].add(sample["epoch"])
            for rank, arrival in arrivals.items():
                release = barrier["releases"][rank]
                assert endpoint(arrival) == endpoint(release) and arrival["task_id"] == release["task_id"]
    if groups is not None:
        assert epochs.keys() == groups.keys(), (epochs.keys(), groups.keys())
        for label, found in epochs.items():
            assert len(found) == groups[label][1] == max(found) - min(found) + 1, (label, found)
    if 136 in records:
        ffn_group = binding.bindings.records["ffn"]["scalars"][0]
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
            keep_down_shards=binding.stages["ffn"]["keep_down_shards"],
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
        _check_paged_attention(group_rounds[number, 134], binding.device_ids, layer.stages["attention"]["cores"])
        _check_packed_down(
            group_rounds[number, 244],
            binding.device_ids,
            keep_down_shards=layer.stages["ffn"]["keep_down_shards"],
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
