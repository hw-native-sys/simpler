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
from collections import defaultdict
from pathlib import Path

from simpler_setup.tools.wse.barrier_records import associate, dispatch, endpoint, kernel_key, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files


def _slot(row):
    return row["owner_instance_id"], row["run_id"], row["task_slot"]


def check_expected_epochs(headers, rounds, expected, calls):
    """Use dispatch headers as the inventory, including slots with no recorded barriers."""
    observed = {_slot(header): [] for header in headers}
    assert len(observed) == calls, "missing or unexpected operator dispatch"
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] == "group" and first["group_id"] == 7 and first["group_device_count"] > 1:
            observed[_slot(first)].append((first["task_id"], first["epoch"]))
    for slot, events in observed.items():
        epochs = [epoch for _, epoch in sorted(events)]
        assert epochs == list(range(1, expected + 1)), (slot, "unexpected domain fence epochs", epochs, expected)


def check_operator_trace(path, digest, expected, calls):
    folders = [
        file.parent
        for file in dispatch_files(path, "dispatch_identity.json")
        if json.loads(file.read_bytes())["callable_digest"] == digest
    ]
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and kernels, (path, issues)
    check_expected_epochs(headers.values(), rounds, expected, calls)
    check_domain_fences(kernels, rounds)


def check_domain_fences(kernels, rounds):
    """Compare local TaskIds only within their own dispatch. K can skip three children."""
    local = defaultdict(list)
    for begin, end in kernels.values():
        local[dispatch(begin)].append((begin["task_id"], begin["monotonic_ns"], end["monotonic_ns"]))
    epochs = defaultdict(list)
    for barrier in rounds:
        first = barrier["arrivals"][0]
        if first["kind"] != "group" or first["group_id"] != 7 or first["group_device_count"] == 1:
            continue
        assert barrier["complete"] and len(barrier["arrivals"]) == first["group_size"]
        epochs[barrier["key"][:-1]].append(first["epoch"])
        for member in barrier["arrivals"].values():
            assert (member["core_id"], member["pe_id"], member["block_idx"]) == (0, 0, 0)
            begin, end = kernels[kernel_key(member)]
            for task, start, finish in local[dispatch(member)]:
                if task < member["task_id"]:
                    assert finish <= begin["monotonic_ns"], "representative overtook a local producer"
                elif task > member["task_id"]:
                    assert start >= end["monotonic_ns"], "consumer started before local fence returned"
    for sequence in epochs.values():
        assert sorted(sequence) == list(range(1, len(sequence) + 1))


def _groups(path, *, entry=None):
    folders = [
        file.parent
        for file in dispatch_files(path, "dispatch_identity.json")
        if entry is None or json.loads(file.read_bytes())["callable_digest"] == entry.digest.hex()
    ]
    assert folders, f"no matching dispatches at {path}"
    rows, headers, issues = read_records(
        path, folders=folders, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID")
    )
    kernels, rounds = associate(rows, issues)
    assert not issues and kernels, (path, issues)
    check_domain_fences(kernels, rounds)
    assert len({header["owner_instance_id"] for header in headers.values()}) == 1
    groups = defaultdict(list)
    for begin, end in kernels.values():
        groups[begin["run_id"], begin["task_slot"], begin["task_id"]].append((begin, end))
    return groups


def _members(devices, cores):
    return {(device, core, pe) for device in devices for core in cores for pe in range(4)}


def _covers(group, expected):
    return {endpoint(begin) for begin, _ in group} == expected and {
        (begin["group_size"], begin["group_index"]) for begin, _ in group
    } == {(4, child) for child in range(4)}


def _bounds(records):
    return min(start["monotonic_ns"] for start, _ in records), max(end["monotonic_ns"] for _, end in records)


def _ordered(stages):
    previous = None
    for name, (begin, end) in stages:
        if previous is not None:
            assert previous[1] <= begin, f"{name} began before all {previous[0]} PEs returned"
        previous = name, end


def _stage(path, expected, *, terminal=False):
    groups = _groups(path)
    candidates = [groups[max(groups)]] if terminal else groups.values()
    assert any(_covers(group, expected) for group in candidates), f"incomplete producer or consumer at {path}"
    return path.name, _bounds([pair for group in groups.values() for pair in group])


def check_compressor(path, entry, devices, placement, *, batches, collect):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    expected = {(devices[child], core, pe) for child, core in placement for pe in range(4)}
    groups = _groups(path, entry=entry)
    runs = defaultdict(list)
    # The L3 ring allocates monotonic slots within each run. Execution order
    # comes from the paired kernel events, independent of slot allocation.
    for (run, slot, _task), group in sorted(groups.items()):
        assert _covers(group, expected) and len(group) == len(expected), (run, slot)
        runs[run].append(((run, slot), _bounds(group)))
    assert len(runs) == batches
    for phases in runs.values():
        assert len(phases) == (4 if collect else 3)
    _ordered([stage for phases in runs.values() for stage in phases])


def _sequence(path, devices, phases):
    """Match ordered full cohorts while allowing parallel publication batches between them."""
    groups = _groups(path)
    remaining = iter(sorted(groups.items()))
    matched = []
    for name, expected in phases:
        for _, group in remaining:
            # K runs on child 0. Other children may already be waiting on the
            # next single-PE domain fence with the same local task ID.
            if name == "K pipeline":
                group = [pair for pair in group if pair[0]["group_index"] == 0]
            cohort = (
                _covers(group, expected)
                if len({d for d, _, _ in expected}) == 4
                else {endpoint(begin) for begin, _ in group} == expected
                and all(begin["group_size"] in (1, 4) and begin["group_index"] == 0 for begin, _ in group)
            )
            if cohort and len(group) == len(expected):
                matched.append((name, _bounds(group)))
                break
        else:
            raise AssertionError(f"{path} missing {name} on {devices}")
    _ordered(matched)
    return path.name, _bounds([pair for group in groups.values() for pair in group])


def check_projection(path, devices, *, resident=False, with_k=False, li=False, scan=False, retrieve=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return None
    full = _members(devices, range(20 if li else 30))
    dense = _members(devices, range(20))
    phases = []
    if li and resident:
        phases.extend((("QA", dense), ("bound input fixture", dense)))
    phases.extend((name, full) for name in ("QR delivery", "Q projection", "RoPE gather", "Q encoding"))
    if resident:
        phases.append(("normalized-X delivery", full))
    phases.extend((name, dense) for name in ("weights projection", "weights reduction", "weights postprocess"))
    if with_k:
        if resident:
            phases.append(("latent delivery", full))
        phases.append(("K pipeline", _members(devices[:1], range(8))))
    if scan:
        phases.append(("scan weights", full))
    if retrieve:
        phases.append(("scan", full))
    return _sequence(path, devices, phases)


def _key(path, devices, compressed):
    phases = [("latent delivery", _members(devices, range(30)))] if compressed else []
    phases.append(("K pipeline", _members(devices[:1], range(8))))
    return _sequence(path, devices, phases)


def check_cache_writeback(path, devices, batches, *, compressed, scan=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1":
        return
    stages = []
    if compressed:
        stages.append(_stage(path / "compressor", _members(devices, range(20))))
    for batch in range(batches):
        root = path / f"batch_{batch}"
        stages.append(_key(root / "prepare", devices, compressed))
        stages.append(_stage(root / "read_latest", _members(devices, range(30))))
    if scan:
        stages.append(check_projection(path / "scan", devices, scan=True, retrieve=True))
    _ordered(stages)


def check_layer(binding, layer, *, combine=False):
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") != "1" or not binding.capture_prefix:
        return
    devices = binding.device_ids
    full = _members(devices, range(30))
    dense = _members(devices, range(20))
    attention = _members(devices, [core for core in range(30) if core % 3 != 2])

    def stage(name, members):
        return _stage(Path(f"{binding.capture_prefix}-{name}"), members, terminal=name in ("ffn", "combine"))

    if layer in (2, 14, 20, 24):
        projection = check_projection(
            Path(binding.capture_prefix + "-index_project"), devices, resident=True, with_k=layer == 20
        )
        delivery = stage("scan_inputs", full)
    if layer in (2, 14):
        _ordered(
            [
                stage("compressor", dense),
                projection,
                delivery,
                _key(Path(binding.capture_prefix + "-key"), devices, True),
                stage("retrieval", full),
                stage("selection_to_attention", attention),
                stage("attention", attention),
            ]
        )
    fetch_attention = (("fetch", attention), ("attention", attention))
    if layer == 20:
        _ordered(
            [
                stage("compressor", dense),
                projection,
                delivery,
                stage("retrieve", full),
                stage("gen_cand_pool", full),
                _sequence(Path(binding.capture_prefix + "-indexed_attention"), devices, fetch_attention),
            ]
        )
    if layer == 24:
        scan = _sequence(Path(binding.capture_prefix + "-reindex"), devices, (("scan", full), *fetch_attention))
        _ordered([projection, delivery, scan])
    if layer == 25:
        _sequence(Path(binding.capture_prefix + "-c1_reuse_fa"), devices, fetch_attention)
    if combine:
        _ordered([stage("ffn", full), stage("combine", dense)])
        for name in ("x", "pre_mix"):
            assert [(ep.child, ep.core) for ep in binding.outputs[name]] == [(r % 4, r // 4) for r in range(80)]
