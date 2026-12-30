# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Inspect the submitted cache graph, live prefix views, replica addresses and synchronization."""

import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from simpler.task_interface import TensorArgType

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import (
    check_index_publication,
    track_transfers,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.extra_tests.dispatch_counts import (
    capture_counts,
    host_counts,
    single_dispatch,
)


def _validate_targets(plan, probe, blocks, scope):
    index = plan.cache.index
    for field in ("split_k", "split_s", "combined_k"):
        assert index[field]["owners"] == blocks
        for block in blocks:
            e = index[field]["endpoints"][block]
            assert (e.child, e.core) == (0, physical_core_id(scope[block]))
            assert e.address == index[field]["addresses"][block]
            assert e.device_id == plan.cache.devices[e.child]
    for n, target in enumerate(probe.targets):
        pos = probe.start + n
        slot = 128 * int(index["split_table"][pos // 128]) + pos % 128
        other = 128 * int(index["combined_table"][pos // 128]) + pos % 128
        group, lane = divmod(other, 8)
        expected = []
        for block in blocks:
            combined = index["combined_k"]["endpoints"][block]
            expected.extend(
                (
                    index["split_k"]["endpoints"][block].slice(64 * slot, 64),
                    index["split_s"]["endpoints"][block].slice(4 * slot, 4),
                    combined.slice(544 * group + 64 * lane, 64),
                    combined.slice(544 * group + 512 + 4 * lane, 4),
                )
            )
        assert target == tuple(expected), "cache row does not match the independent page maps"


def _check_probe(plan, stage, probe, batch):
    """Map all three replica columns at their submitted position, including the observer's local copy."""
    root = plan.tasks[0]
    replicas = plan.cache.index["split_k"]["owner_placement"]
    layout = root.scalar(4)
    records = stage.outputs["records"]
    assert not any(image.readers for image in plan.images)
    assert stage.arguments.scalar(6) == int(bool(stage.targets))
    if plan.scan is not None:
        assert bool(stage.targets) == (set(replicas.values()) == {(0, i) for i in range(8)})
    if stage.targets:
        assert not probe.writers and stage.targets == probe.targets
    else:
        assert set(probe.writers) == set(replicas.values())
        assert all(ep == records for ep in probe.writers.values())
    for i in range(8):
        core = (layout >> (8 * i)) & 255
        owner = next(r for r, site in replicas.items() if site == (0, core))
        for j, name in enumerate(("split_k", "split_s", "combined_k")):
            slot = 3 * i + j
            assert root.tag(slot) == TensorArgType.INOUT
            assert root.tensor(slot) == plan.cache.index[name]["tensors"][owner]
        if stage.targets and core != records.core:
            replica = stage.fields[i, "records"]
            assert replica.core == core and replica.nbytes == records.nbytes
            assert (
                read(plan.batch.worker, replica, "u1", (replica.nbytes,)).tobytes()
                == read(plan.batch.worker, records, "u1", (records.nbytes,)).tobytes()
            )
    (task,) = probe.arguments
    assert task.scalar(0) == (0 if stage.targets else stage.rows)
    assert task.scalar(1) == probe.start % 128
    assert task.scalar(4) == probe.result.core and task.scalar(5) == records.core
    assert task.scalar(6) == sum(e.core << (8 * i) for i, e in enumerate(probe.targets[-1][::4]))
    assert task.tensor_count() == 121 and task.scalar_count() == 7 + len(probe.writers)
    return sum(core != records.core for _, core in replicas.values())


def _handoff(plan, stage, batch):
    worker, devices = plan.batch.worker, plan.cache.devices
    begin = 24 + (plan.compressor.arguments.tensor_count() if plan.compressor else 0) + 145 * batch
    fields = stage.outputs["input_k64"]
    observations = []
    for rank, ep in enumerate(fields):
        assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (0, stage.cores[rank], devices[0], 16384)
        tensor = plan.tasks[0].tensor(begin + 3 * rank + 1)
        assert tensor == stage.arguments.tensor(3 * rank + 1)
        assert tensor.buffer.identity == ep.address.identity
        assert tuple(tensor.shapes) == (128, 64) and tuple(tensor.strides) == (64, 1)
        assert tensor.byte_offset == ep.tensor().byte_offset
        if stage.prefix:
            target = stage.prefix[rank]
            assert target.nbytes == 128 * stage.rows
            assert target.address.identity == tensor.buffer.identity and target.address.base == ep.address.base
            comp = plan.compressor
            name = f"k_prefix{batch}" if stage.rows == 8 else ("latent", "following")[batch]
            source = comp.fields[rank, name]
            assert source.address.base == target.base and source.address.identity == target.address.identity
            assert not read(worker, ep, "<u2", (128, 64))[stage.rows :].any()
            observations.append([rank, source.device_id, source.core, source.address.base, source.nbytes])
    return observations


def records(plan, scope, blocks, probe_owner):
    devices = plan.cache.devices
    replicas = [scope[i] for i in blocks]
    fields = {
        name: tuple(plan.cache.index[name]["endpoints"][i] for i in blocks)
        for name in ("split_k", "split_s", "combined_k")
    }
    observations = []
    for batch, (stage, probe) in enumerate(zip(plan.keys, plan.probes, strict=True)):
        _validate_targets(plan, probe, blocks, scope)
        record_tables = _check_probe(plan, stage, probe, batch)
        sources = _handoff(plan, stage, batch)
        ep = probe.result
        child, core = (0, physical_core_id(scope[probe_owner]))
        assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (child, core, devices[child], 1088)
        origin = stage.outputs["records"]
        assert origin.core == stage.cores[stage.members.index(stage.owner)]
        assert origin.nbytes == 68 * stage.rows
        remote = [o for o, e in zip(replicas, fields["split_k"], strict=True) if e.core != origin.core]
        observations.append(
            dict(
                batch=batch,
                start=probe.start,
                k_members=stage.members,
                k_owner=stage.owner,
                prefixes=sources,
                placement=stage.placement,
                replicas=replicas,
                probe=dict(owner=scope[probe_owner], device=ep.device_id, core=ep.core),
                traffic=track_transfers(records=(origin,), **fields),
                writeback=dict(
                    kernel=132 if stage.targets else 62,
                    remote_replicas=remote,
                    destination_segments=sum(len(t) for t in probe.targets),
                    destination_bytes=sum(e.nbytes for t in probe.targets for e in t),
                    probe_reads=len(probe.targets[-1]),
                    probe_bytes=ep.nbytes,
                    remote_sources=record_tables,
                ),
            )
        )
    return observations


def assert_cache_graph(document, *, child, compression, batches, scan):
    """Require exact producer, current batch and probe edges in the captured Device graph."""
    assert type(child) is int and child == 0 and batches in (1, 2)
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    ids = [str(t["task_id"]) for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task identity"
    by_kernel = defaultdict(list)
    for tid, task in zip(ids, tasks, strict=True):
        actual = [k for k in task["kernel_ids"] if k >= 0]
        assert len(actual) == 1, "ambiguous cache task"
        by_kernel[actual[0]].append((tid, task["block_num"]))
    expected = {62: [120] * batches}
    if compression is not None:
        expected[compression] = [80]
    if not child:
        expected[132] = [8] * batches
    if scan:
        expected.update({131: [80], 130: [64, 120], 138: [120]})
    assert {k: sorted(n for _, n in v) for k, v in by_kernel.items()} == expected, "incorrect cache roles"
    explicit, graph = set(), {t: set() for t in ids}
    for edge in document["edges"]:
        u, v = str(edge["pred"]), str(edge["succ"])
        assert u in graph and v in graph, "unknown cache graph endpoint"
        graph[u].add(v)
        if edge.get("source") == "explicit":
            explicit.add((u, v))
    remaining = set(ids)
    order = []
    while remaining:
        ready = sorted(remaining - set().union(*(graph[t] for t in remaining)))
        assert ready, "cache graph cycle"
        order.extend(ready)
        remaining.difference_update(ready)
    stages = []
    if compression is not None:
        stages.append(by_kernel[compression][0][0])
    probes = sorted((t for t, _ in by_kernel[62]), key=order.index)
    keys = sorted((t for t, _ in by_kernel.get(132, ())), key=order.index)
    for b, probe in enumerate(probes):
        if not child:
            stages.append(keys[b])
        stages.append(probe)
    for u, v in zip(stages[:-1], stages[1:], strict=True):
        assert (u, v) in explicit, "missing explicit compression/K/probe dependency"
    if scan:
        target = by_kernel[138][0][0]
        post = next(t for t, n in by_kernel[130] if n == 120)
        assert (stages[-1], target) in explicit and (post, target) in explicit, "missing cache and projection join"
    return {tid: (k, n) for k, entries in by_kernel.items() for tid, n in entries}


def _sync(path, plan, lookup):
    records, headers, issues = read_records(path, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    kernels, rounds = associate(records, issues)
    assert not issues and len(headers) == 1, issues
    assert len({(h["owner_instance_id"], h["run_id"], h["task_slot"]) for h in headers.values()}) == 1
    actual = defaultdict(set)
    for begin, _ in kernels.values():
        task = begin["device_id"], str(begin["task_id"])
        assert begin["group_size"] == 1 and begin["group_index"] == plan.cache.devices.index(task[0])
        actual[task].add((begin["block_idx"], endpoint(begin)))
    assert actual.keys() == lookup.keys()
    for (device, tid), (kernel, count) in lookup.items():
        assert len(actual[device, tid]) == count * 4
        if kernel in (60, 61):
            cores = [core for _, core in plan.compressor.placement]
        elif kernel == 132:
            cores = plan.keys[0].cores
        elif kernel == 62:
            cores = tuple(physical_core_id(i) for i in range(120))
        else:
            continue
        expected = {(i, (device, core, pe)) for i, core in enumerate(cores) for pe in range(4)}
        assert actual[device, tid] == expected
    if plan.keys[0].arguments.scalar(8):
        check_index_publication(
            kernels,
            rounds,
            {tid: role for (_, tid), role in lookup.items()},
            plan.keys[0],
            tuple(physical_core_id(i) for i in range(120)),
        )
    observed = Counter()
    for barrier in rounds:
        assert barrier["complete"]
        sample = barrier["arrivals"][0]
        if sample["kind"] != "group":
            continue
        group = sample["group_id"]
        kernel = lookup[sample["device_id"], str(sample["task_id"])][0]
        if kernel not in (60, 61, 62, 132):
            continue
        cohort = {p for task, sites in actual.items() if lookup[task][0] == kernel for _, p in sites}
        assert {endpoint(event) for event in barrier["arrivals"].values()} == cohort
        for index, item in barrier["arrivals"].items():
            assert endpoint(item) == endpoint(barrier["releases"][index])
            assert lookup[item["device_id"], str(item["task_id"])][0] == kernel
        observed[kernel, group] += 1
    batches = len(plan.keys)
    expected = {
        (62, 4): sum(2 if stage.targets else 3 for stage in plan.keys),
        (132, 0): batches,
    }
    if plan.compressor is not None:
        k = 60 if plan.keys[0].rows == 8 else 61
        expected[k, 3] = (3 if k == 60 else 7) * batches
    assert dict(observed) == expected, (observed, expected)


def check_run(path, plan, events):
    path = Path(path)
    counts = capture_counts(path)
    counts.update(host_counts(path.parent / "measurement.json"))
    assert single_dispatch(counts, plan.cache.devices) and counts["singles"] == 1 and not counts["grouped"]
    submitted, waited = ([e for e in events if e["op"] == op] for op in ("submit", "wait"))
    assert submitted[0]["handle"] == waited[0]["handle"] == id(plan.completion)
    assert plan.completion is plan.cache.run and plan.completion.finalized
    assert plan.cache.revisions == (int(plan.compressor is not None), 1)
    assert not events.failed
    assert sum(e["memory"] == "gm" for e in events if e["op"] == "h2d") == 1
    assert counts["gm_h2d_bytes"] == plan.cache.main["pool"]["nbytes"]

    def signature(row):
        return row["core"], row["offset"], row["nbytes"], row["owner"], row["sha256"]

    assert Counter(signature(e) for e in events.initializers) == Counter(
        signature(e) for e in events if e["op"] == "h2d" and e["memory"] == "sram"
    )
    lookup = {}
    compression = None if plan.compressor is None else 60 if plan.keys[0].rows == 8 else 61
    for identity in dispatch_files(path, "dispatch_identity.json"):
        meta = json.loads(identity.read_text())
        child = meta["chip_rank"]
        assert meta["callable_digest"] == plan.handle.digest.hex()
        assert meta["run_id"] == submitted[0]["run_id"]
        assert meta["group_index"] == child and meta["group_size"] == 1
        data = json.loads(identity.with_name("deps.json").read_text())
        roles = assert_cache_graph(
            data, child=child, compression=compression, batches=len(plan.keys), scan=plan.scan is not None
        )
        lookup.update({(plan.cache.devices[child], tid): item for tid, item in roles.items()})
    assert len(lookup) == counts["tasks"]
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        _sync(path, plan, lookup)
    (path.parent / "graph.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts
