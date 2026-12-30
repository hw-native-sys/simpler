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
    _independent,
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


def _validate_targets(plan, write, blocks, scope):
    index = plan.cache.index
    for field in ("split_k", "split_s", "combined_k"):
        assert index[field]["owners"] == blocks
        for block in blocks:
            e = index[field]["endpoints"][block]
            assert (e.child, e.core) == (0, physical_core_id(scope[block]))
            assert e.address == index[field]["addresses"][block]
            assert e.device_id == plan.cache.devices[e.child]
    for n, target in enumerate(write.targets):
        pos = write.start + n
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


def _check_write(plan, stage, write):
    """Map all three replica columns at their submitted position."""
    root = plan.tasks[0]
    replicas = plan.cache.index["split_k"]["owner_placement"]
    layout = root.scalar(4)
    records = stage.outputs["records"]
    assert not any(image.readers for image in plan.images)
    assert stage.arguments.scalar(6) == int(bool(stage.targets))
    if plan.scan is not None:
        assert bool(stage.targets) == (set(replicas.values()) == {(0, i) for i in range(8)})
    if stage.targets:
        assert write.arguments is None and stage.targets == write.targets
    else:
        assert write.arguments is not None
        assert write.arguments.tensor_count() == 120 and write.arguments.scalar_count() == 2
        for slot, name in enumerate(("split_table", "combined_table")):
            table = plan.cache.index[name]
            lo, hi = write.start // 128, (write.start + write.rows - 1) // 128
            assert write.arguments.scalar(slot) == int(table[lo]) | (int(table[hi]) << 32)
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
    return sum(core != records.core for _, core in replicas.values())


def _handoff(plan, stage, batch):
    worker, devices = plan.batch.worker, plan.cache.devices
    begin = 24 + (plan.compressor.arguments.tensor_count() if plan.compressor else 0)
    begin += (24 if stage.targets else 144) * batch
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


def records(plan, scope, blocks):
    replicas = [scope[i] for i in blocks]
    fields = {
        name: tuple(plan.cache.index[name]["endpoints"][i] for i in blocks)
        for name in ("split_k", "split_s", "combined_k")
    }
    observations = []
    for batch, (stage, write) in enumerate(zip(plan.keys, plan.writes, strict=True)):
        _validate_targets(plan, write, blocks, scope)
        record_tables = _check_write(plan, stage, write)
        sources = _handoff(plan, stage, batch)
        origin = stage.outputs["records"]
        assert origin.core == stage.cores[stage.members.index(stage.owner)]
        assert origin.nbytes == 68 * stage.rows
        remote = [o for o, e in zip(replicas, fields["split_k"], strict=True) if e.core != origin.core]
        observations.append(
            dict(
                batch=batch,
                start=write.start,
                k_members=stage.members,
                k_owner=stage.owner,
                prefixes=sources,
                placement=stage.placement,
                replicas=replicas,
                traffic=track_transfers(records=(origin,), **fields),
                writeback=dict(
                    kernel=132 if stage.targets else 62,
                    remote_replicas=remote,
                    destination_segments=sum(len(t) for t in write.targets),
                    destination_bytes=sum(e.nbytes for t in write.targets for e in t),
                    remote_sources=record_tables,
                ),
            )
        )
    return observations


def _check_record(edges, compression):
    assert len(edges) == 1, "expected one K record dependency"
    (edge,) = edges
    assert edge["consumer_dtype"] == "UINT8"
    assert edge["consumer_strides"] == edge["producer_strides"] == [1]
    assert edge["consumer_shape"] == edge["producer_shape"] == [68 * (8 if compression == 60 else 4)]
    assert edge["consumer_start_offset"] == edge["producer_start_offset"]


def _gap_records(scan, start):
    """Reconstruct overlaps of an unread four-row publication with each physical Scan span."""
    pages = scan.inputs["history"][0]

    def row(i):
        return int(pages[i // 128]) * 128 + i % 128

    # The next batch begins at the end of a full observation tile. Each
    # split column has two two-row writes, both on the same page.
    assert start % 8 == 0
    bounds = {}
    for key, (codes, _) in scan.cache_sources.items():
        fragment = scan.frames[key].fragment
        first = fragment.first * 8
        end = first + ((fragment.rows + 7) & ~7)
        assert end <= start
        lo, hi = bounds.get(codes.base, (1 << 32, 0))
        for i in range(first, end, 8):
            lo, hi = min(lo, row(i)), max(hi, row(i) + 8)
        bounds[codes.base] = lo, hi
    return Counter(
        (pos * width, 2 * width, lo * width, (hi - lo) * width)
        for lo, hi in bounds.values()
        for pos in (row(start), row(start + 2))
        if lo <= pos and pos + 2 <= hi
        for width in (64, 4)
    )


def assert_cache_graph(document, *, child, compression, batches, scan, distributed):
    """Require exact producer, current batch and writeback edges in the captured Device graph."""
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
    expected = {62: [120] * batches} if distributed else {}
    if compression is not None:
        expected[compression] = [80]
    expected[132] = [8] * batches
    if scan is not None:
        expected.update({131: [80], 130: [64, 120], 138: [120]})
    assert {k: sorted(n for _, n in v) for k, v in by_kernel.items()} == expected, "incorrect cache roles"
    sources = defaultdict(set)
    views = defaultdict(list)
    graph = {t: set() for t in ids}
    for edge in document["edges"]:
        u, v = str(edge["pred"]), str(edge["succ"])
        assert u in graph and v in graph, "unknown cache graph endpoint"
        graph[u].add(v)
        sources[u, v].add(edge["source"])
        if edge["source"] == "tensormap":
            views[u, v].append(edge)
    remaining = set(ids)
    while remaining:
        ready = remaining - set().union(*(graph[t] for t in remaining))
        assert ready, "cache graph cycle"
        remaining.difference_update(ready)
    # Task slots follow submission order even when independent batches execute concurrently.
    writers = sorted((t for t, _ in by_kernel[62]), key=int)
    keys = sorted((t for t, _ in by_kernel[132]), key=int)
    compression_id = by_kernel[compression][0][0] if compression is not None else None
    for b, key in enumerate(keys):
        if compression_id is not None:
            prefixes = views[compression_id, key]
            assert sources[compression_id, key] == {"tensormap"} and len(prefixes) == 8, "missing K.X dependency"
            assert len({e["tensor_id"] for e in prefixes}) == 8, "duplicate K.X dependency"
            for edge in prefixes:
                assert edge["producer_shape"] == [8 if compression == 60 else 4, 64]
                assert edge["consumer_shape"] == [128, 64]
                assert edge["producer_start_offset"] == edge["consumer_start_offset"]
        if distributed:
            writer = writers[b]
            assert sources[key, writer] == {"tensormap"}, "missing K record dependency"
            _check_record(views[key, writer], compression)
            if b:
                assert not sources[writers[b - 1], key], "unexpected cross-batch dependency"
    if scan is not None:
        target = by_kernel[138][0][0]
        post = next(t for t, n in by_kernel[130] if n == 120)
        qb = next(t for t, n in by_kernel[130] if n == 64)
        weights = by_kernel[131][0][0]
        _independent(graph, set(keys + writers), {weights, qb, post})
        assert sources[weights, post] == sources[qb, post] == {"tensormap"}, "missing projection dependency"
        # Score capture reads the full last eight-row tile.
        assert sources[post, target] == {"tensormap"}, "missing cache and projection join"
        scan_start = scan.inputs["start"] // 2
        end = (scan_start + 4 + 7) & ~7
        for b, publisher in enumerate(writers if distributed else keys):
            start = scan_start + 4 * b
            if start < end:
                assert sources[publisher, target] == {"tensormap"}, "missing cache and projection join"
                continue
            gaps = _gap_records(scan, start)
            actual = Counter(
                (
                    int(e["producer_start_offset"]),
                    *e["producer_shape"],
                    int(e["consumer_start_offset"]),
                    *e["consumer_shape"],
                )
                for e in views[publisher, target]
            )
            assert actual == gaps, "incorrect physical gap overlaps"
            assert sources[publisher, target] == ({"tensormap"} if gaps else set()), "unexpected cache dependency"
    return {tid: (k, n) for k, entries in by_kernel.items() for tid, n in entries}


def check_dispatch(path, plan):
    graph = json.loads((path / "deps.json").read_text())
    compressor = None if plan.compressor is None else 60 if plan.keys[0].rows == 8 else 61
    roles = assert_cache_graph(
        graph,
        child=0,
        compression=compressor,
        batches=len(plan.keys),
        scan=plan.scan,
        distributed=not plan.keys[0].targets,
    )
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        _sync(path, plan, {(plan.cache.devices[0], tid): role for tid, role in roles.items()})
    return graph


def _sync(path, plan, lookup):
    records, headers, issues = read_records(path, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    kernels, rounds = associate(records, issues)
    assert not issues and len(headers) == 1, issues
    (header,) = headers.values()
    # Standalone dispatch has no group owner. A grouped capture identifies the single device.
    group_size = len(plan.cache.devices) if int(header["owner_instance_id"], 16) else 0
    assert header["group_size"] == group_size
    actual = defaultdict(set)
    for begin, _ in kernels.values():
        task = begin["device_id"], str(begin["task_id"])
        assert begin["group_size"] == group_size and begin["group_index"] == plan.cache.devices.index(task[0])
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
            layer_barrier=False,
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
    expected = {(132, 0): batches}
    if not plan.keys[0].targets:
        expected[62, 4] = 2 * batches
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
            data,
            child=child,
            compression=compression,
            batches=len(plan.keys),
            scan=plan.scan,
            distributed=not plan.keys[0].targets,
        )
        lookup.update({(plan.cache.devices[child], tid): item for tid, item in roles.items()})
    assert len(lookup) == counts["tasks"]
    if os.environ.get("SIMPLER_WSE_CAPTURE_SYNC") == "1":
        _sync(path, plan, lookup)
    (path.parent / "graph.json").write_text(json.dumps(counts, indent=2) + "\n")
    return counts
