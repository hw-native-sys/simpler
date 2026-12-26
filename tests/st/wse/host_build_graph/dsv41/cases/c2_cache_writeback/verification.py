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
import struct
from collections import Counter, defaultdict
from pathlib import Path

from simpler.task_interface import TensorArgType

from simpler_setup.tools.wse.barrier_records import associate, endpoint, read_records
from simpler_setup.tools.wse.memory_capture import dispatch_files
from tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts import (
    capture_counts,
    host_counts,
    single_dispatch,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.locality import Access, SramLedger, check_physical
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_index_publication
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.index_traffic import track_transfers
from tests.st.wse.host_build_graph.dsv41.common.tensor_transfer import Endpoint


def _table(worker, ep, sources):
    raw = read(worker, ep, "u1", (ep.nbytes,)).tobytes()
    assert ep.nbytes == len(sources) * 40
    for i, src in enumerate(sources):
        assert struct.unpack_from("<QQQIIII", raw, 40 * i) == (
            src.address.base,
            0,
            src.nbytes,
            src.device_id,
            src.core,
            1,
            0,
        ), f"invalid replica directory order at row {i}"


def _validate_targets(plan, probe, blocks, scope):
    index = plan.cache.index
    for field in ("split_k", "split_s", "combined_k"):
        assert index[field]["owners"] == blocks
        for block in blocks:
            e = index[field]["endpoints"][block]
            assert (e.child, e.core) == divmod(scope[block], 30)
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


def _check_writer(plan, tensors, first, site, replica):
    child, core = site
    for i, name in enumerate(("split_k", "split_s", "combined_k")):
        field = tensors[first + i]
        root = plan.tasks[child].tensor(field["window"])
        target = plan.cache.index[name]["tensors"][replica]
        assert field["window"] == core and root.buffer.identity == target.buffer.identity, "wrong cache writer Core"
        assert root.byte_offset + field["offset"] == target.byte_offset, "wrong cache writer offset"
        assert field["tag"] == TensorArgType.INOUT.value
        assert field["dtype"] == int(target.dtype)
        assert tuple(field["shapes"]) == tuple(target.shapes) and tuple(field["strides"]) == tuple(target.strides)


def _check_phase(worker, tables, expected, phase=None):
    """Match each submitted rank's own sends and remote receive count to the physical cache spans."""
    ranks = sorted(tables, key=lambda site: (tables[site].device_id, site[1]))
    bases = {site: worker.device_memory(worker_id=site[0]).get_base_addr(coreid=site[1]).base for site in ranks}
    incoming = Counter()
    sends = defaultdict(list)
    for src, dst in expected:
        a, b = (src.child, src.core), (dst.child, dst.core)
        assert src.nbytes == dst.nbytes
        if a != b:
            incoming[b] += src.nbytes
        sends[a].append((ranks.index(b), src.address.base - bases[a], dst.address.base - bases[b], src.nbytes))
    counters = {}
    notifications = []
    for site, ep in tables.items():
        raw = read(worker, ep, "u1", (ep.nbytes,)).tobytes()
        offset = 0 if phase is None else struct.unpack_from("<I", raw, phase * 4)[0] * 4
        count, notify, remote = struct.unpack_from("<3I", raw, offset)
        assert count == len(sends[site]) and remote == incoming[site]
        assert bool(notify) == bool(remote)
        if phase is None and remote:
            assert notify == ep.address.base - bases[site] + ep.nbytes - 64
        counters[site] = notify
        for i, entry in enumerate(sends[site]):
            target, source, destination, size, counter = struct.unpack_from("<5I", raw, offset + 12 + 20 * i)
            assert (target, source, destination, size) == entry
            notifications.append((site, ranks[target], counter))
    for site, destination, counter in notifications:
        assert counter == (0 if destination == site else counters[destination])


def _check_probe(plan, stage, probe, batch):
    worker = plan.batch.worker
    tables = ({}, {})
    deliveries = []
    records = stage.outputs["records"]
    by_site = {site: rank for rank, site in plan.cache.index["split_k"]["owner_placement"].items()}
    prefix = "next_" if batch else ""
    key = plan.bindings.records[prefix + "key"][0]
    assert key["scalars"][6] == int(bool(stage.targets))
    assert len(key["tensors"]) == (40 if stage.targets else 16)
    if plan.scan is not None:
        assert bool(stage.targets) == (set(by_site) == {(0, i) for i in range(8)}), "wrong Scan cache writer"
    remote = []
    if stage.targets:
        assert not probe.writers and stage.targets == probe.targets
        for rank, core in enumerate(stage.cores):
            site = 0, core
            _check_writer(plan, key["tensors"], 16 + 3 * rank, site, by_site[site])
            if core != records.core:
                remote.append(site)
                deliveries.append((records, stage.fields[rank, "records"]))
        lanes = {(0, core): stage.fields[rank, "lanes"] for rank, core in enumerate(stage.cores)}
        lane_ep = next(iter(lanes.values()))
        sample = read(worker, lane_ep, "u1", (lane_ep.nbytes,)).tobytes()
        assert len(sample) == 544
        bcast_bufs = [struct.unpack_from("<8I", sample, 32 + 256 + 32 * i) for i in range(8)]
        assert bcast_bufs[0][1] == 68 * stage.rows and all(b[3] == 68 * stage.rows for b in bcast_bufs)
        deliveries.clear()
    else:
        assert len(probe.writers) == 8 and probe.writers.keys() == by_site.keys()
        for site, src in probe.writers.items():
            assert (src.child, src.core) == site
            if site == (records.child, records.core):
                assert src == records
            else:
                remote.append(site)
                deliveries.append((records, src))
    assert not any(image.readers for image in plan.images), "writeback reader held past the confirmed wait"
    for c, task in enumerate(probe.arguments):
        assert task.scalar_count() == 12 and task.scalar(0) == c
        assert tuple(task.scalar(i + 1) for i in range(4)) == plan.cache.devices
        assert task.scalar(5) == (0 if stage.targets else stage.rows)
        assert task.scalar(6) == probe.start % 128
        assert task.scalar(9) == sum(1 << k for child, k in probe.writers if child == c)
        assert task.scalar(10) == sum(1 << k for child, k in probe.writers if child == c and (child, k) not in remote)
        assert task.scalar(11) == (probe.result.core if probe.result.child == c else 30)
        assert task.tensor_count() == 4 * int(task.scalar(9)).bit_count() + int(task.scalar(11) != 30) + 60
        tensors = plan.bindings.records[prefix + "probe"][c]["tensors"]
        slot = 0
        for core in range(30):
            if task.scalar(9) & (1 << core):
                _check_writer(plan, tensors, slot + 1, (c, core), by_site[c, core])
                slot += 4
            if core == task.scalar(11):
                assert native_span(task.tensor(slot)) == (probe.result.address.base, probe.result.nbytes)
                slot += 1
        for phase in tables:
            for core in range(30):
                base = worker.device_memory(worker_id=c).get_base_addr(coreid=core)
                address, size = native_span(task.tensor(slot))
                phase[c, core] = Endpoint(base + (address - base.base), size, c, core, plan.cache.devices[c])
                slot += 1
        assert slot == len(tensors)
    if deliveries:
        ep1 = tables[0][records.child, records.core]
        sample1 = read(worker, ep1, "u1", (ep1.nbytes,)).tobytes()
        active1, size1, payload1, _ = struct.unpack_from("<4I", sample1, 0)
        assert active1 == 1 and size1 in (8, 9) and payload1 == 68 * stage.rows
    ep2 = tables[1][probe.result.child, probe.result.core]
    sample2 = read(worker, ep2, "u1", (ep2.nbytes,)).tobytes()
    in_g2, is_probe2, _, size2 = struct.unpack_from("<4I", sample2, 0)
    assert in_g2 == 1 and is_probe2 == 1 and size2 in (8, 9)
    return len(remote)


def _handoff(plan, stage, batch, ledger):
    worker, devices = plan.batch.worker, plan.cache.devices
    key_args = plan.bindings.records["next_key" if batch else "key"][0]
    fields = stage.outputs["input_k64"]
    observations = []
    for rank, ep in enumerate(fields):
        assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (0, stage.cores[rank], devices[0], 16384)
        root = key_args["tensors"][2 * rank + 1]
        actual = ledger.resolve_native(plan.tasks[0], root)
        assert actual.allocation == ep.address.identity and actual.nbytes == 16384
        assert actual.offset == 0 and actual.shape == (128, 64) and actual.strides == (64, 1)
        check_physical(Access("K64", rank, (devices[0], stage.cores[rank]), actual, "TLOAD", "read"))
        if stage.prefix:
            target = stage.prefix[rank]
            assert target.nbytes == 128 * stage.rows
            assert target.address.identity == actual.allocation and target.address.base == ep.address.base
            comp = plan.compressor
            name = f"k_prefix{batch}" if stage.rows == 8 else ("latent", "following")[batch]
            source = comp.fields[rank, name]
            assert source.address.base == target.base and source.address.identity == target.address.identity
            if batch:
                if stage.rows == 8:
                    if rank == 0:
                        table_ep = comp.fields[comp.roots[0], "lanes"]
                        raw_t = read(worker, table_ep, "u1", (table_ep.nbytes,)).tobytes()
                        a2a_off = 80 * 4 + 2 * 80 * 32 + 8 * 4 + 256
                        a2a_bufs = [struct.unpack_from("<8I", raw_t, a2a_off + 32 * i) for i in range(8)]
                        assert all(b[1] == 1024 and b[3] == 1024 for b in a2a_bufs)
                else:
                    owner = comp.placement.index((ep.child, ep.core))
                    _table(worker, comp.fields[owner, "next_prefix"], (source,))
            observations.append([rank, source.device_id, source.core, source.address.base, source.nbytes])
    return observations


def records(plan, scope, blocks, probe_owner):
    worker = plan.batch.worker
    ledger = SramLedger(worker)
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
        sources = _handoff(plan, stage, batch, ledger)
        ep = probe.result
        child, core = divmod(scope[probe_owner], 30)
        assert (ep.child, ep.core, ep.device_id, ep.nbytes) == (child, core, devices[child], 1088)
        origin = stage.outputs["records"]
        assert origin.core == stage.cores[stage.members.index(stage.owner)]
        assert origin.nbytes == 68 * stage.rows
        remote = [o for o, e in zip(replicas, fields["split_k"], strict=True) if e.device_id != origin.device_id]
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
                    record_tables=record_tables,
                ),
            )
        )
    return observations


def assert_cache_graph(document, *, child, compression, batches, scan):
    """Require exact producer, current batch and probe edges in the captured Device graph."""
    assert type(child) is int and 0 <= child < 4 and batches in (1, 2)
    assert document["runtime"] == "host_build_graph"
    tasks = document["tasks"]
    ids = [str(t["task_id"]) for t in tasks]
    assert len(ids) == len(set(ids)), "duplicate task identity"
    by_kernel = defaultdict(list)
    for tid, task in zip(ids, tasks, strict=True):
        actual = [k for k in task["kernel_ids"] if k >= 0]
        assert len(actual) == 1, "ambiguous cache task"
        by_kernel[actual[0]].append((tid, task["block_num"]))
    expected = {62: [30] * batches}
    if compression is not None:
        expected[compression] = [20]
    if not child:
        expected[132] = [8] * batches
    if scan:
        expected.update({131: [20], 130: [16, 30], 138: [30]})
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
        post = next(t for t, n in by_kernel[130] if n == 30)
        assert (stages[-1], target) in explicit and (post, target) in explicit, "missing cache and projection join"
    return {tid: (k, n) for k, entries in by_kernel.items() for tid, n in entries}


def _sync(path, plan, lookup):
    records, headers, issues = read_records(path, capture_id=os.environ.get("SIMPLER_WSE_MEMORY_CAPTURE_ID"))
    kernels, rounds = associate(records, issues)
    assert not issues and len(headers) == 4, issues
    assert len({(h["owner_instance_id"], h["run_id"], h["task_slot"]) for h in headers.values()}) == 1
    actual = defaultdict(set)
    for begin, _ in kernels.values():
        task = begin["device_id"], str(begin["task_id"])
        assert begin["group_size"] == 4 and begin["group_index"] == plan.cache.devices.index(task[0])
        actual[task].add((begin["block_idx"], endpoint(begin)))
    assert actual.keys() == lookup.keys()
    for (device, tid), (kernel, count) in lookup.items():
        assert len(actual[device, tid]) == count * 4
        child = plan.cache.devices.index(device)
        if kernel in (60, 61):
            cores = [plan.compressor.placement[r][1] for r in plan.compressor.ranks[child]]
        elif kernel == 132:
            cores = plan.keys[0].cores
        elif kernel == 62:
            cores = range(30)
        else:
            continue
        expected = {(i, (device, core, pe)) for i, core in enumerate(cores) for pe in range(4)}
        assert actual[device, tid] == expected
    if plan.keys[0].arguments.scalar(8):
        check_index_publication(kernels, rounds, {task: role for task, (role, _) in lookup.items()}, plan.keys[0])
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
        (62, 4): batches,  # Probe delivery consumes only local writes after a Block barrier.
        (132, 0): batches,
    }
    if plan.compressor is not None:
        k = 60 if plan.keys[0].rows == 8 else 61
        expected[k, 3] = 1
    assert dict(observed) == expected, (observed, expected)


def check_run(path, plan, events):
    path = Path(path)
    counts = capture_counts(path)
    counts.update(host_counts(path.parent / "measurement.json"))
    assert single_dispatch(counts, plan.cache.devices) and counts["grouped"] == 1 and not counts["singles"]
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
        assert meta["group_index"] == child and meta["group_size"] == 4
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
