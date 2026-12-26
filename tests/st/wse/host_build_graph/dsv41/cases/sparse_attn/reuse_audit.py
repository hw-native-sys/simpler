# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the submitted Scan and attention fields and their actual dispatch identities."""

import json
import struct
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.orchestrator import Orchestrator
from simpler.task_interface import CallConfig, DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.dispatch_counts import capture_counts
from tests.st.wse.host_build_graph.dsv41.cases.common.graph_dependencies import assert_scan_attention_graph
from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect, grouped_arguments
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_cache_readers, read
from tests.st.wse.host_build_graph.dsv41.cases.common.resource_audit import Frame
from tests.st.wse.host_build_graph.dsv41.cases.common.task_barrier import check_attention_groups
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload as upload_fixed
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.topology import FA_GROUPS, LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration.layout import (
    GATHERED_O,
    OUTPUT,
    WORKSPACE_BYTES,
)


@contextmanager
def measure_initialization(path, *, pool):
    """Reconcile each planned static SRAM range with the completed copy in the same allocation."""
    with collect(path, edge=True) as observed:
        yield observed
    assert observed and not observed.failed
    assert all(e["op"] == "h2d" for e in observed)
    sram = [e for e in observed if e["memory"] == "sram"]
    gm = [e for e in observed if e["memory"] == "gm"]
    assert len(observed) == len(sram) + len(gm) and len(gm) == int(pool)
    fields = ("worker", "owner", "core", "offset", "nbytes", "sha256")

    def inventory(entries):
        return Counter(tuple(entry[field] for field in fields) for entry in entries)

    assert inventory(observed.initializers) == inventory(sram)
    if gm:
        assert observed[-1] is gm[0]
    ends = {}
    for row in sorted(sram, key=lambda e: (e["core"], e["offset"])):
        assert row["offset"] >= ends.get(row["core"], 0), "duplicate or overlapping static upload"
        ends[row["core"]] = row["offset"] + row["nbytes"]


def invoke(worker, submit, config, devices, kernels, *, timeout, exchange=False):
    """Require exactly one completion wait on each submitted Run."""
    work = Path(config.output_prefix)
    config.enable_dep_gen = True
    captured = []
    with collect(work, edge=True) as events:
        grouped = Orchestrator.submit_next_level_group

        def group(orch, handle, args, options, *, workers, **kwargs):
            assert list(workers) == [0, 1, 2, 3] and len(args) == 4
            captured.append((tuple(args), handle.digest.hex()))
            return grouped(orch, handle, args, options, workers=workers, **kwargs)

        with patch.object(Orchestrator, "submit_next_level_group", group):
            run = submit()
            run.wait(timeout=timeout)
    ((args, digest),) = captured
    tally = Counter(event["op"] for event in events)
    assert tally["submit"] == tally["submit_next_level_group"] == 1
    assert not tally["submit_next_level"] and not tally["h2d"]
    (issued,) = [event for event in events if event["op"] == "submit"]
    waits = [event for event in events if event["op"] == "wait"]
    assert len(waits) == 1
    assert issued["worker"] == id(worker) and issued["handle"] == id(run)
    assert waits[-1]["handle"] == id(run) and all(wait["finalized"] for wait in waits)
    assert waits[0]["start_ns"] >= issued["end_ns"]
    if 134 in kernels:
        check_attention_groups(work, devices)
    counts = capture_counts(work)
    assert counts["runs"] == counts["next_level"] == 1 and counts["dispatches"] == 4
    assert counts["ordered_devices"] == list(devices)
    assert counts["by_kernel"] == {
        str(k): dict(role="compute", tasks=4, blocks=120 if k == 138 or exchange else 80) for k in kernels
    }
    for path in work.rglob("dispatch_identity.json"):
        actual = json.loads(path.read_bytes())
        assert actual["owner_instance_id"] == issued["owner_instance_id"] and actual["run_id"] == issued["run_id"]
        assert actual["callable_digest"] == digest and actual["group_size"] == 4
        assert actual["chip_rank"] == actual["group_index"]
        if kernels == (138, 134):
            assert_scan_attention_graph(json.loads(path.with_name("deps.json").read_bytes()))
    report = dict(
        counts=counts,
        arguments=[grouped_arguments(device, task) for device, task in zip(devices, args, strict=True)],
        completion_waits=1,
        replay_checks=len(waits) - 1,
    )
    (work / "submitted.json").write_text(json.dumps(report, indent=2) + "\n")
    return args


def _physical(worker, tensor, device, core):
    address, extent = native_span(tensor)
    window = worker._fixed_sram_windows[device, core]
    assert window.base <= address and address + extent <= window.base + window.nbytes, "remote attention operand"
    return address, extent


def _directory(worker, endpoint, sources):
    assert endpoint.nbytes == 40 * len(sources)
    raw = read(worker, endpoint, "u1", (endpoint.nbytes,)).tobytes()
    for rank, source in enumerate(sources):
        assert struct.unpack_from("<QQQIIII", raw, rank * 40) == (
            source.address.base,
            0,
            source.nbytes,
            source.device_id,
            source.core,
            1,
            0,
        ), "attention delivery lost its ordered sources"


def poison_records(worker, binding, upload):
    """Poison all observable record-storage bytes, including every dynamic tail."""
    for fields in binding["endpoints"].values():
        if "records" not in fields:
            continue
        records = fields["records"]
        upload(worker, records.address, b"\xa5" * records.nbytes)
        if fields["count"].address.base == records.address.base + records.nbytes:
            upload(worker, fields["count"].address, b"\xff" * 4)


def _check_scan_windows(scan, child, task):
    """Resolve every generated Scan field against the windows actually submitted."""
    windows = scan.reindex_tasks[child]
    for index in range(120):
        assert task.tensor(index) == windows.tensor(index) and task.tag(index) == windows.tag(index)
    record = scan.reindex_abi.records["scan"][child]
    source = scan.task_args[child]
    assert len(record["tensors"]) == source.tensor_count()
    for i, field in enumerate(record["tensors"]):
        tensor = source.tensor(i)
        base, size = native_span(task.tensor(field["window"]))
        address, extent = native_span(tensor)
        assert address == base + field["offset"] and field["offset"] + extent <= size
        assert field["shapes"] == list(tensor.shapes) and field["strides"] == list(tensor.strides)
        assert field["dtype"] == tensor.dtype and field["tag"] == source.tag(i).value
    assert record["scalars"] == [int(source.scalar(i)) for i in range(source.scalar_count())]
    check_scan_args(scan, child, source)


def check_reuse(worker, binding, args, inputs, ids, *, scan=None):
    """Resolve the real compact ABI, including paired selection and KV delivery."""
    devices = binding["device_ids"]
    first, scalar = (120, 0) if scan is not None else (0, 0)
    owners = inputs.get("scope_owners", range(120))
    for child, task in enumerate(args):
        assert task.tensor_count() == first + 81 and task.scalar_count() == scalar + 19
        if scan is not None:
            _check_scan_windows(scan, child, task)
        assert int(task.scalar(scalar)) == child and int(task.scalar(scalar + 1)) == 2
        assert [int(task.scalar(scalar + 2 + i)) for i in range(4)] == list(devices)
        assert task.tensor(first + 80) == binding["plans"].pool[child]
        assert task.tag(first + 80) == TensorArgType.INPUT
        roles = int(task.scalar(scalar + 18))
        assert roles >> 40 == (3 if scan is not None else 1)
        for local in range(20):
            t, h, lane = 2 * child + local // 10, local // 5 % 2, local % 5
            key = t, h, lane
            index = first + 4 * local
            core = (int(task.scalar(scalar + 6 + child * 3 + local // 12)) >> (5 * (local % 12))) & 31
            assert (child, core) == divmod(owners[FA_GROUPS[2 * t + h][lane]], 30)
            device = devices[child]
            work, query, window, pages = (task.tensor(index + i) for i in range(4))
            assert task.tag(index) == TensorArgType.INOUT
            assert all(task.tag(index + i) == TensorArgType.INPUT for i in (1, 2, 3))
            address, size = _physical(worker, work, device, core)
            if not binding["exchange"]:
                assert _physical(worker, query, device, core) == (address + 64, 65536)
                assert query.dtype == DataType.BFLOAT16.value
                _physical(worker, window, device, core)
                _physical(worker, pages, device, core)
            elif not lane:
                _physical(worker, window, device, core)
            base = binding["allocations"][child][local]
            assert address == base.base and size == base.nbytes
            ep = binding["endpoints"][key]
            meta = np.frombuffer(_read(worker, base, 64), "<u8")
            flags = int(meta[6])
            assert tuple(map(int, meta[:3])) == (0, 0, 1)
            assert (flags & 3) == ((t % 2) | h << 1)
            assert (flags >> 3) & 7 == 0
            active = bool(roles & (1 << local))
            receiver = bool(flags & 4)
            mask = 0 if active and scan is not None else 512
            end = GATHERED_O if lane else WORKSPACE_BYTES
            extra = end + 128 + mask
            expected = extra
            n = len(ids[t])
            if lane:
                first_id = 128 * (lane - 1)
                selected = np.asarray(ids[t][first_id : first_id + 128], "<i4")
                cap = min(128, max(0, (min(512, inputs["start"] + t + 1) if scan is not None else n) - first_id))
                assert int(meta[5]) == cap and active == bool(cap)
                assert receiver == (active and h == 0)
                assert ("records" in ep) == ("count" in ep) == active
                assert ("pages" in ep) == ("directory" in ep) == receiver
                if receiver:
                    assert native_span(pages) == (ep["pages"].address.base, ep["pages"].nbytes)
                    count = int(meta[3])
                    np.testing.assert_array_equal(read(worker, ep["pages"], "<u4", (count,)), inputs["table"][:count])
                    assert ep["directory"].address.base == address + extra
                    _directory(worker, ep["directory"], (ep["selection"],))
                    if int(meta[7]) == 0:
                        np.testing.assert_array_equal(read(worker, ep["selection"], "<i4", (cap,)), selected)
                    expected += 40
                if active:
                    assert ep["records"].address.base == address + expected
                    assert ep["records"].nbytes == 320 * cap
                    assert read(worker, ep["count"], "<u4", (1,))[0] == len(selected)
                    records = read(worker, ep["records"], "u1", (cap, 320))
                    slots = inputs["table"][selected // 128].astype("i8") * 128 + selected % 128
                    np.testing.assert_array_equal(records[: len(selected)], inputs["pool"][slots])
                    assert np.all(records[len(selected) :] == 0xA5)
                    expected += cap * 320 + 4 * (scan is not None)
                assert int(meta[5]) or not len(selected)
            else:
                assert not active and not receiver and int(meta[5]) == 128
                assert binding.output_endpoints[2 * t + h].address.base == address + OUTPUT
                expected += 512
            with worker._fixed_memory_lock:
                buffer, origin, offset, reserved = worker._fixed_allocations[base.identity]
                peak = max(o + s for _, w, o, s in worker._fixed_allocations.values() if w == origin)
                capacity = worker._fixed_sram_windows[device, core].nbytes
            Frame(device, core, "attention", offset, buffer.nbytes, reserved, peak, capacity).check(
                {"frame": (0, size)}, {"frame": expected}
            )


def _read(worker, base, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, base)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def check_scan_args(scan, child, task):
    source = scan.task_args[child]
    assert source.tensor_count() == 180 and source.scalar_count() == 7
    for i in range(180):
        assert task.tensor(i) == source.tensor(i) and task.tag(i) == source.tag(i)
    for i in range(7):
        assert task.scalar(i) == source.scalar(i)
    assert tuple(int(task.scalar(i)) for i in range(3, 7)) == tuple(scan.device_ids)
    for local in range(30):
        core = int(task.scalar(local // 12)) >> (5 * (local % 12)) & 31
        arena = scan.arenas[2 * child + local // 15, local % 15]
        assert (arena.child, arena.core, arena.device_id) == (child, core, scan.device_ids[child])
        assert native_span(task.tensor(6 * local)) == (arena.address.base, arena.nbytes)
        for field in range(6):
            _physical(scan.batch.worker, task.tensor(6 * local + field), scan.device_ids[child], core)


def _targets(scan, token):
    group = LI_GROUPS[token]
    for name, field in (("selected_positions", 26), ("candidate_blocks", 30)):
        roots = scan.output_addresses[name]
        if not roots:
            continue
        root = roots[group[0]]
        if field == 26 and "selection_fa" in scan.outputs:
            receivers = [scan.outputs["selection_fa"][token, i // 5, i % 5] for i in range(10)]
        elif field == 30 and "cand_pool" in scan.outputs:
            receivers = [scan.outputs["cand_pool"][owner] for owner in group]
        else:
            receivers = [root]
        assert receivers[0] is root
        for ep in receivers:
            yield ep, root, field


def _check_publication(worker, arena, target, root, field, live, offset):
    window = worker.device_memory(worker_id=target.child).get_base_addr(coreid=target.core)
    assert target.address.base == window.base + offset
    words = read(worker, arena.slice(0, 128), "<u4", (32,))
    if target.address.identity == arena.address.identity:
        assert arena.address.base == window.base and offset >= 128
        assert offset + target.nbytes <= arena.nbytes
        assert all(int(words[i]) >= offset + target.nbytes for i in (*range(13, 20), 21, 22, 23, 24, 26, 30))
    expected = [target] if target is root else [target, root]
    size = 40 * len(expected)
    raw = read(worker, arena.slice(int(words[field]), size), "u1", (size,))
    for i, ep in enumerate(expected):
        assert struct.unpack_from("<QQQIIII", raw, i * 40) == (ep.address.base, 0, live, ep.device_id, ep.core, 1, 0)


def check_scan_headers(worker, scan, inputs, prepared, *, base=0):
    """Reconcile each mutable prefix, the uploaded -1 tail and the real peer descriptors."""
    writes = Counter((r["owner"], r["core"], r["offset"], r["nbytes"]) for r in prepared.runtime_writes)
    initial = Counter((r["owner"], r["core"], r["offset"], r["nbytes"], r["sha256"]) for r in prepared.initializers)
    fixed = "selection_fa" in scan.outputs
    regions, prefixes, protected = {}, {}, []
    for token in range(8):
        visible = (inputs["start"] + token + 1) // inputs["ratio"]
        arenas = {(ep.device_id, ep.core): ep for (t, _), ep in scan.arenas.items() if t == token}
        for target, root, field in _targets(scan, token):
            capacity = 512 if field == 26 else 2048
            live = 4 * (1 + min(capacity, visible if field == 26 else (visible + 7) // 8))
            assert target.nbytes == 4 * (capacity + 1)
            key = target.device_id, target.core
            if fixed:
                offset = base + 128 if field == 26 else inputs.get("candidate_offset", base + 2304)
                _check_publication(worker, arenas[key], target, root, field, live, offset)
                regions[target.address.base] = target.nbytes
                prefixes[target.address.base] = live
            else:
                window = worker.device_memory(worker_id=target.child).get_base_addr(coreid=target.core)
                offset = target.address.base - window.base
            where = repr(target.address.identity), f"{key[0]}/{key[1]}"
            assert writes[(*where, offset, live)] == 1
            if live < target.nbytes:
                size = target.nbytes - live
                tail = target.slice(live, size)
                assert initial[(*where, offset + live, size, sha256(b"\xff" * size).hexdigest())] == 1
                assert np.all(read(worker, tail, "<i4", (size // 4,)) == -1)
                if fixed:
                    protected.append((tail.address, size))
    assert {r.starts[0]: r.size for r in scan.fixed_regions} == regions
    assert {r.starts[0]: r.size for r in scan.fixed_writes} == prefixes
    assert len(scan.fixed_writes) == len(scan.fixed_regions) == len(prefixes)
    assert [r.starts for r in scan.fixed_writes] == [r.starts for r in scan.fixed_regions]
    check_cache_readers(worker, protected)


def check_candidate_segments(worker, scan, *, require_moved):
    """Locate each stripe's gathered block IDs and BF16 maxima using the live merge directory."""
    nonzero_prefix = []
    for token in range(8):
        (merge,) = [s for s in range(15) if scan.frames[token, s].flags & 2]
        arena = scan.arenas[token, merge]
        ctrl = read(worker, arena.slice(0, 128), "<u4", (32,))
        assert int(ctrl[2]) & 1024 and int(ctrl[28]) == merge
        visible, total = int(ctrl[3]), int(ctrl[27])
        blocks = (visible + 7) // 8
        nonzero_prefix.append(bool(int(ctrl[4])))
        ids = read(worker, arena.slice(int(ctrl[22]) + total * 4, blocks * 4), "<i4", (blocks,))
        values = read(worker, arena.slice(int(ctrl[23]) + total * 2, blocks * 2), "<u2", (blocks,))
        for stripe in range(15):
            first, end = blocks * stripe // 15, blocks * (stripe + 1) // 15
            if end == first:
                continue
            selected = ids[first:end]
            np.testing.assert_array_equal(np.sort(selected), np.arange(first, end))
            source = scan.arenas[token, stripe]
            meta = read(worker, source.slice(0, 128), "<u4", (32,))
            assert tuple(meta[4:6]) == (first, end)
            size = end - first
            maxima = read(worker, source.slice(int(meta[14]) - size * 2, size * 2), "<u2", (size,))
            np.testing.assert_array_equal(values[first:end], maxima[selected - first])
            if end == blocks and visible % 8:
                assert maxima[-1] == 0x7F80
    if require_moved:
        assert any(nonzero_prefix), "expected a merge stripe after the first block segment"


def check_rebind(inputs, reference, platform, devices, work, chip_level, *, c2_reuse_mla=False):
    """Compare replays and a same-address replacement with a fresh Worker at the public entry."""
    changed = dict(inputs, q=np.bitwise_xor(inputs["q"], np.uint16(0x8000)))
    changed["ids"] = [row[::-1].copy() for row in inputs["ids"]]
    expected = [reference(data)["attention"] for data in (inputs, changed)]
    compiled = program.build_reuse(work / "build", c2_reuse_mla=c2_reuse_mla)
    originals = {}
    for fresh in (False, True):
        worker = Worker(
            WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
            platform=platform,
            runtime="host_build_graph",
        )
        try:
            worker.init()
            handle = worker.register(compiled)
            previous = locations = None
            for version in [1] if fresh else [0, 1]:
                data = changed if version else inputs
                name = "fresh" if fresh else "changed" if version else "original"
                with measure_initialization(work / f"prepare-{name}", pool=True) as prepared:
                    binding = program.prepare(worker, data, device_ids=devices)
                assert [e["memory"] for e in prepared if e["op"] == "h2d"].count("gm") == 1
                assert len(prepared.initializers) == len([e for e in prepared if e["op"] == "h2d"]) - 1
                where = [(ep.device_id, ep.core, ep.address.base) for ep in binding.output_endpoints]
                if previous is not None:
                    assert where == locations
                    with np.testing.assert_raises_regex(ValueError, "generation"):
                        previous.validate()
                homes = [worker.device_memory(worker_id=i).get_base_addr(memory="global") for i in range(4)]
                check_cache_readers(worker, [(home, data["pool"].nbytes) for home in homes])
                for replay in (False, True):
                    config = CallConfig()
                    config.enable_chip_swimlane = chip_level
                    config.output_prefix = str(work / f"{name}-{int(replay)}")
                    args = invoke(
                        worker,
                        lambda: program.launch(worker, handle, binding, config),
                        config,
                        devices,
                        (134,),
                        timeout=1800,
                    )
                    check_reuse(worker, binding, args, data, data["ids"])
                    if not replay:
                        first = next(v for v in binding["endpoints"].values() if "directory" in v)
                        for field in ("pages", "selection", "directory"):
                            ep = first[field]
                            with np.testing.assert_raises_regex(ValueError, "overlaps retained"):
                                upload_fixed(worker, ep.address + (ep.nbytes - 1), b"\x00")
                    bits = np.stack([read(worker, ep, "<u2", (32, 512)) for ep in binding.output_endpoints])
                    actual = (bits.astype("<u4") << 16).view("<f4")
                    np.testing.assert_allclose(actual, expected[version], atol=0.002, rtol=0.016)
                    for row, target in zip(actual, expected[version], strict=True):
                        delta = np.linalg.norm(row.astype("f8") - target)
                        norm = np.linalg.norm(target.astype("f8"))
                        assert delta <= 0.008 * norm
                    np.testing.assert_array_equal(bits, originals.setdefault(version, bits))
                previous, locations = binding, where
            worker.unregister(handle)
            binding["batch"].close()
            assert not worker._fixed_allocations
        finally:
            worker.close()
    assert not np.array_equal(originals[0], originals[1])
