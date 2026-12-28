# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the submitted Scan and attention fields and their actual dispatch identities."""

import struct
from collections import Counter
from contextlib import contextmanager
from hashlib import sha256
from unittest.mock import patch

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.measurement import collect
from tests.st.wse.host_build_graph.dsv41.cases.common.native_validation import check_cache_readers, read
from tests.st.wse.host_build_graph.dsv41.cases.common.resource_audit import Frame
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.fixed_global_regions import native_span
from tests.st.wse.host_build_graph.dsv41.common.topology import FA_GROUPS, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn.kernels.orchestration import layout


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


def _physical(worker, tensor, device, core):
    address, extent = native_span(tensor)
    window = worker._fixed_sram_windows[device, core]
    assert window.base <= address and address + extent <= window.base + window.nbytes, "remote attention operand"
    return address, extent


def _directory(worker, endpoint, sources):
    raw = read(worker, endpoint, "u1", (80,)).tobytes()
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


def check_reuse(worker, binding, inputs, placement=None):
    """Check the standalone single-Device FA stage against its Host owners and SRAM operands."""
    (device,) = binding["device_ids"]
    check_cache_readers(worker, [(worker.device_memory().get_base_addr(memory="global"), inputs["pool"].nbytes)])
    task = binding["tasks"]
    assert task.tensor_count() == 321
    assert task.scalar_count() in (5, 15) and int(task.scalar(0)) == 2
    assert task.tensor(320) == binding["plans"].pool[0] and task.tag(320) == TensorArgType.INPUT
    for shard in range(4):
        roles = int(task.scalar(1 + shard))
        assert roles >> 40 == 1
        for local in range(20):
            block = 20 * shard + local
            token, half, lane = 2 * shard + local // 10, local % 10 // 5, local % 5
            index = 4 * block
            owner = FA_GROUPS[2 * token + half][lane]
            core = physical_core_id(owner, placement)
            encoded = (
                physical_core_id(owner)
                if task.scalar_count() == 5
                else int(task.scalar(5 + block // 8)) >> (8 * (block % 8)) & 255
            )
            assert encoded == binding["cores"][shard][local] == core
            work, query, window, pages = (task.tensor(index + i) for i in range(4))
            assert task.tag(index) == TensorArgType.INOUT
            assert all(task.tag(index + i) == TensorArgType.INPUT for i in (1, 2, 3))
            base = binding["allocations"][shard][local]
            assert _physical(worker, work, device, core) == (base.base, base.nbytes)
            assert _physical(worker, query, device, core) == (base.base + layout.QUERY, 65536)
            assert query.dtype == DataType.BFLOAT16.value
            _physical(worker, window, device, core)
            _physical(worker, pages, device, core)
            key = token, half, lane
            fields = binding["endpoints"][key]
            meta = np.frombuffer(_read(worker, base, 64), "<u8")
            assert tuple(meta[:3]) == (0, 0, 1)
            flags = int(meta[6])
            assert flags & 3 == ((token % 2) | half << 1)
            end = layout.GATHERED_O if lane else layout.WORKSPACE_BYTES
            expected = end + layout.SINK_BYTES + layout.MASK_BYTES
            if not lane:
                assert int(meta[5]) == 128 and not (roles & (1 << local))
                assert binding.output_endpoints[2 * token + half].address.base == base.base + layout.OUTPUT
                expected += 512
            else:
                selected = np.asarray(inputs["ids"][token][128 * (lane - 1) : 128 * lane], "<i4")
                count = len(selected)
                assert int(meta[5]) == count and bool(roles & (1 << local)) == bool(count)
                assert ("records" in fields) == ("count" in fields) == bool(count)
                primary = bool(flags & 4)
                assert ("pages" in fields) == ("directory" in fields) == primary
                if primary:
                    assert native_span(pages) == (fields["pages"].address.base, fields["pages"].nbytes)
                    words = int(meta[3])
                    np.testing.assert_array_equal(
                        read(worker, fields["pages"], "<u4", (words,)), inputs["table"][:words]
                    )
                    assert fields["directory"].address.base == base.base + expected
                    paired = binding["endpoints"][token, 1 - half, lane]["records"]
                    _directory(worker, fields["directory"], (fields["selection"], paired))
                    if "roots" in inputs:
                        root = physical_core_id(inputs["roots"][token], placement)
                        assert (fields["selection"].child, fields["selection"].core) == (0, root)
                        header = np.asarray([len(inputs["ids"][token]), *inputs["ids"][token]], "<i4")
                        np.testing.assert_array_equal(
                            read(worker, fields["selection"].slice(0, header.nbytes), "<i4", header.shape), header
                        )
                    else:
                        np.testing.assert_array_equal(read(worker, fields["selection"], "<i4", (count,)), selected)
                    expected += layout.PAIR_BYTES
                if count:
                    records = fields["records"]
                    assert (records.address.base, records.nbytes) == (base.base + expected, 320 * count)
                    assert read(worker, fields["count"], "<u4", (1,))[0] == count
                    slots = inputs["table"][selected // 128].astype("i8") * 128 + selected % 128
                    np.testing.assert_array_equal(read(worker, records, "u1", (count, 320)), inputs["pool"][slots])
                    expected += 320 * count
            with worker._fixed_memory_lock:
                buffer, origin, offset, reserved = worker._fixed_allocations[base.identity]
                peak = max(o + size for _, window, o, size in worker._fixed_allocations.values() if window == origin)
                capacity = worker._fixed_sram_windows[device, core].nbytes
            Frame(device, core, "attention", offset, buffer.nbytes, reserved, peak, capacity).check(
                {"frame": (0, base.nbytes)}, {"frame": expected}
            )


def _read(worker, base, size):
    host = worker.create_buffer(size)
    try:
        worker.copy_from(host, base)
        return bytes(host.host_view())
    finally:
        worker.release_buffer(host)


def _targets(scan, token):
    group = LI_GROUPS[token]
    for name, field in (("selected_positions", 26), ("candidate_blocks", 30)):
        roots = scan.output_addresses[name]
        if not roots:
            continue
        root = roots[group[0]]
        if field == 26 and "selection_fa" in scan.outputs:
            receivers = [scan.outputs["selection_fa"][token, i // 5, i % 5] for i in range(10)]
            if not scan.fixed_regions:
                receivers.insert(0, root)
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
    fixed = bool(scan.fixed_regions)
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


def run_reuse(worker, binding, handle, inputs, placement=None, *, compiled_for=None):
    poison_records(worker, binding, upload)
    with (
        patch.object(worker, "_submit_locked", wraps=worker._submit_locked) as submit,
        patch.object(worker, "copy_to", wraps=worker.copy_to) as copies,
    ):
        binding["batch"].wait(
            program.launch(worker, handle, binding, CallConfig(), compiled_for=compiled_for), timeout=300
        )
    submit.assert_called_once()
    copies.assert_not_called()
    check_reuse(worker, binding, inputs, placement)
    return np.stack([read(worker, ep, "bf16", (32, 512)) for ep in binding.output_endpoints])


def check_precision(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=0.002, rtol=0.016)
    for observed, reference in zip(actual, expected, strict=True):
        assert np.linalg.norm(observed.astype("f8") - reference) <= 0.008 * np.linalg.norm(reference.astype("f8"))


def check_rebind(inputs, reference, platform, device, work, *, c2_reuse_mla=False):
    """Compare a replay and same-address rebind with a fresh Worker."""
    changed = dict(inputs, q=np.bitwise_xor(inputs["q"], np.uint16(0x8000)))
    changed["ids"] = [row[::-1].copy() for row in inputs["ids"]]
    expected = [reference(sample)["attention"] for sample in (inputs, changed)]
    observed = {}
    for fresh in (False, True):
        with Worker(WorkerSpec(2, device_id=device), platform=platform, runtime="host_build_graph") as worker:
            worker.init()
            binding = handle = previous = locations = manifest = compiled_for = None
            try:
                for version in (1,) if fresh else (0, 1):
                    sample = changed if version else inputs
                    with measure_initialization(work / f"prepare-{fresh}-{version}", pool=True):
                        binding = program.prepare(worker, sample, c2_reuse_mla=c2_reuse_mla)
                    where = [(ep.device_id, ep.core, ep.address.base) for ep in binding.output_endpoints]
                    if previous is not None:
                        assert where == locations
                        with np.testing.assert_raises_regex(ValueError, "generation"):
                            previous.validate()
                    abi = binding["bindings"]
                    if manifest != abi._layout():
                        if handle is not None:
                            worker.unregister(handle)
                        handle = worker.register(program.build_device(binding, work / "build"))
                        manifest = abi._layout()
                        compiled_for = binding
                    for replay in (False, True):
                        actual = run_reuse(worker, binding, handle, sample, compiled_for=compiled_for)
                        check_precision(actual, expected[version])
                        np.testing.assert_array_equal(actual, observed.setdefault(version, actual))
                        if not replay:
                            fields = next(row for row in binding["endpoints"].values() if "directory" in row)
                            for field in ("pages", "selection", "directory"):
                                ep = fields[field]
                                with np.testing.assert_raises_regex(ValueError, "overlaps retained"):
                                    upload(worker, ep.address + (ep.nbytes - 1), b"\x00")
                    previous, locations = binding, where
            finally:
                if binding is not None:
                    binding["batch"].close()
                if handle is not None:
                    worker.unregister(handle)
            assert not worker._fixed_allocations
    assert not np.array_equal(observed[0], observed[1])
