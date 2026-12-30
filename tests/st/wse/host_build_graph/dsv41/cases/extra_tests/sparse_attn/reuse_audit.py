# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the submitted Scan and attention fields and their actual dispatch identities."""

from collections import Counter
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TensorArgType

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import FA_GROUPS, LI_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    native_span,
    read,
    upload,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.resource_audit import collect
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program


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
    assert worker._config.get("device_id", 0) == device, "remote attention operand"
    window = worker.device_memory().get_base_addr(coreid=core)
    assert window.base <= address and address + extent <= window.base + window.nbytes, "remote attention operand"
    return address, extent


def poison_records(worker, binding):
    for fields in binding["endpoints"].values():
        if "records" in fields:
            records = fields["records"]
            upload(worker, records.address, b"\xa5" * records.nbytes)


def _sender_cores(inputs, placement):
    if "roots" not in inputs:
        return set()
    compute = {physical_core_id(owner, placement) for group in FA_GROUPS for owner in group}
    return {
        physical_core_id(owner, placement)
        for owner, row in zip(inputs["roots"], inputs["ids"], strict=True)
        if len(row)
    } - compute


def _check_lane_image(worker, fields, inputs, key, indices, selected, placement):
    token, half, lane = key
    n = 128 if not lane else len(selected)
    first = 128 * max(0, lane - 1)
    reader = bool(lane and n and not half)
    local = "roots" not in inputs or fields["ws"].core == physical_core_id(inputs["roots"][token], placement)
    role = token % 2 | half << 1 | reader << 2 | local << 7 | first << 8 | len(indices) << 18
    words = int(selected.max()) // 128 + 1 if reader else 0
    expected = np.asarray((0, 0, 1, words, len(inputs["pool"]), n, role, int("roots" in inputs)), "<u8")
    q = np.zeros((4, 16, 512), "<u2")
    q[:, :8] = inputs["q"][token, 32 * half : 32 * (half + 1)].reshape(4, 8, 512)
    valid = np.arange(128) < n if lane else inputs["visible"][token] >= 0
    mask = np.where(valid, 0, -np.inf).astype("<f4")
    for field, payload in (("query", q), ("meta", expected), ("mask", mask)):
        assert read(worker, fields[field], "u1", (-1,)).tobytes() == payload.tobytes(), (key, field)
    assert ("pages" in fields) == reader
    assert ("records" in fields) == bool(lane and n)


def _check_column(tensor, name, ep, external):
    columns = {
        "query": (DataType.BFLOAT16, 65536, 64),
        "meta": (DataType.UINT64, 64, 8),
        "mask": (DataType.FLOAT32, 512, 4),
    }
    if name in columns:
        dtype, size, alignment = columns[name]
        assert ep.address.base % alignment == 0 and ep.nbytes == size
        assert DataType(tensor.dtype) == (DataType.UINT8 if external else dtype)
        if external:
            assert tuple(tensor.shapes) == (size,) and tuple(tensor.strides) == (1,)


def _check_deliveries(worker, binding, inputs, placement, senders):
    """Read each receiver's actual source, byte count and notification after K134."""
    intervals = {core: [] for core in senders}
    for (token, half, lane), fields in binding["endpoints"].items():
        ws = fields["ws"]
        offset = ws.address.base - worker.device_memory().get_base_addr(coreid=ws.core).base
        # {count, local_core, {src_core, bytes, notify_offset}}: one Device, no device word.
        table = read(worker, ws.slice(64 + 65536 + 7424, 20), "<u4", (5,))
        first = 128 * max(0, lane - 1)
        capacity = min(128, max(0, len(inputs["ids"][token]) - first))
        if half or not lane or not capacity:
            assert table[0] == 0
            continue
        src = physical_core_id(inputs["roots"][token], placement)
        if src not in senders:
            assert table[0] == 0
            continue
        skip = int(first == 0)
        begin = 4 * (first + 1 - skip)
        size = 4 * (capacity + skip)
        assert tuple(table) == (1, ws.core, src, size, offset + 64 + 65536 + 7936)
        intervals[src].append((begin, begin + int(table[3])))
    for core, ranges in intervals.items():
        # Each active lane has one destination and cannot coalesce with a different destination.
        assert ranges and ranges[0][0] == 0
        assert all(left[1] == right[0] for left, right in zip(ranges[:-1], ranges[1:], strict=True))
        assert ranges[-1][1] <= 2052
        (token,) = [t for t, owner in enumerate(inputs["roots"]) if physical_core_id(owner, placement) == core]
        assert ranges[-1][1] == 4 * (1 + len(inputs["ids"][token]))


def check_reuse_inputs(worker, binding, inputs, placement=None):
    """Match the submitted K134 operands to the CPU selection and the two local copies."""
    (device,) = binding["device_ids"]
    task = binding["tasks"]
    senders = _sender_cores(inputs, placement)
    assert not senders or binding["c2_reuse_mla"]
    assert task.tag(0) == TensorArgType.INPUT
    assert native_span(task.tensor(0)) == (
        worker.device_memory().get_base_addr(memory="global").base,
        inputs["pool"].nbytes,
    )
    assert task.scalar_count() == (20 if "roots" in inputs else 19)
    assert int(task.scalar(0)) == 2
    if "roots" in inputs:
        assert int(task.scalar(19)) == sum(
            physical_core_id(owner, placement) << (8 * t) for t, owner in enumerate(inputs["roots"])
        )
    assert binding["source"].published and binding["source"].upload is None
    cursor = 1
    for block in range(80):
        token, local = divmod(block, 10)
        half, lane = divmod(local, 5)
        owner = FA_GROUPS[2 * token + half][lane]
        core = physical_core_id(owner, placement)
        assert (int(task.scalar(1 + block // 8)) >> (8 * (block % 8))) & 255 == core
        assert int(task.scalar(11 + token)) == len(inputs["ids"][token])
        fields = binding["endpoints"][token, half, lane]
        indices = np.asarray(inputs["ids"][token], "<i4")
        selected = indices[128 * (lane - 1) : 128 * lane] if lane else None
        names = ["ws", "sink", "query", "meta", "mask"]
        if lane == 0:
            names.extend(("window", "pos", "result"))
        elif len(selected):
            names.append("records")
            if "pages" in fields:
                names.append("pages")
                if "roots" not in inputs or lane == 1:
                    names.append("selection")
                else:
                    first = binding["endpoints"][token, half, 1]["selection"]
                    assert fields["selection"].address.base == first.address.base
        _check_lane_image(worker, fields, inputs, (token, half, lane), indices, selected, placement)
        for name in names:
            ep = fields[name]
            tensor = task.tensor(cursor)
            assert native_span(tensor) == (ep.address.base, ep.nbytes)
            if name != "selection":
                assert ep.core == core
            _physical(worker, tensor, device, ep.core)
            _check_column(tensor, name, ep, bool(senders))
            tag = (
                TensorArgType.INOUT
                if name == "ws"
                else TensorArgType.OUTPUT_EXISTING
                if name in ("records", "result")
                else TensorArgType.INPUT
            )
            assert task.tag(cursor) == tag
            cursor += 1
        np.testing.assert_array_equal(read(worker, fields["sink"], "<f4", (32,)), inputs["sink"].reshape(2, 32)[half])
        if not lane:
            assert binding.output_endpoints[2 * token + half].address.base == fields["result"].address.base
            np.testing.assert_array_equal(read(worker, fields["pos"], "<i4", (128,)), inputs["visible"][token])
            continue
        if not len(selected):
            assert "pages" not in fields and "selection" not in fields
            continue
        pair = binding["endpoints"][token, 1 - half, lane]
        assert ("pages" in fields) != ("pages" in pair)
        if "pages" in fields:
            words = int(selected.max()) // 128 + 1
            np.testing.assert_array_equal(read(worker, fields["pages"], "<u4", (-1,)), inputs["table"][:words])
            if "roots" in inputs:
                assert fields["selection"].core == physical_core_id(inputs["roots"][token], placement)
                assert fields["selection"].nbytes == 2052
                header = np.full(513, -1, "<i4")
                header[0] = len(indices)
                header[1 : 1 + len(indices)] = indices
                np.testing.assert_array_equal(
                    read(worker, fields["selection"].slice(0, header.nbytes), "<i4", (-1,)), header
                )
            else:
                np.testing.assert_array_equal(read(worker, fields["selection"], "<i4", (-1,)), selected)
    assert cursor == task.tensor_count()


def check_reuse(worker, binding, inputs, placement=None):
    check_reuse_inputs(worker, binding, inputs, placement)
    senders = _sender_cores(inputs, placement)
    if senders:
        _check_deliveries(worker, binding, inputs, placement, senders)
    for (token, _, lane), fields in binding["endpoints"].items():
        if "records" not in fields:
            continue
        selected = np.asarray(inputs["ids"][token][128 * (lane - 1) : 128 * lane], "<i4")
        slots = inputs["table"][selected // 128].astype("i8") * 128 + selected % 128
        np.testing.assert_array_equal(
            read(worker, fields["records"], "u1", (len(selected), 320)), inputs["pool"][slots]
        )


def check_scan_headers(worker, scan, views):
    """Check the count, ordered payload and unused words of every published replica."""
    for t, group in enumerate(LI_GROUPS):
        for name, source, capacity in (
            ("selection_fa", "selected_positions", 512),
            ("cand_pool", "candidate_blocks", 2048),
        ):
            if not views.get(source):
                continue
            row = views[source][group[0]].view("<i4").ravel()
            assert len(row) == capacity + 1 and 0 <= row[0] <= capacity
            assert np.all(row[1 + row[0] :] == -1)
            copies = scan.outputs[name]
            keys = (
                [(t, h, lane) for h in range(2) for lane in range(5)]
                if name == "selection_fa"
                else (group if scan.c1 else group[:1])
            )
            for key in keys:
                ep = copies[key]
                assert ep.nbytes == row.nbytes
                np.testing.assert_array_equal(read(worker, ep, "<i4", row.shape), row)


def check_candidate_segments(worker, scan, *, require_moved):
    """Locate each stripe's gathered block IDs and BF16 maxima using the live merge directory."""
    nonzero_prefix = []
    for token in range(8):
        (merge,) = [s for s in range(15) if scan.frames[token, s].merge == scan.frames[token, s].site]
        arena = scan.arenas[token, merge]
        ctrl = read(worker, arena.slice(0, 128), "<u4", (32,))
        assert int(ctrl[2]) & 1024 and int(ctrl[28]) == merge
        visible, total = int(ctrl[3]), int(ctrl[27])
        blocks = (visible + 7) // 8
        nonzero_prefix.append(bool(int(ctrl[4])))
        prefix = 0 if int(ctrl[2]) & 128 and int(ctrl[2]) & 1 else 128
        ids = read(worker, arena.slice(prefix + int(ctrl[22]) + total * 4, blocks * 4), "<i4", (blocks,))
        values = read(worker, arena.slice(prefix + int(ctrl[23]) + total * 2, blocks * 2), "<u2", (blocks,))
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
            source_prefix = 0 if int(meta[2]) & 128 and int(meta[2]) & 2048 else 128
            maxima = read(worker, source.slice(source_prefix + int(meta[14]) - size * 2, size * 2), "<u2", (size,))
            np.testing.assert_array_equal(values[first:end], maxima[selected - first])
            if end == blocks and visible % 8:
                assert maxima[-1] == 0x7F80
    if require_moved:
        assert any(nonzero_prefix), "expected a merge stripe after the first block segment"


def run_reuse(worker, binding, handle, inputs, placement=None, *, compiled_for=None):
    poison_records(worker, binding)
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
                        assert previous["batch"]._state == "closed"
                        with np.testing.assert_raises_regex(ValueError, "no longer live"):
                            previous.validate()
                    abi = binding["signature"]
                    if manifest != abi:
                        if handle is not None:
                            worker.unregister(handle)
                        handle = worker.register(program.build_device(binding, work / "build"))
                        manifest = abi
                        compiled_for = binding
                    for replay in (False, True):
                        actual = run_reuse(worker, binding, handle, sample, compiled_for=compiled_for)
                        check_precision(actual, expected[version])
                        np.testing.assert_array_equal(actual, observed.setdefault(version, actual))
                    previous, locations = binding, where
            finally:
                if binding is not None:
                    binding["batch"].close()
                if handle is not None:
                    worker.unregister(handle)
            assert not worker._fixed_allocations
    assert not np.array_equal(observed[0], observed[1])
