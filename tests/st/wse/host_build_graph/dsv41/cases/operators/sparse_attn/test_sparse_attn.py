# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check K134 results, C2 handoff and standalone L25 selection fields."""

import json
import os
import uuid

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType, TensorArgType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.graph_dependencies import check_attention_groups
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import CORES, FA_GROUPS, physical_core_id
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import (
    allocate_frames,
    native_span,
    read,
)
from tests.st.wse.host_build_graph.dsv41.cases.operators.sparse_attn import golden
from tests.st.wse.host_build_graph.dsv41.cases.operators.sparse_attn import inputs as samples
from tests.st.wse.host_build_graph.dsv41.common.communication.tensor_transfer import Endpoint
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


# ── Execution ─────────────────────────


def _check_direct_inputs(worker, binding, inputs, placement):
    """Resolve local K134 roots at their real byte offsets before launch."""
    args = binding["tasks"]
    (device,) = binding["device_ids"]
    query = inputs["q"].data
    sink = inputs["sink"].data.reshape(2, 32)
    visible = inputs["window_slots"].data
    cursor = 0
    for block in range(80):
        token, local = divmod(block, 10)
        half, lane = divmod(local, 5)
        core = physical_core_id(FA_GROUPS[2 * token + half][lane], placement)
        assert (int(args.scalar(1 + block // 8)) >> (8 * (block % 8))) & 255 == core
        base = worker.device_memory().get_base_addr(coreid=core)

        def operand(index, dtype):
            tensor = args.tensor(cursor + index)
            assert args.tag(cursor + index) == TensorArgType.INPUT and DataType(tensor.dtype) == dtype
            addr, size = native_span(tensor)
            assert base.base <= addr and addr + size <= base.base + base.nbytes
            return Endpoint(base + (addr - base.base), size, 0, core, device)

        assert args.tag(cursor) == TensorArgType.INOUT
        np.testing.assert_array_equal(read(worker, operand(1, DataType.UINT8), "<f4", (32,)), sink[half])
        q = read(worker, operand(2, DataType.BFLOAT16), "bf16", (4, 16, 512))
        np.testing.assert_array_equal(q[:, :8].reshape(32, 512), query[token, half * 32 : half * 32 + 32])
        assert not q[:, 8:].any()
        meta = read(worker, operand(3, DataType.UINT64), "<u8", (8,))
        mask = read(worker, operand(4, DataType.FLOAT32), "<f4", (128,))
        positions = read(worker, operand(5, DataType.INT32), "<i4", (-1,))
        if not len(inputs["cache"].data):
            expected = np.array_split(visible[token], 5)[lane]
        elif not lane:
            expected = visible[token]
        else:
            ids = inputs["cache_ids"].data[token, 128 * (lane - 1) : 128 * lane]
            expected = 128 * inputs["table"].data[ids // 128].astype("i8") + ids % 128
        assert len(positions) == meta[5] == len(expected)
        valid = expected >= 0
        assert bool(meta[3]) == bool(not valid.any())
        np.testing.assert_array_equal(mask[: len(expected)], np.where(valid, 0, -np.inf))
        assert np.isneginf(mask[len(expected) :]).all() and np.all(positions[~valid] == -1)
        if valid.any():
            pool = inputs["cache" if lane and len(inputs["cache"].data) else "window"].data
            records = read(worker, operand(6, DataType.UINT8), "u1", (-1, pool.shape[1]))
            assert np.all(positions[valid] >= 0)
            np.testing.assert_array_equal(records[positions[valid]], pool[expected[valid]])
        cursor += 6 + int(valid.any())
        if not lane:
            result = binding.output_endpoints[2 * token + half]
            assert args.tag(cursor) == TensorArgType.OUTPUT_EXISTING
            assert native_span(args.tensor(cursor)) == (result.address.base, 32768)
            cursor += 1
    assert cursor == args.tensor_count()


@pytest.mark.parametrize("case", ["dense128", "hybrid640", "rounding_sink"])
def test_sparse_attn(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    inputs = samples.make_inputs(case)
    cores = None
    if case == "hybrid640":
        cores = [physical_core_id(owner) for owner in range(CORES)]
        last = FA_GROUPS[-1][-1]
        cores[last], cores[119] = cores[119], cores[last]
        monkeypatch.setenv("SIMPLER_WSE_CAPTURE_SYNC", "1")
        if "SIMPLER_WSE_MEMORY_CAPTURE_ID" not in os.environ:
            monkeypatch.setenv("SIMPLER_WSE_CAPTURE_MEMORY", "0")
            monkeypatch.setenv("SIMPLER_WSE_MEMORY_CAPTURE_ID", uuid.uuid4().hex)
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        binding = program.prepare(worker, inputs, placement=cores)
        _check_direct_inputs(worker, binding, inputs, cores)
        entry = worker.register(program.build_device(binding, tmp_path / "build"))
        config = CallConfig()
        config.enable_dep_gen = True
        config.output_prefix = str(tmp_path / "capture")
        binding["batch"].wait(program.launch(worker, entry, binding, config), timeout=180)
        views = {
            "attention": {
                group[0]: read(worker, endpoint, "bf16", (32, 512))
                for group, endpoint in zip(FA_GROUPS, binding.output_endpoints, strict=True)
            }
        }
        errors, count = golden.check_precision(case, views)
        assert count > 0 and not errors, "\n".join(errors)
        check_attention_groups(tmp_path / "capture", (device,))
        calendar = json.loads((tmp_path / "capture/calendar.json").read_text())
        assert {job["task"] for row in calendar["cores"] for job in row} == {0}
        active = [core for core, row in enumerate(calendar["cores"]) if row]
        assert active == sorted(physical_core_id(owner, cores) for row in FA_GROUPS for owner in row)
        assert len(active) == 80 and len(calendar["groups"]) == 16
        assert all(group["scope"] == "local" for group in calendar["groups"])
        binding["batch"].close()


@pytest.mark.parametrize("long_context", [False, True])
def test_c2_fields(long_context, st_platform, st_device_ids):
    start, slots, lanes = (131064, 65536, 4) if long_context else (1, 256, 1)
    cores = [30 * (t // 2) + 3 * (t % 2) + h + 6 * lane for t in range(8) for h in range(2) for lane in range(5)]
    readers = [cores[10 * t + lane] for t in range(8) for lane in range(1, lanes + 1)]
    table = np.arange(slots // 128, dtype="<u4")[::-1]
    ids = [np.arange(512 if long_context else 1 + t // 2, dtype="<i4") for t in range(8)]
    sink = np.arange(64, dtype="<f4")
    inputs = dict(
        options=dict(index_start=start, layer=3),
        attention=dict(table=table, sink=sink, visible=np.full((8, 128), -1, "<i4")),
        incoming=dict(table=table, ids=ids, pool=np.zeros((slots, 320), "u1")),
    )
    weights, ws = program.fa_plan(inputs)
    assert list(weights) == list(ws) == cores
    for b, core in enumerate(cores):
        assert weights[core] == sink.reshape(2, 32)[b // 5 % 2].tobytes()
        assert ws[core] == (249984 if b % 5 == 0 else 209024)
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with SramBinding(worker) as batch:
            addresses, _ = allocate_frames(batch, cores, 2052)
            scan = [Endpoint(addr, 2052, 0, c, device) for c, addr in zip(cores, addresses, strict=True)]
            for ep in scan:
                batch.output(ep.tensor(), child=0, core=ep.core, address=ep.address)
            main = dict(table=table, slots=slots)
            wrong = scan.copy()
            wrong[1], wrong[6] = wrong[6], wrong[1]
            with pytest.raises(ValueError, match="replica"):
                program.bind_fa_fields(batch, inputs, scan=wrong, main=main)
            with pytest.raises(ValueError, match="page order"):
                program.bind_fa_fields(batch, inputs, scan=scan, main=dict(main, table=table[::-1]))
            resident = program.bind_fa_fields(batch, inputs, scan=scan, main=main)
            cpu = program.bind_fa_fields(batch, inputs)
        try:
            for b, meta in enumerate(resident["roots"]["fa_meta"]):
                window = worker.device_memory().get_base_addr(coreid=cores[b])
                start_addr, size = native_span(meta)
                raw = read(
                    worker, Endpoint(window + (start_addr - window.base), size, 0, cores[b], device), "u1", (size,)
                ).tobytes()
                words = np.frombuffer(raw, "<u8")
                assert int(words[6]) >> 18 == (start + b // 10 + 1) // 2
                assert bool(int(words[6]) & 4) == (cores[b] in readers)
            headers = resident["roots"]["Reuse.headers"]
            assert len(headers) == len(readers)
            # The resident selection is a read-only U8 prefix borrowed from the same Scan core.
            args = resident["args"]
            first_header = args.tensor_count() - len(readers)
            for k, header in enumerate(headers):
                slot = first_header + k
                assert args.tag(slot) == TensorArgType.INPUT
                assert DataType(args.tensor(slot).dtype) == DataType.UINT8
                assert native_span(args.tensor(slot)) == native_span(header)
                ep = scan[10 * (k // lanes) + 1 + k % lanes]
                assert native_span(header) == (ep.address.base, 4 * (1 + len(ids[k // lanes])))
            for variant in (cpu, resident):
                assert [ep.core for ep in variant["result"]] == cores[::5]
                assert all(ep.nbytes == 32768 for ep in variant["result"])
            for name, values, owners, expected in (
                ("FA.pages.C2", resident, readers, [table[: 512 if long_context else 1]] * len(readers)),
                ("FA.pages.CPU", cpu, readers, [table[: 1 + k % lanes] for k in range(len(readers))]),
                (
                    "Reuse.ids",
                    cpu,
                    sorted(readers),
                    [
                        ids[k // lanes][128 * (k % lanes) : 128 * (1 + k % lanes)]
                        for k in sorted(range(len(readers)), key=readers.__getitem__)
                    ],
                ),
                ("page_pos", cpu, cores[::5], [np.full(128, -1, "<i4")] * 16),
            ):
                for v, c, data in zip(values["roots"][name], owners, expected, strict=True):
                    base = worker.device_memory().get_base_addr(coreid=c)
                    addr, n = native_span(v)
                    assert addr % 4 == 0 and n == data.nbytes and DataType(v.dtype) == DataType.UINT8
                    assert (
                        read(worker, Endpoint(base + (addr - base.base), n, 0, c, device), "u1", (n,)).tobytes()
                        == data.tobytes()
                    )
        finally:
            batch.close()


@pytest.mark.parametrize("start", [8, 131064])
def test_l25_cpu_selection(start, st_platform, st_device_ids):
    """Read only CPU-selected positions, including inactive compressed lanes."""
    lanes = 1 if start == 8 else 4
    pages = np.arange((start + 135) // 128, dtype="<u4")[::-1].copy()
    ids = [np.arange(start + t, start + t - min(512, start + t + 1), -1, dtype="<i4") for t in range(8)]
    prior = dict(ids=ids, table=pages, pool=np.zeros((128 * len(pages), 320), "u1"))
    request = dict(
        options=dict(index_start=start, layer=25),
        attention=dict(table=pages, visible=np.full((8, 128), -1, "<i4"), sink=np.arange(64, dtype="<f4")),
        incoming=prior,
    )
    device = st_device_ids[0]
    with Worker(WorkerSpec(2, device_id=device), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()
        with SramBinding(worker) as batch:
            invalid = ids[0].copy()
            invalid[0] = -1
            with pytest.raises(ValueError, match="ID segment"):
                program.bind_fa_fields(batch, dict(request, incoming=dict(prior, ids=[invalid, *ids[1:]])), c1=True)
            if lanes == 4:
                with pytest.raises(ValueError, match="page order"):
                    program.bind_fa_fields(batch, dict(request, incoming=dict(prior, table=pages[::-1])), c1=True)
            fa = program.bind_fa_fields(batch, request, c1=True)
        try:
            roots = fa["roots"]
            assert "Reuse.headers" not in roots and "fa_length" not in roots
            assert len(roots["fa_records"]) == 16 * lanes and len(roots["fa_mask"]) == 80
            assert all(DataType(v.dtype) == DataType.FLOAT32 for v in roots["fa_mask"])
            slices = {}
            for token, row in enumerate(ids):
                for lane in range(lanes):
                    core = physical_core_id(FA_GROUPS[2 * token][1 + lane])
                    slices[core] = row[128 * lane : 128 * (lane + 1)]
            for field, cores in (("Reuse.ids", sorted(slices)), ("FA.pages.CPU", slices)):
                for tensor, core in zip(roots[field], cores, strict=True):
                    selected = slices[core]
                    expected = selected if field == "Reuse.ids" else pages[: 1 + int(selected.max()) // 128]
                    addr, size = native_span(tensor)
                    assert DataType(tensor.dtype) == DataType.UINT8 and size == expected.nbytes and addr % 4 == 0
                    base = worker.device_memory().get_base_addr(coreid=core)
                    ep = Endpoint(base + (addr - base.base), size, 0, core, device)
                    np.testing.assert_array_equal(read(worker, ep, expected.dtype, expected.shape), expected)
        finally:
            batch.close()
