# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Original whole-operator cases with native resident ownership and reuse checks."""

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import CallConfig, DataType
from simpler.wse import SramBinding

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.attention import recipes_attention_rows
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.audit import check
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import invoke, measure_initialization
from tests.st.wse.host_build_graph.dsv41.common.deployment import allocate_frames
from tests.st.wse.host_build_graph.dsv41.common.topology import COLUMNS, FA_GROUPS, RETICLES, ROWS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


def test_single_key_rounding():
    """A single visible key places exp(-sink) at a BF16 rounding boundary."""
    query = np.zeros((1, 512), dtype=np.float32)
    sink = np.array([3.511698007583618], dtype=np.float32)
    output = recipes_attention_rows(query, [np.ones_like(query)], sink)
    np.testing.assert_array_equal(output, np.full_like(query, 0.0289306640625))


@pytest.fixture
def native_profile(dsv41_profile):
    return dsv41_profile


def read(worker, address, shape, dtype):
    count = int(np.prod(shape)) * np.dtype(dtype).itemsize
    host = worker.create_buffer(count)
    try:
        worker.copy_from(host, address)
        return np.frombuffer(host.host_view(), dtype=dtype).copy().reshape(shape)
    finally:
        worker.release_buffer(host)


def _resident(worker, devices, values):
    """Place compact Q and updated Window on the FA producers independently of K134."""
    rows = tuple(tuple(owner % 30 for group in FA_GROUPS[4 * i : 4 * i + 4] for owner in group) for i in range(4))
    memories = [worker.device_memory(worker_id=i) for i in range(4)]
    query, window = [{} for _ in devices], [{} for _ in devices]
    with SramBinding(worker) as batch:
        buffers, _ = allocate_frames(batch, memories, rows, 32768 + 256 * 544)
        for child, row in enumerate(rows):
            for block, core in enumerate(row):
                address = buffers[child][block]
                owner = dict(child=child, core=core)
                q = batch.view(address.tensor((32, 512), DataType.BFLOAT16), address=address, **owner)
                source = address + 32768
                w = batch.view(source.tensor((256, 544), DataType.UINT8), address=source, **owner)
                token, half = 2 * child + block // 10, (block // 5) % 2
                batch.input(q, data=values["q"][token, 32 * half : 32 * (half + 1)].tobytes())
                batch.input(w, data=values["window"].tobytes())
                query[child][core] = q
                window[child][core] = w
        sources = {
            name: dict(layout="fa_source_owner_order", device_ids=devices, operands=operand)
            for name, operand in (("query", query), ("window", window))
        }
        return program.prepare(worker, {**values, **sources}, device_ids=devices, batch=batch)


@pytest.mark.parametrize("case", application.cases)
def test_swa(request, case, tmp_path, st_platform, st_device_ids, native_profile):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(reversed(st_device_ids)) if case == "spread_window" else tuple(st_device_ids)
    assert len(devices) == 4
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in devices]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def run(inputs):
            if case == "spread_window":
                per_device = ROWS * COLUMNS
                owners = tuple(
                    child * per_device + core for child in range(RETICLES) for core in reversed(range(per_device))
                )
                inputs = dict(inputs, scope_owners=owners)
            values = {name: value.data if hasattr(value, "axes") else value for name, value in inputs.items()}
            values["visible"] = values.pop("slots")
            with measure_initialization(tmp_path / "preparation", pool=False) as events:
                deployment = program.prepare(worker, values, device_ids=devices)
            assert events and all(event["op"] == "h2d" and event["memory"] == "sram" for event in events)
            if case == "spread_window":
                root = worker.device_memory(worker_id=0).get_base_addr(coreid=per_device - 1)
                assert deployment["cores"][0][0] == per_device - 1
                workspace = deployment["allocations"][0][0]
                assert deployment.output_endpoints[0].core == per_device - 1
                assert root.base <= workspace.base and workspace.base + workspace.nbytes <= root.base + root.nbytes
            handles = worker.register(program.build_program(tmp_path / "build"))
            previous = None
            for generation in range(3 if case in ("padded_window", "spread_window") else 2):
                if generation == 2:
                    with measure_initialization(tmp_path / "resident", pool=False):
                        deployment = _resident(worker, devices, values)
                    check(deployment, deployment["bindings"].arguments())
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"run_{generation}")

                submitted = invoke(
                    worker,
                    lambda: program.launch(worker, handles, deployment, config),
                    config,
                    devices,
                    (134,),
                    timeout=1800,
                    exchange=deployment["exchange"],
                )
                counts = check(deployment, submitted)
                # Both head groups decode each nonempty window shard locally, even for remote sources.
                shards = np.array_split(values["visible"], 5, axis=1)
                active = sum(np.any(shard >= 0, axis=1).sum() for shard in shards)
                assert counts.get("window", (0, 0, 0)) == (2 * active, 0, 0)
                bits = np.stack(
                    [read(worker, endpoint.address, (32, 512), "<u2") for endpoint in deployment.output_endpoints]
                )
                actual = (bits.astype("<u4") << 16).view("<f4")
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            worker.unregister(handles)
            deployment["batch"].close()
            return dict(attention=actual)

        def compare(actual, expected, *, atol=0, rtol=0, max_nrms=None):
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            assert np.isfinite(actual).all()
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, b in zip(actual, expected):
                    delta = np.linalg.norm(a.astype("f8") - b)
                    norm = np.linalg.norm(b.astype("f8"))
                    assert delta <= max_nrms * norm

        application.example(case, run, compare)
    finally:
        worker.close()
