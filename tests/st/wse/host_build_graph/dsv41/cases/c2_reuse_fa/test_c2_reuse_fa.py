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

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.layer_math import headers
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import (
    check_rebind,
    check_reuse,
    invoke,
    measure_initialization,
    poison_records,
)
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.index_scan_inputs import SELECTION
from tests.st.wse.host_build_graph.dsv41.common.topology import CORES, CORES_PER_DEVICE, FA_GROUPS, LI_GROUPS
from tests.st.wse.host_build_graph.dsv41.operators.sparse_attn import program as attention_program
from tests.st.wse.host_build_graph.scene_helpers import requested_chip_level

from . import application, golden

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(4, aligned=True),
]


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


@pytest.mark.parametrize(
    "case, remap",
    [pytest.param(name, False, id=name) for name in application.cases]
    + [pytest.param("fixed_batch", True, id="remapped")],
)
def test_c2_reuse_fa(request, case, remap, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = attention_program.build_reuse(tmp_path / "build", c2_reuse_mla=True)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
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

        def reject_write(*args, **kwargs):
            pytest.fail("invalid C2 inputs reached a device write")

        def run(inputs):
            if remap:
                owners = tuple(30 * c + (29 - 7 * b + c) % 30 for c in range(4) for b in range(30))
                inputs = dict(inputs, scope_owners=owners)
            if case == "full_640":
                # Source each header on the next Device and rotate each Device's Core map independently.
                owners = tuple(
                    child * CORES_PER_DEVICE + (core + child + 1) % CORES_PER_DEVICE
                    for child in range(len(devices))
                    for core in range(CORES_PER_DEVICE)
                )
                roots = tuple(group[-1] for group in LI_GROUPS[2:] + LI_GROUPS[:2])
                inputs = dict(inputs, roots=roots, scope_owners=owners)
            options = dict(device_ids=devices)
            with monkeypatch.context() as guard:
                guard.setattr(Worker, "copy_to", reject_write)
                slots = len(inputs["pool"])
                windows = [worker.device_memory(worker_id=i).get_base_addr(memory="global") for i in range(4)]
                pool_views = tuple(base.tensor(shapes=(slots, 320), dtype=DataType.UINT8) for base in windows)
                for bad in (
                    dict(pool=inputs["pool"][:, :1]),
                    dict(q=inputs["q"][..., :-1]),
                    dict(window=inputs["window"][:, :-1]),
                    dict(visible=inputs["visible"][:, :-1]),
                    dict(visible=np.full((8, 128), 256, "<i4")),
                    dict(sink=inputs["sink"][:32]),
                    dict(ids=[[-1]] * 8),
                    dict(ids=[[128 * len(inputs["table"])]] * 8),
                    dict(pool_binding=pool_views, pool_slots=slots),
                    dict(pool_binding=pool_views[::-1], pool_slots=slots),
                ):
                    with pytest.raises(ValueError):
                        attention_program.prepare(worker, dict(inputs, **bad), **options)

            with measure_initialization(tmp_path / "preparation", pool=True):
                deployment = attention_program.prepare(worker, inputs, **options)
            handle = worker.register(program)
            expected = headers(inputs["ids"], SELECTION - 1)
            owners = inputs.get("scope_owners", range(CORES))
            assert len(deployment["endpoints"]) == sum(len(group) for group in FA_GROUPS)
            previous = None
            for generation in range(2):
                poison_records(worker, deployment, upload)
                config = CallConfig()
                config.enable_chip_swimlane = requested_chip_level(request)
                config.output_prefix = str(tmp_path / f"run_{generation}")

                submitted = invoke(
                    worker,
                    lambda: attention_program.launch(worker, handle, deployment, config),
                    config,
                    devices,
                    (134,),
                    timeout=1800,
                    exchange=deployment["exchange"],
                )
                check_reuse(worker, deployment, submitted, inputs, inputs["ids"])
                if case == "full_640":
                    for token, root in enumerate(roots):
                        fields = deployment["endpoints"][token, 0, 1]
                        endpoint = fields["selection"]
                        assert (endpoint.child, endpoint.core) == divmod(owners[root], CORES_PER_DEVICE)
                        assert endpoint.child != token // 2
                        header = read(worker, endpoint.address, expected[token].shape, "u1")
                        np.testing.assert_array_equal(header, expected[token])
                bits = np.stack(
                    [read(worker, endpoint.address, (32, 512), "<u2") for endpoint in deployment.output_endpoints]
                )
                actual = (bits.astype("<u4") << 16).view("<f4")
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            worker.unregister(handle)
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


def test_c2_reuse_rebind(request, tmp_path, st_platform, st_device_ids, native_profile):
    assert native_profile["hardware"]["core_count"] == 30
    check_rebind(
        golden.make_inputs("fixed_batch"),
        golden.reference,
        st_platform,
        tuple(reversed(st_device_ids)),
        tmp_path,
        requested_chip_level(request),
        c2_reuse_mla=True,
    )
