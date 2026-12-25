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
from simpler.task_interface import CallConfig

from tests.st.wse.host_build_graph.dsv41.cases.common.golden.numerics import bf16_bytes
from tests.st.wse.host_build_graph.dsv41.cases.sparse_attn.reuse_audit import (
    check_rebind,
    check_reuse,
    invoke,
    measure_initialization,
    poison_records,
)
from tests.st.wse.host_build_graph.dsv41.common.deployment import FA_GROUPS
from tests.st.wse.host_build_graph.dsv41.common.exchange.native import upload
from tests.st.wse.host_build_graph.dsv41.common.index_scan_inputs import SELECTION, bind_id_rows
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


@pytest.mark.parametrize("case", application.cases)
def test_c1_reuse_fa(request, case, tmp_path, st_platform, st_device_ids, native_profile, monkeypatch):
    assert st_platform == "wsesim"
    assert native_profile["hardware"]["core_count"] == 30
    assert native_profile["hardware"]["pe_per_core"] == 4
    devices = tuple(st_device_ids)
    assert len(devices) == 4
    program = attention_program.build_reuse(tmp_path / "build", pto_isa_root=None)
    worker = Worker(
        WorkerSpec(3, children=[WorkerSpec(2, device_id=device) for device in st_device_ids]),
        platform=st_platform,
        runtime="host_build_graph",
    )
    views = {}
    try:
        worker.init()
        for child in range(4):
            memory = worker.device_memory(worker_id=child)
            assert memory.get_base_addr(coreid=29).nbytes > 0
            with pytest.raises((ValueError, RuntimeError, IndexError)):
                memory.get_base_addr(coreid=30)

        def reject_write(*args, **kwargs):
            pytest.fail("invalid C1 header reached a device write")

        def run(inputs):
            options = dict(device_ids=devices)
            if case == "fixed_batch":
                with monkeypatch.context() as guard:
                    guard.setattr(Worker, "copy_to", reject_write)
                    rows = bind_id_rows("selection_fa", SELECTION, [[0]] * 8, 2)
                    too_many, negative = rows[0].copy(), rows[0].copy()
                    too_many[0, 0], negative[0, 1] = SELECTION, -1
                    for header in (rows[0].astype("<i8"), rows[0][:, :-1], too_many, negative):
                        with pytest.raises(ValueError, match="selection_fa"):
                            attention_program.prepare(worker, dict(inputs, selection_fa={**rows, 0: header}), **options)
                for invalid in ([-1], [0, 0], list(range(513))):
                    with pytest.raises(ValueError, match="selection_fa"):
                        attention_program.prepare(worker, dict(inputs, ids=[invalid, *inputs["ids"][1:]]), **options)
                with pytest.raises(ValueError, match="page table"):
                    attention_program.prepare(
                        worker, dict(inputs, ids=[[128 * len(inputs["table"])], *inputs["ids"][1:]]), **options
                    )
            with measure_initialization(tmp_path / "preparation", pool=True):
                deployment = attention_program.prepare(worker, inputs, **options)
            handle = worker.register(program)
            output_shape = (32, 512)
            nan_output = bf16_bytes(np.full(output_shape, np.nan, dtype=np.float32))
            previous = None
            for generation in range(2):
                poison_records(worker, deployment, upload)
                for endpoint in deployment.output_endpoints:
                    upload(worker, endpoint.address, nan_output)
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
                )
                check_reuse(worker, deployment, submitted, inputs, inputs["ids"])
                attention = {}
                for group, endpoint in zip(FA_GROUPS, deployment.output_endpoints, strict=True):
                    bits = read(worker, endpoint.address, output_shape, "<u2")
                    attention[group[0]] = (bits.astype("<u4") << 16).view("<f4")
                views["attention"] = attention
                actual = np.stack([attention[group[0]] for group in FA_GROUPS])
                assert np.isfinite(actual).all()
                if previous is not None:
                    np.testing.assert_array_equal(actual, previous)
                previous = actual.copy()
            worker.unregister(handle)
            deployment["batch"].close()
            return dict(attention=actual)

        def compare(actual, expected=None, *, atol=0, rtol=0, max_nrms=None, final_check=None):
            if final_check is not None:
                errors, _ = application.final_checks[final_check](case, views)
                assert not errors, "\n".join(errors)
                return
            actual, expected = np.asarray(actual), np.asarray(expected)
            assert actual.shape == expected.shape
            np.testing.assert_allclose(actual, expected, atol=atol, rtol=rtol)
            if max_nrms is not None:
                for a, b in zip(actual, expected):
                    delta = np.linalg.norm(a.astype("f8") - b)
                    norm = np.linalg.norm(b.astype("f8"))
                    assert delta <= max_nrms * norm

        application.example(case, run, compare)
    finally:
        worker.close()


def test_c1_reuse_rebind(request, tmp_path, st_platform, st_device_ids, native_profile):
    assert native_profile["hardware"]["core_count"] == 30
    check_rebind(
        golden.make_inputs("fixed_batch"),
        golden.reference,
        st_platform,
        tuple(reversed(st_device_ids)),
        tmp_path,
        requested_chip_level(request),
    )
