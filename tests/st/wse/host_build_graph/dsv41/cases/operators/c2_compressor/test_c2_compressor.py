# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run each complete compressor on a single Device."""

from unittest.mock import patch

import numpy as np
import pytest
from simpler import Worker, WorkerSpec
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.inputs import (
    CORES,
    interleaved_owner,
    physical_core_id,
)
from tests.st.wse.host_build_graph.dsv41.cases.common.test_support.native_validation import read
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor import test_c1_compressor as c1_runner
from tests.st.wse.host_build_graph.dsv41.cases.operators.c2_compressor import inputs as c2_case
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2


def _read(worker, address, nbytes):
    buffer = worker.create_buffer(nbytes)
    try:
        worker.copy_from(buffer, address)
        return bytes(buffer.host_view())
    finally:
        worker.release_buffer(buffer)


def compare(actual, expected, *, exact=False, atol=0, rtol=0, max_nrms=None):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    if exact or (atol == 0 and rtol == 0):
        np.testing.assert_array_equal(actual, expected)
        return
    # The pinned source final_outputs judges each declared owner separately.
    for value, ref in zip(actual, expected, strict=True):
        delta = value.astype("f8") - ref
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(ref)), float(np.max(np.abs(delta)))
        if max_nrms is not None:
            assert np.linalg.norm(delta) <= max_nrms * np.linalg.norm(ref.astype("f8"))


def _outputs(deployment):
    result = {}
    for name, views in deployment.output_bindings().items():
        values = []
        for address, nbytes in views:
            payload = _read(deployment.worker, address, nbytes)
            if name == "q_gather":
                value = np.frombuffer(payload, "u1").reshape(8, 2176)
            elif name in ("latent_out", "latent_k64", "weights"):
                shape = {"latent_out": (8, 512), "latent_k64": (4, 64), "weights": (8, 32)}[name]
                value = (np.frombuffer(payload, "<u2").astype("<u4") << 16).view("<f4").reshape(shape)
            elif name == "c2_state":
                value = np.frombuffer(payload, "<f4").reshape(2, 64)
            else:
                value = np.frombuffer(payload, "<f4").reshape(1, 512)
            values.append(value)
        result[name] = np.stack(values)
    return result


pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", (*c2_case.cases, "fixed_batch-remapped"))
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    compiled = c2.build(build_dir=tmp_path / "build")
    remapped = case == "fixed_batch-remapped"
    placement = (119, *(physical_core_id(i) for i in range(1, CORES - 1)), 0) if remapped else None
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            deployment = c2.prepare(worker, inputs, placement=placement)
            entry = compiled.register_device(deployment)
            try:
                with patch.object(KernelCompiler, "compile_orchestration", side_effect=AssertionError("late compile")):
                    deployment.wait(deployment.launch(entry), timeout=300)
                    if remapped:
                        assert {frame.core for frame in deployment.frames} == {
                            placement[interleaved_owner(rank)] for rank in range(80)
                        }
                    return _outputs(deployment)
            finally:
                deployment.batch.close()
                worker.unregister(entry)

        c2_case.example("fixed_batch" if remapped else case, run, c1_runner.compare_values)


def test_fixed_sender(tmp_path, st_platform, st_device_ids):
    compiled = c2.build(build_dir=tmp_path / "build")
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def run(inputs):
            with SramBinding(worker) as batch:
                shards = {
                    "x": c1_runner.fixed_sender_inputs(batch, inputs["x"]),
                    "following": c1_runner.fixed_sender_inputs(batch, inputs["following"], following=True),
                }
                binding = c2.prepare_in_graph(batch, dict(inputs, **shards), arena_offset=16 << 20)
            entry = None
            try:
                assert binding.placement[:4] == ((0, 0), (0, 30), (0, 60), (0, 90))
                assert (0, 119) not in binding.placement
                assert [ep.core for ep, _ in binding.source_bindings[0][:4]] == [119, 60, 30, 90]
                assert [ep.core for ep, _ in binding.source_bindings[1][:4]] == [0, 119, 90, 60]
                assert all(binding.fields[r, "scratch"].nbytes == 2048 for r in range(4))
                entry = compiled.register_device(binding)
                batch.wait(batch.launch(entry, binding.arguments), timeout=300)
                return {
                    name: np.stack(
                        [read(worker, binding.fields[rank, field].slice(0, 512), dtype, shape) for rank in range(8)]
                    )
                    for name, field, dtype, shape in (
                        ("c2_state", "state", "<f4", (2, 64)),
                        ("latent_k64", "latent", "bf16", (4, 64)),
                    )
                }
            finally:
                batch.close()
                if entry is not None:
                    worker.unregister(entry)

        c2_case.example("two_batches", run, c1_runner.compare_values)
