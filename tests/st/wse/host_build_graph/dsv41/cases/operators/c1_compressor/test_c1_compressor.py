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
from simpler.task_interface import DataType, TaskArgs
from simpler.wse import SramBinding

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.operators.c1_compressor import inputs as c1_case
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program as c1
from tests.st.wse.host_build_graph.dsv41.operators.hc_qa.program import cores_for, encode_bf16


def _read(worker, address, nbytes):
    buffer = worker.create_buffer(nbytes)
    try:
        worker.copy_from(buffer, address)
        return bytes(buffer.host_view())
    finally:
        worker.release_buffer(buffer)


def compare_values(actual, expected, *, atol, rtol, max_nrms):
    actual = np.asarray(actual)
    expected = np.asarray(expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    # The pinned source final_outputs judges each declared owner separately.
    for value, ref in zip(actual, expected, strict=True):
        delta = value.astype("f8") - ref
        assert np.isfinite(delta).all()
        assert np.all(np.abs(delta) <= atol + rtol * np.abs(ref)), float(np.max(np.abs(delta)))
        assert np.linalg.norm(delta) <= max_nrms * np.linalg.norm(ref.astype("f8"))


def _outputs(deployment, batch):
    result = {}
    for name, views in deployment.output_bindings(batch).items():
        values = []
        for e in views:
            payload = _read(deployment.worker, e.address, e.nbytes)
            if name == "latent_out":
                value = (np.frombuffer(payload, "<u2").astype("<u4") << 16).view("<f4").reshape(1, 512)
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


def fixed_sender_inputs(batch, x, *, following=False):
    """Combine an external BF16 sender with an internal swap at different ranks in each batch."""
    cores = list(cores_for(80, None))
    dest = int(following)
    cores[dest] = 119
    cores[dest + 1], cores[dest + 2] = cores[dest + 2], cores[dest + 1]
    memory = batch.worker.device_memory()
    addresses = memory.alloc_local(cores, shape=(8, 64), dtype=DataType.BFLOAT16)
    batch.callback(memory.free_local, addresses)
    return tuple(
        batch.input(
            address.tensor((8, 64), DataType.BFLOAT16),
            child=0,
            core=core,
            address=address,
            data=encode_bf16(x[:, 64 * rank : 64 * (rank + 1)]),
        )
        for rank, (core, address) in enumerate(zip(cores, addresses, strict=True))
    )


@pytest.mark.parametrize("case", (*c1_case.cases, "fixed_batch-sender"))
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    sender = case == "fixed_batch-sender"
    if sender:
        case = "fixed_batch"
    build_dir = tmp_path / "build"
    compiled = c1.build(build_dir=build_dir)
    if case == "fixed_batch":
        with pytest.raises(ValueError, match="K prefixes"):
            compiled.chip(1, cache=True)
    observed = {}
    placement = list(range(120))
    placement[0], placement[119] = 119, 0
    with Worker(WorkerSpec(2, device_id=st_device_ids[0]), platform=st_platform, runtime="host_build_graph") as worker:
        worker.init()

        def capture(deployment, entry):
            deployment.wait(deployment.launch(entry), timeout=300)
            results = {}
            for batch in range(deployment.batches):
                suffix = f"_{batch}" if deployment.batches > 1 else ""
                results.update({name + suffix: value for name, value in _outputs(deployment, batch).items()})
            return results

        def run(inputs):
            if sender:
                with SramBinding(worker) as batch:
                    shards = fixed_sender_inputs(batch, inputs["batches"][0])
                    deployment = c1.prepare_in_graph(
                        batch, dict(inputs, batches=(shards,)), arena_offset=16 << 20, binding_type=c1.Deployment
                    )
            else:
                deployment = c1.prepare(worker, inputs)
            entry = compiled.register_device(deployment)
            try:
                with patch.object(KernelCompiler, "compile_orchestration", side_effect=AssertionError("late compile")):
                    if case == "permuted_two_batches":
                        positions = list(deployment.placement)
                        first, second = 0, 1
                        positions[first], positions[second] = positions[second], positions[first]
                        with (
                            patch.object(deployment, "placement", tuple(positions)),
                            pytest.raises(ValueError, match="changed its prepared placement"),
                        ):
                            deployment.launch(entry)
                        root = deployment.arguments
                        changed = TaskArgs()
                        for i in range(root.tensor_count()):
                            source = 1 if i == 0 else i
                            changed.add_tensor(root.tensor(source), root.tag(i))
                        for i in range(root.scalar_count()):
                            changed.add_scalar(root.scalar(i))
                        with (
                            patch.object(deployment, "arguments", changed),
                            pytest.raises(ValueError, match="changed its prepared placement"),
                        ):
                            deployment.launch(entry)
                    if sender:
                        assert deployment.placement[:3] == ((0, 0), (0, 30), (0, 60))
                        assert [ep.core for ep, _ in deployment.source_bindings[0][:3]] == [119, 60, 30]
                        assert [layout.gathers for layout in deployment.layouts[:4]] == [1, 1, 1, 0]
                        assert (0, 119) not in deployment.placement
                    first_base = deployment.frames[0].address.base
                    observed.update(capture(deployment, entry))
                    if case == "permuted_two_batches":
                        deployment.batch.close()
                        reordered = dict(inputs, batches=inputs["batches"][::-1])
                        deployment = c1.prepare(worker, reordered, placement=placement, arena_offset=18 * 1024**2)
                        assert first_base != deployment.frames[0].address.base
                        changed = capture(deployment, entry)
                        assert not np.array_equal(changed["latent_0"], observed["latent_0"])
                        for name in ("latent", "latent_out"):
                            np.testing.assert_array_equal(changed[f"{name}_0"], observed[f"{name}_1"])
                            np.testing.assert_array_equal(changed[f"{name}_1"], observed[f"{name}_0"])
                return observed
            finally:
                deployment.batch.close()
                worker.unregister(entry)

        def compare(actual, expected=None, *, final_check=None, **kwargs):
            if final_check is None:
                compare_values(actual, expected, **kwargs)

        c1_case.example(case, run, compare)
        views = {key: dict(enumerate(rows)) for key, rows in observed.items()}
        for check in c1_case.final_checks.values():
            errors, count = check(case, views)
            assert count > 0 and not errors, "\n".join(errors)
