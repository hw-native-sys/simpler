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
from simpler import Worker
from simpler.task_interface import TaskArgs

from simpler_setup.kernel_compiler import KernelCompiler
from tests.st.wse.host_build_graph.dsv41.cases.c1_compressor import application as c1_case
from tests.st.wse.host_build_graph.dsv41.cases.c1_compressor import runner as c1_runner
from tests.st.wse.host_build_graph.dsv41.cases.c2_compressor import runner as c2_runner
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program as c1
from tests.st.wse.host_build_graph.dsv41.operators.c2_compressor import program as c2

pytestmark = [
    pytest.mark.manual(["wsesim"]),
    pytest.mark.platforms(["wsesim"]),
    pytest.mark.runtime("host_build_graph"),
    pytest.mark.device_count(1),
]


@pytest.mark.parametrize("case", c1_case.cases)
def test_whole_operator(case, tmp_path, st_platform, st_device_ids, monkeypatch):
    module, case_module = c1, c1_case
    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    build_dir = tmp_path / "build"
    compiled = module.build(build_dir=build_dir)
    other = c2.build(build_dir=tmp_path / "c2") if case == "permuted_two_batches" else None
    observed = {}
    placement = list(range(30)) + list(range(36, 66)) + list(range(72, 102)) + list(range(108, 138))
    placement[0] = 143
    with Worker(level=2, platform=st_platform, runtime="host_build_graph", device_id=st_device_ids[0]) as worker:
        worker.init()

        def capture(deployment, entry):
            deployment.wait(deployment.launch(entry), timeout=300)
            if module is c2:
                return c2_runner._outputs(deployment)
            results = {}
            for batch in range(deployment.batches):
                suffix = f"_{batch}" if deployment.batches > 1 else ""
                results.update({name + suffix: value for name, value in c1_runner._outputs(deployment, batch).items()})
            return results

        def run(inputs):
            deployment = module.prepare(worker, inputs)
            entry = compiled.register_device(deployment)
            try:
                with patch.object(KernelCompiler, "compile_orchestration", side_effect=AssertionError("late compile")):
                    if case == "permuted_two_batches":
                        wrong = other.register(worker, batches=deployment.batches)
                        try:
                            with pytest.raises(ValueError, match="standalone compressor and batch count"):
                                deployment.launch(wrong)
                        finally:
                            worker.unregister(wrong)
                        positions = list(deployment.placement)
                        first, second = deployment.ranks[0][:2]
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
                    first_base = deployment.frames[0].address.base
                    observed.update(capture(deployment, entry))
                    if case == "permuted_two_batches":
                        deployment.batch.close()
                        reordered = dict(inputs, batches=inputs["batches"][::-1])
                        deployment = module.prepare(worker, reordered, placement=placement, arena_offset=18 * 1024**2)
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
                c1_runner.compare(actual, expected, **kwargs)

        case_module.example(case, run, compare)
        if module is c1:
            views = {key: dict(enumerate(rows)) for key, rows in observed.items()}
            for check in case_module.final_checks.values():
                errors, count = check(case, views)
                assert count > 0 and not errors, "\n".join(errors)


def test_resident_whole_operator(tmp_path, st_platform, st_device_ids, monkeypatch):
    from tests.st.wse.host_build_graph.dsv41.cases.c1_compressor.resident import run_resident_case  # noqa: PLC0415

    monkeypatch.setenv("DSV41_FIXTURES", str(tmp_path / "fixtures"))
    run_resident_case(tmp_path / "norm", platform=st_platform, device_ids=st_device_ids)
