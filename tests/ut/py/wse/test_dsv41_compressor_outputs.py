# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""C1 may expose a batch only after its own successful execution."""

from unittest.mock import Mock

import pytest
from simpler.task_interface import TaskArgs
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.common import compressor_binding
from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program


@pytest.fixture
def deployment(monkeypatch):
    def launch(binding, entry, config, before_submit, *, kernel):
        return binding.batch.launch(entry, binding.arguments, config, before_submit=before_submit)

    monkeypatch.setattr(compressor_binding, "launch_direct", launch)
    deployment = program.Deployment(
        batch=Mock(),
        device_ids=(0,),
        placement=(),
        ranks=(),
        mode=program.layout.NORMALIZE,
        batches=2,
        layouts=(),
        frames=(),
        roots=(3, 0, 6, 2, 7, 1, 5, 4),
        source_bindings=(),
        start=0,
        cache=None,
        pool_updates=(),
        publications=(),
        image=Mock(),
        fields={
            (rank, f"{name}{batch}"): Mock()
            for batch in range(2)
            for name in ("partial", "normalized")
            for rank in range(8)
        },
        arguments=TaskArgs(),
    )
    deployment.batch.wait.side_effect = lambda run, timeout=None: run.wait(timeout=timeout)
    deployment.original = deployment._signature()
    return deployment


def test_unfinished_and_failed_run_cannot_publish(deployment):
    run = Mock(spec=RunHandle, finalized=False)
    deployment.batch.launch.return_value = run
    assert deployment.launch(object()) is run
    with pytest.raises(ValueError, match="completed"):
        deployment.output_bindings(0)
    run.wait.assert_not_called()
    run.finalized = True
    failure = RuntimeError("failed C1 computation")
    run.wait.side_effect = failure
    for i in (0, 1):
        with pytest.raises(RuntimeError, match="failed C1") as caught:
            deployment.output_bindings(i)
        assert caught.value is failure
    for endpoint in deployment.fields.values():
        endpoint.slice.assert_not_called()


def _check_both_batches(deployment):
    for batch in range(2):
        outputs = deployment.output_bindings(batch)
        partials = [deployment.fields[rank, f"partial{batch}"] for rank in deployment.roots]
        assert outputs["latent"] == [part.slice.return_value for part in partials]
        assert outputs["latent_out"] == [deployment.fields[rank, f"normalized{batch}"] for rank in deployment.roots]
        for row, part in enumerate(partials):
            part.slice.assert_called_with(row * 2048, 2048)


def test_c1_replay_requires_a_new_success(deployment):
    first, second = (Mock(spec=RunHandle, finalized=True) for _ in range(2))
    deployment.batch.launch.side_effect = [first, second]
    deployment.wait(deployment.launch(object()), timeout=600)
    _check_both_batches(deployment)
    first.wait.assert_called_once_with(timeout=600)
    assert deployment.launch(object()) is second
    deployment.metadata["completion"] = first
    with pytest.raises(ValueError, match="actual C1"):
        deployment.output_bindings(1)
    deployment.metadata["completion"] = second
    _check_both_batches(deployment)
    second.wait.assert_called_once_with(timeout=None)
