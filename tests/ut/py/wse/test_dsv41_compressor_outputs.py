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
from simpler.worker import RunHandle

from tests.st.wse.host_build_graph.dsv41.operators.c1_compressor import program


def _deployment():
    deployment = program.Deployment(
        batch=Mock(),
        device_ids=(0, 1, 2, 3),
        placement=(),
        ranks=(),
        mode=program.layout.PROJECT,
        batches=2,
        layouts=(),
        frames=(),
        roots=tuple(range(8)),
        source_bindings=(),
        start=0,
        cache=None,
        pool_updates=(),
        publications=(),
        image=Mock(),
        fields={(rank, name): Mock() for name in ("partial0", "partial1") for rank in range(8)},
    )
    deployment.original = deployment._signature()
    return deployment


def test_unfinished_and_failed_run_cannot_publish():
    deployment = _deployment()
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


def test_c1_replay_requires_a_new_success():
    deployment = _deployment()
    first, second = (Mock(spec=RunHandle, finalized=True) for _ in range(2))
    deployment.batch.launch.side_effect = [first, second]
    deployment.wait(deployment.launch(object()), timeout=600)
    for i in (0, 1):
        assert len(deployment.output_bindings(i)["latent"]) == 8
    first.wait.assert_called_once_with(timeout=600)
    assert deployment.launch(object()) is second
    deployment.metadata["completion"] = first
    with pytest.raises(ValueError, match="actual C1"):
        deployment.output_bindings(1)
    deployment.metadata["completion"] = second
    assert len(deployment.output_bindings(0)["latent"]) == 8
    second.wait.assert_called_once_with(timeout=None)
