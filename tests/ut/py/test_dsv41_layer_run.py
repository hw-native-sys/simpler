# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Layer graph construction, completion and registration ownership."""

from contextlib import nullcontext
from unittest.mock import Mock

import pytest
from simpler.task_interface import TaskArgs

from tests.st.wse.host_build_graph.dsv41.common.operator_tasks import Submission
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa.kernels.orchestration.deploy import create_binding
from tests.st.wse.host_build_graph.dsv41.multilayers.l20_l24_l25.kernels.orchestration import layout


@pytest.mark.parametrize("failure", [None, "prepare", "launch", "wait"])
def test_layer_run(tmp_path, failure):
    events = []
    worker = Mock()
    layer = create_binding(worker, built={}, build_dir=tmp_path)
    worker.unregister.side_effect = events.append
    token = object()

    def fail(where):
        events.append(where)
        if failure == where:
            raise ValueError(where)

    def submit(build):
        build(object(), None, None)
        return Mock(wait=lambda timeout: fail("wait"))

    def source(orch, *, config, dependencies):
        assert not dependencies
        return (token,)

    def consumer(orch, *, config, dependencies):
        assert dependencies == producer.resolve() == (token,)
        fail("launch")
        return object()

    worker.submit.side_effect = submit
    with pytest.raises(ValueError, match=failure) if failure else nullcontext():
        with layer.single_run():
            producer = layer.enqueue("source", source, (1,))
            layer.enqueue("consumer", consumer, (2,))
            fail("prepare")
    assert events[-2:] == [2, 1]
    assert events[:-2] == ["prepare", "launch", "wait"][: {None: 3, "wait": 3, "launch": 2, "prepare": 1}[failure]]
    with pytest.raises(RuntimeError, match="outside"):
        producer.resolve()
    with layer.single_run():
        layer.enqueue("retry", source, (3,))
        failure = None
    assert events[-2:] == ["wait", 3]
    assert layer.cleanup is None and not layer.plan


def test_timeout_drains_before_unregister(tmp_path):
    events = []
    worker = Mock()
    worker.unregister.side_effect = events.append
    layer = create_binding(worker, built={}, build_dir=tmp_path)

    def wait(timeout=None):
        events.append(timeout)
        if timeout is not None:
            raise TimeoutError

    worker.submit.return_value.wait.side_effect = wait
    with pytest.raises(TimeoutError), layer.single_run():
        layer.enqueue("source", Mock(), (17,))
    assert events == [1200, None, 17]


def test_reuse_prepared_submission():
    worker = Mock()
    blueprint = TaskArgs()
    blueprint.add_scalar(41)
    submission = Submission(worker.register(object()), {0: blueprint}, [])
    invocations = []
    for _ in range(2):
        orch = Mock()
        assert submission.launch(orch, None) == (orch.submit_next_level_group.return_value,)
        args = orch.submit_next_level_group.call_args.args[1]
        orch.submit_next_level_group.assert_called_once_with(submission.handle, args, None, workers=[0])
        assert args[0].scalar(0) == 41
        invocations.append(args[0])
    assert invocations[0] is not invocations[1]
    worker.register.assert_called_once()


def test_multilayer_combine_does_not_overlap_ffn():
    samples = {
        layer: dict(options=dict(slot_rows=[range(rows)] * 3), ep_mx=[range(2)])
        for layer, rows in ((20, 1), (24, 9), (25, 0))
    }
    offsets, _, _ = layout.allocate(samples)
    for layer, capacity in ((20, 16), (24, 24), (25, 8)):
        stage = offsets[layer]
        assert stage["gate"] + layout.gate_frame_bytes(capacity, 2) <= stage["ffn"]
        assert stage["ffn"] + layout.ffn_frame_bytes(capacity) <= stage["combine"]
