# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate output group IDs when building the Chip arguments."""

from dataclasses import replace
from unittest.mock import Mock, patch

import pytest
from simpler import Worker
from simpler.task_interface import TaskArgs

from tests.st.wse.host_build_graph.dsv41.cases.operators.wo_projection.test_wo_projection import run_projection
from tests.st.wse.host_build_graph.dsv41.layers.l0_swa import program as swa
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection


@pytest.mark.parametrize(
    "operator, options, reason",
    [
        (wo_input, {"group_id": 8}, "WO input"),
        (wo_projection, {"group_id": -1}, "WO projection"),
        (hc_ffn, {"group_id": 8}, "HC FFN"),
        (gate, {"group_ids": (1, 1)}, "two distinct groups"),
        (ffn, {"group_ids": (8,)}, "one group"),
    ],
)
def test_invalid_group_rejected_during_argument_binding(operator, options, reason):
    with pytest.raises(ValueError, match=reason):
        if operator is wo_input:
            operator.arguments({}, **options)
        elif operator is ffn:
            operator.prepare_preset(None, {}, **options)
        else:
            operator.prepare_fields(None, {}, **options)


def test_layer_checks_layout_and_build_options_for_rebind():
    worker = Mock(spec=Worker)
    batch = Mock(worker=worker)
    original = swa.Binding(worker, (b"binary", ()), batch, {}, {"ModelWeights": (0, 119)}, TaskArgs(), {}, 0)
    handle = object()
    rebound = replace(original, args=TaskArgs())
    with patch.object(swa, "validate_fields") as validate, patch.object(swa, "_outputs"):
        swa.execute(rebound, handle, None, compiled_for=original)
        batch.launch.assert_called_once_with(handle, rebound.args, None)
        batch.wait.assert_called_once_with(batch.launch.return_value, timeout=1200)
        batch.launch.reset_mock()
        for changed in (
            replace(rebound, layout={"ModelWeights": (119, 0)}),
            replace(rebound, placements={"wo_input": (119, 0)}),
            replace(rebound, built=(b"other", ())),
            replace(rebound, worker=Mock(spec=Worker)),
        ):
            with pytest.raises(ValueError, match="SWA rebind"):
                swa.execute(changed, handle, None, compiled_for=original)
        batch.launch.assert_not_called()
        validate.assert_called_once_with(rebound, rebound.args)


def _binding(batch):
    return {"batch": batch, "root_args": (TaskArgs(),)}


@pytest.mark.parametrize("state", ["running", "closed", "quarantined"])
def test_failed_direct_submission_retires_only_safe_registration(state):
    worker = Mock(spec=Worker)
    batch = Mock(worker=worker, _state=state)
    error = ValueError("submission rejected")
    batch.launch.side_effect = error
    with pytest.raises(ValueError) as caught:
        run_projection(worker, _binding(batch), object(), None)
    assert caught.value is error
    batch.close.assert_not_called()
    issued = worker.register.return_value
    if state == "quarantined":
        worker.unregister.assert_not_called()
        assert worker._dsv41_pending == (batch, issued)
    else:
        worker.unregister.assert_called_once_with(issued)


def test_busy_direct_submission_preserves_previous_handle():
    worker = Mock(spec=Worker)
    batch = Mock(worker=worker, _state="running")
    previous, rejected = object(), object()
    worker.register.side_effect = [previous, rejected]

    def concurrent_launch(*_args, **_kwargs):
        batch.launch.side_effect = RuntimeError("busy")
        with pytest.raises(RuntimeError, match="busy"):
            run_projection(worker, _binding(batch), object(), None)
        worker.unregister.assert_called_once_with(rejected)

    batch.wait.side_effect = concurrent_launch
    assert run_projection(worker, _binding(batch), object(), None) is batch.launch.return_value
    assert worker.unregister.call_args_list[-1].args == (previous,)
    batch.close.assert_not_called()


def test_wrong_direct_owner_leaves_batch_and_registration_alone():
    worker = Mock(spec=Worker)
    batch = Mock(worker=Mock(spec=Worker))
    with pytest.raises(ValueError, match="another Worker"):
        run_projection(worker, _binding(batch), object(), None)
    worker.register.assert_not_called()
    batch.launch.assert_not_called()
    batch.close.assert_not_called()


def test_direct_retirement_error_preserves_submission_error():
    worker = Mock(spec=Worker)
    batch = Mock(worker=worker, _state="closed")
    error = ValueError("submission rejected")
    batch.launch.side_effect = error
    worker.unregister.side_effect = retirement = RuntimeError("retirement failed")
    with pytest.raises(ValueError) as caught:
        run_projection(worker, _binding(batch), object(), None)
    assert caught.value is error
    assert worker._dsv41_lost_registration == [(worker.register.return_value, "RuntimeError", str(retirement))]
    with pytest.raises(RuntimeError, match="teardown"):
        run_projection(worker, _binding(batch), object(), None)
    worker.unregister.assert_called_once()


def test_unconfirmed_projection_wait_keeps_its_handle():
    worker = Mock(spec=Worker)
    batch = Mock(worker=worker, _state="running")
    batch.launch.return_value.finalized = False
    batch.wait.side_effect = TimeoutError("unconfirmed")
    with pytest.raises(TimeoutError, match="unconfirmed"):
        run_projection(worker, _binding(batch), object(), None)
    worker.unregister.assert_not_called()
    assert worker._dsv41_pending == (batch, worker.register.return_value)
