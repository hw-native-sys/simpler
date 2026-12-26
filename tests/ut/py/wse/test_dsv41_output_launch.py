# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Validate output group IDs when building the Chip arguments."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from simpler import Worker, WorkerSpec
from simpler.task_interface import TaskArgs

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common.host_binding import launch_registered
from tests.st.wse.host_build_graph.dsv41.common.orchestration.native_arguments import NativeBindings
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
        operator.arguments({}, **options)


def test_layer_checks_layout_and_build_options_for_rebind(tmp_path):
    with Worker(WorkerSpec(2, device_id=0), platform="wsesim", runtime="host_build_graph") as worker:
        worker.init()
        original = NativeBindings(worker, (0,), core_ids=(0, 143))
        batch = Mock(worker=worker)
        built = swa.build(build_dir=tmp_path)
        source = tmp_path / "entry.cpp"
        source.write_text(
            '#include "orchestration_api.h"\n'
            'extern "C" OrchestrationConfig aicpu_orchestration_config(const ChipTaskArgs &) { return {}; }\n'
            'extern "C" void aicpu_orchestration_entry(const ChipTaskArgs &) {}\n'
        )
        original._l0_build_options = swa._build_options(built)
        compiled_for = SimpleNamespace(bindings=original)
        rebound = NativeBindings(worker, (0,), core_ids=(0, 143))
        remapped = NativeBindings(worker, (0,), core_ids=(143, 0))
        for abi in (original, rebound, remapped):
            abi.seal(batch)
        handle = worker.register(original.compile_callable("wsesim", source, tmp_path, []))
        binding = SimpleNamespace(batch=batch, bindings=rebound, config=None, built=None)
        tasks = rebound.arguments()

        with (
            patch.object(NativeBindings, "arguments", return_value=tasks),
            patch.object(NativeBindings, "require_live"),
        ):
            swa.launch(worker, handle, binding, compiled_for=compiled_for)
            batch.launch.assert_called_once_with(handle, tasks[0], None)
            batch.launch.reset_mock()
            binding.bindings = remapped
            assert rebound.signature() == remapped.signature()
            with pytest.raises(ValueError, match="prepared DSv4.1 layout"):
                swa.launch(worker, handle, binding, compiled_for=compiled_for)
            binding.bindings = rebound
            binding.built = swa.build(build_dir=tmp_path, c2_reuse_mla=True)
            with pytest.raises(ValueError, match="L0 build options"):
                swa.launch(worker, handle, binding, compiled_for=compiled_for)
            batch.launch.assert_not_called()
        worker.unregister(handle)


@pytest.mark.parametrize("state", ["running", "closed", "quarantined"])
def test_failed_direct_submission_retires_only_safe_registration(state):
    worker = Mock()
    batch = Mock(worker=worker, _state=state)
    issued = object()
    error = ValueError("submission rejected")
    batch.launch.side_effect = error
    with pytest.raises(ValueError) as caught:
        launch_registered(worker, batch, lambda: issued, TaskArgs(), None)
    assert caught.value is error
    batch.close.assert_not_called()
    if state == "quarantined":
        worker.unregister.assert_not_called()
        assert storage.quarantined(worker)
    else:
        worker.unregister.assert_called_once_with(issued)


def test_busy_direct_submission_preserves_previous_handle():
    worker = Mock()
    batch = Mock(worker=worker, _state="running")
    previous = object()
    run, registrations = launch_registered(worker, batch, lambda: previous, TaskArgs(), None)
    assert run is batch.launch.return_value and registrations == (previous,)
    rejected = object()
    batch.launch.side_effect = RuntimeError("busy")
    with pytest.raises(RuntimeError, match="busy"):
        launch_registered(worker, batch, lambda: rejected, TaskArgs(), None)
    worker.unregister.assert_called_once_with(rejected)
    batch.close.assert_not_called()


def test_wrong_direct_owner_leaves_batch_and_registration_alone():
    worker = Mock()
    batch = Mock(worker=Mock())
    register = Mock()
    with pytest.raises(ValueError, match="another Worker"):
        launch_registered(worker, batch, register, TaskArgs(), None)
    register.assert_not_called()
    batch.launch.assert_not_called()
    batch.close.assert_not_called()


def test_direct_retirement_error_preserves_submission_error():
    worker = Mock()
    batch = Mock(worker=worker, _state="closed")
    error = ValueError("submission rejected")
    batch.launch.side_effect = error
    worker.unregister.side_effect = RuntimeError("retirement failed")
    with pytest.raises(ValueError) as caught:
        launch_registered(worker, batch, object, TaskArgs(), None)
    assert caught.value is error and storage.quarantined(worker)
