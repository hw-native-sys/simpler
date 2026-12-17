# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The onboard early-enqueue consumer supplies the shared HBG callable's host control."""

import importlib.util
import sys
from contextlib import ExitStack
from pathlib import Path

import pytest
from simpler.buffer import AddressSpace, create_host_shared_buffer, mint_owner_instance_id, wrap_device_malloc
from simpler.task_interface import ArgDirection, TensorArgType, TensorTransfer


@pytest.fixture
def early_enqueue(monkeypatch):
    path = Path(__file__).resolve().parents[3] / "st/a2a3/host_build_graph/early_enqueue/test_early_enqueue.py"
    spec = importlib.util.spec_from_file_location("_early_enqueue_argument_contract", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("device_chain", [False, True])
def test_early_enqueue_passes_separate_host_control(early_enqueue, device_chain):
    module = early_enqueue
    owner = mint_owner_instance_id()
    with ExitStack() as cleanup:
        buffers = []
        for i in range(3):
            if device_chain and i != 1:
                buffer = wrap_device_malloc(0x100000 * (i + 1), module._SIZE * 4, owner, i + 1)
            else:
                buffer = create_host_shared_buffer(module._SIZE * 4, owner, i + 1)
            cleanup.callback(buffer.close)
            buffers.append(buffer)
        signature = module._CALLABLES["callables"][0]["orchestration"]["signature"]
        args = module._chip_args(buffers, signature, 123)
        assert args.tensor_count() == 4
        assert signature == [ArgDirection.IN, ArgDirection.IN, ArgDirection.OUT, ArgDirection.IN]
        assert args.scalar_count() == 1
        assert args.scalar(0) == 123
        assert args.transfer(1) == TensorTransfer.H2D
        assert args.transfer(3) == TensorTransfer.NONE
        assert args.tag(3) == TensorArgType.INPUT
        assert args.tensor(3).buffer.address_space == AddressSpace.HOST
        assert args.tensor(3).buffer == args.tensor(1).buffer
        assert args.tensor(3).shapes == args.tensor(1).shapes
        for i in (0, 2):
            assert args.transfer(i) == (TensorTransfer.NONE if device_chain else TensorTransfer.H2D)


def test_per_run_swimlane_checks_receive_delay_and_both_intervals(early_enqueue):
    def recording(sequence):
        start = 1000 * sequence
        collection = {
            "execution_end": {
                "sequence": sequence,
                "start_cycle": start,
                "end_cycle": start + 500,
                "published_buffers": 1,
                "status": 0,
                "dropped_records": 0,
            },
            "dispatch": {
                "status": "identified",
                "owner_instance_id": "a1",
                "chip_rank": 0,
                "run_id": sequence,
                "endpoint_dispatch_id": sequence,
            },
            "verdict": "published",
            "metadata_complete": True,
            "processing_complete": True,
            "handoff_identity_verified": True,
            "transport_retired": 0,
            "transport_retired_records": 0,
            "unattributable_handoffs": 0,
            "not_received_buffers": 0,
            "unpublished_loss": 0,
            "cut_failed_queues": 0,
        }
        return {
            "metadata": {"collection": collection, "core_types": ["aic", "aiv"], "num_cores": 2},
            "chip_swimlane_level": 2,
            "aicore_tasks": [[1, 0, 1, start + 100, start + 200, 72]],
            "scheduler_tasks": {"producer": "aicpu", "records": [[1, 1, start + 20, start + 210]]},
        }

    runs = [recording(1), recording(2)]
    early_enqueue._assert_per_run_artifacts(runs, [], expected_level=2)
    for stream, index, invalid in (("aicore_tasks", 5, -1), ("aicore_tasks", 3, 900), ("scheduler_tasks", 3, 1800)):
        damaged = recording(1)
        rows = damaged[stream] if stream == "aicore_tasks" else damaged[stream]["records"]
        rows[0][index] = invalid
        with pytest.raises(AssertionError):
            early_enqueue._assert_per_run_artifacts([damaged, runs[1]], [], expected_level=2)
