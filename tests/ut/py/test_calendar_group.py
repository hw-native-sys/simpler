# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Ordered Calendar submissions preserve each rank's own callable and arguments."""

from unittest.mock import Mock

import pytest
from simpler.callable_identity import CallableHandle
from simpler.orchestrator import Orchestrator
from simpler.task_interface import CallConfig, ChipCallable, TaskArgs
from simpler.worker import Worker


def _spec():
    return {
        "version": 1,
        "workers": [1, 0],
        "domain": 3,
        "generation": 4,
        "storage": [(1, 2, 3, 0, True, 1)],
        "completion_covers_reset": True,
    }


def _handles():
    return [CallableHandle(f"sha256:{value * 64}", "CHIP_CALLABLE", "LOCAL_CHIP") for value in ("a", "b")]


def test_calendar_group_single_node_carries_ordered_members():
    native = Mock()
    members = _handles()
    args = [TaskArgs(), TaskArgs()]
    spec = _spec()
    Orchestrator(native).submit_next_level_group(members, args, workers=[1, 0], calendar_group=spec)
    native.submit_next_level_group.assert_called_once()
    call = native.submit_next_level_group.call_args
    assert call.args[3] == args
    assert call.args[5] == [1, 0]
    assert call.kwargs["member_digests"] == [member.digest for member in members]
    assert call.kwargs["calendar_group"] == spec
    native.submit_next_level.assert_not_called()


@pytest.mark.parametrize("workers", [[0, 1], [1], [0, 0]])
def test_calendar_group_rejects_inconsistent_members_before_submission(workers):
    native = Mock()
    with pytest.raises(ValueError):
        Orchestrator(native).submit_next_level_group(
            _handles(), [TaskArgs(), TaskArgs()], workers=workers, calendar_group=_spec()
        )
    native.submit_next_level_group.assert_not_called()


@pytest.mark.parametrize("pgo_first", [False, True])
def test_calendar_group_validates_outer_hash_for_every_member_before_submit(pgo_first):
    worker = Worker(level=3, platform="a5sim", runtime="host_build_graph", device_ids=[0, 1], num_sub_workers=0)
    try:
        target = ChipCallable.build(signature=[], func_name="test", binary=b"x", children=[])
        enabled = worker.register(target)
        disabled = worker.register(target, disable_pgo=True)
        members = [enabled, disabled] if pgo_first else [disabled, enabled]
        args = [TaskArgs(), TaskArgs()]
        native = Mock()
        orch = Orchestrator(native, worker=worker)
        with pytest.raises(ValueError, match="CallConfig.outer_calendar_hash must be set"):
            orch.submit_next_level_group(members, args, workers=[1, 0], calendar_group=_spec())
        native.submit_next_level_group.assert_not_called()

        cfg = CallConfig()
        cfg.outer_calendar_hash = 0
        orch.submit_next_level_group(members, args, cfg, workers=[1, 0], calendar_group=_spec())
        native.submit_next_level_group.assert_called_once()
        assert native.submit_next_level_group.call_args.args[4].outer_calendar_hash == 0
    finally:
        worker.close()


def test_per_rank_callables_cannot_silently_use_partial_dispatch():
    native = Mock()
    with pytest.raises(ValueError, match="calendar_group"):
        Orchestrator(native).submit_next_level_group(_handles(), [TaskArgs(), TaskArgs()], workers=[1, 0])
    native.submit_next_level_group.assert_not_called()
