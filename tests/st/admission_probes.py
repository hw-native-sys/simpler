#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Passive L3 resource observations shared by the onboard scenes."""

import time

from simpler.worker import _IDLE, _TASK_ACCEPTED, _TASK_DONE, _TASK_ENDED, _TASK_FAILED, _TASK_LAUNCHED


def wait_for_first_release(worker, first, timeout=30.0):
    """Observe FIFO retirement without synchronizing a successor's device stream.

    The caller starts with an idle FIFO. Its first run is the head until
    execution credit returns, even if a later submission remains gated.
    """
    run_id = first._run_id
    assert run_id is not None
    deadline = time.monotonic() + timeout
    while worker._orch._o._active_run_id == run_id:
        assert time.monotonic() < deadline, f"FIFO still holds execution credit for run {run_id}"
        time.sleep(0.001)


def fill_fifo(worker, handles):
    """Fill spare FIFO entries behind a live device prefix without extra chip work."""
    capacity = worker._orch._o._admissible_depth
    assert len(handles) <= capacity <= min(worker._chip_run_resource_set_counts)
    # A closed empty graph waits behind the live FIFO head. Its retirement
    # adds no device records to the independently observed prefix.
    idle = worker.register(lambda *_: None, kind="orch")
    for _ in range(capacity - len(handles)):
        handles.append(worker.submit(idle))
    assert not handles[0].done, "device prefix retired before FIFO saturation"


class ReuseEvidence:
    """Track simultaneous occupancy, acceptance and successive leases for one endpoint."""

    def __init__(self, grant):
        self.grant = grant
        self.peak_held = 0
        self.peak_launched = 0
        self.frontiers = set()
        self.histories = {}

    def observe(self, snapshot):
        held = set()
        launched = set()
        for identity, state, accepted in snapshot:
            # A result entry can outlive execution. Count only live executions.
            if state in (_IDLE, _TASK_ENDED, _TASK_DONE, _TASK_FAILED):
                continue
            slot, generation, dispatch = identity[1:4]
            assert 0 <= slot < self.grant and generation > 0 and dispatch > 0, identity
            assert slot not in held, f"two live dispatches own slot {slot} in {snapshot}"
            held.add(slot)
            if state == _TASK_LAUNCHED and accepted == _TASK_ACCEPTED:
                assert dispatch not in launched, f"duplicate launch in {snapshot}"
                launched.add(dispatch)
                history = self.histories.setdefault(slot, [])
                if not history or history[-1] != (dispatch, generation):
                    if history:
                        assert dispatch > history[-1][0] and generation > history[-1][1], (identity, history)
                    history.append((dispatch, generation))
        self.peak_held = max(self.peak_held, len(held))
        self.peak_launched = max(self.peak_launched, len(launched))
        if len(launched) >= 5:
            self.frontiers.add(max(launched))

    def assert_refilled(self):
        # The workload must exercise at least eight live resources and reach
        # at least five concurrent launches more than once. Larger widths are
        # valid up to the actual endpoint grant.
        assert 8 <= self.peak_held <= self.grant, vars(self)
        assert 5 <= self.peak_launched <= self.peak_held, vars(self)
        assert len(self.frontiers) >= 2, vars(self)
        assert any(len(history) > 1 for history in self.histories.values()), vars(self)
