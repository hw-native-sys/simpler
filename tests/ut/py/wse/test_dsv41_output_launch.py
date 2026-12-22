# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Ownership of the standalone output operators' registration until a launch returns."""

import pytest
from simpler.task_interface import TaskArgs

from tests.st.wse.host_build_graph.dsv41.common import fixed_global_regions as storage
from tests.st.wse.host_build_graph.dsv41.common import host_binding
from tests.st.wse.host_build_graph.dsv41.operators.ffn import program as ffn
from tests.st.wse.host_build_graph.dsv41.operators.gate import program as gate
from tests.st.wse.host_build_graph.dsv41.operators.hc_ffn import program as hc_ffn
from tests.st.wse.host_build_graph.dsv41.operators.wo_input import program as wo_input
from tests.st.wse.host_build_graph.dsv41.operators.wo_projection import program as wo_projection


class Registry:
    def __init__(self):
        self.issued = []
        self.live = set()

    def register(self, program):
        token = object()
        self.issued.append(token)
        self.live.add(token)
        return token

    def unregister(self, token):
        self.live.remove(token)


class Program:
    def register(self, worker):
        return worker.register(self)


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
def test_group_rejection_does_not_register(operator, options, reason):
    worker = Registry()
    with pytest.raises(ValueError, match=reason):
        operator.launch(worker, Program(), {}, **options)
    assert not worker.issued


class Batch:
    """Report admission and reclamation independently of the graph error."""

    def __init__(self, worker, outcome):
        self.worker = worker
        self.outcome = outcome
        self.closed = False
        self.error = ValueError("submission rejected")

    def launch(self, root):
        assert not self.closed
        if self.outcome == "busy":
            raise self.error
        root(self, None, None)
        return self

    def submit_next_level_group(self, handle, calls, config, *, workers):
        assert handle in self.worker.live
        assert workers == [0, 1, 2, 3] and len(calls) == 4
        if self.outcome != "success":
            raise self.error

    def close(self):
        if self.outcome == "unconfirmed":
            raise RuntimeError("unconfirmed reclamation")
        self.closed = True


def _launch(worker, batch):
    return host_binding.launch_grouped(
        worker, batch, lambda: worker.register(Program()), [TaskArgs() for _ in range(4)]
    )


@pytest.mark.parametrize("outcome", ["busy", "confirmed", "unconfirmed"])
def test_failed_submission_keeps_only_unconfirmed_registration(outcome):
    worker = Registry()
    batch = Batch(worker, outcome)
    with pytest.raises(ValueError) as caught:
        _launch(worker, batch)
    assert caught.value is batch.error
    assert len(worker.issued) == 1
    assert worker.live == (set(worker.issued) if outcome == "unconfirmed" else set())
    assert batch.closed == (outcome == "confirmed")
    if outcome == "unconfirmed":
        with pytest.raises(RuntimeError, match="teardown"):
            _launch(worker, batch)
        assert len(worker.issued) == 1
    else:
        storage.preflight(worker, ())


def test_rejected_launch_does_not_retire_a_previous_run():
    worker = Registry()
    batch = Batch(worker, "success")
    run, (handle,) = _launch(worker, batch)
    assert run is batch and worker.live == {handle}
    batch.outcome = "busy"
    with pytest.raises(ValueError, match="submission rejected"):
        _launch(worker, batch)
    assert not batch.closed and worker.live == {handle}
    worker.unregister(handle)
    batch.outcome = "success"
    _, (new,) = _launch(worker, batch)
    assert worker.live == {new}
    worker.unregister(new)


def test_wrong_owner_keeps_the_prepared_batch():
    owner, other = Registry(), Registry()
    batch = Batch(owner, "success")
    with pytest.raises(ValueError, match="another Worker"):
        _launch(other, batch)
    assert not batch.closed and not other.issued
    _, (handle,) = _launch(owner, batch)
    owner.unregister(handle)


def test_failed_unregister_keeps_the_submission_error():
    class Refusal(Registry):
        def unregister(self, token):
            raise RuntimeError("retirement failed")

    worker = Refusal()
    batch = Batch(worker, "confirmed")
    with pytest.raises(ValueError) as caught:
        _launch(worker, batch)
    assert caught.value is batch.error
    assert len(worker.live) == 1 and storage.quarantined(worker)
