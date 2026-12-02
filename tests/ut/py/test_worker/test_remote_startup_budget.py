# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""All MPI attachments share one startup deadline and keep a separate command timeout."""

from unittest.mock import Mock

import pytest
from simpler.worker import Worker

from tests.ut.py.mpi_worker_topology import configure_mpi_children


@pytest.mark.parametrize("timeout", [0, -1, float("nan"), float("inf")])
def test_invalid_mpi_command_timeout_is_rejected_before_endpoint_attach(timeout):
    with Worker(level=4, num_sub_workers=0, remote_session_timeout_s=timeout) as worker:
        configure_mpi_children(worker)
        native = Mock()
        worker._worker = native
        try:
            with pytest.raises(ValueError, match="positive finite"):
                worker._activate_mpi_direct_workers(float("inf"))
            native.add_remote_l3_mpi.assert_not_called()
        finally:
            worker._worker = None


@pytest.mark.parametrize(("elapsed", "attempts", "fails"), [(2, 3, False), (7, 2, True), (5, 2, True)])
def test_each_mpi_attach_consumes_the_same_root_budget(monkeypatch, elapsed, attempts, fails):
    now = [100.0]
    monkeypatch.setattr("simpler.worker._monotonic", lambda: now[0])
    with Worker(level=4, num_sub_workers=0, remote_session_timeout_s=21.0) as worker:
        configure_mpi_children(worker, hosts=("localhost",) * 3)
        native = Mock()
        timeouts = []

        def attach(_child, _session, _profile, _hub, remaining, command_timeout, _level):
            timeouts.append((remaining, command_timeout))
            now[0] += elapsed

        native.add_remote_l3_mpi.side_effect = attach
        worker._worker = native
        try:
            if fails:
                with pytest.raises(TimeoutError, match="startup deadline exceeded"):
                    worker._activate_mpi_direct_workers(110.0)
                assert worker._mpi_direct_session is not None
                assert worker._mpi_direct_session.retired
                assert not worker._mpi_direct_session.active
            else:
                worker._activate_mpi_direct_workers(110.0)
                assert worker._mpi_direct_session is not None
                assert worker._mpi_direct_session.active
            assert timeouts == [(10.0 - i * elapsed, 21.0) for i in range(attempts)]
        finally:
            worker._worker = None


def test_final_mpi_attach_rechecks_root_deadline_before_publishing_ready(monkeypatch):
    clock = iter((5.0, 12.0))
    with Worker(level=4, num_sub_workers=0) as worker:
        configure_mpi_children(worker)
        worker._worker = Mock()
        monkeypatch.setattr("simpler.worker._monotonic", lambda: next(clock))
        try:
            with pytest.raises(TimeoutError, match="activation"):
                worker._activate_mpi_direct_workers(10.0)
            assert worker._mpi_direct_session is not None
            assert worker._mpi_direct_session.retired
            assert not worker._mpi_direct_session.active
        finally:
            worker._worker = None
            monkeypatch.undo()
