# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import base64
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from simpler import mpi_direct_runtime as runtime_mod
from simpler.mpi_direct_cleanup import (
    MpiDirectCleanupLedger,
    MpiDirectCleanupReport,
    _CleanupReceiver,
    _RankCleanupReporter,
)
from simpler.mpi_direct_protocol import MPI_DIRECT_STARTUP_TOKEN_ENV
from simpler.mpi_direct_topology import MpiDirectTopology


@pytest.mark.parametrize("resources_remain", [False, True])
@pytest.mark.parametrize(
    ("platform", "runtime"), [("a2a3sim", "tensormap_and_ringbuffer"), ("a5sim", "host_build_graph")]
)
def test_standalone_l2_reports_startup_rollback(monkeypatch, resources_remain, platform, runtime):
    topology = MpiDirectTopology.from_dict(
        {
            "controller_level": 3,
            "controller_host": "127.0.0.1",
            "controller_platform": platform,
            "controller_runtime": runtime,
            "executor_ranks": [
                {
                    "rank": 1,
                    "worker_id": 0,
                    "level": 2,
                    "host": "127.0.0.1",
                    "platform": platform,
                    "runtime": runtime,
                    "device_ids": [0],
                }
            ],
        }
    )
    init_error = RuntimeError("device initialization failed")
    worker = SimpleNamespace(
        init=Mock(side_effect=init_error),
        close=Mock(),
        _has_live_resources=lambda: resources_remain,
    )

    def reject(*_args, cleanup, **_kwargs):
        cleanup()
        raise RuntimeError("startup gate rejected rank")

    monkeypatch.setenv(MPI_DIRECT_STARTUP_TOKEN_ENV, "token")
    monkeypatch.setattr(runtime_mod, "_launcher_rank", lambda: 1)
    monkeypatch.setattr(runtime_mod, "_assert_native_wire_constants", lambda: None)
    monkeypatch.setattr(runtime_mod, "_create_rank_worker", lambda *_args: worker)
    monkeypatch.setattr(runtime_mod, "_pre_mpi_gate", reject)
    ledger = MpiDirectCleanupLedger(topology, "job", 42)
    with _CleanupReceiver("127.0.0.1", "token", ledger) as receiver:
        manifest = topology.runtime_manifest(42)
        manifest["cleanup_report"] = {"job_id": "job", "port": receiver.port}
        data = base64.urlsafe_b64encode(json.dumps(manifest).encode("utf-8")).decode("ascii")
        with pytest.raises(RuntimeError, match="device initialization failed"):
            runtime_mod.run_runtime(data, "", startup_host="127.0.0.1", startup_port=1)

    report = ledger.snapshot()[1]
    assert report.sequence == 2
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if resources_remain else "succeeded")
    assert bool(report.failures) == resources_remain
    assert ledger.snapshot()[0].cleanup == "unknown"


@pytest.mark.parametrize("buffer_fails", [False, True])
@pytest.mark.parametrize("worker_fails", [False, True])
def test_fatal_command_error_is_independent_of_release_result(monkeypatch, buffer_fails, worker_fails):
    topology = MpiDirectTopology.from_dict(
        {
            "controller_host": "127.0.0.1",
            "executor_ranks": [{"rank": 1, "worker_id": 0, "host": "127.0.0.1", "platform": "a2a3sim"}],
        }
    )
    command_error = RuntimeError("controller SLR3 frame identity mismatch")

    def loop(*_args, cleanup_errors=None, cancellation):
        if buffer_fails and cleanup_errors is not None:
            cleanup_errors.append(RuntimeError("buffer release failed"))
        raise command_error

    monkeypatch.setitem(sys.modules, "simpler.remote_l3_session", SimpleNamespace(_run_command_loop=loop))
    channel = Mock(shutdown_observed=False)
    monkeypatch.setattr(runtime_mod, "_ExecutorFrameSocket", lambda *_args: channel)
    worker = Mock(close=Mock(side_effect=RuntimeError("worker release failed") if worker_fails else None))
    records = []
    reporter = _RankCleanupReporter("127.0.0.1", 1, "token", MpiDirectCleanupReport("job", 1, 1, 0, "L3"))
    monkeypatch.setattr(reporter, "_send", records.append)

    with pytest.raises(RuntimeError) as raised:
        runtime_mod._run_executor(None, None, topology, 1, topology.executors[0], worker, reporter)
    assert raised.value is command_error
    worker.close.assert_called_once()
    channel.close.assert_called_once()
    assert len(records) == 1
    report = records[0]
    assert report.command == "not_observed"
    assert report.cleanup == ("failed" if buffer_fails or worker_fails else "succeeded")
    assert all("identity mismatch" not in failure for failure in report.failures)
    assert any("buffer release failed" in failure for failure in report.failures) == buffer_fails
    assert any("worker release failed" in failure for failure in report.failures) == worker_fails
