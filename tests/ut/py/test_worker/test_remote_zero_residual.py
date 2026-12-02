# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Observe real executor PIDs, subworkers and owned mappings through failed MPI jobs."""

import json
import os
import shutil
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.task_interface import TaskArgs
from simpler.worker import RemoteCallable


class _EpochResources:
    def __init__(self, context):
        self.worker = context.inner_worker
        self.marker = Path(context.parameters["marker"])
        marker = self.marker.with_suffix(".sub")

        def record_pid(_args):
            marker.write_text(str(os.getpid()))

        self.worker._test_sub_handle = self.worker.register(record_pid)
        self.shm = SharedMemory(create=True, size=8)
        self.marker.write_text(json.dumps({"pid": os.getpid(), "shm": self.shm.name}))
        if context.parameters["reject"]:
            # MPI bootstrap rejects a non-callable completion hook after ownership was taken.
            self.task_completed = 1

    def task_completed(self):
        snapshot = json.loads(self.marker.read_text())
        snapshot["subworkers"] = [int(self.marker.with_suffix(".sub").read_text())]
        snapshot["runtime_shm"] = [shm.name for shm in self.worker._named_heap_backings]
        self.marker.write_text(json.dumps(snapshot))

    def close(self):
        assert not self.worker._has_live_resources()
        self.shm.unlink()
        self.shm.close()


def acquire_epoch(context):
    return _EpochResources(context)


def visit_executor(orch, _args, _cfg):
    orch.submit_sub(orch._worker._test_sub_handle, TaskArgs())


def fail_controller(context):
    worker = context.create_worker(num_sub_workers=0)
    handle = worker.register(RemoteCallable(__name__ + ":visit_executor"), workers=[0, 1])
    worker.init()

    def run(orch, _args, cfg):
        for worker_id in (0, 1):
            orch.submit_next_level(handle, TaskArgs(), cfg, worker=worker_id)

    worker.run(run)
    raise ValueError("injected controller failure after both tasks completed")


@pytest.mark.parametrize("during_startup", [True, False], ids=["partial-startup", "after-ready"])
def test_failed_mpi_epoch_reclaims_rank_processes_subworkers_and_named_mappings(tmp_path, monkeypatch, during_startup):
    if not (launcher := shutil.which("mpiexec") or shutil.which("mpirun")):
        return pytest.skip("MPI launcher unavailable")
    pytest.importorskip("mpi4py")
    repo = Path(__file__).resolve().parents[4]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join((str(repo), os.environ.get("PYTHONPATH", ""))))
    topology = tmp_path / "topology.json"
    topology.write_text(
        json.dumps(
            {
                "controller_host": "localhost",
                "startup_timeout_s": 30,
                "executor_ranks": [
                    {
                        "rank": rank,
                        "worker_id": rank - 1,
                        "host": "localhost",
                        "num_sub_workers": 1,
                        "platform": "a2a3sim",
                    }
                    for rank in (1, 2)
                ],
            }
        )
    )
    mod = "tests.ut.py.test_worker.test_remote_zero_residual"
    records = {
        rank: {
            "startup_hook": {
                "import_path": mod + ":acquire_epoch",
                "parameters": {"marker": str(tmp_path / f"rank-{rank}"), "reject": during_startup and rank == 2},
            }
        }
        for rank in (1, 2)
    }
    if during_startup:
        with pytest.raises(RuntimeError, match="task_completed must be callable"):
            run_supervisor(str(topology), mod + ":fail_controller", mpirun_path=launcher, startup_by_rank=records)
    else:
        assert (
            run_supervisor(str(topology), mod + ":fail_controller", mpirun_path=launcher, startup_by_rank=records) != 0
        )
    for rank in (1, 2):
        snapshot = json.loads((tmp_path / f"rank-{rank}").read_text())
        pids = [snapshot["pid"]]
        names = [snapshot["shm"]]
        if not during_startup:
            assert len(snapshot["subworkers"]) == 1
            assert snapshot["runtime_shm"]
            pids.extend(snapshot["subworkers"])
            names.extend(snapshot["runtime_shm"])
        for pid in pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
        for name in names:
            with pytest.raises(FileNotFoundError):
                SharedMemory(name=name)
