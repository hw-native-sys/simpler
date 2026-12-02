# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Launch a CPU MPI application and verify every participating rank's shutdown receipt."""

import os
import shutil
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest
from simpler.callable_identity import build_python_import_descriptor, compute_callable_hashid, hashid_to_digest
from simpler.mpi_direct_supervisor import run_supervisor


def mpi_test_launcher(monkeypatch) -> str:
    launcher = shutil.which("mpiexec") or shutil.which("mpirun")
    if not launcher:
        return pytest.skip("MPI launcher required for the direct executor test")
    pytest.importorskip("mpi4py")
    roots = [str(Path(__file__).parent), str(Path(__file__).parents[1]), *sys.path]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(roots))
    return launcher


def run_mpi_app(monkeypatch, topology, entry, *, controller_entry="app", launcher=None):
    if launcher is None:
        launcher = mpi_test_launcher(monkeypatch)
    reports = {}
    code = run_supervisor(
        topology, entry, controller_entry=controller_entry, mpirun_path=launcher, cleanup_reports=reports
    )
    assert code == 0
    roles = [f"L{topology.controller_level}", *(spec.report_role for spec in topology.executors)]
    assert [(reports[rank].role, reports[rank].cleanup) for rank in range(topology.world_size)] == [
        (role, "succeeded") for role in roles
    ]


@contextmanager
def inner_sub_callable(root, fn, *, children=(0,)):
    target = f"{fn.__module__}:{fn.__qualname__}"
    digest = hashid_to_digest(compute_callable_hashid(build_python_import_descriptor(fn.__module__, fn.__qualname__)))
    committed = []
    try:
        for child in children:
            reply = root._worker.remote_prepare_register(
                child, "INNER_L3_WORKER", "PYTHON_IMPORT", target.encode(), digest
            )
            assert reply.ok, reply.error_message
            reply = root._worker.remote_commit_register(child, "INNER_L3_WORKER", "PYTHON_IMPORT", digest)
            assert reply.ok, reply.error_message
            committed.append(child)
        yield digest
    finally:
        for child in committed:
            reply = root._worker.remote_unregister(child, "INNER_L3_WORKER", "PYTHON_IMPORT", digest)
            assert reply.ok, reply.error_message
