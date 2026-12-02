# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Launch a two-rank MPI tree with a CPU driver and shared native fault controls."""

import ctypes
import functools
import json
import os
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology


def install_driver():
    from simpler_setup.runtime_builder import RuntimeBuilder  # noqa: PLC0415

    library = Path(os.environ["SIMPLER_TEST_CHIP_DSO"])
    control = ctypes.CDLL(str(library))
    if control.test_progress_init() != 0:
        raise RuntimeError("test driver cannot map its shared control file")
    bins = SimpleNamespace(host_path=library, aicpu_path=os.devnull, aicore_path=os.devnull)
    RuntimeBuilder.get_binaries = lambda *_: bins
    return control


class ChipRankCase:
    def __init__(self, tmp_path, library, monkeypatch, pipeline_depth, launch_depth, semantic):
        self.monkeypatch = monkeypatch
        self.semantic = semantic
        self.topology = MpiDirectTopology.from_dict(
            dict(
                controller_level=3,
                controller_host="localhost",
                controller_platform="a2a3sim",
                controller_admission=dict(pipeline_depth=pipeline_depth, launch_depth=launch_depth),
                executor_ranks=[
                    dict(
                        rank=1,
                        level=2,
                        worker_id=0,
                        parent_rank=0,
                        host="localhost",
                        platform="a2a3sim",
                        comm_profile="sim",
                        device_ids=[0],
                        global_device_ranks=[0],
                    )
                ],
            )
        )
        control = tmp_path / "native-control"
        control.write_bytes(bytes(4096))
        (tmp_path / "sitecustomize.py").write_text(
            "from tests.ut.py.test_worker._mpi_chip_harness import install_driver\n"
            "chip_test_driver = install_driver()\n",
            encoding="utf-8",
        )
        monkeypatch.setenv("SIMPLER_TEST_CHIP_DSO", str(library))
        monkeypatch.setenv("SIMPLER_TEST_CHIP_CONTROL", str(control))
        monkeypatch.setenv(
            "PYTHONPATH", os.pathsep.join((str(tmp_path), str(Path.cwd()), os.environ.get("PYTHONPATH", "")))
        )

    def run(self, name, parameters):
        launcher = shutil.which("mpiexec") or shutil.which("mpirun")
        if not launcher:
            return pytest.skip("requires MPI launcher")
        self.monkeypatch.setenv("SIMPLER_TEST_CHIP_CASE", json.dumps([name, parameters, self.semantic]))
        reports = {}
        assert (
            run_supervisor(
                self.topology,
                "tests.ut.py.test_chip_worker:mpi_chip_driver_case",
                mpirun_path=launcher,
                python_executable=sys.executable,
                cleanup_reports=reports,
            )
            == 0
        )
        assert set(reports) == {0, 1}


def mpi_chip_case(method):
    @functools.wraps(method)
    def launch(self, *args, **kwargs):
        fixtures = [v for v in (*args, *kwargs.values()) if isinstance(v, ChipRankCase)]
        (case,) = fixtures
        return case.run(method.__name__, {k: v for k, v in kwargs.items() if v is not case})

    return launch
