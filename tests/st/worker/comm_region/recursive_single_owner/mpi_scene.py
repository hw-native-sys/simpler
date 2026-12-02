# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Execute the same application and resource-release oracle in independent MPI ranks."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import ChipCallable, TaskArgs
from simpler.worker import RemoteCallable

from ._helpers import (
    _RUNTIME,
    _chip_task_args,
    build_chip_callable,
    install_lifecycle_recorder,
    make_l3_submit,
    run_two_lifecycles,
)

_MODULE = "recursive_single_owner.mpi_scene"


def death_hook(context):
    Path(context.parameters["journal"]).with_suffix(".pid").write_text(str(os.getpid()))


def leaf_hook(context):
    journal = Path(context.parameters["journal"])
    recorder = install_lifecycle_recorder(context.inner_worker, journal)

    class State:
        def close(self):
            recorder.restore()

    return State()


def forward(orch, args, cfg):
    count = args.scalar_count() - 4
    digest = b"".join(int(args.scalar(index)).to_bytes(8, "little") for index in range(count, count + 4))
    chip_args = TaskArgs()
    for index in range(count):
        chip_args.add_scalar(int(args.scalar(index)))
    orch.submit_next_level(get_inner_handle(digest.hex()), chip_args, cfg, worker=0)


def controller(context):
    params = context.startup_parameters
    lvl = context.topology.controller_level
    cfg = {"platform": params["platform"], "runtime": _RUNTIME} if lvl == 4 else {}
    worker = context.create_worker(**cfg)
    if params["case"] != "success":
        # The ordinary scene can load without importing the fault-injection test module.
        from .test_fault_injection import exercise_fault  # noqa: PLC0415

        if lvl == 4:
            worker.init()
        exercise_fault(worker, params)
        return
    chip = worker.register(ChipCallable.from_bytes(params["chip"]))
    recorder = install_lifecycle_recorder(worker, Path(params["journal"]))
    try:
        if lvl == 3:
            submit = make_l3_submit(chip)
            provider_path = "L3/L2[0]"
        else:
            handle = worker.register(RemoteCallable(f"{_MODULE}:forward"), workers=[0])

            def submit(orch, region, cfg):
                args = _chip_task_args(region)
                for offset in range(0, len(chip.digest), 8):
                    args.add_scalar(int.from_bytes(chip.digest[offset : offset + 8], "little"))
                orch.submit_next_level(handle, args, cfg, worker=0)

            provider_path = "L4/L3[0]/L2[0]"
            worker.init()
        run_two_lifecycles(worker, provider_path=provider_path, submit_chip=submit, recorder=recorder)
    finally:
        recorder.restore()


def launch_scene(level, platform, device, directory, monkeypatch, *, case="success"):
    package_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([package_root, os.environ.get("PYTHONPATH", "")]))
    nodes = []
    common = dict(host="localhost", platform=platform, worker_id=0, runtime=_RUNTIME)
    if level == 4:
        nodes.append(dict(rank=1, level=3, parent_rank=0, **common))
    leaf = len(nodes) + 1
    nodes.append(dict(rank=leaf, level=2, parent_rank=leaf - 1, device_ids=[device], **common))
    topology = MpiDirectTopology.from_dict(
        dict(controller_level=level, controller_platform=platform, executor_ranks=nodes)
    )
    journal = str(directory / "lifecycle.bin")
    parameters = dict(journal=journal, platform=platform, case=case)
    if case == "success":
        chip = build_chip_callable(platform)
        parameters["chip"] = ctypes.string_at(chip.buffer_ptr(), chip.buffer_size())
    records = {
        0: {"parameters": parameters},
        leaf: {"startup_hook": {"import_path": f"{_MODULE}:leaf_hook", "parameters": {"journal": journal}}},
    }
    if case != "success":
        records = {0: {"parameters": parameters}}
    if case == "death":
        records[1] = {"startup_hook": {"import_path": f"{_MODULE}:death_hook", "parameters": {"journal": journal}}}
    reports = {}
    result = run_supervisor(topology, f"{_MODULE}:controller", startup_by_rank=records, cleanup_reports=reports)
    if case == "death":
        assert Path(journal).with_suffix(".death").is_file()
        assert result != 0
        assert reports[1].cleanup == "unknown"
        assert not Path(journal).with_suffix(".release").exists()
        return
    assert result == 0
    assert set(reports) == set(range(topology.world_size))
    assert all(r.cleanup == "succeeded" for r in reports.values())
