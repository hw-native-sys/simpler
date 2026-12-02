# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Launch colocated CCU chip owners and retain their start and shutdown evidence."""

import ctypes
import os
from pathlib import Path

from simpler.ccu import ChipCcuRunSet
from simpler.mpi_direct_supervisor import run_supervisor
from simpler.mpi_direct_topology import MpiDirectTopology

_MODULE = "tests.st.a5.tensormap_and_ringbuffer.ccu_native_domain.mpi_scene"


def image(callable):
    return ctypes.string_at(callable.buffer_ptr(), callable.buffer_size())


def observe_leaf(context):
    params = context.parameters
    Path(params["pid_file"]).write_text(str(os.getpid()))
    fifo = params.get("begin_fifo")
    if not fifo:
        return None
    original = ChipCcuRunSet.begin

    def begin(mission):
        original(mission)
        # The peer is deliberately absent until the controller observes this receipt.
        ChipCcuRunSet.begin = original
        fd = os.open(fifo, os.O_WRONLY)
        try:
            os.write(fd, b"1")
        finally:
            os.close(fd)

    ChipCcuRunSet.begin = begin

    class Observer:
        def close(self):
            ChipCcuRunSet.begin = original

    return Observer()


def launch(controller, platform, devices, runtime, directory, parameters, *, observe_begin=False):
    directory.mkdir(parents=True, exist_ok=True)
    ranks = [
        dict(
            rank=i + 1,
            parent_rank=0,
            worker_id=i,
            level=2,
            host="localhost",
            platform=platform,
            runtime=runtime,
            device_ids=[int(device)],
        )
        for i, device in enumerate(devices)
    ]
    topology = MpiDirectTopology.from_dict(
        dict(controller_level=3, controller_platform=platform, controller_runtime=runtime, executor_ranks=ranks)
    )
    fifo = directory / "first-ccu-mission"
    if observe_begin:
        os.mkfifo(fifo)
        parameters["begin_fifo"] = str(fifo)
    records = {0: {"parameters": parameters}}
    pids = []
    for rank in ranks:
        pid_file = directory / f"rank-{rank['rank']}.pid"
        pids.append(pid_file)
        params = {"pid_file": str(pid_file)}
        if observe_begin and rank["worker_id"] == 0:
            params["begin_fifo"] = str(fifo)
        records[rank["rank"]] = {"startup_hook": {"import_path": f"{_MODULE}:observe_leaf", "parameters": params}}
    reports = {}
    assert run_supervisor(topology, controller, startup_by_rank=records, cleanup_reports=reports) == 0
    assert set(reports) == set(range(topology.world_size))
    assert all(report.cleanup == "succeeded" for report in reports.values())
    owners = {int(path.read_text()) for path in pids}
    assert len(owners) == len(devices)
    for pid in owners:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        raise AssertionError(f"CCU chip owner {pid} survived the MPI job")
    return owners
