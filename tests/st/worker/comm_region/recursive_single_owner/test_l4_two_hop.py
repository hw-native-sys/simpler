#!/usr/bin/env python3
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Private L4→L3→L2 two-hop delegated-region scene test."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from simpler.remote_l3_session import get_inner_handle
from simpler.task_interface import DataType, TaskArgs
from simpler.worker import RemoteCallable, Worker
from simpler.worker_chip_orch_comm import NotifyOp

from ._helpers import (
    _DATA_READY_COUNTER,
    _HEADER,
    _HEADER_BYTES,
    _RUNTIME,
    SUCCESS_PLATFORMS,
    _chip_task_args,
    _LifecycleEventKind,
    _write_header,
    build_chip_callable,
    close_owned_workers,
    create_live_region,
    install_lifecycle_recorder,
    make_l3_forward,
    make_l4_submit,
    run_two_lifecycles,
)


def _mpi_forward(orch, args, cfg):
    scalar_count = args.scalar_count() - 4
    digest = b"".join(int(args.scalar(index)).to_bytes(8, "little") for index in range(scalar_count, scalar_count + 4))
    task_args = TaskArgs()
    for index in range(scalar_count):
        task_args.add_scalar(int(args.scalar(index)))
    orch.submit_next_level(get_inner_handle(digest.hex()), task_args, cfg, worker=0)


@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3", "a5"])
@pytest.mark.direct_mpi
def test_mpi_l4_two_hop_two_lifecycles(mpi_two_hop):
    worker, submit, recorder = mpi_two_hop
    run_two_lifecycles(
        worker,
        provider_path="L4/L3[0]/L2[0]",
        submit_chip=submit,
        recorder=recorder,
        provider_forked=False,
    )


@pytest.mark.platforms(["a2a3sim", "a5sim"])
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.direct_mpi
def test_mpi_l4_two_hop_provider_drain(mpi_two_hop, st_platform):
    worker, submit, recorder = mpi_two_hop

    def fail_provider(orch, _args, cfg):
        region = create_live_region(orch, "L4/L3[0]/L2[0]")
        header = orch.alloc([_HEADER_BYTES], DataType.UINT8)
        _write_header(header, seq=1, opcode=3)
        region.payload_write(0, header, nbytes=_HEADER.size)
        region.counter(_DATA_READY_COUNTER).notify(1, NotifyOp.Set)
        submit(orch, region, cfg)

    probe = worker.register(lambda *_: pytest.fail("L4 admitted work after its L2 provider drained"), kind="orch")
    expected = "failed with code -9" if st_platform == "a5sim" else "channel unknown opcode"
    with pytest.raises(RuntimeError, match=expected):
        worker.run(worker.register(fail_provider, kind="orch"))
    assert recorder.events()[-1][0] == _LifecycleEventKind.RELEASE_RESULT
    assert not worker._region_instance_registry._instances
    with pytest.raises(RuntimeError, match="no further work is admitted"):
        worker.run(probe)


@pytest.mark.manual(["a5"])
@pytest.mark.platforms(SUCCESS_PLATFORMS)
@pytest.mark.device_count(1)
@pytest.mark.runtime(_RUNTIME)
@pytest.mark.manual(["a2a3"])
def test_l4_two_hop_two_lifecycles(st_platform, st_device_ids):
    chip_callable = build_chip_callable(st_platform)
    l3 = Worker(
        level=3,
        device_ids=[int(st_device_ids[0])],
        num_sub_workers=0,
        platform=st_platform,
        runtime=_RUNTIME,
        l2_transport="mailbox",
    )
    worker = None
    recorder = None
    primary = None
    try:
        chip_handle = l3.register(chip_callable)
        worker = Worker(level=4, num_sub_workers=0, platform=st_platform, runtime=_RUNTIME)
        recorder = install_lifecycle_recorder(worker)
        l3_worker_id = worker.add_worker(l3)
        worker.register(chip_callable)
        l3_orch_handle = worker.register(make_l3_forward(chip_handle))
        worker.init()
        run_two_lifecycles(
            worker,
            provider_path=f"L4/L3[{int(l3_worker_id)}]/L2[0]",
            submit_chip=make_l4_submit(l3_orch_handle, int(l3_worker_id)),
            recorder=recorder,
        )
    except BaseException as exc:
        primary = exc
        raise
    finally:
        try:
            close_owned_workers(primary, worker, l3)
        finally:
            if recorder is not None and recorder.restore is not None:
                recorder.restore()


@pytest.fixture
def mpi_two_hop(st_platform, st_device_ids, monkeypatch, require_mpi):
    require_mpi(native=True, default_mpich=True)
    package_root = str(Path(__file__).resolve().parents[1])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([package_root, os.environ.get("PYTHONPATH", "")]))
    platform, device = st_platform, int(st_device_ids[0])
    with Worker(
        level=4,
        deployment={"children": [{"device_ids": [device], "platform": platform, "runtime": _RUNTIME}]},
    ) as worker:
        chip = worker.register(build_chip_callable(platform))
        forward = worker.register(RemoteCallable(f"{__name__}:_mpi_forward"), workers=[0])
        recorder = install_lifecycle_recorder(worker)
        try:
            worker.init()

            def submit(orch, region, cfg):
                args = _chip_task_args(region)
                for offset in range(0, len(chip.digest), 8):
                    args.add_scalar(int.from_bytes(chip.digest[offset : offset + 8], "little"))
                orch.submit_next_level(forward, args, cfg, worker=0)

            yield worker, submit, recorder
        finally:
            if recorder.restore is not None:
                recorder.restore()
